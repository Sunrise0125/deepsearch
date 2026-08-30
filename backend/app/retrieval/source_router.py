"""
Provider Registry + Source Router（矩阵式并发）。

架构修正（关键）：
    不是"每个 PlannedQuery 绑定单一 Provider"。
    而是"每个扩展 Query 对所有启用的 Provider 并发执行"。
    规模 T = len(queries) × len(enabled_providers)。
    参考 paperfinder：for query in queries: for src in enabled_sources: search(...)，
    只是这里全部并发化（asyncio.gather），线性循环改为并行矩阵。

两层设计:
    ProviderRegistry: 静态注册 Provider 实例（stub/local）。
    SourceRouter:     接收 PlannedQuery 列表 + filters + enabled_providers 白名单，
                      产出矩阵式并发任务，扁平化返回 PaperCandidate 列表。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional

from sqlalchemy.orm import Session

from app.retrieval.base_provider import BaseProvider
from app.retrieval.providers import (
    ArXivProvider,
    LocalProvider,
    OpenAlexProvider,
    PubMedProvider,
    SemanticScholarProvider,
)
from app.retrieval.schemas import PaperCandidate, PlannedQuery, SearchFilters

logger = logging.getLogger(__name__)


# Provider 构造函数类型：可选接收 DB Session，返回 Provider 实例
ProviderFactory = Callable[..., BaseProvider]


@dataclass
class ProviderRegistry:
    """
    Provider 注册表。

    设计:
        - name → Provider 单例。
        - LocalProvider 需要 db Session（按需 build），stub 不需要。
        - 调用方通过 register / get / list_names 统一管理。
    """

    _providers: Dict[str, BaseProvider] = field(default_factory=dict)

    # --- 基础增改查 ---
    def register(self, provider: BaseProvider) -> None:
        self._providers[provider.name] = provider

    def get(self, name: str) -> Optional[BaseProvider]:
        return self._providers.get(name)

    def list_names(self) -> List[str]:
        return sorted(self._providers.keys())

    # --- 构建标准注册表：骨架阶段默认 Local + S2 stub + arXiv stub ---
    @classmethod
    def build_default(cls, db: Optional[Session] = None) -> "ProviderRegistry":
        reg = cls()
        # 外部 stub Provider 不依赖 DB
        reg.register(SemanticScholarProvider())
        reg.register(ArXivProvider())
        reg.register(OpenAlexProvider())
        reg.register(PubMedProvider())
        # LocalProvider 需要 DB session
        if db is not None:
            reg.register(LocalProvider(db))
        return reg

    def enabled_providers(
        self,
        whitelist: Optional[Iterable[str]] = None,
    ) -> List[BaseProvider]:
        """
        根据白名单 + Provider.enabled 条件返回最终要执行的 Provider 列表。

        与用户需求对齐："一个领域有几个平台可选，每个平台对每个 query 都并行检索"。
        白名单即"当前领域的可选平台集合"；None 表示全部启用。
        """
        wl_set = set(whitelist) if whitelist else None
        result: List[BaseProvider] = []
        for name in sorted(self._providers.keys()):
            p = self._providers[name]
            if not p.enabled:
                continue
            if wl_set is not None and name not in wl_set:
                continue
            result.append(p)
        return result


@dataclass
class SourceRouter:
    """
    矩阵式并发路由：(queries × providers) → gather → flatten → List[PaperCandidate]。

    使用方式:
        router = SourceRouter(registry=ProviderRegistry.build_default(db))
        cands, stats = await router.route(planned_queries, filters)

    为什么需要 SourceRouter 独立出来:
        SearchService 不应该知道"有哪些 Provider 以及如何并发"，
        它只消费"统一的候选集合 + 统计信息"。
    """

    registry: ProviderRegistry

    async def route(
        self,
        queries: List[PlannedQuery],
        filters: SearchFilters,
        *,
        enabled_providers: Optional[List[str]] = None,
        session_id: Optional[int] = None,
        per_provider_top_k: Optional[dict[str, int]] = None,
    ) -> tuple[List[PaperCandidate], dict]:
        """
        矩阵式并发检索。

        步骤:
            1. 依据 enabled_providers 白名单 + Provider.enabled 条件得到最终 providers。
            2. 对每个 (query, provider) 对发起一个 provider.search 调用。
               若 per_provider_top_k 指定了该 provider 的 top_k，则用副本覆盖 filters.top_k。
            3. 使用 asyncio.gather(return_exceptions=True)：
               单个 provider 失败不影响其他，异常被转为空列表并记录。
            4. 把 N×M 个结果扁平化为单一 PaperCandidate 列表，同时带上统计。

        返回:
            (candidates, stats)
            stats: { call_count, provider_count, per_call_ok/fail, errors }
        """
        providers = self.registry.enabled_providers(enabled_providers)

        # ⑦ 熔断后降级：检查各外部 Provider 熔断状态
        external = [p for p in providers if p.name != "local"]
        open_external = [p for p in external if p.is_circuit_open()]
        if open_external:
            logger.warning(
                "熔断中的外部 Provider: %s",
                [p.name for p in open_external],
            )
            # 过滤掉熔断的 Provider
            providers = [p for p in providers if not p.is_circuit_open()]
            # 如果所有外部 Provider 都熔断，降级只查 LocalProvider
            if providers and not any(p.name != "local" for p in providers):
                logger.warning("所有外部 Provider 熔断，降级只查 LocalProvider")
            elif not providers:
                # 极端情况：连 LocalProvider 都不在 enabled 列表
                logger.error("没有可用 Provider（含 LocalProvider），返回空结果")
                return [], {
                    "call_count": 0,
                    "provider_count": 0,
                    "calls_ok": 0,
                    "calls_fail": 0,
                    "errors": ["all_providers_circuit_open"],
                }

        call_count = len(queries) * len(providers)

        # 构造并发任务，附带元信息便于异常归类
        async def _run(p: BaseProvider, q: PlannedQuery) -> tuple[BaseProvider, PlannedQuery, List[PaperCandidate] | Exception]:
            try:
                # 若指定了按平台 top_k，为该 provider 创建 filters 副本
                f = filters
                if per_provider_top_k and p.name in per_provider_top_k:
                    f = filters.model_copy(update={"top_k": per_provider_top_k[p.name]})
                cands = await p.search(q.query_text, f, session_id=session_id)
                return (p, q, cands)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Provider.search 失败: provider=%s query=%s err=%s", p.name, q.query_text, exc)
                return (p, q, exc)

        tasks = [
            _run(provider, q)
            for q in queries
            for provider in providers
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        candidates: List[PaperCandidate] = []
        ok = fail = 0
        errors: List[str] = []
        # 统计 provider_scores：保留 (provider, q) 的 max 融合权值
        per_query_weight = {q.query_text: q.weight for q in queries}

        for res in results:
            # gather 的 return_exceptions 会把 _run 自身异常转为 Exception 对象
            if isinstance(res, Exception):
                fail += 1
                errors.append(f"task-level: {res!r}")
                continue
            p, q, payload = res
            if isinstance(payload, Exception):
                fail += 1
                errors.append(f"{p.name}/{q.query_text[:40]}: {payload!r}")
                continue
            # 候选：应用 PlannedQuery 的权重（放 provider_score 乘积，不直接改原值，留在 extra）
            weight = per_query_weight.get(q.query_text, 1.0)
            for cand in payload:
                if cand.provider_score is not None:
                    cand.provider_score = cand.provider_score * weight
                cand.extra = dict(cand.extra or {})
                cand.extra.setdefault("query_weights", []).append(
                    {"query": q.query_text, "type": q.query_type, "weight": weight, "provider": p.name}
                )
                candidates.append(cand)
            ok += 1

        stats = {
            "call_count": call_count,
            "provider_count": len(providers),
            "calls_ok": ok,
            "calls_fail": fail,
            "errors": errors,
        }
        return candidates, stats
