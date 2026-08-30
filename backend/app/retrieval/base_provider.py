"""
Provider 抽象基类。

为什么存在:
    ScholarSpace 的论文候选来自多个"来源（Source / Provider）"：
        - 本地库 LocalProvider：已入库的 paper / paper_chunk 通过 DB 检索召回。
        - 外部 Provider：SemanticScholar / arXiv / OpenAlex 等，通过 HTTP API 检索。
    若让 SearchService 直接依赖具体实现，会导致代码"每加一个 Provider 改一次主流程"，
    违背开闭原则。
    抽象基类 `BaseProvider` 强制所有 Provider 暴露统一接口：
        search(query, filters) -> List[PaperCandidate]
    Search Workflow（SourceRouter / SearchService）只依赖这个接口，
    不关心论文来自本地还是互联网。

Provider 返回格式约束:
    统一返回 PaperCandidate，Schema 见 retrieval.schemas。
    每个字段含义在 schemas 中有中文注释。

Provider 并发:
    SourceRouter 通过 asyncio.gather 并发调用各 Provider，
    因此 search 方法必须是 async。
    同步 DB 查询或阻塞 HTTP 调用须自行在线程池/async client 中执行。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from app.retrieval.schemas import PaperCandidate, SearchFilters


class BaseProvider(ABC):
    """
    所有论文 Provider 的抽象基类。

    子类必须实现:
        name      (property): Provider 唯一标识（如 "local" / "semantic_scholar"）
        search    (async)   : 给定 query + filters，返回 PaperCandidate 列表

    子类可以选实现:
        enabled   (property): Provider 是否启用（例如需要 API Key）
        is_circuit_open (method): 熔断器是否打开（外部 Provider 覆盖）
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Provider 名称（唯一标识）。

        使用方:
            - SourceRouter 映射"来源名→Provider"。
            - CanonicalResolver 合并来源时写入 source_tuples。
            - 统计 Provider Statistics（学习闭环）。
        """

    @property
    def enabled(self) -> bool:
        """
        Provider 是否可用。

        默认 True：本地库 / Mock 外部来源通常恒为 True。
        真实外部来源（如 SemanticScholar 用 API key）可按需覆盖：
            return bool(S2_API_KEY)
        """
        return True

    def is_circuit_open(self) -> bool:
        """
        熔断器是否打开（外部 Provider 覆盖此方法）。

        为什么存在:
            外部 Provider 接入 CircuitBreaker 后，SourceRouter 在构造并发任务前
            检查各 Provider 熔断状态。若所有外部 Provider 都熔断，SourceRouter
            自动降级只查 LocalProvider，避免无谓的 HTTP 调用。

        返回:
            True 表示熔断中（应跳过此 Provider）。
            默认 False（LocalProvider 无熔断器，永不熔断）。

        调用位置:
            SourceRouter.route() 在构造任务前检查。
        """
        return False

    @abstractmethod
    async def search(
        self,
        query: str,
        filters: SearchFilters,
        *,
        session_id: Optional[int] = None,
    ) -> List[PaperCandidate]:
        """
        按查询 + 过滤器检索论文。

        参数:
            query:
                规范化后的单个检索词（自然语言短语或布尔表达式均可）。
                扩展 query（多 query）应由上层拆成多次调用。
            filters:
                硬过滤约束（年份 / venue / 作者 / 最低引用 / 类型 / OA 等）。
                Provider 可以：
                    - 服务端过滤（外部 API 支持时，效率最高）。
                    - 或客户端兜底过滤（返回后按 filters 筛）。
                最终返回结果"必须满足 filters"，SourceRouter 不再对 Provider 内部重复过滤。
            session_id:
                可选，搜索会话 ID，用于 Provider 内部写入 paper_source_record 或调试日志。

        返回:
            List[PaperCandidate]：
                - 长度 <= filters.top_k。
                - 已通过自身的"内部去重 + 过滤"。
                - 若发生错误（HTTP 失败等），应 log 后返回 []，不抛异常。
                  异常会破坏 SourceRouter 的 asyncio.gather，导致其他 Provider 也中断。
        """
