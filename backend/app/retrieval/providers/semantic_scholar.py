"""
Semantic Scholar Provider（真实 API 实现 + 弹性基础设施）。

责任:
    - 对接 Semantic Scholar Graph API（https://api.semanticscholar.org/graph/v1/paper/search），
      把 S2 返回的 JSON 映射为统一的 PaperCandidate 列表。
    - 在客户端兜底执行 SearchFilters 硬过滤（S2 服务端仅支持部分过滤维度）。
    - 弹性基础设施（resilience.py）:
        ① 指数退避 + Jitter（替代固定 2s 等待，防 thundering herd）
        ② 熔断器（连续失败 5 次暂停 60s）
        ③ 主动限流（S2 配额 1 req/s，不等 429）
        ④ 响应缓存（Redis TTL 5min，相同 query 不重复调 API）
        ⑤ 连接池复用（全局 SharedHttpClient，不每次 new AsyncClient）
        ⑥ API Key 轮换（多 Key 逗号分隔，单 Key 耗尽自动切换）
    - API 不可达时返回空列表，绝不抛异常（避免破坏 SourceRouter 的 asyncio.gather）。

为什么独立成文件:
    - 与 stubs.py 解耦：保留 stubs.py 用于离线测试与向后兼容。
    - S2 的字段映射 / publicationTypes 推断逻辑较复杂，单独成文件便于维护。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, List, Optional

import httpx

from app.core.config import settings
from app.retrieval.base_provider import BaseProvider
from app.retrieval.providers.resilience import (
    ApiKeyRotator,
    CircuitBreaker,
    RateLimiter,
    ResponseCache,
    SharedHttpClient,
    exponential_backoff_with_jitter,
)
from app.retrieval.schemas import PaperCandidate, SearchFilters

logger = logging.getLogger(__name__)

# S2 Graph API 检索端点
_S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"

# 请求字段：覆盖 PaperCandidate 所需全部来源字段
_S2_FIELDS = (
    "paperId,title,abstract,year,authors,externalIds,"
    "citationCount,influentialCitationCount,venue,openAccessPdf,url,publicationTypes"
)

# 单请求超时（秒）
_S2_TIMEOUT = 5.0
# 最大重试次数（含首次共发起 3 次请求）
_S2_MAX_RETRIES = 3

# venue_impact 默认值：后续从 venue_master 查表覆盖，此处给中性默认
_DEFAULT_VENUE_IMPACT = 0.5

# === 弹性基础设施实例（模块级单例，进程内复用） ===
# ② 熔断器：连续失败 5 次暂停 60s
_breaker = CircuitBreaker("semantic_scholar", threshold=5, cooldown_seconds=60.0)
# ③ 主动限流：S2 无 Key 配额 1 req/s（1000ms interval）
_rate_limiter = RateLimiter("semantic_scholar", min_interval=1.0)
# ④ 响应缓存：TTL 5min
_cache = ResponseCache("semantic_scholar", ttl=300)
# ⑥ API Key 轮换：从 config.S2_API_KEYS 逗号分隔读取
_key_rotator = ApiKeyRotator(
    [k.strip() for k in settings.S2_API_KEYS.split(",") if k.strip()]
)


def _infer_venue_type(publication_types: Optional[List[str]]) -> Optional[str]:
    """
    根据 S2 publicationTypes 推断 venue_type。

    输入:
        publication_types: S2 返回的 publicationTypes 数组（如 ["Conference"]、["JournalArticle"]）。
    输出:
        标准化 venue_type: "conference" / "journal"，缺数据时返回 None。
    调用流程:
        若数组含 "Conference" → "conference"；
        否则若含 "JournalArticle" 或 "Review" → "journal"；
        否则 None。
    数据库操作:
        无（纯内存映射）。
    """
    if not publication_types:
        return None
    if "Conference" in publication_types:
        return "conference"
    if "JournalArticle" in publication_types or "Review" in publication_types:
        return "journal"
    return None


def _map_s2_paper(raw: dict) -> Optional[PaperCandidate]:
    """
    把 S2 单条 paper JSON 映射为 PaperCandidate。

    输入:
        raw: S2 API data 数组中的单条 paper dict。
    输出:
        PaperCandidate 实例；若缺少 paperId/title 等关键字段则返回 None（跳过该条）。
    调用流程:
        1. 取 paperId 作为 source_paper_id，缺失则丢弃。
        2. 解析 authors -> [name, ...]。
        3. 解析 externalIds -> doi / arxiv_id。
        4. 解析 openAccessPdf.url -> pdf_url（不存在则 None）。
        5. 根据 publicationTypes 推断 venue_type，venue_name 取 venue 字段。
        6. venue_impact 用默认值（后续由 venue_master 查表覆盖）。
    数据库操作:
        无。
    """
    paper_id = raw.get("paperId")
    title = raw.get("title")
    if not paper_id or not title:
        # 关键字段缺失，丢弃避免下游归一化崩溃
        return None

    authors_raw = raw.get("authors") or []
    authors = [a.get("name") for a in authors_raw if a.get("name")]

    external_ids = raw.get("externalIds") or {}
    doi = external_ids.get("DOI")
    arxiv_id = external_ids.get("ArXiv")

    open_access_pdf = raw.get("openAccessPdf") or {}
    pdf_url = open_access_pdf.get("url") if isinstance(open_access_pdf, dict) else None

    venue_name = raw.get("venue") or None
    venue_type = _infer_venue_type(raw.get("publicationTypes"))

    return PaperCandidate(
        source_provider="semantic_scholar",
        source_paper_id=paper_id,
        paper_id=None,
        title=title,
        abstract=raw.get("abstract"),
        authors=authors,
        year=raw.get("year"),
        publish_date=None,  # S2 仅返回 year，无精确日期
        doi=doi,
        arxiv_id=arxiv_id,
        venue_name=venue_name,
        venue_type=venue_type,
        venue_impact=_DEFAULT_VENUE_IMPACT,
        citations=raw.get("citationCount"),
        influential_citations=raw.get("influentialCitationCount"),
        open_access=bool(pdf_url),
        pdf_url=pdf_url,
        source_url=raw.get("url"),
        language="en",
        keywords=[],
        provider_score=None,
        extra={"source_api": "semantic_scholar_graph_v1"},
    )


def _passes_filters(paper: PaperCandidate, filters: SearchFilters) -> bool:
    """
    客户端硬过滤：判断单条 PaperCandidate 是否满足 SearchFilters。

    输入:
        paper: 已映射的 PaperCandidate。
        filters: SearchFilters 硬过滤条件。
    输出:
        True 表示通过过滤，应保留；False 表示丢弃。
    调用流程:
        依次检查 year_min/year_max/venues/publication_types/min_citations/
        min_influential_citations/open_access_only/author 八个维度，任一不满足即返回 False。
    数据库操作:
        无。
    """
    if filters.year_min is not None and (paper.year is None or paper.year < filters.year_min):
        return False
    if filters.year_max is not None and (paper.year is None or paper.year > filters.year_max):
        return False
    if filters.venues:
        if not paper.venue_name or not any(
            v.lower() == paper.venue_name.lower() for v in filters.venues
        ):
            return False
    if filters.publication_types:
        if not paper.venue_type or paper.venue_type not in filters.publication_types:
            return False
    if filters.min_citations is not None:
        if paper.citations is None or paper.citations < filters.min_citations:
            return False
    if filters.min_influential_citations is not None:
        if (
            paper.influential_citations is None
            or paper.influential_citations < filters.min_influential_citations
        ):
            return False
    if filters.open_access_only and not paper.open_access:
        return False
    if filters.author:
        if not any(filters.author.lower() in a.lower() for a in paper.authors):
            return False
    return True


class SemanticScholarProvider(BaseProvider):
    """
    Semantic Scholar Provider（真实 API 实现）。

    设计目的:
        - 替代 stubs.py 中的 mock 版本，对接真实的 S2 Graph API。
        - 输出格式与 LocalProvider / ArXivProvider 完全一致（PaperCandidate），
          供 SourceRouter 统一调度。
        - 失败优雅降级：网络错误 / 限流 / 超时全部返回空列表，不破坏并发检索。
    """

    @property
    def name(self) -> str:
        return "semantic_scholar"

    def is_circuit_open(self) -> bool:
        """S2 熔断器是否打开（SourceRouter 调用检查是否降级）。"""
        return not _breaker.can_call()

    async def search(
        self,
        query: str,
        filters: SearchFilters,
        *,
        session_id: Optional[int] = None,
    ) -> List[PaperCandidate]:
        """
        调用 S2 Graph API 检索论文并返回 PaperCandidate 列表。

        弹性流程（6 步）:
            ① 熔断器检查: _breaker.can_call() → False 则直接返回 []（已熔断）
            ② 响应缓存: _cache.get() → 命中则直接返回（不调 API）
            ③ 主动限流: _rate_limiter.wait() → 主动 sleep 控 QPS（不等 429）
            ④ 连接池 + Key 轮换: SharedHttpClient + _key_rotator.next_key()
            ⑤ 指数退避重试: 429/非 200/异常 → backoff(attempt) 后重试
            ⑥ 成功: _cache.set() + _breaker.on_success(); 失败: _breaker.on_fail()

        输入:
            query: 用户检索词（自然语言短语）。
            filters: SearchFilters 硬过滤；top_k 控制单 Provider 返回数量上限。
            session_id: 可选，搜索会话 ID，仅写入 extra 供审计。
        输出:
            List[PaperCandidate]：已通过客户端硬过滤，长度 <= filters.top_k。
            API 不可达时返回 []。
        数据库操作:
            无（外部 Provider 不访问本地 DB）。
        """
        if not query or not query.strip():
            return []

        top_k = max(1, filters.top_k)

        # ① 熔断器检查：已熔断则直接返回空列表
        if not _breaker.can_call():
            logger.warning("S2 熔断中，跳过本次调用")
            return []

        # ② 响应缓存：命中则直接返回（不调 API）
        cached = _cache.get(query, top_k)
        if cached is not None:
            return self._build_from_raw_list(cached, filters, session_id, top_k)

        # ③ 主动限流：按 S2 配额控制 QPS（不等 429）
        await _rate_limiter.wait()

        params = {
            "query": query,
            "limit": str(top_k),
            "fields": _S2_FIELDS,
        }
        # ⑥ API Key 轮换：多 Key 循环使用
        api_key = _key_rotator.next_key()
        headers = {"x-api-key": api_key} if api_key else {}

        last_exc: Optional[Exception] = None
        for attempt in range(1, _S2_MAX_RETRIES + 1):
            try:
                # ⑤ 连接池复用：全局 SharedHttpClient，不每次 new AsyncClient
                client = SharedHttpClient.get_client(timeout=_S2_TIMEOUT)
                resp = await client.get(_S2_SEARCH_URL, params=params, headers=headers)

                # 限流降级：指数退避 + jitter 后重试
                if resp.status_code == 429:
                    logger.warning(
                        "S2 限流 (429)，attempt=%d/%d 指数退避重试",
                        attempt, _S2_MAX_RETRIES,
                    )
                    last_exc = RuntimeError("S2 rate limited (429)")
                    if attempt < _S2_MAX_RETRIES:
                        await exponential_backoff_with_jitter(attempt)
                        continue
                    break

                if resp.status_code != 200:
                    logger.warning(
                        "S2 非 200 响应 status=%d body=%s attempt=%d/%d",
                        resp.status_code, resp.text[:200], attempt, _S2_MAX_RETRIES,
                    )
                    last_exc = RuntimeError(f"S2 status {resp.status_code}")
                    if attempt < _S2_MAX_RETRIES:
                        await exponential_backoff_with_jitter(attempt)
                        continue
                    break

                payload = resp.json()
                data = payload.get("data") or []
                # ⑥ 成功：写缓存 + 重置熔断器
                _cache.set(query, top_k, data)
                _breaker.on_success()
                return self._build_from_raw_list(data, filters, session_id, top_k)
            except (httpx.HTTPError, ValueError) as exc:
                # 网络异常 / JSON 解析失败：指数退避 + jitter 后重试
                logger.warning(
                    "S2 请求异常 attempt=%d/%d err=%s", attempt, _S2_MAX_RETRIES, exc,
                )
                last_exc = exc
                if attempt < _S2_MAX_RETRIES:
                    await exponential_backoff_with_jitter(attempt)
                    continue
                break

        # 全部重试失败：记录熔断器失败
        logger.error("S2 全部重试失败，返回空列表 last_err=%s", last_exc)
        _breaker.on_fail()
        return []

    @staticmethod
    def _build_from_raw_list(
        data: list,
        filters: SearchFilters,
        session_id: Optional[int],
        top_k: int,
    ) -> List[PaperCandidate]:
        """把 S2 raw JSON 列表映射 + 过滤 + 截断为 PaperCandidate 列表。"""
        results: List[PaperCandidate] = []
        for raw in data:
            paper = _map_s2_paper(raw)
            if paper is None:
                continue
            if session_id is not None:
                paper.extra["session_id"] = session_id
            if not _passes_filters(paper, filters):
                continue
            results.append(paper)
            if len(results) >= top_k:
                break
        return results
