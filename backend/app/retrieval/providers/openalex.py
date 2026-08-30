"""
OpenAlex Provider（真实 API 实现 + 弹性基础设施）。

责任:
    - 对接 OpenAlex Works API（https://api.openalex.org/works），把返回的 JSON
      映射为统一的 PaperCandidate 列表。
    - 客户端兜底执行 SearchFilters 硬过滤。
    - 弹性基础设施（resilience.py）:
        ① 指数退避 + Jitter（防 thundering herd）
        ② 熔断器（连续失败 5 次暂停 60s）
        ③ 主动限流（polite pool 10 req/s → 0.1s interval）
        ④ 响应缓存（Redis TTL 5min）
        ⑤ 连接池复用（全局 SharedHttpClient）
    - API 不可达时返回空列表，绝不抛异常。

为什么独立成文件:
    - 与 stubs.py 解耦：保留 stubs.py 用于离线测试与向后兼容。
    - OpenAlex 摘要采用倒排索引（abstract_inverted_index）格式，需要专门还原逻辑。
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Dict, List, Optional

import httpx

from app.retrieval.base_provider import BaseProvider
from app.retrieval.providers.resilience import (
    CircuitBreaker,
    RateLimiter,
    ResponseCache,
    SharedHttpClient,
    exponential_backoff_with_jitter,
)
from app.retrieval.schemas import PaperCandidate, SearchFilters

logger = logging.getLogger(__name__)

# OpenAlex Works API 检索端点
_OPENALEX_SEARCH_URL = "https://api.openalex.org/works"
# 调用 OpenAlex 时使用的 mailto（进入 polite pool，提升配额与稳定性）
_OPENALEX_MAILTO = "research@scholar.space"

# 单请求超时（秒）
_OPENALEX_TIMEOUT = 10.0
# 最大重试次数（含首次共发起 3 次请求）
_OPENALEX_MAX_RETRIES = 3

# venue_impact 默认值：OpenAlex 未直接返回影响因子，给中性默认
_DEFAULT_VENUE_IMPACT = 0.5

# === 弹性基础设施实例（模块级单例） ===
_breaker = CircuitBreaker("openalex", threshold=5, cooldown_seconds=60.0)
# polite pool 配额 10 req/s → 0.1s interval
_rate_limiter = RateLimiter("openalex", min_interval=0.1)
_cache = ResponseCache("openalex", ttl=300)


def _restore_inverted_index(inverted_index: Optional[Dict[str, List[int]]]) -> Optional[str]:
    """
    把 OpenAlex 的 abstract_inverted_index 还原为顺序文本。

    输入:
        inverted_index: OpenAlex 返回的 {word: [pos1, pos2, ...]} 倒排索引字典。
    输出:
        还原后的摘要字符串；输入为空或无有效位置时返回 None。
    调用流程:
        1. 把 (pos, word) 收集成元组列表。
        2. 按 pos 升序排序。
        3. 用空格拼回为字符串。
    数据库操作:
        无（纯内存映射）。
    """
    if not inverted_index:
        return None
    pos_word: List[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        for p in positions:
            pos_word.append((p, word))
    if not pos_word:
        return None
    pos_word.sort(key=lambda x: x[0])
    return " ".join(w for _, w in pos_word)


def _strip_openalex_id(openalex_url: Optional[str]) -> str:
    """
    从 OpenAlex work 的完整 URL 提取数字 ID。

    输入:
        openalex_url: OpenAlex 返回的 id 字段，形如 "https://openalex.org/W1234567890"。
    输出:
        去掉 "https://openalex.org/W" 前缀后的数字 ID 字符串；输入为空返回空串。
    调用流程:
        优先匹配 "https://openalex.org/W" 前缀；未命中则尝试 "https://openalex.org/"；
        都不命中时原样返回（兜底兼容格式变更）。
    数据库操作:
        无。
    """
    if not openalex_url:
        return ""
    prefix = "https://openalex.org/W"
    if openalex_url.startswith(prefix):
        return openalex_url[len(prefix):]
    alt = "https://openalex.org/"
    if openalex_url.startswith(alt):
        return openalex_url[len(alt):]
    return openalex_url


def _strip_doi_prefix(doi_url: Optional[str]) -> Optional[str]:
    """
    去掉 DOI 的 https://doi.org/ 前缀。

    输入:
        doi_url: OpenAlex 返回的 doi 字段，通常形如 "https://doi.org/10.xxx/yyy"。
    输出:
        去前缀后的 DOI 字符串；输入为空返回 None。
    调用流程:
        若以 https://doi.org/ 开头，则截掉前缀；否则原样返回。
    数据库操作:
        无。
    """
    if not doi_url:
        return None
    prefix = "https://doi.org/"
    if doi_url.startswith(prefix):
        return doi_url[len(prefix):]
    return doi_url


def _map_venue_type(work_type: Optional[str]) -> Optional[str]:
    """
    OpenAlex work type 映射为 PaperCandidate 的 venue_type。

    输入:
        work_type: OpenAlex 返回的 type 字段（article / book-chapter / proceedings-article / ...）。
    输出:
        venue_type 字符串：article→journal，conference→conference；其它不映射返回 None。
    调用流程:
        按用户约定做最小映射；其它类型不强行猜测，由后续 venue_master 查表覆盖。
    数据库操作:
        无。
    """
    if not work_type:
        return None
    if work_type == "article":
        return "journal"
    if work_type == "conference":
        return "conference"
    return None


def _map_openalex_work(raw: dict) -> Optional[PaperCandidate]:
    """
    把 OpenAlex 单条 work JSON 映射为 PaperCandidate。

    输入:
        raw: OpenAlex API results 数组中的单条 work dict。
    输出:
        PaperCandidate 实例；缺少 id/title 时返回 None（跳过该条）。
    调用流程:
        1. id 去前缀 → source_paper_id；原 id 同时作为 source_url。
        2. title / abstract_inverted_index(还原) → title / abstract。
        3. publication_year / publication_date → year / publish_date。
        4. authorships.author.display_name → authors。
        5. doi 去 https://doi.org/ 前缀 → doi。
        6. concepts.display_name（前 5 个） → keywords。
        7. cited_by_count → citations；cited_by_count//10 → influential_citations。
        8. host_venue.display_name → venue_name；type → venue_type。
        9. open_access.oa_url → pdf_url；open_access.is_oa → open_access。
        10. venue_impact 默认 0.5。
    数据库操作:
        无。
    """
    work_id = raw.get("id") or ""
    source_paper_id = _strip_openalex_id(work_id)
    title = (raw.get("title") or "").strip()
    if not work_id or not title:
        # 关键字段缺失，丢弃避免下游归一化崩溃
        return None

    abstract = _restore_inverted_index(raw.get("abstract_inverted_index"))

    year = raw.get("publication_year")
    publication_date = raw.get("publication_date")
    publish_date: Optional[date] = None
    if publication_date:
        try:
            publish_date = date.fromisoformat(str(publication_date)[:10])
        except ValueError:
            publish_date = None

    authors: List[str] = []
    for a in (raw.get("authorships") or []):
        au = a.get("author") or {}
        nm = au.get("display_name")
        if nm:
            authors.append(nm)

    doi = _strip_doi_prefix(raw.get("doi"))

    keywords: List[str] = []
    for c in (raw.get("concepts") or [])[:5]:
        nm = c.get("display_name")
        if nm:
            keywords.append(nm)

    cited_by_count = raw.get("cited_by_count") or 0
    citations = int(cited_by_count) if cited_by_count is not None else 0
    influential_citations = citations // 10

    # host_venue（OpenAlex 旧字段）；新版本可能是 primary_location.source
    host_venue = raw.get("host_venue") or {}
    if not host_venue:
        primary_location = raw.get("primary_location") or {}
        host_venue = primary_location.get("source") or {}
    venue_name = host_venue.get("display_name")
    venue_type = _map_venue_type(raw.get("type"))

    oa = raw.get("open_access") or {}
    is_oa = bool(oa.get("is_oa"))
    pdf_url = oa.get("oa_url")

    return PaperCandidate(
        source_provider="openalex",
        source_paper_id=source_paper_id,
        paper_id=None,
        title=title,
        abstract=abstract,
        authors=authors,
        year=int(year) if year is not None else None,
        publish_date=publish_date,
        doi=doi,
        arxiv_id=None,
        venue_name=venue_name,
        venue_type=venue_type,
        venue_impact=_DEFAULT_VENUE_IMPACT,
        citations=citations,
        influential_citations=influential_citations,
        open_access=is_oa,
        pdf_url=pdf_url,
        source_url=work_id or None,
        language="en",
        keywords=keywords,
        provider_score=None,
        extra={"source_api": "openalex_works"},
    )


def _passes_filters(paper: PaperCandidate, filters: SearchFilters) -> bool:
    """
    客户端硬过滤：判断单条 PaperCandidate 是否满足 SearchFilters（OpenAlex 版本）。

    输入:
        paper: 已映射的 PaperCandidate。
        filters: SearchFilters 硬过滤条件。
    输出:
        True 表示通过过滤，应保留；False 表示丢弃。
    调用流程:
        检查 year_min/year_max/venues/min_citations/open_access_only/author 六个维度，
        任一不满足即返回 False。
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
    if filters.min_citations is not None:
        if paper.citations is None or paper.citations < filters.min_citations:
            return False
    if filters.open_access_only and not paper.open_access:
        return False
    if filters.author:
        if not any(filters.author.lower() in (a or "").lower() for a in paper.authors):
            return False
    return True


class OpenAlexProvider(BaseProvider):
    """
    OpenAlex Provider（真实 API 实现）。

    设计目的:
        - 对接真实的 OpenAlex Works API，输出格式与 LocalProvider /
          SemanticScholarProvider / ArXivProvider 完全一致（PaperCandidate），
          供 SourceRouter 统一调度。
        - OpenAlex 是开放学术资源聚合 API，覆盖引用、作者、概念、venue、OA 等维度，
          是 ScholarSpace 外部检索的核心来源之一。
        - 失败优雅降级：网络错误 / 超时全部返回空列表，不破坏并发检索。
    """

    @property
    def name(self) -> str:
        return "openalex"

    def is_circuit_open(self) -> bool:
        """OpenAlex 熔断器是否打开（SourceRouter 调用检查是否降级）。"""
        return not _breaker.can_call()

    async def search(
        self,
        query: str,
        filters: SearchFilters,
        *,
        session_id: Optional[int] = None,
    ) -> List[PaperCandidate]:
        """
        调用 OpenAlex Works API 检索论文并返回 PaperCandidate 列表。

        弹性流程（5 步）:
            ① 熔断器检查: _breaker.can_call() → False 则直接返回 []
            ② 响应缓存: _cache.get() → 命中则直接返回（不调 API）
            ③ 主动限流: _rate_limiter.wait() → 0.1s interval（polite pool）
            ④ 连接池复用: SharedHttpClient.get_client()
            ⑤ 指数退避重试: 非 200/异常 → backoff(attempt) 后重试
            成功: _cache.set() + _breaker.on_success(); 失败: _breaker.on_fail()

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

        # ① 熔断器检查
        if not _breaker.can_call():
            logger.warning("OpenAlex 熔断中，跳过本次调用")
            return []

        # ② 响应缓存：命中则直接返回
        cached = _cache.get(query, top_k)
        if cached is not None:
            return self._build_from_raw_list(cached, filters, session_id, top_k)

        # ③ 主动限流
        await _rate_limiter.wait()

        params = {
            "search": query,
            "per_page": str(min(top_k, 200)),
            "mailto": _OPENALEX_MAILTO,
        }

        last_exc: Optional[Exception] = None
        for attempt in range(1, _OPENALEX_MAX_RETRIES + 1):
            try:
                # ④ 连接池复用
                client = SharedHttpClient.get_client(timeout=_OPENALEX_TIMEOUT)
                resp = await client.get(_OPENALEX_SEARCH_URL, params=params)

                if resp.status_code != 200:
                    logger.warning(
                        "OpenAlex 非 200 响应 status=%d body=%s attempt=%d/%d",
                        resp.status_code, resp.text[:200], attempt, _OPENALEX_MAX_RETRIES,
                    )
                    last_exc = RuntimeError(f"OpenAlex status {resp.status_code}")
                    if attempt < _OPENALEX_MAX_RETRIES:
                        await exponential_backoff_with_jitter(attempt)
                        continue
                    break

                payload = resp.json()
                data = payload.get("results") or []
                # 成功：写缓存 + 重置熔断器
                _cache.set(query, top_k, data)
                _breaker.on_success()
                return self._build_from_raw_list(data, filters, session_id, top_k)
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning(
                    "OpenAlex 请求异常 attempt=%d/%d err=%s",
                    attempt, _OPENALEX_MAX_RETRIES, exc,
                )
                last_exc = exc
                if attempt < _OPENALEX_MAX_RETRIES:
                    await exponential_backoff_with_jitter(attempt)
                    continue
                break

        # 全部重试失败：记录熔断器失败
        logger.error("OpenAlex 全部重试失败，返回空列表 last_err=%s", last_exc)
        _breaker.on_fail()
        return []

    @staticmethod
    def _build_from_raw_list(
        data: list,
        filters: SearchFilters,
        session_id: Optional[int],
        top_k: int,
    ) -> List[PaperCandidate]:
        """把 OpenAlex raw JSON 列表映射 + 过滤 + 截断为 PaperCandidate 列表。"""
        results: List[PaperCandidate] = []
        for raw in data:
            paper = _map_openalex_work(raw)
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
