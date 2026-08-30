"""
arXiv Provider（真实 API 实现 + 弹性基础设施）。

责任:
    - 对接 arXiv Atom API（http://export.arxiv.org/api/query），解析返回的 Atom XML，
      映射为统一的 PaperCandidate 列表。
    - 客户端兜底执行 SearchFilters 硬过滤（year_min/year_max/author）。
    - 弹性基础设施（resilience.py）:
        ① 指数退避 + Jitter（防 thundering herd）
        ② 熔断器（连续失败 5 次暂停 60s）
        ③ 主动限流（arXiv 官方建议 3s interval）
        ④ 响应缓存（Redis TTL 5min，缓存 XML 文本）
        ⑤ 连接池复用（全局 SharedHttpClient）
    - API 不可达时返回空列表，绝不抛异常。

为什么独立成文件:
    - 与 stubs.py 解耦：保留 stubs.py 用于离线测试与向后兼容。
    - arXiv 返回 Atom XML 而非 JSON，解析路径与 S2 完全不同，单独成文件便于维护。
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime
from typing import List, Optional
from xml.etree import ElementTree as ET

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

# arXiv Atom API 端点
_ARXIV_QUERY_URL = "http://export.arxiv.org/api/query"

# Atom 命名空间
_ATOM_NS = "{http://www.w3.org/2005/Atom}"

# 单请求超时（秒）
_ARXIV_TIMEOUT = 10.0
# 最大重试次数（含首次共发起 3 次请求）
_ARXIV_MAX_RETRIES = 3

# arXiv preprint 默认影响力分
_ARXIV_VENUE_IMPACT = 0.4

# === 弹性基础设施实例（模块级单例） ===
_breaker = CircuitBreaker("arxiv", threshold=5, cooldown_seconds=60.0)
# arXiv 官方建议 3s interval（避免被 ban）
_rate_limiter = RateLimiter("arxiv", min_interval=3.0)
# 响应缓存：缓存 XML 文本（key 用 query+top_k）
_cache = ResponseCache("arxiv", ttl=300)

# 从 entry.id 提取 arxiv_id 的正则：匹配末尾的非斜杠片段（含版本号 vN）
# 例: http://arxiv.org/abs/2401.12345v1 -> 2401.12345v1
_ARXIV_ID_RE = re.compile(r"(?:abs|pdf)/([^/?#]+)$")


def _extract_arxiv_id(entry_id: str) -> Optional[str]:
    """
    从 arXiv entry.id 提取 arxiv_id。

    输入:
        entry_id: arXiv Atom entry 的 <id> 文本，形如 "http://arxiv.org/abs/2401.12345v1"。
    输出:
        arxiv_id 字符串（如 "2401.12345v1"）；无法匹配时返回 None。
    调用流程:
        用正则匹配 abs/ 或 pdf/ 之后的末尾片段。
    数据库操作:
        无。
    """
    if not entry_id:
        return None
    m = _ARXIV_ID_RE.search(entry_id.strip())
    return m.group(1) if m else None


def _parse_published(text: str) -> tuple[Optional[int], Optional[date]]:
    """
    解析 arXiv <published> 时间戳为 (year, publish_date)。

    输入:
        text: arXiv Atom <published> 文本，形如 "2024-01-15T00:00:00Z"。
    输出:
        (year, publish_date)：解析失败时对应位置为 None。
    调用流程:
        用 datetime.fromisoformat 解析（兼容末尾 Z）；解析失败时回退用前 4 位作 year。
    数据库操作:
        无。
    """
    if not text:
        return None, None
    s = text.strip()
    # Python 3.11+ 的 fromisoformat 支持 Z；兼容旧版本手动替换
    iso = s.replace("Z", "+00:00") if s.endswith("Z") else s
    try:
        dt = datetime.fromisoformat(iso)
        return dt.year, dt.date()
    except ValueError:
        # 回退：前 4 位作为年份
        if len(s) >= 4 and s[:4].isdigit():
            return int(s[:4]), None
        return None, None


def _find_pdf_link(entry: ET.Element) -> Optional[str]:
    """
    从 arXiv entry 中查找 PDF 直链。

    输入:
        entry: Atom <entry> Element 对象。
    输出:
        PDF URL 字符串；找不到则 None。
    调用流程:
        遍历 <link> 子元素，匹配 rel="related" 且 type="application/pdf"。
    数据库操作:
        无。
    """
    for link in entry.findall(f"{_ATOM_NS}link"):
        rel = link.get("rel")
        link_type = link.get("type")
        href = link.get("href")
        if rel == "related" and link_type == "application/pdf" and href:
            return href
    return None


def _map_arxiv_entry(entry: ET.Element) -> Optional[PaperCandidate]:
    """
    把 arXiv Atom <entry> 映射为 PaperCandidate。

    输入:
        entry: 已解析的 Atom <entry> Element。
    输出:
        PaperCandidate 实例；缺少 id/title 时返回 None（跳过该条）。
    调用流程:
        1. 从 <id> 提取 arxiv_id；缺失则丢弃。
        2. <title> 去除多余空白；<summary> 作为 abstract。
        3. <published> 解析为 (year, publish_date)。
        4. <author><name> 列表作为 authors。
        5. <link rel=related type=application/pdf> 作为 pdf_url。
        6. venue 固定为 arXiv preprint，影响力分 0.4，开放获取 True，引用数 0。
    数据库操作:
        无。
    """
    id_elem = entry.find(f"{_ATOM_NS}id")
    entry_id = id_elem.text if id_elem is not None else None
    arxiv_id = _extract_arxiv_id(entry_id or "")
    if not arxiv_id:
        return None

    title_elem = entry.find(f"{_ATOM_NS}title")
    title = " ".join((title_elem.text or "").split()) if title_elem is not None else ""
    if not title:
        return None

    summary_elem = entry.find(f"{_ATOM_NS}summary")
    abstract = " ".join((summary_elem.text or "").split()) if summary_elem is not None else None

    published_elem = entry.find(f"{_ATOM_NS}published")
    published_text = published_elem.text if published_elem is not None else None
    year, publish_date = _parse_published(published_text or "")

    authors: List[str] = []
    for author_elem in entry.findall(f"{_ATOM_NS}author"):
        name_elem = author_elem.find(f"{_ATOM_NS}name")
        if name_elem is not None and name_elem.text:
            authors.append(name_elem.text.strip())

    pdf_url = _find_pdf_link(entry)
    source_url = entry_id or None

    return PaperCandidate(
        source_provider="arxiv",
        source_paper_id=arxiv_id,
        paper_id=None,
        title=title,
        abstract=abstract,
        authors=authors,
        year=year,
        publish_date=publish_date,
        doi=None,  # arXiv 通常无 DOI
        arxiv_id=arxiv_id,
        venue_name="arXiv",
        venue_type="preprint",
        venue_impact=_ARXIV_VENUE_IMPACT,
        citations=0,  # arXiv 不返回引用数
        influential_citations=0,
        open_access=True,  # arXiv 默认开放获取
        pdf_url=pdf_url,
        source_url=source_url,
        language="en",
        keywords=[],
        provider_score=None,
        extra={"source_api": "arxiv_atom"},
    )


def _passes_filters(paper: PaperCandidate, filters: SearchFilters) -> bool:
    """
    客户端硬过滤：判断单条 PaperCandidate 是否满足 SearchFilters（arXiv 版本）。

    输入:
        paper: 已映射的 PaperCandidate。
        filters: SearchFilters 硬过滤条件。
    输出:
        True 表示通过过滤，应保留；False 表示丢弃。
    调用流程:
        仅检查 year_min/year_max/author（arXiv 不返回引用/venue 等信息，其他维度不过滤）。
    数据库操作:
        无。
    """
    if filters.year_min is not None and (paper.year is None or paper.year < filters.year_min):
        return False
    if filters.year_max is not None and (paper.year is None or paper.year > filters.year_max):
        return False
    if filters.author:
        if not any(filters.author.lower() in a.lower() for a in paper.authors):
            return False
    return True


class ArXivProvider(BaseProvider):
    """
    arXiv Provider（真实 API 实现）。

    设计目的:
        - 替代 stubs.py 中的 mock 版本，对接真实 arXiv Atom API。
        - 输出格式与 LocalProvider / SemanticScholarProvider 完全一致（PaperCandidate），
          供 SourceRouter 统一调度。
        - 失败优雅降级：网络错误 / 超时全部返回空列表，不破坏并发检索。
    """

    @property
    def name(self) -> str:
        return "arxiv"

    def is_circuit_open(self) -> bool:
        """arXiv 熔断器是否打开（SourceRouter 调用检查是否降级）。"""
        return not _breaker.can_call()

    async def search(
        self,
        query: str,
        filters: SearchFilters,
        *,
        session_id: Optional[int] = None,
    ) -> List[PaperCandidate]:
        """
        调用 arXiv Atom API 检索论文并返回 PaperCandidate 列表。

        弹性流程（5 步）:
            ① 熔断器检查: _breaker.can_call() → False 则直接返回 []
            ② 响应缓存: _cache.get() → 命中则从缓存的 XML 文本解析（不调 API）
            ③ 主动限流: _rate_limiter.wait() → 3s interval（arXiv 官方建议）
            ④ 连接池复用: SharedHttpClient.get_client()
            ⑤ 指数退避重试: 非 200/异常 → backoff(attempt) 后重试
            成功: _cache.set(xml_text) + _breaker.on_success(); 失败: _breaker.on_fail()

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
            logger.warning("arXiv 熔断中，跳过本次调用")
            return []

        # ② 响应缓存：命中则从缓存的 XML 文本解析
        cached_xml = _cache.get(query, top_k)
        if cached_xml is not None:
            try:
                root = ET.fromstring(cached_xml)
                return self._build_from_root(root, filters, session_id, top_k)
            except ET.ParseError:
                pass  # 缓存损坏，继续调 API

        # ③ 主动限流：arXiv 官方建议 3s interval
        await _rate_limiter.wait()

        params = {
            "search_query": f"all:{query}",
            "start": "0",
            "max_results": str(top_k),
        }

        last_exc: Optional[Exception] = None
        for attempt in range(1, _ARXIV_MAX_RETRIES + 1):
            try:
                # ④ 连接池复用
                client = SharedHttpClient.get_client(timeout=_ARXIV_TIMEOUT)
                resp = await client.get(_ARXIV_QUERY_URL, params=params)

                if resp.status_code != 200:
                    logger.warning(
                        "arXiv 非 200 响应 status=%d body=%s attempt=%d/%d",
                        resp.status_code, resp.text[:200], attempt, _ARXIV_MAX_RETRIES,
                    )
                    last_exc = RuntimeError(f"arXiv status {resp.status_code}")
                    if attempt < _ARXIV_MAX_RETRIES:
                        await exponential_backoff_with_jitter(attempt)
                        continue
                    break

                # arXiv 限流通常返回 503，按异常重试
                xml_text = resp.text
                root = ET.fromstring(xml_text)
                # 成功：写缓存（存 XML 文本）+ 重置熔断器
                _cache.set(query, top_k, xml_text)
                _breaker.on_success()
                return self._build_from_root(root, filters, session_id, top_k)
            except (httpx.HTTPError, ET.ParseError) as exc:
                logger.warning(
                    "arXiv 请求异常 attempt=%d/%d err=%s", attempt, _ARXIV_MAX_RETRIES, exc,
                )
                last_exc = exc
                if attempt < _ARXIV_MAX_RETRIES:
                    await exponential_backoff_with_jitter(attempt)
                    continue
                break

        # 全部重试失败：记录熔断器失败
        logger.error("arXiv 全部重试失败，返回空列表 last_err=%s", last_exc)
        _breaker.on_fail()
        return []

    @staticmethod
    def _build_from_root(
        root: ET.Element,
        filters: SearchFilters,
        session_id: Optional[int],
        top_k: int,
    ) -> List[PaperCandidate]:
        """从 XML root 解析 entry 列表 + 映射 + 过滤 + 截断为 PaperCandidate。"""
        results: List[PaperCandidate] = []
        for entry in root.findall(f"{_ATOM_NS}entry"):
            paper = _map_arxiv_entry(entry)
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
