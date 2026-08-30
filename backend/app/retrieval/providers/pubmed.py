"""
PubMed Provider（真实 API 实现 + 弹性基础设施）。

责任:
    - 对接 NCBI PubMed E-utilities（esearch.fcgi + efetch.fcgi），把返回的 XML
      映射为统一的 PaperCandidate 列表。
    - 客户端兜底执行 SearchFilters 硬过滤（year_min/year_max/author）。
    - 弹性基础设施（与 OpenAlexProvider 一致）:
        ① 指数退避 + Jitter（防 thundering herd）
        ② 熔断器（连续失败 5 次暂停 60s）
        ③ 主动限流（无 Key 3 req/s → 0.334s interval；有 Key 10 req/s → 0.1s interval）
        ④ 响应缓存（Redis TTL 5min）
        ⑤ 连接池复用（全局 SharedHttpClient）
    - API 不可达时返回空列表，绝不抛异常。
"""

from __future__ import annotations

import logging
import os
import re
import xml.etree.ElementTree as ET
from datetime import date
from typing import Any, Dict, List, Optional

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

# PubMed E-utilities 端点
_PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
_PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

# 单请求超时（秒）
_PUBMED_TIMEOUT = 10.0
# 最大重试次数（含首次共发起 3 次请求）
_PUBMED_MAX_RETRIES = 3

# venue_impact 默认值：医学期刊通常影响因子较高，给 0.6 偏向
_DEFAULT_VENUE_IMPACT = 0.6

# 从环境变量读取 API Key（可选）
_NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")
# 有无 API Key 决定限流间隔
_RATE_LIMIT_INTERVAL = 0.1 if _NCBI_API_KEY else 1.0 / 3.0  # 10 req/s 或 3 req/s

# DOI 匹配正则：10.\d{4,9}/\S+
_DOI_PATTERN = re.compile(r"10\.\d{4,9}/\S+")


# === 弹性基础设施实例（模块级单例） ===
_breaker = CircuitBreaker("pubmed", threshold=5, cooldown_seconds=60.0)
_rate_limiter = RateLimiter("pubmed", min_interval=_RATE_LIMIT_INTERVAL)
_cache = ResponseCache("pubmed", ttl=300)


def _clean_doi(value: Optional[str]) -> Optional[str]:
    """
    从字符串中提取并规范化 DOI。

    输入:
        value: 原始字符串，可能含 "doi:" 前缀、https://doi.org/ 前缀等。
    输出:
        规范化后的 DOI 字符串（形如 10.xxx/yyy）；未匹配到返回 None。
    """
    if not value:
        return None
    s = value.strip()
    lower = s.lower()
    if lower.startswith("https://doi.org/"):
        s = s[len("https://doi.org/"):]
    elif lower.startswith("doi:"):
        s = s[4:].strip()
    m = _DOI_PATTERN.search(s)
    return m.group(0) if m else None


def _parse_pubdate(year_elem: Optional[ET.Element], pubdate_elem: Optional[ET.Element]) -> tuple[Optional[int], Optional[date]]:
    """
    从 PubMed EFetch XML 中解析出版年份和日期。

    输入:
        year_elem: XML 中的 <Year> 元素
        pubdate_elem: XML 中的 <PubDate> 元素
    输出:
        (year, publish_date)：解析失败时对应位置为 None。
    """
    year: Optional[int] = None
    if year_elem is not None and year_elem.text:
        try:
            year = int(year_elem.text.strip())
        except ValueError:
            pass

    # 如果 Year 不存在，尝试从 PubDate 中提取
    if year is None and pubdate_elem is not None and pubdate_elem.text:
        match = re.search(r"(\d{4})", pubdate_elem.text)
        if match:
            try:
                year = int(match.group(1))
            except ValueError:
                pass

    # 尝试构建完整日期（仅当有 Month 和 Day 时）
    publish_date: Optional[date] = None
    if pubdate_elem is not None and year is not None:
        month_elem = pubdate_elem.find("Month")
        day_elem = pubdate_elem.find("Day")
        month = int(month_elem.text) if month_elem is not None and month_elem.text else None
        day = int(day_elem.text) if day_elem is not None and day_elem.text else None
        if month and day:
            try:
                publish_date = date(year, month, day)
            except ValueError:
                pass
        elif month:
            try:
                publish_date = date(year, month, 1)
            except ValueError:
                pass

    return year, publish_date


def _parse_pubmed_article(article: ET.Element) -> Optional[PaperCandidate]:
    """
    把 PubMed EFetch XML 中的单条 <PubmedArticle> 映射为 PaperCandidate。

    输入:
        article: XML 中的 PubmedArticle 元素。
    输出:
        PaperCandidate 实例；缺少 title 或 pmid 时返回 None。
    """
    medline = article.find("MedlineCitation")
    if medline is None:
        return None

    # PMID
    pmid_elem = medline.find("PMID")
    pmid = pmid_elem.text.strip() if pmid_elem is not None and pmid_elem.text else None
    if not pmid:
        return None

    # Article
    art = medline.find("Article")
    if art is None:
        return None

    # Title
    title_elem = art.find("ArticleTitle")
    title = "".join(title_elem.itertext()).strip() if title_elem is not None else ""
    if not title:
        return None

    # Abstract
    abstract_parts: List[str] = []
    for abs_elem in art.findall(".//AbstractText"):
        if abs_elem.text:
            abstract_parts.append(abs_elem.text.strip())
        # 处理带 Label 的 AbstractText（如 "BACKGROUND:", "METHODS:" 等）
        label = abs_elem.get("Label")
        if label and abs_elem.text:
            abstract_parts.append(f"{label}: {abs_elem.text.strip()}")
    abstract = " ".join(abstract_parts) if abstract_parts else None

    # Authors
    authors: List[str] = []
    for author in art.findall(".//Author"):
        last = author.findtext("LastName", "")
        fore = author.findtext("ForeName", "")
        if last:
            authors.append(f"{last} {fore}".strip())
        elif fore:
            authors.append(fore)

    # Publication Date
    pubdate = art.find("PubDate")
    year_elem = pubdate.find("Year") if pubdate is not None else None
    year, publish_date = _parse_pubdate(year_elem, pubdate)

    # Journal
    journal = art.find("Journal")
    venue_name = None
    if journal is not None:
        title_elem = journal.find("Title")
        if title_elem is not None and title_elem.text:
            venue_name = title_elem.text.strip()
        if not venue_name:
            issn_elem = journal.find("ISSN")
            if issn_elem is not None and issn_elem.text:
                venue_name = f"ISSN {issn_elem.text.strip()}"

    # DOI (从 ArticleId 中提取)
    doi: Optional[str] = None
    for id_elem in article.findall(".//ArticleId"):
        if id_elem.get("IdType") == "doi" and id_elem.text:
            doi = _clean_doi(id_elem.text)
            break

    # 引用数（从 PubMed 的引用统计中获取，若存在）
    citations = 0
    # PubMed 不直接返回引用数，这里保留为 0，可由外部服务补充
    # 部分 PMC 文章可通过其他途径获取，此处暂不实现

    return PaperCandidate(
        source_provider="pubmed",
        source_paper_id=pmid,
        paper_id=None,
        title=title,
        abstract=abstract,
        authors=authors,
        year=year,
        publish_date=publish_date,
        doi=doi,
        arxiv_id=None,
        venue_name=venue_name,
        venue_type="journal",
        venue_impact=_DEFAULT_VENUE_IMPACT,
        citations=citations,
        influential_citations=0,
        open_access=False,
        pdf_url=None,
        source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        language="en",
        keywords=[],
        provider_score=None,
        extra={"source_api": "pubmed_efetch"},
    )


def _passes_filters(paper: PaperCandidate, filters: SearchFilters) -> bool:
    """
    客户端硬过滤：判断单条 PaperCandidate 是否满足 SearchFilters。
    """
    if filters.year_min is not None and (paper.year is None or paper.year < filters.year_min):
        return False
    if filters.year_max is not None and (paper.year is None or paper.year > filters.year_max):
        return False
    if filters.author:
        if not any(filters.author.lower() in (a or "").lower() for a in paper.authors):
            return False
    # venues / min_citations / open_access_only 在 PubMed 数据中不可用，跳过
    return True


class PubMedProvider(BaseProvider):
    """
    PubMed Provider（真实 API 实现 + 弹性基础设施）。

    设计目的:
        - 对接真实的 NCBI PubMed E-utilities（esearch + efetch 两步调用）。
        - 输出格式与 OpenAlexProvider 等完全一致（PaperCandidate）。
        - 失败优雅降级：网络错误 / 超时全部返回空列表。
    """

    @property
    def name(self) -> str:
        return "pubmed"

    def is_circuit_open(self) -> bool:
        """PubMed 熔断器是否打开。"""
        return not _breaker.can_call()

    async def search(
        self,
        query: str,
        filters: SearchFilters,
        *,
        session_id: Optional[int] = None,
    ) -> List[PaperCandidate]:
        """
        调用 PubMed E-utilities 检索论文并返回 PaperCandidate 列表。

        弹性流程（5 步）:
            ① 熔断器检查
            ② 响应缓存
            ③ 主动限流
            ④ 连接池复用
            ⑤ 指数退避重试
        """
        if not query or not query.strip():
            return []

        top_k = max(1, filters.top_k)

        # ① 熔断器检查
        if not _breaker.can_call():
            logger.warning("PubMed 熔断中，跳过本次调用")
            return []

        # ② 响应缓存
        cached = _cache.get(query, top_k)
        if cached is not None:
            return self._build_from_xml_list(cached, filters, session_id, top_k)

        # ③ 主动限流
        await _rate_limiter.wait()

        # ④ 连接池复用
        client = SharedHttpClient.get_client(timeout=_PUBMED_TIMEOUT)

        # 第一步：ESearch 获取 PMID 列表
        pmids = await self._esearch(client, query, top_k)
        if not pmids:
            return []

        # 第二步：EFetch 获取完整记录（XML）
        xml_data = await self._efetch(client, pmids)
        if not xml_data:
            return []

        # 写入缓存
        _cache.set(query, top_k, xml_data)
        _breaker.on_success()

        return self._build_from_xml_list(xml_data, filters, session_id, top_k)

    async def _esearch(self, client: httpx.AsyncClient, query: str, retmax: int) -> List[str]:
        """
        调用 PubMed esearch.fcgi 获取 PMID 列表。
        """
        params = {
            "db": "pubmed",
            "term": query,
            "retmax": str(min(retmax, 200)),
            "retmode": "json",
            "sort": "relevance",
        }
        if _NCBI_API_KEY:
            params["api_key"] = _NCBI_API_KEY

        last_exc: Optional[Exception] = None
        for attempt in range(1, _PUBMED_MAX_RETRIES + 1):
            try:
                resp = await client.get(_PUBMED_ESEARCH_URL, params=params)
                if resp.status_code != 200:
                    logger.warning(
                        "PubMed esearch 非 200 响应 status=%d attempt=%d/%d",
                        resp.status_code, attempt, _PUBMED_MAX_RETRIES,
                    )
                    last_exc = RuntimeError(f"PubMed esearch status {resp.status_code}")
                    if attempt < _PUBMED_MAX_RETRIES:
                        await exponential_backoff_with_jitter(attempt)
                        continue
                    break

                payload = resp.json()
                ids = (payload.get("esearchresult") or {}).get("idlist", []) or []
                return [str(i) for i in ids]

            except (httpx.HTTPError, ValueError) as exc:
                logger.warning(
                    "PubMed esearch 请求异常 attempt=%d/%d err=%s",
                    attempt, _PUBMED_MAX_RETRIES, exc,
                )
                last_exc = exc
                if attempt < _PUBMED_MAX_RETRIES:
                    await exponential_backoff_with_jitter(attempt)
                    continue
                break

        logger.error("PubMed esearch 全部重试失败 last_err=%s", last_exc)
        _breaker.on_fail()
        return []

    async def _efetch(self, client: httpx.AsyncClient, pmids: List[str]) -> Optional[str]:
        """
        调用 PubMed efetch.fcgi 获取完整记录（XML 格式）。
        """
        if not pmids:
            return None

        # EFetch 一次最多支持约 200 个 ID
        ids_chunk = pmids[:200]
        params = {
            "db": "pubmed",
            "id": ",".join(ids_chunk),
            "retmode": "xml",
            "rettype": "abstract",
        }
        if _NCBI_API_KEY:
            params["api_key"] = _NCBI_API_KEY

        last_exc: Optional[Exception] = None
        for attempt in range(1, _PUBMED_MAX_RETRIES + 1):
            try:
                resp = await client.get(_PUBMED_EFETCH_URL, params=params)
                if resp.status_code != 200:
                    logger.warning(
                        "PubMed efetch 非 200 响应 status=%d attempt=%d/%d",
                        resp.status_code, attempt, _PUBMED_MAX_RETRIES,
                    )
                    last_exc = RuntimeError(f"PubMed efetch status {resp.status_code}")
                    if attempt < _PUBMED_MAX_RETRIES:
                        await exponential_backoff_with_jitter(attempt)
                        continue
                    break

                return resp.text

            except (httpx.HTTPError, ValueError) as exc:
                logger.warning(
                    "PubMed efetch 请求异常 attempt=%d/%d err=%s",
                    attempt, _PUBMED_MAX_RETRIES, exc,
                )
                last_exc = exc
                if attempt < _PUBMED_MAX_RETRIES:
                    await exponential_backoff_with_jitter(attempt)
                    continue
                break

        logger.error("PubMed efetch 全部重试失败 last_err=%s", last_exc)
        _breaker.on_fail()
        return None

    @staticmethod
    def _build_from_xml_list(
        xml_data: str,
        filters: SearchFilters,
        session_id: Optional[int],
        top_k: int,
    ) -> List[PaperCandidate]:
        """
        把 PubMed EFetch XML 解析并映射为 PaperCandidate 列表。
        """
        try:
            root = ET.fromstring(xml_data)
        except ET.ParseError as e:
            logger.error("PubMed XML 解析失败: %s", e)
            return []

        results: List[PaperCandidate] = []
        for article in root.findall(".//PubmedArticle"):
            paper = _parse_pubmed_article(article)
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