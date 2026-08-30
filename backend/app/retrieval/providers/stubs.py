"""
外部 Provider Stub（Mock）。

设计原则:
    - 先不接真实 API，保证接口与 LocalProvider 完全一致。
    - 每个 Provider 返回风格贴合其真实平台：
        * SemanticScholarProvider：字段带 citationCount / influentialCitationCount，
          与 paperfinder 旧代码对齐。
        * ArXivProvider：返回带 arXiv ID / 版本信息的 preprint 风格。
    - mock 数据带"命中 query 关键词"的倾向性标题/作者，便于端到端测试。
"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from typing import Dict, List, Optional

from app.retrieval.base_provider import BaseProvider
from app.retrieval.schemas import PaperCandidate, SearchFilters


# 公共的 mock 生成辅助：基于 query hash 构造稳定、可重复的伪数据
def _seed_from(query: str) -> int:
    h = 0
    for ch in query:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return h or 1


class SemanticScholarProvider(BaseProvider):
    """
    Semantic Scholar Provider（Stub / Mock）。

    真实接口: https://api.semanticscholar.org/graph/v1/paper/search
    字段对齐 S2 API: paperId / title / abstract / year / authors / externalIds /
                    citationCount / influentialCitationCount / venue / openAccessPdf / url。
    """

    @property
    def name(self) -> str:
        return "semantic_scholar"

    async def search(
        self,
        query: str,
        filters: SearchFilters,
        *,
        session_id: Optional[int] = None,
    ) -> List[PaperCandidate]:
        # S2 HTTP 本来就是异步，stub 这里用 sleep 模拟网络延迟，便于测并发
        await asyncio.sleep(0.01)

        seed = _seed_from(query)
        tokens = [t for t in query.split() if t] or ["LLM"]
        q_join = " ".join(tokens)

        results: List[PaperCandidate] = []
        for i in range(min(filters.top_k, 15)):
            s = seed + i * 31

            year = 2018 + (s % 8)
            # venue 类型 + 硬过滤检查
            venue_choices = [
                ("NeurIPS", "conference", 0.95),
                ("ICML", "conference", 0.93),
                ("ICLR", "conference", 0.92),
                ("ACL", "conference", 0.90),
                ("Nature", "journal", 0.98),
            ]
            vn, vt, vi = venue_choices[s % len(venue_choices)]
            citations = 10 + (s % 990)
            influ = citations // (10 + (s % 6))
            authors = [f"{tokens[0] if tokens else 'Author'}{j+1} A" for j in range(1 + (s % 3))]
            doi = f"10.1234/s2-{seed}-{i:04d}"
            open_access = (s % 3) != 0

            # 客户端硬过滤：模拟"服务端不过滤时，stub 本地兜底"
            if filters.year_min is not None and year < filters.year_min:
                continue
            if filters.year_max is not None and year > filters.year_max:
                continue
            if filters.venues and vn not in filters.venues:
                continue
            if filters.publication_types and vt not in filters.publication_types:
                continue
            if filters.min_citations is not None and citations < filters.min_citations:
                continue
            if (
                filters.min_influential_citations is not None
                and influ < filters.min_influential_citations
            ):
                continue
            if filters.open_access_only and not open_access:
                continue
            if filters.author:
                if not any(filters.author.lower() in a.lower() for a in authors):
                    continue

            pscore = 0.5 + (15 - i) * 0.02  # Provider 内部相对分，递减

            results.append(
                PaperCandidate(
                    source_provider="semantic_scholar",
                    source_paper_id=f"s2-{seed:08x}-{i}",
                    paper_id=None,
                    title=f"{q_join}: A {vn} Approach #{i+1} (S2)",
                    abstract=(
                        f"We study {q_join} through the lens of {tokens[0] if tokens else 'novel ideas'}, "
                        f"presenting a comprehensive study published at {vn}. "
                        f"We achieve state-of-the-art results on standard benchmarks, with {citations} citations and {influ} influential citations."
                    ),
                    authors=authors,
                    year=year,
                    publish_date=date(year, 6, 1 + (i % 28)),
                    doi=doi,
                    arxiv_id=None,
                    venue_name=vn,
                    venue_type=vt,
                    venue_impact=vi,
                    citations=citations,
                    influential_citations=influ,
                    open_access=open_access,
                    pdf_url=f"https://semanticscholar.example/paper/s2-{seed:08x}-{i}.pdf" if open_access else None,
                    source_url=f"https://www.semanticscholar.org/paper/s2-{seed:08x}-{i}",
                    language="en",
                    keywords=tokens,
                    provider_score=pscore,
                    extra={"mock": True, "session_id": session_id},
                )
            )
        return results


class ArXivProvider(BaseProvider):
    """
    arXiv Provider（Stub / Mock）。

    真实接口: http://export.arxiv.org/api/query
    Stub 产出 preprint 风格结果：venue_type=preprint、arXiv ID、可能无 DOI。
    """

    @property
    def name(self) -> str:
        return "arxiv"

    async def search(
        self,
        query: str,
        filters: SearchFilters,
        *,
        session_id: Optional[int] = None,
    ) -> List[PaperCandidate]:
        await asyncio.sleep(0.01)

        seed = _seed_from(query)
        tokens = [t for t in query.split() if t] or ["LLM"]
        q_join = " ".join(tokens)

        results: List[PaperCandidate] = []
        for i in range(min(filters.top_k, 15)):
            s = seed + i * 17

            year = 2020 + (s % 6)
            citations = s % 120
            influ = citations // (15 + (s % 4))
            arxiv_id = f"{year:04d}.{seed % 10000:04d}v{i % 3 + 1}"
            authors = [f"Researcher{j+1}" for j in range(1 + (s % 4))]

            if filters.year_min is not None and year < filters.year_min:
                continue
            if filters.year_max is not None and year > filters.year_max:
                continue
            if filters.publication_types and "preprint" not in filters.publication_types:
                continue
            if filters.min_citations is not None and citations < filters.min_citations:
                continue
            if (
                filters.min_influential_citations is not None
                and influ < filters.min_influential_citations
            ):
                continue
            if filters.author:
                if not any(filters.author.lower() in a.lower() for a in authors):
                    continue

            pscore = 0.4 + (15 - i) * 0.015

            results.append(
                PaperCandidate(
                    source_provider="arxiv",
                    source_paper_id=arxiv_id,
                    paper_id=None,
                    title=f"{q_join}: An arXiv Preprint Study #{i+1}",
                    abstract=(
                        f"In this arXiv preprint, we explore {q_join}. "
                        f"We propose a novel method and present preliminary results, "
                        f"with {citations} citations and {influ} influential citations in downstream work."
                    ),
                    authors=authors,
                    year=year,
                    publish_date=date(year, 1, 1) + timedelta(days=s % 360),
                    doi=None,  # arXiv 通常无 DOI
                    arxiv_id=arxiv_id,
                    venue_name="arXiv",
                    venue_type="preprint",
                    venue_impact=0.4,
                    citations=citations,
                    influential_citations=influ,
                    open_access=True,  # arXiv 通常都是 OA
                    pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                    source_url=f"https://arxiv.org/abs/{arxiv_id}",
                    language="en",
                    keywords=tokens,
                    provider_score=pscore,
                    extra={"mock": True, "session_id": session_id},
                )
            )
        return results
