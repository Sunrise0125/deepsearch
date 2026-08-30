"""
LocalProvider：与外部 Provider 接口一致的本地检索实现。

核心理念（用户明确要求）：
    不要把 LocalProvider 理解成简单 SQL 查询。它必须实现"与外部论文平台一致的检索抽象"，
    通过两个召回通道生成候选（各自在数据库层一步完成"元数据过滤 + 检索"）：
        - BM25Retriever（PostgreSQL：元数据 WHERE + ILIKE 关键词 BM25）
        - VectorRetriever（Qdrant：payload filter + 向量检索；内存降级同理）
    两通道 RRF 融合去重后返回 PaperCandidate。
    Search Workflow 不关心论文来自本地还是互联网，只依赖 Provider 接口。

为什么两通道而非三通道:
    PostgreSQL 和 Qdrant 本身都原生支持"过滤+检索"一步到位，
    MetadataFilter 不再作为独立并行通道，而是融入 BM25/Vector 各自的 SQL/filter 中。
    MetadataFilter 降级为 fallback：当 BM25+Vector 两通道都未命中时的基线候选。

与 ORM 关系:
    LocalProvider 是唯一**可以直接读取本地 paper / venue / author 表**的 Provider。
    External Provider 不访问 DB。
"""

from __future__ import annotations

import asyncio
from datetime import date as _date
from typing import Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.paper import Paper, PaperAuthor, VenueMaster
from app.retrieval.base_provider import BaseProvider
from app.retrieval.components.bm25_retriever import BM25Retriever
from app.retrieval.components.metadata_filter import MetadataFilter
from app.retrieval.components.vector_retriever import VectorRetriever
from app.retrieval.schemas import PaperCandidate, SearchFilters


class LocalProvider(BaseProvider):
    """本地库 Provider。name = "local"。"""

    def __init__(self, db: Session):
        self.db = db
        self.metadata_filter = MetadataFilter(db)
        self.bm25 = BM25Retriever(db)
        self.vector = VectorRetriever(db)

    @property
    def name(self) -> str:
        return "local"

    async def search(
        self,
        query: str,
        filters: SearchFilters,
        *,
        session_id: Optional[int] = None,
    ) -> List[PaperCandidate]:
        """
        并发调用两通道（BM25 + Vector），RRF 融合返回 PaperCandidate 列表。

        两通道各自在数据库层一步完成"元数据过滤 + 检索"：
            - BM25Retriever：PostgreSQL JOIN Paper + 元数据 WHERE + ILIKE BM25
            - VectorRetriever：Qdrant payload filter + 向量检索（内存降级同理）

        为保证 async 调用不阻塞事件循环（Session 是同步 I/O），
        默认通过 asyncio.to_thread 跑到线程池里。

        SQLite 线程安全说明:
            SQLite 连接有"单线程使用"限制（check_same_thread=True），
            在线程池中执行会抛 ProgrammingError（生产环境 Postgres/MySQL 不会出现）。
            因此 LocalProvider 对每个通道任务做"try to_thread → except 失败则同步 fallback"，
            兼顾生产 PG 的高性能并发与 SQLite 骨架环境的可运行性。
        """
        per_k = max(filters.top_k, 30)#

        async def _run(fn, *args, **kwargs):
            try:
                return await asyncio.to_thread(fn, *args, **kwargs)
            except Exception as exc:
                # SQLite check_same_thread 错误或连接不可跨线程 → 同步降级
                if "same thread" in str(exc) or isinstance(exc, BaseException):
                    return fn(*args, **kwargs)
                raise

        # 两通道并行（各自自带元数据过滤，无需独立 MetadataFilter 通道）
        bm, vs = await asyncio.gather(
            _run(self.bm25.search, query, filters, top_k=per_k),
            _run(self.vector.search, query, filters, top_k=per_k),
        )

        # 标准 RRF (Reciprocal Rank Fusion) 融合：只看排名，不看原始分数尺度
        # RRF_score(d) = Σ 1/(k + rank_i(d))，k=60 是经验值
        # 优势：不同通道分数尺度差异大（BM25 是相关性，余弦是 [-1,1]），RRF 规避尺度对齐问题
        _RRF_K = 60
        merged_scores: Dict[int, float] = {}
        for ranked_list in (bm, vs):
            for rank, (pid, _score) in enumerate(ranked_list, start=1):
                merged_scores[pid] = merged_scores.get(pid, 0.0) + 1.0 / (_RRF_K + rank)

        # Fallback：两通道都未命中时，用 MetadataFilter 基线候选兜底
        if not merged_scores:
            md = await _run(
                self.metadata_filter.get_candidate_paper_ids, filters, top_k=per_k
            )
            for rank, (pid, _score) in enumerate(md, start=1):
                merged_scores[pid] = 1.0 / (_RRF_K + rank)

        ranked_ids = sorted(merged_scores.items(), key=lambda kv: kv[1], reverse=True)[: filters.top_k]
        if not ranked_ids:
            return []

        paper_ids = [pid for pid, _ in ranked_ids]
        score_by_pid = {pid: s for pid, s in ranked_ids}

        try:
            return await asyncio.to_thread(
                self._build_candidates,
                paper_ids,
                score_by_pid,
                session_id=session_id,
            )
        except Exception as exc:
            if "same thread" in str(exc) or isinstance(exc, BaseException):
                return self._build_candidates(paper_ids, score_by_pid, session_id=session_id)
            raise

    def _build_candidates(
        self,
        paper_ids: List[int],
        score_by_pid: Dict[int, float],
        *,
        session_id: Optional[int] = None,
    ) -> List[PaperCandidate]:
        stmt = (
            select(Paper, VenueMaster)
            .outerjoin(VenueMaster, Paper.venue_id == VenueMaster.id)
            .where(Paper.id.in_(paper_ids))
        )
        rows = self.db.execute(stmt).all()
        paper_map: Dict[int, Tuple[Paper, Optional[VenueMaster]]] = {
            int(p.id): (p, vm) for (p, vm) in rows
        }

        author_stmt = (
            select(PaperAuthor.paper_id, PaperAuthor.name, PaperAuthor.order)
            .where(PaperAuthor.paper_id.in_(paper_ids))
            .order_by(PaperAuthor.paper_id, PaperAuthor.order)
        )
        author_map: Dict[int, List[str]] = {}
        for pid, name, _order in self.db.execute(author_stmt).all():
            author_map.setdefault(int(pid), []).append(name or "")

        result: List[PaperCandidate] = []
        for pid in paper_ids:
            paper, venue = paper_map.get(pid, (None, None))
            if paper is None:
                continue
            authors = author_map.get(int(paper.id), [])
            pub_date = None
            if getattr(paper, "publish_date", None):
                try:
                    pub_date = _date.fromisoformat(str(paper.publish_date)[:10])
                except Exception:
                    pub_date = None

            open_access = bool(paper.has_pdf)
            pscore = score_by_pid.get(int(paper.id), 0.0)

            result.append(
                PaperCandidate(
                    source_provider="local",
                    source_paper_id=f"local:{paper.id}",
                    paper_id=int(paper.id),
                    title=paper.title or "",
                    abstract=paper.abstract,
                    authors=authors,
                    year=paper.year,
                    publish_date=pub_date,
                    doi=paper.doi,
                    arxiv_id=paper.arxiv_id,
                    venue_name=venue.canonical_name if venue else None,
                    venue_type=venue.venue_type if venue else None,
                    venue_impact=float(venue.impact_score) if venue and venue.impact_score is not None else None,
                    citations=int(paper.citations) if paper.citations is not None else None,
                    influential_citations=int(paper.influential_citations)
                    if paper.influential_citations is not None
                    else None,
                    open_access=open_access,
                    pdf_url=None,
                    source_url=None,
                    language=paper.language or "en",
                    keywords=[],
                    provider_score=pscore,
                    extra={
                        "channels": "bm25+vector",
                        "session_id": session_id,
                    },
                )
            )
        return result
