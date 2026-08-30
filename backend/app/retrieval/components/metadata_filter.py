"""
LocalProvider 组件 1：MetadataFilter。

为什么存在:
    当用户给出硬过滤（年份 / venue 白名单 / 作者 / 最低引用 / 最低有影响力引用 / OA）时，
    最直接、最高效的召回方式就是走 DB 过滤 + 简单召回分。
    与 BM25/Vector 的区别：MetadataFilter 不依赖 query 内容语义，
    但能快速得到"满足硬过滤"的候选集合，保证 BM25/Vector 未命中时也有基线候选。

三级检索架构定位:
    本组件工作在 Level 1 Paper Retrieval。
    若 filters.workspace_id 存在，优先通过 paper_search_profile.workspace_ids
    做**领域过滤**（缩小范围），再在子集上施加硬过滤。
    避免全库扫描。

依赖:
    SQLAlchemy Session，操作 paper / venue_master / paper_author / paper_search_profile 表。

产出:
    paper_id 集合 + 对应的 metadata_score（过滤匹配度，如 venue 命中 + 年份近）。
"""

from __future__ import annotations

import json
from typing import List, Optional, Set, Tuple

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from app.models.paper import Paper, PaperAuthor, PaperSearchProfile, VenueMaster
from app.retrieval.schemas import SearchFilters


class MetadataFilter:
    """
    基于硬过滤条件的数据库召回通道。

    设计:
        1. 若 filters.workspace_id 存在，先通过 paper_search_profile 缩小到该 workspace 的论文。
        2. 按 filters 构造 WHERE 条件。
        3. 按 (citations + 10 * influential + year/2) 做一个简单启发式分数。
        4. 返回 (paper_id, score) 列表供后续融合。
    """

    def __init__(self, db: Session):
        self.db = db

    @staticmethod
    def build_paper_conditions(filters: SearchFilters) -> list:
        """
        构造 Paper 表的元数据硬过滤 WHERE 条件列表。

        为什么存在:
            PostgreSQL 原生支持"元数据过滤 + 关键词/向量检索"一步到位，
            BM25Retriever 和 VectorRetriever 在各自 SQL 查询里直接拼这些条件，
            实现"先过滤元数据再检索"，无需独立 MetadataFilter 并行通道。
            本方法集中维护条件构造逻辑，避免在 BM25/Vector 里重复编写。

        输入:
            filters: SearchFilters（year/venue/author/language/open_access/citations 等）。

        输出:
            list[ColumnExpression]，可直接 .where(*conds) 拼到任何 JOIN 了 Paper 表的查询。

        调用流程:
            BM25Retriever._search_via_profile / VectorRetriever._search_via_profile
            JOIN Paper 后 .where(*MetadataFilter.build_paper_conditions(filters))。

        数据库: 无（只构造条件，不执行查询）。
        """
        conditions: list = []
        if filters.year_min is not None:
            conditions.append(Paper.year >= filters.year_min)
        if filters.year_max is not None:
            conditions.append(Paper.year <= filters.year_max)
        if filters.min_citations is not None:
            conditions.append(
                or_(Paper.citations.is_(None), Paper.citations >= filters.min_citations)
            )
        if filters.min_influential_citations is not None:
            conditions.append(
                or_(
                    Paper.influential_citations.is_(None),
                    Paper.influential_citations >= filters.min_influential_citations,
                )
            )
        if filters.open_access_only:
            conditions.append(Paper.has_pdf.is_(True))
        if filters.language:
            conditions.append(Paper.language == filters.language)

        # venue 白名单：匹配 venue_master.canonical_name 或 aliases 包含
        if filters.venues:
            lower_venues = {v.lower() for v in filters.venues}
            alias_likes = [
                func.lower(VenueMaster.aliases).ilike(f"%{v.lower()}%")
                for v in filters.venues
            ]
            subq = (
                select(VenueMaster.id)
                .where(
                    or_(
                        func.lower(VenueMaster.canonical_name).in_(list(lower_venues)),
                        *alias_likes,
                    )
                )
                .subquery()
            )
            conditions.append(Paper.venue_id.in_(select(subq.c.id)))

        # publication_types：映射到 venue_master.venue_type
        if filters.publication_types:
            subq = (
                select(VenueMaster.id)
                .where(VenueMaster.venue_type.in_(filters.publication_types))
                .subquery()
            )
            conditions.append(Paper.venue_id.in_(select(subq.c.id)))

        # 作者关键词：子查询 paper_author 表
        if filters.author:
            author_subq = (
                select(PaperAuthor.paper_id)
                .where(func.lower(PaperAuthor.name).ilike(f"%{filters.author.lower()}%"))
                .subquery()
            )
            conditions.append(Paper.id.in_(select(author_subq.c.paper_id)))

        return conditions

    def _get_workspace_paper_ids(self, workspace_id: int) -> Optional[Set[int]]:
        """通过 paper_search_profile.workspace_ids 获取 workspace 内的 paper_id 集合。

        数据库:
            读: paper_search_profile WHERE workspace_ids IS NOT NULL。
        """
        rows = self.db.execute(
            select(PaperSearchProfile.paper_id, PaperSearchProfile.workspace_ids).where(
                PaperSearchProfile.workspace_ids.isnot(None)
            )
        ).all()

        result: Set[int] = set()
        for pid, ws_ids_json in rows:
            if not ws_ids_json:
                continue
            try:
                ws_ids = json.loads(ws_ids_json)
                if workspace_id in ws_ids:
                    result.add(int(pid))
            except (json.JSONDecodeError, TypeError):
                continue
        return result if result else None

    def get_candidate_paper_ids(
        self,
        filters: SearchFilters,
        *,
        top_k: int,
    ) -> List[Tuple[int, float]]:
        """
        按 filters 过滤 paper 表，返回 Top-K (paper_id, metadata_score)。

        定位变更:
            原"三通道并行"架构中作为独立召回通道 → 现降级为 fallback 基线候选
            （当 BM25/Vector 两通道都未命中时兜底）。
            BM25/Vector 现各自在数据库层一步完成"元数据过滤 + 关键词/向量检索"。

        评分仅用于 fallback 排序，不进入最终 Ranking 分项。

        调用流程:
            1. 复用 build_paper_conditions 构造元数据 WHERE 条件。
            2. 若 filters.workspace_id 存在，追加 workspace 领域过滤。
            3. 启发式打分 + Top-K。
        """
        conditions: list = self.build_paper_conditions(filters)

        # 领域过滤：缩小到 workspace 范围
        if filters.workspace_id is not None:
            ws_paper_ids = self._get_workspace_paper_ids(filters.workspace_id)
            if ws_paper_ids is not None:
                conditions.append(Paper.id.in_(list(ws_paper_ids)))

        where_clause = and_(*conditions) if conditions else True

        # 启发式 metadata_score：citation/year/influential 归一
        citations_col = func.coalesce(Paper.citations, 0)
        infl_col = func.coalesce(Paper.influential_citations, 0)
        year_col = func.coalesce(Paper.year, 0)
        score = (
            func.log(citations_col + 1) * 0.5
            + func.sqrt(infl_col + 1) * 0.3
            + (year_col - 2010) * 0.01
        )

        stmt = (
            select(Paper.id, score.label("score"))
            .where(where_clause)
            .order_by(score.desc())
            .limit(top_k)
        )
        rows = self.db.execute(stmt).all()
        return [(int(r[0]), float(r[1] or 0.0)) for r in rows]

    def apply_post_filter(
        self, paper_ids: Set[int], filters: SearchFilters
    ) -> Set[int]:
        """
        对召回的 paper_id 集合做 post 过滤，保证全链路一致性。

        定位变更:
            BM25/Vector 现各自在数据库层自带元数据过滤，
            本方法仅作为 LocalProvider 的最终兜底（防遗漏），不再是主过滤路径。
        """
        if not paper_ids:
            return set()

        ids = list(paper_ids)
        conds = [Paper.id.in_(ids)] + self.build_paper_conditions(filters)

        stmt = select(Paper.id).where(and_(*conds))
        return {int(r[0]) for r in self.db.execute(stmt).all()}
