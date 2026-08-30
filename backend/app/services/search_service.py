"""
SearchService：Search Domain 的编排入口。

本阶段（P0/P2 核心）只打通 Search Domain 主链，不依赖 Auth/Workspace：
    Request(raw_query + PlannedQuery 列表 + filters + enabled_providers)
      ↓
    SourceRouter（矩阵式 queries × providers 并发）
      ↓
    CanonicalResolver（DOI + title similarity 归一化去重）
      ↓
    MetadataFilter post_check（兜底：确保候选满足硬过滤，防 stub/外部 provider 漏过滤）
      ↓
    RankingService（6 分项加权，含 influential_score）
      ↓
    Response(Top-K RankedPaper + 统计)

Auth / Workspace / Intent Planner 在第三阶段 P1 再接入：
    - Intent：将 raw_query → PlannedQuery 列表（目前调用方手工传）。
    - Query Planner：未来可扩展为自动扩展；现在 SearchRequest.planned_queries 直接透传。
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from app.retrieval.canonical import CanonicalResolver
from app.retrieval.ranking import RankingService
from app.retrieval.schemas import (
    CanonicalResult,
    PlannedQuery,
    SearchFilters,
    SearchRequest,
    SearchResponse,
)
from app.retrieval.source_router import ProviderRegistry, SourceRouter


class SearchService:
    """Search Workflow 编排器。"""

    def __init__(
        self,
        db: Optional[Session] = None,
        *,
        registry: Optional[ProviderRegistry] = None,
        canonical_resolver: Optional[CanonicalResolver] = None,
        ranking: Optional[RankingService] = None,
    ):
        self.db = db
        self.registry = registry or ProviderRegistry.build_default(db)
        self.router = SourceRouter(self.registry)
        self.canonical = canonical_resolver or CanonicalResolver()
        self.ranking = ranking or RankingService(db)

    # ---------- 便捷入口 ----------
    @staticmethod
    def simple_planned_query(raw_query: str) -> list[PlannedQuery]:
        """对于没有 Query Planner 的阶段，提供"原 query 原样扩展 1 条"的默认行为。"""
        return [PlannedQuery(query_text=raw_query, query_type="semantic", weight=1.0)]

    @staticmethod
    def build_request(
        raw_query: str,
        *,
        planned_queries: Optional[list[PlannedQuery]] = None,
        filters: Optional[SearchFilters] = None,
        enabled_providers: Optional[list[str]] = None,
        top_k: int = 20,
        user_id: Optional[int] = None,
        workspace_id: Optional[int] = None,
    ) -> SearchRequest:
        """便捷构造 SearchRequest（上层调用不必逐个处理字段）。"""
        return SearchRequest(
            raw_query=raw_query,
            planned_queries=planned_queries or SearchService.simple_planned_query(raw_query),
            filters=filters or SearchFilters(top_k=max(30, top_k)),
            enabled_providers=enabled_providers,
            top_k=top_k,
            user_id=user_id,
            workspace_id=workspace_id,
        )

    # ---------- 主流程 ----------
    async def search(self, request: SearchRequest) -> SearchResponse:
        """执行一次完整的 Search Domain 流程。"""
        # 1) 矩阵式并发召回：每个 PlannedQuery 对每个启用的 Provider 并发执行
        candidates, stats = await self.router.route(
            queries=request.planned_queries,
            filters=request.filters,
            enabled_providers=request.enabled_providers,
        )
        raw_candidate_count = len(candidates)

        # 2) Canonical 归一化
        canonicals = self.canonical.merge(candidates)
        canonical_count = len(canonicals)

        # 3) 硬过滤兜底：stub 外部 Provider 可能有没覆盖的过滤位（如 language）
        canonicals = [c for c in canonicals if self._passes_filters(c, request.filters)]

        # 4) Ranking
        ranked = self.ranking.rank(canonicals, request=request)
        # 按 top_k 截断
        results = ranked[: request.top_k]

        return SearchResponse(
            results=results,
            provider_count=stats.get("provider_count", 0),
            call_count=stats.get("call_count", 0),
            raw_candidate_count=raw_candidate_count,
            canonical_count=canonical_count,
        )

    # ---------- 工具函数 ----------
    @staticmethod
    def _passes_filters(c: CanonicalResult, f: SearchFilters) -> bool:
        if f.year_min is not None and c.canonical_year is not None and c.canonical_year < f.year_min:
            return False
        if f.year_max is not None and c.canonical_year is not None and c.canonical_year > f.year_max:
            return False
        if f.language and c.canonical_language != f.language:
            return False
        if f.min_citations is not None:
            if c.canonical_citations is None or c.canonical_citations < f.min_citations:
                return False
        if f.min_influential_citations is not None:
            if (
                c.canonical_influential_citations is None
                or c.canonical_influential_citations < f.min_influential_citations
            ):
                return False
        if f.open_access_only and not c.canonical_open_access:
            return False
        if f.venues:
            lset = {v.lower() for v in f.venues}
            if c.canonical_venue_name and c.canonical_venue_name.lower() not in lset:
                return False
        if f.publication_types:
            if c.canonical_venue_type and c.canonical_venue_type not in f.publication_types:
                return False
        return True
