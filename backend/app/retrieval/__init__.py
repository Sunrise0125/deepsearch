"""
retrieval 子包统一导出。

SearchService 通过这些组件工作：
    schemas: 所有数据结构（PaperCandidate / CanonicalResult / RankedPaper / SearchRequest / ...）
    base_provider: BaseProvider 抽象基类
    providers: LocalProvider + 外部 Provider Stubs
    source_router: ProviderRegistry + SourceRouter 矩阵并发
    canonical: CanonicalResolver（DOI + title similarity）
    ranking: RankingService（6 分项，含 influential_score）
"""

from app.retrieval.base_provider import BaseProvider
from app.retrieval.canonical import CanonicalResolver
from app.retrieval.ranking import RankingService, DEFAULT_WEIGHTS
from app.retrieval.schemas import (
    PaperCandidate,
    CanonicalResult,
    PlannedQuery,
    RankedPaper,
    SearchFilters,
    SearchRequest,
    SearchResponse,
)
from app.retrieval.source_router import ProviderRegistry, SourceRouter

__all__ = [
    "BaseProvider",
    "CanonicalResolver",
    "RankingService",
    "DEFAULT_WEIGHTS",
    "PaperCandidate",
    "CanonicalResult",
    "PlannedQuery",
    "RankedPaper",
    "SearchFilters",
    "SearchRequest",
    "SearchResponse",
    "ProviderRegistry",
    "SourceRouter",
]
