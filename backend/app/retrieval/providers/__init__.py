"""
Provider 包。

目录:
    local_provider.py:    LocalProvider（MetadataFilter + BM25 + Vector 三通道融合）
    semantic_scholar.py:  SemanticScholarProvider（真实 S2 Graph API）
    arxiv.py:            ArXivProvider（真实 arXiv Atom API）
    openalex.py:         OpenAlexProvider（真实 OpenAlex Works API）
    pubmed.py:           PubMedProvider（真实 NCBI PubMed E-utilities）
    stubs.py:            旧 Mock 实现，保留用于向后兼容，不再导入
"""

from app.retrieval.providers.local_provider import LocalProvider
from app.retrieval.providers.semantic_scholar import SemanticScholarProvider
from app.retrieval.providers.arxiv import ArXivProvider
from app.retrieval.providers.openalex import OpenAlexProvider
from app.retrieval.providers.pubmed import PubMedProvider

__all__ = [
    "LocalProvider",
    "SemanticScholarProvider",
    "ArXivProvider",
    "OpenAlexProvider",
    "PubMedProvider",
]
