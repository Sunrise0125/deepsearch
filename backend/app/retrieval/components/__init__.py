"""
LocalProvider 组件模块。

为什么存在:
    LocalProvider 要完成"与外部 Provider 一致的检索抽象"，
    不是简单的 session.query(Paper)。
    必须有三个独立召回通道，再做融合去重：
        1. MetadataFilter：基于硬过滤条件直接 DB 查询（年份/venue/作者/类型/OA）。
        2. BM25Retriever：关键词全文检索（PostgreSQL tsvector），高相关度的长尾召回。
        3. VectorRetriever：语义向量检索（Qdrant 中的 paper_chunk 向量），语义相似召回。
    三通道结果融合后，按 scores 排序并截断为 LocalProvider 的 Top-K。

谁写入:
    三通道组件分别由 LocalProvider.search() 调用。
谁读取:
    融合模块生成 PaperCandidate 返回给 SourceRouter。
"""

from __future__ import annotations

from .metadata_filter import MetadataFilter
from .bm25_retriever import BM25Retriever
from .vector_retriever import VectorRetriever

__all__ = ["MetadataFilter", "BM25Retriever", "VectorRetriever"]
