"""
Qdrant 向量库客户端封装。

为什么存在:
    ScholarSpace 采用三级检索架构：
        Level 1 Paper Retrieval → 用 paper_profile collection（论文级向量）
        Level 3 Chunk Retrieval → 用 paper_chunk collection（chunk 级证据向量）
    本模块封装 Qdrant 连接 + collection 管理 + upsert + search，
    让上层（VectorRetriever / EvidenceRetriever）不直接操作 Qdrant SDK。

两个 Collection 设计:
    1. paper_profile:
        - vector: 标题 BGE-M3 embed（1024 维）—— 标题是最精准的论文语义锚点
        - payload: {paper_id, title, abstract, workspace_ids, domain_tags,
                     doi, year, venue_id, first_author, influential_citations, language}
        - 强过滤字段（doi/year/venue/first_author/influential/language）作为 payload，
          支持 Qdrant Filter 预过滤后再向量检索（先缩范围再算余弦）
        - 用于 LocalProvider 的 Dense Retrieval 通道
    2. paper_chunk:
        - vector: chunk text BGE-M3 embed（1024 维）
        - payload: {chunk_id, paper_id, section_id, section_type, chunk_index, chunk_text}
        - 用于 Evidence Workflow 的 chunk 级证据检索

调用流程:
    VectorRetriever → QdrantManager.search_paper_profiles(query_vec, top_k)
    EvidenceRetriever → QdrantManager.search_paper_chunks(query_vec, paper_id, top_k)

数据库: Qdrant（非 PostgreSQL）。
"""

from __future__ import annotations

import json
from typing import Any, List, Optional

from app.core.config import settings

# Qdrant collection 名称
PROFILE_COLLECTION = "paper_profiles"
CHUNK_COLLECTION = "paper_chunks"

# BGE-M3 向量维度
VECTOR_DIM = 1024


class QdrantManager:
    """
    Qdrant 向量库管理器。

    职责:
        1. 初始化 collection（幂等，已存在则跳过）。
        2. upsert 论文级 / chunk 级向量。
        3. 向量检索（带 payload filter）。
    """

    def __init__(self):
        """初始化 Qdrant 客户端连接。"""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            self._client = QdrantClient(url=settings.QDRANT_URL)
            self._Distance = Distance
            self._VectorParams = VectorParams
            # 探活
            self._client.get_collections()
            self._available = True
        except Exception as exc:
            print(f"[QdrantManager] 连接失败，降级到内存模式: {exc}")
            self._client = None
            self._available = False

    @property
    def available(self) -> bool:
        """Qdrant 是否可用。"""
        return self._available

    def init_collections(self) -> None:
        """
        创建两个 collection（幂等）。

        调用流程:
            1. 检查 collection 是否已存在。
            2. 不存在则创建，指定 VECTOR_DIM 维 + Cosine 距离。
        """
        if not self._available:
            print("[QdrantManager] Qdrant 不可用，跳过 collection 初始化")
            return

        from qdrant_client.models import Distance, VectorParams

        collections = [c.name for c in self._client.get_collections().collections]

        if PROFILE_COLLECTION not in collections:
            self._client.create_collection(
                collection_name=PROFILE_COLLECTION,
                vectors_config=VectorParams(
                    size=VECTOR_DIM,
                    distance=Distance.COSINE,
                ),
            )
            print(f"[QdrantManager] 创建 collection: {PROFILE_COLLECTION}")

        if CHUNK_COLLECTION not in collections:
            self._client.create_collection(
                collection_name=CHUNK_COLLECTION,
                vectors_config=VectorParams(
                    size=VECTOR_DIM,
                    distance=Distance.COSINE,
                ),
            )
            print(f"[QdrantManager] 创建 collection: {CHUNK_COLLECTION}")

    def upsert_profile(
        self,
        paper_id: int,
        vector: List[float],
        payload: dict[str, Any],
    ) -> None:
        """
        插入/更新论文级标题向量。

        输入:
            paper_id: 论文 ID（作为 Qdrant point ID）。
            vector: 标题 BGE-M3 向量（1024 维）。
            payload: 强过滤字段 + 展示字段，至少含:
                {title, abstract, workspace_ids, domain_tags,
                 doi, year, venue_name, first_author, influential_citations, language}
              workspace_ids 格式化为 "ws_{id}" 列表以支持 MatchValue 过滤。
              venue_name/first_author/language 统一小写，便于 MatchAny/MatchValue 命中。

        调用流程:
            1. workspace_ids 数组转为 ["ws_1","ws_2"] 字符串列表（Qdrant MatchValue 不支持 JSON 数组 contains）。
            2. upsert 到 paper_profiles collection。
            3. paper_id 作为 point id 保证幂等更新。
        """
        if not self._available:
            return

        from qdrant_client.models import PointStruct

        # workspace_ids 格式化为 Qdrant 可过滤的字符串列表
        ws_ids = payload.get("workspace_ids")
        if isinstance(ws_ids, list):
            payload["workspace_ids"] = [f"ws_{w}" for w in ws_ids]

        self._client.upsert(
            collection_name=PROFILE_COLLECTION,
            points=[
                PointStruct(
                    id=paper_id,
                    vector=vector,
                    payload={**payload, "paper_id": paper_id},
                )
            ],
        )

    def upsert_chunks(
        self,
        paper_id: int,
        chunks: List[dict[str, Any]],
    ) -> None:
        """
        批量插入/更新论文 chunk 向量。

        输入:
            paper_id: 论文 ID。
            chunks: [{chunk_id, vector, section_id, section_type, chunk_index, chunk_text}]
        """
        if not self._available or not chunks:
            return

        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=chunk["chunk_id"],
                vector=chunk["vector"],
                payload={
                    "paper_id": paper_id,
                    "section_id": chunk.get("section_id"),
                    "section_type": chunk.get("section_type"),
                    "chunk_index": chunk.get("chunk_index"),
                    "chunk_text": chunk.get("chunk_text", "")[:500],
                },
            )
            for chunk in chunks
        ]

        self._client.upsert(
            collection_name=CHUNK_COLLECTION,
            points=points,
        )

    def delete_paper_chunks(self, paper_id: int) -> int:
        """
        删除指定论文在 Qdrant chunks collection 中的全部点。

        用于 force=True 重建索引前清理旧 chunk 向量，
        避免 Qdrant 返回已从 DB 删除的旧 chunk_id 导致 FK 违约。

        输入:
            paper_id: 论文 ID。

        输出: 删除的点数（Qdrant 不返回精确数时返回 0）。
        """
        if not self._available:
            return 0

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        try:
            self._client.delete(
                collection_name=CHUNK_COLLECTION,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="paper_id",
                            match=MatchValue(value=paper_id),
                        )
                    ]
                ),
            )
            return 0
        except Exception as exc:
            print(f"[QdrantManager] delete_paper_chunks 失败: {exc}")
            return 0

    def search_profiles(
        self,
        query_vector: List[float],
        *,
        top_k: int = 50,
        workspace_id: Optional[int] = None,
        filters: Optional["SearchFilters"] = None,
    ) -> List[dict[str, Any]]:
        """
        论文级标题向量检索（带强过滤预过滤）。

        输入:
            query_vector: 查询向量（1024 维，与标题向量同模型）。
            top_k: 返回数量。
            workspace_id: 可选，按 workspace 过滤（payload 字符串 "ws_{id}"）。
            filters: 可选，强过滤条件（year_min/year_max/venues/author/language/
                     min_influential_citations），转 Qdrant Filter 预过滤。

        输出:
            [{paper_id, score, title, abstract, year, venue_id, first_author, ...}]

        调用流程:
            1. workspace_id → workspace_ids "ws_{id}" MatchValue。
            2. year_min/year_max → range 过滤（gte/lte）。
            3. venues/author/language → MatchAny/MatchValue。
            4. min_influential_citations → gte。
            5. Qdrant 先按 Filter 缩范围，再算余弦相似度，返回 top_k。
        """
        if not self._available:
            return []

        from qdrant_client.models import (
            Filter,
            FieldCondition,
            MatchValue,
            MatchAny,
            Range,
        )

        must: list[Any] = []

        # workspace 过滤
        if workspace_id is not None:
            must.append(
                FieldCondition(
                    key="workspace_ids",
                    match=MatchValue(value=f"ws_{workspace_id}"),
                )
            )

        # 强过滤字段（来自 SearchFilters）
        if filters is not None:
            # 年份范围
            if filters.year_min is not None or filters.year_max is not None:
                year_range: dict[str, Any] = {}
                if filters.year_min is not None:
                    year_range["gte"] = filters.year_min
                if filters.year_max is not None:
                    year_range["lte"] = filters.year_max
                must.append(
                    FieldCondition(key="year", range=Range(**year_range))
                )

            # venue 过滤（MatchAny 任一命中，按 venue_name 匹配）
            if filters.venues:
                must.append(
                    FieldCondition(
                        key="venue_name",
                        match=MatchAny(any=[v.lower() for v in filters.venues]),
                    )
                )

            # 第一作者过滤
            if filters.author:
                must.append(
                    FieldCondition(
                        key="first_author",
                        match=MatchValue(value=filters.author),
                    )
                )

            # 语言过滤
            if filters.language:
                must.append(
                    FieldCondition(
                        key="language",
                        match=MatchValue(value=filters.language),
                    )
                )

            # 最小影响力引用
            if filters.min_influential_citations is not None:
                must.append(
                    FieldCondition(
                        key="influential_citations",
                        range=Range(gte=filters.min_influential_citations),
                    )
                )

        query_filter = Filter(must=must) if must else None

        # 兼容新旧 Qdrant SDK：新版 query_points，旧版 search
        try:
            response = self._client.query_points(
                collection_name=PROFILE_COLLECTION,
                query=query_vector,
                limit=top_k,
                query_filter=query_filter,
            )
            results = response.points
        except (AttributeError, TypeError):
            results = self._client.search(
                collection_name=PROFILE_COLLECTION,
                query_vector=query_vector,
                limit=top_k,
                query_filter=query_filter,
            )

        return [
            {
                "paper_id": r.payload.get("paper_id"),
                "score": r.score,
                "title": r.payload.get("title"),
                "abstract": r.payload.get("abstract"),
                "domain_tags": r.payload.get("domain_tags"),
                "year": r.payload.get("year"),
                "venue_id": r.payload.get("venue_id"),
                "doi": r.payload.get("doi"),
                "first_author": r.payload.get("first_author"),
                "influential_citations": r.payload.get("influential_citations"),
                "language": r.payload.get("language"),
            }
            for r in results
        ]

    def info(self) -> dict[str, Any]:
        """
        返回两个 collection 的基本信息（点数、状态、向量维度）。

        用于健康检查 / 冒烟测试 / 日志记录。

        输出:
            {
                "available": bool,
                "collections": {
                    "paper_profiles": {"points": int, "status": str},
                    "paper_chunks": {"points": int, "status": str},
                },
            }
        """
        if not self._available:
            return {"available": False, "collections": {}}

        result: dict[str, Any] = {"available": True, "collections": {}}
        for name in (PROFILE_COLLECTION, CHUNK_COLLECTION):
            try:
                info = self._client.get_collection(name)
                result["collections"][name] = {
                    "points": info.points_count or 0,
                    "status": str(info.status),
                    "vector_dim": VECTOR_DIM,
                }
            except Exception as exc:
                result["collections"][name] = {
                    "points": -1,
                    "status": f"error: {exc}",
                    "vector_dim": VECTOR_DIM,
                }
        return result

    def search_chunks(
        self,
        query_vector: List[float],
        *,
        paper_id: Optional[int] = None,
        section_types: Optional[List[str]] = None,
        top_k: int = 10,
    ) -> List[dict[str, Any]]:
        """
        chunk 级向量检索（用于 Evidence Retrieval）。

        输入:
            query_vector: 查询向量。
            paper_id: 可选，限定论文范围（Deep Verification 场景必传）。
            section_types: 可选，限定章节范围（如 ["method", "results"]）。
                AbstractJudge shortcomings 标注需从哪个章节验证 → 此参数实现按章节过滤。
            top_k: 返回数量。

        输出:
            [{chunk_id, score, section_type, chunk_text, chunk_index, paper_id}]

        调用流程:
            EvidenceRetriever._dense_via_qdrant(query_vec, paper_id, fetch_k, section_types)
            → Qdrant Filter(must=[paper_id, section_type]) 双重过滤检索

        数据库: Qdrant。
        """
        if not self._available:
            return []

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        # 构造 payload filter：paper_id + section_type 双重过滤
        must_conditions = []
        if paper_id is not None:
            must_conditions.append(
                FieldCondition(key="paper_id", match=MatchValue(value=paper_id))
            )
        if section_types:
            # 多章节用 should + minimum_should_match=1（OR 关系）
            from qdrant_client.models import Filter as QFilter
            must_conditions.append(QFilter(
                should=[
                    FieldCondition(key="section_type", match=MatchValue(value=st))
                    for st in section_types
                ],
                min_should=1,
            ))

        query_filter = Filter(must=must_conditions) if must_conditions else None

        # 兼容新旧 Qdrant SDK：新版 query_points，旧版 search
        try:
            response = self._client.query_points(
                collection_name=CHUNK_COLLECTION,
                query=query_vector,
                limit=top_k,
                query_filter=query_filter,
            )
            results = response.points
        except (AttributeError, TypeError):
            results = self._client.search(
                collection_name=CHUNK_COLLECTION,
                query_vector=query_vector,
                limit=top_k,
                query_filter=query_filter,
            )

        return [
            {
                "chunk_id": r.id,
                "score": r.score,
                "section_type": r.payload.get("section_type"),
                "chunk_text": r.payload.get("chunk_text"),
                "chunk_index": r.payload.get("chunk_index"),
                "paper_id": r.payload.get("paper_id"),
            }
            for r in results
        ]


# 模块级单例
qdrant = QdrantManager()
