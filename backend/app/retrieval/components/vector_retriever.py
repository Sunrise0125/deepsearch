"""
LocalProvider 组件 3：VectorRetriever（论文级语义向量检索通道）。

责任描述：
    在 Level 1 Paper Retrieval 提供语义召回通道，与 BM25 互补：
        - BM25 抓"关键词 exact match"（低频专有名词、方法名）。
        - Vector 抓"语义相似但词面不同"（同义改写、概念召回）。
    两条通道结果在 LocalProvider 层融合，提升整体召回质量。

    本组件三级检索路径（按可用性优先级降级）：
        1. Qdrant paper_profiles collection（真实向量检索，带 workspace 领域过滤）。
        2. paper_search_profile 表预计算向量 + 内存余弦（Qdrant 不可用时）。
        3. paper 表实时 embed + 内存余弦（无 profile 时）。

设计目的:
    - 真实 Qdrant 检索：优先走 QdrantManager.search_profiles，
      让论文级语义检索不再依赖内存全量扫描。
    - workspace 领域过滤：workspace_id 作为 payload filter 传给 Qdrant，
      先缩小范围再检索，避免全库扫描。
    - 接口稳定：上层 LocalProvider 只调 search(query, filters, top_k)，
      内部 Qdrant/内存切换不影响调用方。

调用流程:
    LocalProvider.search → VectorRetriever.search(query, filters, top_k)
        → [(paper_id, score)]

数据库:
    读: paper_search_profile（预计算向量 + workspace_ids，次优路径）
    读: paper（title + abstract，降级路径）
    Qdrant: search_profiles（优先路径）
"""

from __future__ import annotations

import json
from typing import List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.paper import Paper, PaperSearchProfile
from app.rag import embedding
from app.rag.qdrant_client import qdrant
from app.retrieval.components.metadata_filter import MetadataFilter
from app.retrieval.schemas import SearchFilters


def _safe_load_vec(json_str: Optional[str]) -> List[float]:
    """
    从 profile 的 JSON 字段反序列化向量；非法时返回空向量。

    输入:
        json_str: paper_search_profile 的 *_embedding JSON 字符串。

    输出:
        list[float]；解析失败返回 []。

    调用流程: 逐字段解析 abstract_embedding / title_embedding。

    数据库: 无。
    """
    if not json_str:
        return []
    try:
        vec = json.loads(json_str)
        if isinstance(vec, list):
            return [float(x) for x in vec]
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    return []


class VectorRetriever:
    """
    论文级语义向量检索通道。

    设计目的:
        提供与外部 Provider 语义搜索对等的本地能力，
        优先 Qdrant 真实向量检索，逐级降级到内存实现，
        保证在 Qdrant 离线 / 无 profile / 无 GPU 的环境仍可召回。

    策略优先级:
        1. Qdrant paper_profiles collection（workspace_id 作为 payload filter）。
        2. paper_search_profile.abstract_embedding 预计算向量 + 内存余弦。
        3. paper.title + abstract 实时 embed + 内存余弦。
        4. 返回 (paper_id, score)，score 仅用于三通道融合。

    降级:
        - Qdrant 不可用 → 走 profile 预计算向量路径。
        - profile 无结果 → 走 paper 表实时 embed 路径。
    """

    def __init__(self, db: Session):
        """
        输入:
            db: SQLAlchemy Session，用于读取 paper_search_profile / paper。
        """
        self.db = db

    # ------ 优先路径：Qdrant paper_profiles collection（标题向量 + 强过滤预过滤）------
    def _search_via_qdrant(
        self, query_vec: List[float], filters: SearchFilters, top_k: int
    ) -> List[Tuple[int, float]]:
        """
        Qdrant 论文级标题向量检索（优先路径，带强过滤预过滤）。

        输入:
            query_vec: 查询向量（与标题向量同模型）。
            filters: SearchFilters，workspace_id + 强过滤（year/venue/author/language/influential）。
            top_k: 返回数量。

        输出:
            [(paper_id, score)]，按 score 降序。

        调用流程:
            1. 检查 qdrant.available。
            2. 调 qdrant.search_profiles(query_vec, top_k, workspace_id, filters)。
               Qdrant 先按 filters 转 Filter 预过滤缩范围，再算标题向量余弦。
            3. 异常或不可用 → 返回 []，触发降级到 PG profile 全表扫。

        数据库:
            Qdrant: search_profiles（非 PostgreSQL）。
        """
        if not qdrant.available:
            return []
        try:
            results = qdrant.search_profiles(
                query_vec,
                top_k=top_k,
                workspace_id=filters.workspace_id,
                filters=filters,
            )
        except Exception as exc:
            print(f"[VectorRetriever] Qdrant search_profiles 失败，降级内存: {exc}")
            return []

        scored: List[Tuple[int, float]] = []
        for r in results:
            pid = r.get("paper_id")
            if pid is None:
                continue
            scored.append((int(pid), float(r.get("score") or 0.0)))
        return scored  # Qdrant 返回已按 score 降序

    # ------ 次优路径：paper_search_profile 预计算向量 + 内存余弦 ------
    def _search_via_profile(
        self, query_vec: List[float], filters: SearchFilters, top_k: int
    ) -> List[Tuple[int, float]]:
        """
        通过 paper_search_profile.abstract_embedding 做语义检索（次优路径）。

        两步一体（PostgreSQL 原生能力）:
            JOIN Paper 表 + 元数据 WHERE（year/venue/author/language 等）
            —— 数据库层一步完成"先过滤元数据再做向量检索"，
            与 Qdrant 路径的 payload filter 对齐。

        输入:
            query_vec: 查询向量。
            filters: SearchFilters，workspace_id 做客户端领域过滤 + 元数据硬条件。
            top_k: 返回数量。

        输出:
            [(paper_id, score)]，按 score 降序。

        调用流程:
            1. JOIN Paper + 元数据 WHERE 过滤候选集。
            2. 若 filters.workspace_id 存在，按 workspace_ids JSON 过滤候选集。
            3. query_vec 与 abstract_embedding 余弦相似度（标题向量辅助加权）。
            4. 排序取 Top-K。

        数据库:
            读: paper_search_profile JOIN paper（元数据过滤）。
        """
        stmt = select(
            PaperSearchProfile.paper_id,
            PaperSearchProfile.abstract_embedding,
            PaperSearchProfile.title_embedding,
            PaperSearchProfile.workspace_ids,
        ).join(
            Paper, Paper.id == PaperSearchProfile.paper_id
        ).where(PaperSearchProfile.abstract_embedding.isnot(None))

        # 元数据硬条件过滤（数据库原生过滤，与 Qdrant payload filter 对齐）
        meta_conds = MetadataFilter.build_paper_conditions(filters)
        if meta_conds:
            stmt = stmt.where(*meta_conds)

        rows = self.db.execute(stmt).all()

        # workspace 领域过滤（Qdrant 不可用时由客户端兜底）
        if filters.workspace_id is not None:
            ws_id = filters.workspace_id
            filtered = []
            for pid, abs_emb, title_emb, ws_json in rows:
                if not ws_json:
                    continue
                try:
                    ws_ids = json.loads(ws_json)
                    if ws_id in ws_ids:
                        filtered.append((pid, abs_emb, title_emb))
                except (json.JSONDecodeError, TypeError):
                    continue
            rows = filtered
        else:
            rows = [(int(r[0]), r[1], r[2]) for r in rows]

        if not rows:
            return []

        scored: List[Tuple[int, float]] = []
        for pid, abs_emb, title_emb in rows:
            # 主信号：abstract_embedding（摘要含问题/方法/贡献，最具代表性）
            v = _safe_load_vec(abs_emb)
            if not v:
                continue
            score = embedding.cosine(query_vec, v)

            # 辅助信号加权（标题向量）：论文级 hybrid 向量
            title_v = _safe_load_vec(title_emb)
            if title_v:
                score = 0.7 * score + 0.3 * embedding.cosine(query_vec, title_v)

            scored.append((int(pid), float(score)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    # ------ 降级路径：paper 表实时 embed + 内存余弦 ------
    def _search_via_paper(
        self, query_vec: List[float], filters: SearchFilters, top_k: int
    ) -> List[Tuple[int, float]]:
        """
        从 paper 表实时 embed 做语义检索（降级路径，无 profile 时兜底）。

        输入:
            query_vec: 查询向量。
            filters: SearchFilters，year_min/year_max 做候选库预过滤。
            top_k: 返回数量。

        输出:
            [(paper_id, score)]，按 score 降序。

        调用流程:
            1. 从 paper 表按 year 过滤，按 citations 降序取候选 1000 条。
            2. 拼接 title + abstract，embed_batch 批量向量化。
            3. 与 query_vec 余弦相似度，排序取 Top-K。

        数据库:
            读: paper（title / abstract / year / citations）。
        """
        q = select(Paper.id, Paper.title, Paper.abstract)
        # 元数据硬条件过滤（复用 MetadataFilter 条件构造，一步到位）
        meta_conds = MetadataFilter.build_paper_conditions(filters)
        if meta_conds:
            q = q.where(*meta_conds)
        q = q.order_by(Paper.citations.desc()).limit(1000)
        rows = self.db.execute(q).all()

        texts = [f"{r[1] or ''} {r[2] or ''}" for r in rows]
        vecs = embedding.embed_batch(texts)
        scored: List[Tuple[int, float]] = []
        for r, v in zip(rows, vecs):
            s = embedding.cosine(query_vec, v)
            scored.append((int(r[0]), float(s)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def search(
        self,
        query: str,
        filters: SearchFilters,
        *,
        top_k: int,
    ) -> List[Tuple[int, float]]:
        """
        向量检索：优先 Qdrant，其次 profile 预计算向量，最后 paper 表实时 embed。

        输入:
            query: 查询文本。
            filters: SearchFilters（workspace_id / year_min / year_max）。
            top_k: 返回数量。

        输出:
            [(paper_id, score)]，按 score 降序。

        调用流程:
            1. query 向量化。
            2. Qdrant paper_profiles（带 workspace 过滤）。
            3. 若 Qdrant 无结果 → paper_search_profile 预计算向量。
            4. 若 profile 无结果 → paper 表实时 embed。
            5. 任意一级命中即返回，避免重复计算。

        数据库:
            读: paper_search_profile（次优路径）/ paper（降级路径）。
            Qdrant: search_profiles（优先路径）。
        """
        query_vec = embedding.embed(query)

        # 1. 优先路径：Qdrant paper_profiles collection
        qdrant_results = self._search_via_qdrant(query_vec, filters, top_k)
        if qdrant_results:
            return qdrant_results

        # 2. 次优路径：paper_search_profile 预计算向量 + 内存余弦
        profile_results = self._search_via_profile(query_vec, filters, top_k)
        if profile_results:
            return profile_results

        # 3. 降级路径：paper 表实时 embed + 内存余弦
        return self._search_via_paper(query_vec, filters, top_k)
