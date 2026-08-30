"""
QueryContextRetriever：Query 上下文检索器。

为什么存在:
    Workspace 知识不是全量注入 LLM，而是通过 embedding 检索 Top-K 相关
    Concept/Method/Topic 注入 QueryPlanner，避免全量上下文导致 token 超限。
    这是 "Retrieval Intelligence" 的核心环节。

设计:
    1. 把用户 query embedding。
    2. 对 workspace_concept / workspace_method / workspace_topic 的 embedding
       做余弦相似度检索。
    3. 返回 Top5 Concept + Top3 Method + Top3 Topic。
    4. Embedding 不可用时降级: 按 importance 排序返回。

调用流程:
    Step3.5 of SearchWorkflow.run() → QueryContextRetriever.retrieve(workspace_id, query)
        → QueryContext(concepts, methods, topics)

数据库:
    读: workspace_concept / workspace_method / workspace_topic（含 embedding 字段）。
    写: 无。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.knowledge import WorkspaceConcept, WorkspaceMethod, WorkspaceTopic
from app.rag import embedding

logger = logging.getLogger(__name__)


@dataclass
class KnowledgeItem:
    """单个知识项（Concept/Method/Topic 通用）。"""
    name: str
    description: str = ""
    aliases: List[str] = field(default_factory=list)
    importance: float = 0.0
    paper_count: int = 0


@dataclass
class QueryContext:
    """Query Context Retrieval 输出：注入 QueryPlanner 的领域先验。"""
    concepts: List[KnowledgeItem] = field(default_factory=list)
    methods: List[KnowledgeItem] = field(default_factory=list)
    topics: List[KnowledgeItem] = field(default_factory=list)

    def to_prompt_text(self) -> str:
        """转换为 LLM prompt 片段。"""
        lines = []
        if self.concepts:
            names = [c.name for c in self.concepts]
            lines.append(f"核心概念: {', '.join(names)}")
        if self.methods:
            names = [m.name for m in self.methods]
            lines.append(f"常用方法: {', '.join(names)}")
        if self.topics:
            names = [t.name for t in self.topics]
            lines.append(f"研究方向: {', '.join(names)}")
        return "\n".join(lines)


class QueryContextRetriever:
    """
    Query 上下文检索器。

    设计目的:
        通过 embedding 语义检索 Workspace 知识，返回 Top-K 相关
        Concept/Method/Topic，作为 QueryPlanner 的领域先验。
        避免全量上下文注入 LLM。
    """

    def __init__(self, db: Session):
        self.db = db

    def retrieve(
        self,
        workspace_id: int,
        query: str,
        *,
        top_k_concepts: int = 5,
        top_k_methods: int = 3,
        top_k_topics: int = 3,
    ) -> QueryContext:
        """
        检索 Workspace 知识的 Top-K 相关项。

        输入:
            workspace_id: 工作空间 ID。
            query: 用户查询（用于 embedding 检索）。
            top_k_concepts/methods/topics: 各类知识返回数量。

        输出: QueryContext 含 Top-K Concept/Method/Topic。

        调用流程:
            1. 尝试 query embedding。
            2. embedding 可用 → 对 workspace 知识的 embedding 做余弦相似度排序。
            3. embedding 不可用 → 降级按 importance/paper_count 排序。

        数据库:
            读: workspace_concept / workspace_method / workspace_topic。
        """
        # 尝试 query embedding
        query_vec = None
        try:
            query_vec = embedding.embed(query)
        except Exception as e:
            logger.warning("QueryContextRetriever embedding 失败，降级到 importance 排序: %s", e)

        # 检索 concepts
        concepts = self._retrieve_concepts(workspace_id, query_vec, top_k_concepts)
        # 检索 methods
        methods = self._retrieve_methods(workspace_id, query_vec, top_k_methods)
        # 检索 topics
        topics = self._retrieve_topics(workspace_id, query_vec, top_k_topics)

        return QueryContext(concepts=concepts, methods=methods, topics=topics)

    # ==================== 内部检索方法 ====================

    def _retrieve_concepts(
        self, workspace_id: int, query_vec: Optional[list], top_k: int
    ) -> List[KnowledgeItem]:
        """
        检索 Top-K 相关 Concept。

        数据库:
            读: workspace_concept WHERE workspace_id = ?。
        """
        rows = self.db.execute(
            select(WorkspaceConcept).where(
                WorkspaceConcept.workspace_id == workspace_id
            )
        ).scalars().all()

        if not rows:
            return []

        items = []
        for row in rows:
            item = KnowledgeItem(
                name=row.name,
                description=row.description or "",
                importance=row.importance or 0.5,
                paper_count=row.paper_count or 0,
            )
            # 解析 aliases
            if row.aliases:
                try:
                    item.aliases = json.loads(row.aliases)
                except (json.JSONDecodeError, TypeError):
                    pass

            # 如果有 query_vec 和 embedding，计算余弦相似度
            if query_vec is not None and row.embedding:
                try:
                    concept_vec = json.loads(row.embedding)
                    sim = embedding.cosine(query_vec, concept_vec)
                    item.importance = sim  # 用相似度覆盖 importance 用于排序
                except (json.JSONDecodeError, TypeError):
                    pass

            items.append(item)

        # 按 importance（或相似度）降序排序
        items.sort(key=lambda x: x.importance, reverse=True)
        return items[:top_k]

    def _retrieve_methods(
        self, workspace_id: int, query_vec: Optional[list], top_k: int
    ) -> List[KnowledgeItem]:
        """
        检索 Top-K 相关 Method。

        数据库:
            读: workspace_method WHERE workspace_id = ?。
        """
        rows = self.db.execute(
            select(WorkspaceMethod).where(
                WorkspaceMethod.workspace_id == workspace_id
            )
        ).scalars().all()

        if not rows:
            return []

        items = []
        for row in rows:
            item = KnowledgeItem(
                name=row.name,
                description=row.description or "",
                importance=row.importance or 0.5,
                paper_count=row.paper_count or 0,
            )

            if query_vec is not None and row.embedding:
                try:
                    method_vec = json.loads(row.embedding)
                    sim = embedding.cosine(query_vec, method_vec)
                    item.importance = sim
                except (json.JSONDecodeError, TypeError):
                    pass

            items.append(item)

        items.sort(key=lambda x: x.importance, reverse=True)
        return items[:top_k]

    def _retrieve_topics(
        self, workspace_id: int, query_vec: Optional[list], top_k: int
    ) -> List[KnowledgeItem]:
        """
        检索 Top-K 相关 Topic。

        数据库:
            读: workspace_topic WHERE workspace_id = ?。
        """
        rows = self.db.execute(
            select(WorkspaceTopic).where(
                WorkspaceTopic.workspace_id == workspace_id
            )
        ).scalars().all()

        if not rows:
            return []

        items = []
        for row in rows:
            item = KnowledgeItem(
                name=row.name,
                description=row.description or "",
                importance=float(row.heat or 0),
                paper_count=row.heat or 0,
            )

            if query_vec is not None and row.embedding:
                try:
                    topic_vec = json.loads(row.embedding)
                    sim = embedding.cosine(query_vec, topic_vec)
                    item.importance = sim
                except (json.JSONDecodeError, TypeError):
                    pass

            items.append(item)

        items.sort(key=lambda x: x.importance, reverse=True)
        return items[:top_k]
