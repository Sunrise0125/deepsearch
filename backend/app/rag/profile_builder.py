"""
PaperSearchProfile 构建器。

为什么存在:
    LocalProvider 的三通道（MetadataFilter / BM25 / VectorSearch）依赖
    paper_search_profile 表的预计算向量 + search_text。
    ProfileBuilder 负责在论文入库后构建/更新该索引，让检索时"查已算好的"而非"实时算"。

构建内容:
    1. search_text: title + abstract + keywords 拼接（供 BM25）。
    2. title_embedding / abstract_embedding / keyword_embedding: 预计算向量。
    3. workspace_ids: 反范式化的 workspace 归属列表（供领域过滤）。
    4. domain_tags / research_topics: 从 Workspace 知识抽取（mock）。

调用流程:
    WorkspaceInitWorkflow._upsert_papers → ProfileBuilder.build_for_paper(paper_id, workspace_id)
    → 写 paper_search_profile

数据库:
    读: paper（取 title/abstract/keywords）、workspace_concept/workspace_topic（取领域标签）。
    写: paper_search_profile UPSERT。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.knowledge import WorkspaceConcept, WorkspaceTopic
from app.models.paper import Paper, PaperSearchProfile
from app.rag import embedding


class ProfileBuilder:
    """论文级检索索引构建器。"""

    def __init__(self, db: Session):
        self.db = db

    def build_for_paper(
        self,
        paper_id: int,
        workspace_id: Optional[int] = None,
        *,
        extra_keywords: Optional[list[str]] = None,
    ) -> PaperSearchProfile:
        """
        为单篇论文构建/更新 paper_search_profile。

        输入:
            paper_id: 论文 ID。
            workspace_id: 所属工作空间 ID（追加到 workspace_ids）。
            extra_keywords: 额外关键词（如从 IntentPlanner 提取的）。

        输出:
            PaperSearchProfile ORM 对象（已 flush）。

        调用流程:
            1. 加载 paper（title / abstract）。
            2. 加载 workspace 知识（concepts / topics → domain_tags / research_topics）。
            3. 拼接 search_text。
            4. 计算三组向量（title / abstract / keyword）。
            5. UPSERT paper_search_profile。

        数据库:
            读: paper、workspace_concept、workspace_topic。
            写: paper_search_profile INSERT 或 UPDATE。
        """
        paper = self.db.execute(
            select(Paper).where(Paper.id == paper_id)
        ).scalar_one_or_none()
        if paper is None:
            raise ValueError(f"paper {paper_id} not found")

        # 加载 workspace 知识（mock：取前 5 个 concept + topic 名）
        domain_tags: list[str] = []
        research_topics: list[str] = []
        if workspace_id is not None:
            concepts = self.db.execute(
                select(WorkspaceConcept.name).where(
                    WorkspaceConcept.workspace_id == workspace_id
                ).limit(5)
            ).scalars().all()
            domain_tags = list(concepts)

            topics = self.db.execute(
                select(WorkspaceTopic.name).where(
                    WorkspaceTopic.workspace_id == workspace_id
                ).limit(5)
            ).scalars().all()
            research_topics = list(topics)

        # 关键词：extra_keywords + domain_tags 去重
        keywords = list(dict.fromkeys((extra_keywords or []) + domain_tags[:3]))

        # 拼接 search_text
        parts = [paper.title or ""]
        if paper.abstract:
            parts.append(paper.abstract)
        if keywords:
            parts.append(" ".join(keywords))
        search_text = " ".join(p for p in parts if p).strip()

        # 计算向量（骨架阶段用 mock stable-hash）
        title_emb = embedding.embed(paper.title or "") if paper.title else None
        abs_emb = embedding.embed(paper.abstract or "") if paper.abstract else None
        kw_emb = embedding.embed(" ".join(keywords)) if keywords else None
        concept_emb = embedding.embed(" ".join(domain_tags)) if domain_tags else None

        # workspace_ids
        ws_ids: list[int] = []
        if workspace_id is not None:
            ws_ids = [workspace_id]

        # UPSERT
        existing = self.db.execute(
            select(PaperSearchProfile).where(
                PaperSearchProfile.paper_id == paper_id
            )
        ).scalar_one_or_none()

        if existing is not None:
            # UPDATE：追加 workspace_id（若新的）
            existing_ws = json.loads(existing.workspace_ids or "[]")
            if workspace_id is not None and workspace_id not in existing_ws:
                existing_ws.append(workspace_id)
            existing.workspace_ids = json.dumps(existing_ws)
            existing.domain_tags = json.dumps(domain_tags) if domain_tags else existing.domain_tags
            existing.research_topics = json.dumps(research_topics) if research_topics else existing.research_topics
            existing.keywords = json.dumps(keywords) if keywords else existing.keywords
            existing.search_text = search_text or existing.search_text
            existing.title_embedding = json.dumps(title_emb) if title_emb else existing.title_embedding
            existing.abstract_embedding = json.dumps(abs_emb) if abs_emb else existing.abstract_embedding
            existing.keyword_embedding = json.dumps(kw_emb) if kw_emb else existing.keyword_embedding
            existing.concept_embedding = json.dumps(concept_emb) if concept_emb else existing.concept_embedding
            existing.last_indexed_at = datetime.now(timezone.utc)
            self.db.flush()
            return existing

        # INSERT
        profile = PaperSearchProfile(
            paper_id=paper_id,
            workspace_ids=json.dumps(ws_ids),
            domain_tags=json.dumps(domain_tags) if domain_tags else None,
            research_topics=json.dumps(research_topics) if research_topics else None,
            keywords=json.dumps(keywords) if keywords else None,
            search_text=search_text or None,
            title_embedding=json.dumps(title_emb) if title_emb else None,
            abstract_embedding=json.dumps(abs_emb) if abs_emb else None,
            keyword_embedding=json.dumps(kw_emb) if kw_emb else None,
            concept_embedding=json.dumps(concept_emb) if concept_emb else None,
            embedding_model=embedding.EMBEDDING_MODEL_NAME,
            last_indexed_at=datetime.now(timezone.utc),
        )
        self.db.add(profile)
        self.db.flush()
        return profile

    def build_batch(
        self,
        paper_ids: list[int],
        workspace_id: Optional[int] = None,
    ) -> int:
        """
        批量构建索引。

        输入: paper_ids 列表, workspace_id。
        输出: 成功构建数。

        数据库: 逐条调用 build_for_paper。
        """
        count = 0
        for pid in paper_ids:
            try:
                self.build_for_paper(pid, workspace_id)
                count += 1
            except Exception:
                continue
        return count
