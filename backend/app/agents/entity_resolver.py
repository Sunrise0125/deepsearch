"""
EntityResolver：知识实体归一器。

为什么存在:
    避免 100 篇论文抽出 1000 个 Concept 造成知识爆炸。
    通过 embedding 匹配 + LLM 判断，合并同义概念到统一 WorkspaceConcept。

    例如:
        新抽取: "Persistent Memory"
        已有: "Long-term Memory" (embedding 相似 0.91)
        → LLM 判断是否同一概念
        → 合并: WorkspaceConcept(name="Long-term Memory", aliases=["Persistent Memory"])

调用流程:
    KnowledgeMergeService → EntityResolver.resolve(workspace_id, extracted_concepts)
        → list[ConceptResolution]

数据库:
    读: workspace_concept（已有概念 + embedding）。
    写: 无（输出 ConceptResolution，由调用方落表）。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.llm_gateway import llm
from app.models.knowledge import WorkspaceConcept
from app.rag import embedding

logger = logging.getLogger(__name__)


@dataclass
class ConceptResolution:
    """单个概念的去重结果。"""
    name: str  # 规范名（已有或新创建）
    is_new: bool  # 是否新概念
    matched_concept_id: Optional[int] = None  # 匹配的已有概念 ID
    alias_to_add: Optional[str] = None  # 如果匹配到已有概念，新概念名作为 alias 加入


_LLM_SYSTEM_PROMPT = "你是科研概念归一助手。判断两个概念是否为同一概念。输出 JSON。"

_LLM_USER_TEMPLATE = """概念1: {concept1}
概念2: {concept2}

判断这两个概念是否为同一科研概念，输出 JSON:
{{"is_same": true/false, "confidence": 0.0, "reason": "..."}}

规则:
1. 同一概念的不同表达视为相同（如 "Long-term Memory" 和 "Persistent Memory"）。
2. 完全不同的概念视为不同（如 "Attention" 和 "Transformer" 虽相关但不同）。
3. confidence 范围 [0, 1]。
"""


class EntityResolver:
    """
    知识实体归一器。

    设计目的:
        通过 embedding 语义匹配 + LLM 判断，合并同义概念。
        避免知识爆炸，保持 Workspace 知识库精简。
    """

    # embedding 余弦相似度阈值，超过则触发 LLM 判断
    SIMILARITY_THRESHOLD = 0.85

    def __init__(self, db: Session):
        self.db = db

    def resolve_concepts(
        self,
        workspace_id: int,
        extracted_concepts: list[str],
    ) -> list[ConceptResolution]:
        """
        对抽取的概念做实体归一。

        输入:
            workspace_id: 工作空间 ID。
            extracted_concepts: 新抽取的概念名列表。

        输出:
            list[ConceptResolution]，每个概念的归一结果。

        调用流程:
            1. 加载 workspace 已有 Concept（含 embedding）。
            2. 对每个新概念:
               a. embedding 匹配已有概念。
               b. 相似度 > 阈值 → LLM 判断是否同一概念。
               c. 是 → 合并（新概念作为 alias）。
               d. 否 → 新建概念。

        数据库:
            读: workspace_concept。
        """
        if not extracted_concepts:
            return []

        # 加载已有概念
        existing_concepts = self.db.execute(
            select(WorkspaceConcept).where(
                WorkspaceConcept.workspace_id == workspace_id
            )
        ).scalars().all()

        # 构造已有概念 embedding 池
        existing_pool = []
        for ec in existing_concepts:
            emb = None
            if ec.embedding:
                try:
                    emb = json.loads(ec.embedding)
                except (json.JSONDecodeError, TypeError):
                    pass
            existing_pool.append({"id": ec.id, "name": ec.name, "embedding": emb})

        resolutions: list[ConceptResolution] = []

        for new_concept in extracted_concepts:
            resolution = self._resolve_single(new_concept, existing_pool)
            resolutions.append(resolution)

            # 如果匹配到已有概念，把新概念加入 pool 避免重复匹配
            if not resolution.is_new and resolution.matched_concept_id:
                existing_pool.append({
                    "id": resolution.matched_concept_id,
                    "name": resolution.name,
                    "embedding": None,
                })

        return resolutions

    # ==================== 内部方法 ====================

    def _resolve_single(
        self,
        new_concept: str,
        existing_pool: list[dict],
    ) -> ConceptResolution:
        """
        对单个概念做归一。

        数据库: 无（数据由调用方加载）。
        """
        # 尝试新概念 embedding
        try:
            new_emb = embedding.embed(new_concept)
        except Exception as e:
            logger.warning("EntityResolver embedding 失败: %s", e)
            new_emb = None

        # 如果没有已有概念，直接新建
        if not existing_pool:
            return ConceptResolution(name=new_concept, is_new=True)

        # 如果新概念没有 embedding，用名称精确匹配
        if new_emb is None:
            for ep in existing_pool:
                if ep["name"].lower() == new_concept.lower():
                    return ConceptResolution(
                        name=ep["name"],
                        is_new=False,
                        matched_concept_id=ep["id"],
                        alias_to_add=new_concept,
                    )
            return ConceptResolution(name=new_concept, is_new=True)

        # embedding 匹配
        best_match = None
        best_sim = 0.0
        for ep in existing_pool:
            if ep["embedding"] is None:
                continue
            try:
                sim = embedding.cosine(new_emb, ep["embedding"])
                if sim > best_sim:
                    best_sim = sim
                    best_match = ep
            except Exception:
                continue

        # 相似度 < 阈值 → 新建
        if best_match is None or best_sim < self.SIMILARITY_THRESHOLD:
            return ConceptResolution(name=new_concept, is_new=True)

        # 相似度 >= 阈值 → LLM 判断是否同一概念
        if llm is not None:
            is_same = self._llm_judge_same(new_concept, best_match["name"])
            if is_same:
                return ConceptResolution(
                    name=best_match["name"],
                    is_new=False,
                    matched_concept_id=best_match["id"],
                    alias_to_add=new_concept,
                )
            # LLM 判断不同 → 新建
            return ConceptResolution(name=new_concept, is_new=True)

        # LLM 不可用 → 高相似度直接合并
        return ConceptResolution(
            name=best_match["name"],
            is_new=False,
            matched_concept_id=best_match["id"],
            alias_to_add=new_concept,
        )

    def _llm_judge_same(self, concept1: str, concept2: str) -> bool:
        """
        调 LLM 判断两个概念是否为同一概念。

        数据库: 无。
        """
        user_content = _LLM_USER_TEMPLATE.format(concept1=concept1, concept2=concept2)
        messages = [{"role": "user", "content": user_content}]

        try:
            result = llm.chat_json(messages, system=_LLM_SYSTEM_PROMPT, temperature=0.1)
            if not isinstance(result, dict) or result.get("_error"):
                return False
            return bool(result.get("is_same", False))
        except Exception as e:
            logger.warning("EntityResolver LLM 判断失败: %s", e)
            return False
