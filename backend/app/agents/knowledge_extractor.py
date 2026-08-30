"""
KnowledgeExtractor：论文知识卡片抽取 Agent（重构版）。

为什么存在:
    不再是简单关键词抽取，而是从论文中抽取结构化知识:
        1. one_sentence_summary: 一句话总结（用户展示 + 知识合并核心字段）
        2. contribution: 贡献描述
        3. problem_statement: 问题陈述
        4. concepts: 核心概念列表
        5. methods: 方法列表
        6. topics: 研究方向列表

    这是 Knowledge Evolution 的第一步: Paper Knowledge Extraction。
    后续流程: PaperKnowledgeCard → Entity Resolution → Knowledge Merge → WorkspaceConcept。

调用流程:
    workspace_init.py → KnowledgeExtractor.extract_card(paper)
        → PaperKnowledgeCard dict → 由调用方落表 paper_knowledge_card。

数据库: 无（纯计算 + LLM 调用；落表由调用方负责）。
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from app.agents.llm_gateway import llm

logger = logging.getLogger(__name__)


_LLM_SYSTEM_PROMPT = (
    "你是科研论文知识抽取助手。从论文中抽取结构化知识，"
    "包括一句话总结、贡献、问题陈述、核心概念、方法、研究方向。输出 JSON。"
)

_LLM_USER_TEMPLATE = """论文标题: {title}
论文摘要: {abstract}
论文关键词: {keywords}

抽取结构化知识，输出 JSON:
{{
  "summary": "一句话总结论文核心贡献",
  "contribution": "论文的主要贡献描述",
  "problem_statement": "论文要解决的问题",
  "concepts": ["核心概念1", "概念2"],
  "methods": ["方法1", "方法2"],
  "topics": ["研究方向1", "方向2"]
}}

规则:
1. summary: 简洁一句话，便于用户快速理解。
2. contribution: 描述论文提出了什么，不是简单重复标题。
3. concepts: 论文涉及的核心概念（不是关键词频率统计，而是语义概念）。
4. methods: 论文使用或提出的技术方法。
5. topics: 论文所属的研究方向。
"""


class KnowledgeExtractor:
    """
    论文知识卡片抽取器（重构版）。

    设计目的:
        从单篇论文抽取 PaperKnowledgeCard（总结+概念+方法+方向+贡献）。
        这是知识演化的中间产物，后续通过 Entity Resolution 合并到 Workspace 知识库。
    """

    def extract_card(self, paper: dict) -> dict:
        """
        从单篇论文抽取知识卡片。

        输入:
            paper: 论文 dict，含 title / abstract / keywords。
        输出:
            dict 含 summary / contribution / problem_statement /
            concepts / methods / topics。

        调用流程:
            1. LLM 可用 → 调 LLM 抽取结构化知识。
            2. LLM 不可用/失败 → 降级到规则（标题分词 + 默认值）。

        数据库: 无。
        """
        if not paper:
            return self._empty_card()

        if llm is not None:
            try:
                return self._extract_with_llm(paper)
            except Exception as e:
                logger.warning("KnowledgeExtractor LLM 调用失败，降级: %s", e)

        return self._extract_with_rules(paper)

    # ==================== LLM 路径 ====================

    def _extract_with_llm(self, paper: dict) -> dict:
        """
        调 LLM 抽取知识卡片。

        数据库: 无。
        """
        title = paper.get("title") or ""
        abstract = paper.get("abstract") or ""
        keywords = paper.get("keywords") or []

        user_content = _LLM_USER_TEMPLATE.format(
            title=title,
            abstract=abstract[:500],
            keywords=keywords,
        )

        messages = [{"role": "user", "content": user_content}]
        result = llm.chat_json(messages, system=_LLM_SYSTEM_PROMPT, temperature=0.1)

        if not isinstance(result, dict) or result.get("_error"):
            return self._extract_with_rules(paper)

        return {
            "summary": str(result.get("summary", "")).strip() or title,
            "contribution": str(result.get("contribution", "")).strip(),
            "problem_statement": str(result.get("problem_statement", "")).strip(),
            "concepts": self._normalize_list(result.get("concepts")),
            "methods": self._normalize_list(result.get("methods")),
            "topics": self._normalize_list(result.get("topics")),
        }

    # ==================== 降级路径 ====================

    def _extract_with_rules(self, paper: dict) -> dict:
        """
        规则降级：从标题分词作为概念。

        数据库: 无。
        """
        title = paper.get("title") or ""
        abstract = paper.get("abstract") or ""

        # 标题分词提取概念
        words = [w for w in title.replace(":", " ").split() if len(w) > 4]

        return {
            "summary": title[:200],
            "contribution": f"From paper: {title[:200]}",
            "problem_statement": "",
            "concepts": words[:4],
            "methods": ["Survey Method"],
            "topics": ["Research Direction"],
        }

    # ==================== 工具方法 ====================

    def _empty_card(self) -> dict:
        """空知识卡片。"""
        return {
            "summary": "",
            "contribution": "",
            "problem_statement": "",
            "concepts": [],
            "methods": [],
            "topics": [],
        }

    @staticmethod
    def _normalize_list(raw) -> list[str]:
        """标准化列表字段。"""
        if not isinstance(raw, list):
            return []
        return [str(x).strip() for x in raw if isinstance(x, str) and x.strip()]
