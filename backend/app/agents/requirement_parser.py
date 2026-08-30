"""
ResearchRequirementParser：科研需求解析器。

为什么存在:
    替代原 IntentPlanner 的单一"意图识别"职责。
    用户 raw_query 中包含多种类型的需求，需要拆解为结构化检索需求：
        1. hard_constraints: 可用规则判断的硬过滤元数据需求（年份、venue、author、language）
           —— 不需要看摘要和原文，直接从元数据过滤
        2. semantic_requirements: 需要通过摘要语义判断的需求
           —— 例如"研究 Agent 规划方法" → 论文应讨论 agent planning mechanism
        3. evidence_requirements: 可能需要原文验证的细粒度需求
           —— 例如"提出新的架构" → 需要验证 Method/Architecture 章节
        4. topic: 用户想找的研究方向关键词/意图
           —— 用于 Query 生成前检索 Workspace 内部知识点

关键设计:
    - 硬过滤优先级: API 输入的硬过滤（year_min/venues/author/language）优先级高于 raw_query 提取的。
      外面有的，提取出来的就不用（避免冲突）。
    - LLM 主路径解析语义需求和证据需求；规则路径提取硬过滤元数据。
    - 降级路径: LLM 不可用时，用规则提取关键词和简单意图。

调用流程:
    Step2 of SearchWorkflow.run() → RequirementParser.parse(raw_query, external_filters)
        → ResearchRequirement(topic, hard_constraints, semantic_requirements, evidence_requirements)

数据库:
    写: 由调用方 SearchWorkflow 落表到 search_intent + search_requirement。
    读: 无。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from app.agents.llm_gateway import llm

logger = logging.getLogger(__name__)


@dataclass
class HardConstraint:
    """硬过滤约束（规则可判断，不需要语义）。"""
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    venues: list[str] = field(default_factory=list)
    author: Optional[str] = None
    language: Optional[str] = None


@dataclass
class SemanticRequirement:
    """语义需求：需要通过摘要判断。"""
    description: str  # 需求描述
    keywords: list[str] = field(default_factory=list)  # 匹配关键词
    req_id: Optional[str] = None  # 可选外部 ID，用于 requirement_coverage / shortcomings 归因
    priority: str = "medium"  # "high" | "medium" | "low"，用于 LLM judge 权重


@dataclass
class EvidenceRequirement:
    """证据需求：可能需要原文验证。"""
    requirement: str  # 需求描述
    verify_sections: list[str] = field(default_factory=list)  # 需要验证的 Section


@dataclass
class ResearchRequirement:
    """ResearchRequirementParser 输出：结构化检索需求。"""
    topic: list[str] = field(default_factory=list)  # 研究方向关键词
    hard_constraints: HardConstraint = field(default_factory=HardConstraint)
    semantic_requirements: list[SemanticRequirement] = field(default_factory=list)
    evidence_requirements: list[EvidenceRequirement] = field(default_factory=list)
    # 保留 intent_type 用于下游兼容（AbstractJudge / QueryPlanner）
    intent_type: str = "open_exploration"
    confidence: float = 0.5


# 年份提取正则（从 raw_query 中提取年份约束）
_YEAR_PATTERN = re.compile(r"(?:20\d{2}|19\d{2})")

# intent_type 合法值
_VALID_INTENT_TYPES = {
    "find_survey", "find_method", "find_dataset", "find_baseline", "open_exploration",
}

# LLM 系统提示词
_LLM_SYSTEM_PROMPT = (
    "你是科研检索需求解析助手。把用户自然语言查询解析为结构化检索需求。"
    "输出 JSON 格式。"
)

# LLM 用户提示词模板
_LLM_USER_TEMPLATE = """查询: {query}

已有硬过滤约束（从 API 输入，优先级高，不要重复提取）:
  year_min: {ext_year_min}
  year_max: {ext_year_max}
  venues: {ext_venues}
  author: {ext_author}
  language: {ext_language}

解析用户查询，输出 JSON:
{{
  "topic": ["研究方向关键词1", "关键词2"],
  "hard_constraints": {{
    "year_min": null,
    "year_max": null,
    "venues": [],
    "author": null,
    "language": null
  }},
  "semantic_requirements": [
    {{"description": "论文应讨论什么", "keywords": ["关键词"]}}
  ],
  "evidence_requirements": [
    {{"requirement": "需要验证什么", "verify_sections": ["Method", "Architecture"]}}
  ],
  "intent_type": "find_method|find_survey|find_dataset|find_baseline|open_exploration",
  "confidence": 0.0
}}

规则:
1. hard_constraints 只提取 raw_query 中明确提到的元数据约束（如"2023年以后的"、"NeurIPS"）。
   如果已有硬过滤约束（上面列出的），不要重复提取。
2. semantic_requirements 提取需要通过摘要语义判断的需求（如"研究Agent规划方法"）。
3. evidence_requirements 提取可能需要原文验证的细粒度需求（如"提出新的架构"）。
   verify_sections 指定需要验证的 Section 类型（Method/Experiment/Architecture/Results等）。
4. topic 提取用户想找的研究方向关键词，用于内部知识检索。
5. intent_type 判断用户检索意图。
"""


class ResearchRequirementParser:
    """
    科研需求解析器。

    设计目的:
        把用户自然语言 query 拆解为结构化检索需求：
        topic / hard_constraints / semantic_requirements / evidence_requirements。
        硬过滤优先级: API 输入 > raw_query 提取。
        LLM 主路径解析语义需求和证据需求；规则路径提取硬过滤元数据。
    """

    def parse(
        self,
        raw_query: str,
        external_filters: Optional[HardConstraint] = None,
    ) -> ResearchRequirement:
        """
        解析用户 raw_query 为结构化检索需求。

        输入:
            raw_query: 用户原始自然语言需求。
            external_filters: API 输入的硬过滤约束（优先级高于 raw_query 提取）。

        输出:
            ResearchRequirement 含 topic / hard_constraints / semantic_requirements /
            evidence_requirements / intent_type / confidence。

        调用流程:
            1. 规则提取 raw_query 中的硬过滤元数据（年份等）。
            2. 与 external_filters 合并（external 优先）。
            3. LLM 可用时，解析 semantic_requirements / evidence_requirements / topic。
            4. LLM 不可用或失败时，降级到规则关键词提取。

        数据库: 无（纯计算 + LLM API 调用）。
        """
        # Step1: 规则提取 raw_query 中的硬过滤元数据
        extracted_constraints = self._extract_hard_constraints_from_query(raw_query)

        # Step2: 与 external_filters 合并（external 优先）
        merged_constraints = self._merge_constraints(external_filters, extracted_constraints)

        # Step3: LLM 解析语义需求/证据需求/topic
        if llm is not None:
            try:
                result = self._parse_with_llm(raw_query, external_filters)
                if result is not None:
                    # 用 LLM 解析的 topic/semantic/evidence，但 hard_constraints 用合并后的
                    result.hard_constraints = merged_constraints
                    return result
                logger.warning("RequirementParser LLM 返回空结果，降级到规则逻辑")
            except Exception as e:
                logger.warning("RequirementParser LLM 调用失败，降级到规则逻辑: %s", e)

        # 降级路径：规则提取
        return self._parse_with_rules(raw_query, merged_constraints)

    # ==================== 硬过滤规则提取 ====================

    def _extract_hard_constraints_from_query(self, raw_query: str) -> HardConstraint:
        """
        从 raw_query 中用规则提取硬过滤元数据。

        提取逻辑:
            1. 年份: 匹配 4 位数字年份，识别"20XX 年以后/之前"等模式。
            2. venue: 匹配常见顶会/顶刊名称。
            3. author: 匹配"作者:XXX"模式。
            4. language: 匹配"中文/英文"等语言标识。

        数据库: 无。
        """
        constraints = HardConstraint()
        q_lower = raw_query.lower()

        # 1. 提取年份
        years = _YEAR_PATTERN.findall(raw_query)
        if years:
            year_ints = [int(y) for y in years]
            # 判断是否有"以后/之后/after"等后缀
            if any(w in q_lower for w in ["以后", "之后", "after", "since", "from"]):
                constraints.year_min = min(year_ints)
            elif any(w in q_lower for w in ["以前", "之前", "before", "until", "to"]):
                constraints.year_max = max(year_ints)
            else:
                # 单个年份视为精确匹配范围
                if len(year_ints) == 1:
                    constraints.year_min = year_ints[0]
                    constraints.year_max = year_ints[0]
                else:
                    constraints.year_min = min(year_ints)
                    constraints.year_max = max(year_ints)

        # 2. 提取 venue（常见顶会/顶刊）
        top_venues = [
            "neurips", "icml", "iclr", "acl", "emnlp", "naacl",
            "cvpr", "iccv", "eccv", "aaai", "ijcai",
            "nature", "science", "pami", "jmlr",
        ]
        for venue in top_venues:
            if venue in q_lower:
                constraints.venues.append(venue.upper())

        # 3. 提取语言
        if any(w in q_lower for w in ["中文", "chinese", "zh"]):
            constraints.language = "zh"
        elif any(w in q_lower for w in ["英文", "english", "en"]):
            constraints.language = "en"

        return constraints

    def _merge_constraints(
        self,
        external: Optional[HardConstraint],
        extracted: HardConstraint,
    ) -> HardConstraint:
        """
        合并外部输入和 raw_query 提取的硬过滤约束。

        优先级规则: 外部输入（API）优先，raw_query 提取的只在外部没有时才用。

        数据库: 无。
        """
        external = external or HardConstraint()
        return HardConstraint(
            year_min=external.year_min if external.year_min is not None else extracted.year_min,
            year_max=external.year_max if external.year_max is not None else extracted.year_max,
            venues=external.venues if external.venues else extracted.venues,
            author=external.author if external.author else extracted.author,
            language=external.language if external.language else extracted.language,
        )

    # ==================== LLM 路径 ====================

    def _parse_with_llm(
        self,
        raw_query: str,
        external_filters: Optional[HardConstraint],
    ) -> Optional[ResearchRequirement]:
        """
        调用 LLM 解析需求。

        输入: raw_query + external_filters。
        输出: ResearchRequirement 或 None。

        数据库: 无。
        """
        ext = external_filters or HardConstraint()
        user_content = _LLM_USER_TEMPLATE.format(
            query=raw_query,
            ext_year_min=ext.year_min,
            ext_year_max=ext.year_max,
            ext_venues=ext.venues,
            ext_author=ext.author,
            ext_language=ext.language,
        )

        messages = [{"role": "user", "content": user_content}]
        result = llm.chat_json(messages, system=_LLM_SYSTEM_PROMPT, temperature=0.1)

        if not isinstance(result, dict) or result.get("_error"):
            return None

        # 解析 topic
        topic_raw = result.get("topic", [])
        topic = [t for t in topic_raw if isinstance(t, str) and t.strip()][:10] if isinstance(topic_raw, list) else []

        # 解析 intent_type
        intent_type = result.get("intent_type", "open_exploration")
        if intent_type not in _VALID_INTENT_TYPES:
            intent_type = "open_exploration"

        # 解析 semantic_requirements
        semantic_reqs = []
        sr_raw = result.get("semantic_requirements", [])
        if isinstance(sr_raw, list):
            for sr in sr_raw:
                if not isinstance(sr, dict):
                    continue
                desc = str(sr.get("description", "")).strip()
                if not desc:
                    continue
                kws = sr.get("keywords", [])
                kws = [k for k in kws if isinstance(k, str)] if isinstance(kws, list) else []
                semantic_reqs.append(SemanticRequirement(description=desc, keywords=kws))

        # 解析 evidence_requirements
        evidence_reqs = []
        er_raw = result.get("evidence_requirements", [])
        if isinstance(er_raw, list):
            for er in er_raw:
                if not isinstance(er, dict):
                    continue
                req = str(er.get("requirement", "")).strip()
                if not req:
                    continue
                vs = er.get("verify_sections", [])
                vs = [s for s in vs if isinstance(s, str)] if isinstance(vs, list) else []
                evidence_reqs.append(EvidenceRequirement(requirement=req, verify_sections=vs))

        # 解析 confidence
        try:
            confidence = float(result.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        return ResearchRequirement(
            topic=topic,
            hard_constraints=HardConstraint(),  # 由调用方合并
            semantic_requirements=semantic_reqs,
            evidence_requirements=evidence_reqs,
            intent_type=intent_type,
            confidence=confidence,
        )

    # ==================== 降级路径（规则） ====================

    def _parse_with_rules(
        self,
        raw_query: str,
        merged_constraints: HardConstraint,
    ) -> ResearchRequirement:
        """
        基于规则的需求解析（LLM 不可用时降级）。

        提取逻辑:
            1. 用正则切词提取 topic 关键词。
            2. 从 topic 构造简单 semantic_requirements。
            3. intent_type 基于关键词字典判断。

        数据库: 无。
        """
        token_re = re.compile(r"[A-Za-z][A-Za-z\-]*|[\u4e00-\u9fff]+")
        stopwords = {
            "the", "a", "an", "of", "for", "and", "or", "to", "in", "on", "with",
            "is", "are", "find", "show", "give", "list", "paper", "research",
        }

        tokens = token_re.findall(raw_query)
        topic: list[str] = []
        seen = set()
        for tok in tokens:
            t = tok.lower()
            if t in stopwords or len(t) < 2:
                continue
            if t in seen:
                continue
            seen.add(t)
            topic.append(tok)
        topic = topic[:10]

        # 简单 intent 判断
        q_lower = raw_query.lower()
        intent_type = "open_exploration"
        if any(w in q_lower for w in ["survey", "review", "综述"]):
            intent_type = "find_survey"
        elif any(w in q_lower for w in ["method", "approach", "how to", "如何", "实现"]):
            intent_type = "find_method"
        elif any(w in q_lower for w in ["dataset", "benchmark", "数据集"]):
            intent_type = "find_dataset"
        elif any(w in q_lower for w in ["baseline", "sota", "基线"]):
            intent_type = "find_baseline"

        # 从 topic 构造 semantic_requirements
        semantic_reqs = []
        if topic:
            semantic_reqs.append(SemanticRequirement(
                description=f"Papers should discuss: {', '.join(topic[:5])}",
                keywords=topic[:5],
            ))

        return ResearchRequirement(
            topic=topic,
            hard_constraints=merged_constraints,
            semantic_requirements=semantic_reqs,
            evidence_requirements=[],
            intent_type=intent_type,
            confidence=0.6,
        )
