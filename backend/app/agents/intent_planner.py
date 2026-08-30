"""
IntentPlanner：搜索意图解析 Agent。

为什么存在:
    用户输入的自然语言 query 直接交给检索系统召回率低（关键词失配）。
    IntentPlanner 用 LLM 把 raw query 解析为：
        - intent_type: 找方法 / 找综述 / 找数据集 / 找基线 / 开放探索。
        - keywords: 关键名词列表，供 QueryPlanner 扩展时优先匹配。
        - description: LLM 提炼的需求摘要（人类可读）。
        - confidence: 置信度 [0,1]。

调用流程:
    Step2 of SearchWorkflow.run() → IntentPlanner.plan(raw_query) → SearchIntent ORM

数据库:
    写: 由调用方 SearchWorkflow 落表到 search_intent。
    读: 后续 QueryPlanner 读取 keywords / intent_type 生成扩展 query。

实现策略:
    主路径：调用 DeepSeek LLM（llm_gateway 单例）解析意图，输出 JSON。
    降级路径：llm is None（API Key 未配置）或 LLM 调用失败时，
              回退到基于规则的字典匹配 + 正则切词（原始 mock 逻辑），
              保证无 API Key 环境下链路可跑通。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from app.agents.llm_gateway import llm

logger = logging.getLogger(__name__)


@dataclass
class IntentPlan:
    """IntentPlanner 输出。"""
    intent_type: str       # find_method / find_survey / find_dataset / find_baseline / open_exploration
    description: str
    keywords: list[str]
    confidence: float


# 意图关键词字典（降级路径 mock 用，LLM 路径不依赖）
_INTENT_KEYWORDS = {
    "find_survey": ["survey", "review", "综述", "tutorial", "introduction to"],
    "find_method": ["method", "approach", "how to", "怎么", "如何", "实现", "algorithm"],
    "find_dataset": ["dataset", "benchmark", "数据集", "corpus"],
    "find_baseline": ["baseline", "state-of-the-art", "SOTA", "基线"],
}

# 停用词（不作为 keywords）
_STOPWORDS = {
    "the", "a", "an", "of", "for", "and", "or", "to", "in", "on", "with", "by",
    "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those",
    "i", "we", "you", "they", "he", "she",
    "my", "our", "their",
    "what", "which", "who", "where", "when", "why", "how",
    "find", "show", "give", "list",
}

# intent_type 合法值集合（校验 LLM 输出用）
_VALID_INTENT_TYPES = {
    "find_survey", "find_method", "find_dataset", "find_baseline", "open_exploration",
}

# LLM 系统提示词
_LLM_SYSTEM_PROMPT = (
    "你是科研检索意图解析助手。分析用户的检索查询，提取研究对象、方法、约束和验证需求。"
    "输出 JSON 格式。"
)

# LLM 用户提示词模板
_LLM_USER_TEMPLATE = (
    "查询: {query}\n\n"
    "分析意图并输出 JSON:\n"
    '{{"intent_type": "...", "description": "...", "keywords": [...], "confidence": 0.0}}\n'
    "intent_type 可选值: find_survey, find_method, find_dataset, find_baseline, open_exploration"
)


class IntentPlanner:
    """
    搜索意图解析器。

    设计目的:
        主路径通过 DeepSeek LLM 解析自然语言 query 的检索意图，
        输出结构化 IntentPlan（intent_type / keywords / description / confidence），
        相比规则匹配能更好地处理语义近似的表述。
        降级路径保留原始的字典匹配 + 正则切词逻辑，
        在 LLM_API_KEY 未配置或 LLM 调用失败时仍可正常工作。
    """

    # 关键词 token 正则：连续字母数字 + 中文（降级路径用）
    _TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-]*|[\u4e00-\u9fff]+")

    def plan(self, raw_query: str) -> IntentPlan:
        """
        解析用户 raw_query 为结构化意图。

        输入:
            raw_query: 用户原始自然语言需求。

        输出:
            IntentPlan 含 intent_type / description / keywords / confidence。

        调用流程:
            1. 若 llm 单例可用（API Key 已配置），调 DeepSeek LLM 以 JSON 模式解析意图。
            2. LLM 返回结果经字段校验后构造 IntentPlan。
            3. 若 llm is None 或 LLM 调用失败或输出非法，降级到 _plan_with_mock()，
               走字典匹配 + 正则切词逻辑，保证链路可用。

        数据库: 无（纯计算 + LLM API 调用）。
        """
        # 主路径：LLM 解析
        if llm is not None:
            try:
                plan = self._plan_with_llm(raw_query)
                if plan is not None:
                    return plan
                logger.warning("IntentPlanner LLM 返回空结果，降级到 mock 逻辑")
            except Exception as e:
                logger.warning("IntentPlanner LLM 调用失败，降级到 mock 逻辑: %s", e)

        # 降级路径：规则匹配
        return self._plan_with_mock(raw_query)

    # ==================== LLM 路径 ====================

    def _plan_with_llm(self, raw_query: str) -> Optional[IntentPlan]:
        """
        调用 LLM 解析意图。

        输入: raw_query 用户原始需求。
        输出: IntentPlan 或 None（输出非法时返回 None，由上层降级）。

        调用流程:
            1. 构造 messages，system 提示意图解析职责，user 提示查询与输出格式。
            2. 调 llm.chat_json() 以 JSON 模式获取 dict。
            3. 校验 intent_type 是否在合法集合内、keywords 是否为 list、confidence 为数值。
            4. 任一字段非法 → 返回 None 触发降级。

        数据库: 无。
        """
        messages = [
            {"role": "user", "content": _LLM_USER_TEMPLATE.format(query=raw_query)},
        ]

        result = llm.chat_json(
            messages,
            system=_LLM_SYSTEM_PROMPT,
            temperature=0.1,
        )

        # chat_json 失败兜底返回的 dict 带 _error 字段，触发降级
        if not isinstance(result, dict) or result.get("_error"):
            return None

        # 校验 intent_type
        intent_type = result.get("intent_type")
        if not isinstance(intent_type, str) or intent_type not in _VALID_INTENT_TYPES:
            return None

        # 校验 keywords（必须为 list[str]）
        keywords_raw = result.get("keywords")
        if not isinstance(keywords_raw, list):
            return None
        keywords = [k for k in keywords_raw if isinstance(k, str) and k.strip()]
        keywords = [k.strip() for k in keywords][:10]

        # 校验 description
        description = result.get("description")
        if not isinstance(description, str) or not description.strip():
            description = f"LLM parsed intent: {intent_type}"
        description = description.strip()

        # 校验 confidence（非法时回退 0.5）
        confidence_raw = result.get("confidence", 0.5)
        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        return IntentPlan(
            intent_type=intent_type,
            description=description,
            keywords=keywords,
            confidence=confidence,
        )

    # ==================== 降级路径（原始 mock 逻辑） ====================

    def _plan_with_mock(self, raw_query: str) -> IntentPlan:
        """
        基于规则的意图解析（mock 逻辑，LLM 不可用时降级用）。

        输入: raw_query 用户原始需求。
        输出: IntentPlan。

        调用流程:
            1. 小写化 raw_query。
            2. 检查是否命中 _INTENT_KEYWORDS 各类型的关键词。
            3. 命中 → intent_type 对应类型，置信度 0.7+；
               未命中 → open_exploration，置信度 0.5。
            4. 提取 keywords：去停用词 + 去意图关键词本身。

        数据库: 无。
        """
        q_lower = raw_query.lower().strip()

        # 1. 识别意图类型
        intent_type = "open_exploration"
        confidence = 0.5
        matched_intent_keyword: Optional[str] = None

        for it_type, kws in _INTENT_KEYWORDS.items():
            for kw in kws:
                if kw.lower() in q_lower:
                    intent_type = it_type
                    confidence = 0.75
                    matched_intent_keyword = kw
                    break
            if intent_type != "open_exploration":
                break

        # 2. 提取关键词 tokens
        tokens = self._TOKEN_RE.findall(raw_query)
        keywords: list[str] = []
        seen = set()
        for tok in tokens:
            t = tok.lower()
            if t in _STOPWORDS or len(t) < 2:
                continue
            if matched_intent_keyword and t == matched_intent_keyword.lower():
                continue
            if t in seen:
                continue
            seen.add(t)
            keywords.append(tok)  # 保留原大小写

        # 3. 生成 description
        if intent_type == "open_exploration":
            description = f"Open exploration: {raw_query[:200]}"
        else:
            label = intent_type.replace("find_", "").replace("_", " ")
            description = f"User wants to {label}. Original: {raw_query[:200]}"

        return IntentPlan(
            intent_type=intent_type,
            description=description,
            keywords=keywords[:10],  # 限制最多 10 个
            confidence=confidence,
        )
