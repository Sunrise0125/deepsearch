"""
QueryPlanner：检索 Query 扩展 Agent（两阶段版）。

两阶段设计:
    ROUND1: 首轮 Query 生成（3 个互补 Query，覆盖 Topic/Method/Application/Concept/Title-Precise）
            temperature=0.2，限定平台 Semantic Scholar + arXiv + Local
    ROUND2: 扩容 Query 生成（首轮 RELEVANT+NEEDS_FULLTEXT <2 篇时触发）
            temperature=0.7，扩展平台 +OpenAlex/Crossref/PubMed，每源 Top-30
            输入首轮正例/负例摘要 + 已用 Query 列表，禁重复

为什么存在:
    基于 ResearchRequirement + QueryContextRetriever 领域知识先验，
    生成高精度高召回的学术数据库检索 Query。
    两阶段设计解决"首轮检索相关论文数量不足"的问题。

调用流程:
    SearchWorkflow.run() Step4 → QueryPlanner.generate_round1(...)
    SearchWorkflow.run() Step3.5 → QueryPlanner.generate_round2(...)

数据库: 无（LLM 调用 + 降级规则）。
"""

from __future__ import annotations

import logging
from typing import List, Optional

from app.agents.llm_gateway import llm
from app.agents.requirement_parser import ResearchRequirement
from app.rag.query_context_retriever import QueryContext
from app.retrieval.schemas import PlannedQuery

logger = logging.getLogger(__name__)

# ROUND1: 首轮 Query 生成
ROUND1_SYSTEM = (
    "你是科研检索查询规划专家。你专注于将复杂的用户研究需求，转化为高精度、高召回率的学术数据库检索语句。"
    "你的核心能力是："
    "1. 精准提取用户需求中的核心研究主题、关键技术方法和应用场景；"
    "2. 融合领域知识先验中的高频概念和同义术语，进行可控的语义扩展；"
    "3. 避免生成语义相近或重复的 Query，确保输出的多样性。"
)

ROUND1_USER_TEMPLATE = """
### 一、用户原始需求
{raw_query}

### 二、结构化的语义需求（必须满足的核心要素）
{semantic_reqs_text}

### 三、领域知识先验（仅作为术语来源参考，不强制覆盖）
- Top Concepts: {concepts}
- Top Methods: {methods}
- Top Topics: {topics}

### 四、用户明确的硬约束（由适配层处理，Query 文本中不要包含具体年份或期刊名）
- 时间范围: {year_constraint}（如有）
- 期刊/会议: {venue_constraint}（如有）
- 作者: {author_constraint}（如有）

### 五、Query 生成要求
请生成 3 个互补的检索 Query，必须覆盖以下类型中的至少 2 种：

| Query 类型 | 说明 | 示例 |
|-----------|------|------|
| **Topic（核心主题）** | 直接描述用户研究的核心对象或问题 | "Retrieval-Augmented Generation" |
| **Method（技术方法）** | 聚焦关键技术路径或算法框架 | "Dense Passage Retrieval" |
| **Application（应用场景）** | 描述任务领域或下游应用 | "open-domain question answering" |
| **Concept Expansion（概念扩展）** | 使用领域知识中的同义词或近义表达 | "knowledge-intensive NLP tasks" |
| **Title-Precise（标题精准）** | 用短词组合，适合匹配论文标题 | "RAG + LLM hallucination" |

### 六、输出格式与规则
输出 JSON 数组，严格按以下结构：
[
  {{
    "query_text": "string",
    "intent": "topic|method|application|concept_expansion|title_precise",
    "weight": 0.0,
    "rationale": "说明为什么生成此 Query，对应语义需求中的哪一项"
  }}
]

权重规则：
- Topic / Method 类 Query：weight ∈ [0.8, 1.0]
- Application / Title-Precise 类：weight ∈ [0.6, 0.8]
- Concept Expansion 类：weight ∈ [0.5, 0.7]

约束：
1. 3 个 Query 之间的语义余弦相似度必须低于 0.7（即彼此有明显差异）。
2. Query 文本中**不得包含**具体年份、期刊名、作者名（这些由适配层处理）。
3. 优先使用英文，除非用户需求明确包含中文专有名词。
4. 每个 Query 长度控制在 2-8 个单词，避免长句。

### 七、输出
只输出 JSON 数组，不要有任何额外解释。
"""

# ROUND2: 第二轮扩容 Query 生成
ROUND2_SYSTEM = (
    "你正在进行第二轮扩容检索。首轮检索后，语义相关的论文数量严重不足（少于2篇）。"
    "你需要根据首轮结果的实际情况（正例、负例的存在性），从策略工具箱中灵活选择，"
    "生成3个互补有效的新Query。"
)

ROUND2_USER_TEMPLATE = """
### 一、原始用户需求
{raw_query}

### 二、首轮正例（RELEVANT / NEEDS_FULLTEXT 的论文摘要）
状态：{positive_status}（存在 / 为空）
{positive_snippets}

### 三、首轮负例（IRRELEVANT 的论文摘要）
状态：{negative_status}（存在 / 为空）
{negative_snippets}

### 四、首轮已用 Query 列表（严禁重复）
{used_queries}

### 五、策略工具箱（请根据上述数据状态，灵活选择 0~3 种组合）
| 策略 | 适用条件 | 操作说明 |
|:---|:---|:---|
| **Gap Filling（精准补漏）** | 正例**不为空** | 从正例摘要中提取首轮Query未覆盖的具体实体（模型名、Benchmark、数据集）作为新Query锚点 |
| **Controlled Broadening（可控泛化）** | 用户需求中包含**过细的限定词**（如特定疾病名、特定子任务），且存在可上升的上一层概念 | 将过细限定词上升一层：医疗问答→知识密集型问答；DPR→检索式生成；但不是盲目扩大到整个领域 |
| **Negation-Guided（负向避让）** | 负例**不为空** | 分析负例中的高频噪音词/子领域，刻意生成**方向正交**的新Query（避开这些词） |
| **Synonym Variant（同义变形）** | 始终可用 | 对用户需求中的核心词进行同义替换或语序调整，挖掘不同表达方式的论文（如"RAG" ↔ "retrieval-augmented" ↔ "generative retrieval"） |
| **Aspect Focus（子维度聚焦）** | 用户需求包含多个隐含子维度 | 将用户需求拆解为多个子维度，单独聚焦其中一个未被首轮覆盖的子维度（如聚焦"评估方法"或"训练效率"） |

### 六、决策规则（自适应组合）
请按以下逻辑决定生成哪几种策略：

1. **如果正例存在** → 优先使用 **1-2 个 Gap Filling**（精准补漏最有效）。
2. **如果正例存在 且 用户需求有明显可泛化空间** → 再用 **1 个 Controlled Broadening**。
3. **如果正例为空** → 放弃 Gap Filling，改用 **Synonym Variant + Aspect Focus** 或 **Controlled Broadening**（如有泛化空间）。
4. **如果负例存在** → 考虑用 **1 个 Negation-Guided**，但不强制（若负例噪音不明显可以不用）。
5. **如果负例为空** → 忽略 Negation-Guided，用其他策略补足 3 个。
6. **如果用户需求本身已经非常宽泛（如"RAG"）** → 不要使用 Controlled Broadening，改用 **Aspect Focus**（聚焦 RAG 的某个子方向，如评估、多模态、长文本）。

### 七、输出格式
输出 JSON 数组，严格按以下结构：
[
  {{
    "query_text": "string",
    "strategy": "gap_filling|controlled_broadening|negation_guided|synonym_variant|aspect_focus",
    "weight": 0.9,
    "rationale": "说明为什么选择此策略，以及具体依据（从哪个正例/负例/用户需求中提取的关键词）"
  }}
]

### 八、约束
1. 三个Query的语义方向必须彼此有明显差异。
2. Query文本中不得包含具体年份、期刊名、作者名（由适配层处理）。
3. 每个Query长度控制在 2-10 个单词。
4. 严格避免重复首轮已使用的 Query 文本。

只输出 JSON 数组，不要有任何额外解释。
"""


class QueryPlanner:
    """
    检索 Query 扩展器（两阶段版）。

    设计目的:
        ROUND1: 注入 QueryContext + Requirement，生成高精度互补 Query。
        ROUND2: 基于首轮正/负例摘要做 Gap Analysis，生成高多样性新 Query。
        两阶段都有 LLM 路径 + 规则降级路径。
    """

    # Query 类型 → 权重范围映射
    _INTENT_WEIGHT_RANGES = {
        "topic": (0.8, 1.0),
        "method": (0.8, 1.0),
        "application": (0.6, 0.8),
        "title_precise": (0.6, 0.8),
        "concept_expansion": (0.5, 0.7),
        "gap_filling": (0.8, 1.0),
    }

    # ==================== ROUND1 ====================

    def generate_round1(
        self,
        raw_query: str,
        requirement: ResearchRequirement,
        query_context: Optional[QueryContext] = None,
    ) -> list[PlannedQuery]:
        """
        首轮 Query 生成（temperature=0.2）。

        输入:
            raw_query: 用户原始需求。
            requirement: ResearchRequirementParser 解析的需求。
            query_context: QueryContextRetriever 检索的领域先验。

        输出: list[PlannedQuery]，3 个互补 Query。

        数据库: 无。
        """
        if llm is not None:
            try:
                queries = self._generate_round1_with_llm(raw_query, requirement, query_context)
                if queries:
                    return queries
            except Exception as e:
                logger.warning("QueryPlanner ROUND1 LLM 调用失败，降级规则: %s", e)
        return self._generate_round1_with_rules(raw_query, requirement, query_context)

    def _generate_round1_with_llm(
        self,
        raw_query: str,
        requirement: ResearchRequirement,
        query_context: Optional[QueryContext],
    ) -> list[PlannedQuery]:
        """ROUND1 LLM 路径。"""
        # 构造语义需求文本
        sr_lines = []
        for sr in requirement.semantic_requirements:
            kws = ", ".join(sr.keywords) if sr.keywords else "(无关键词)"
            sr_lines.append(f"  {len(sr_lines)+1}. 描述: {sr.description} | 关键词: {kws}")
        semantic_reqs_text = "\n".join(sr_lines) if sr_lines else "  (无明确语义需求)"

        # 构造领域知识
        concepts = methods = topics = "无"
        if query_context:
            concepts = ", ".join(c.name for c in query_context.concepts[:3]) or "无"
            methods = ", ".join(m.name for m in query_context.methods[:3]) or "无"
            topics = ", ".join(t.name for t in query_context.topics[:3]) or "无"

        # 硬约束（Query 文本中不含，但让 LLM 知道存在）
        hc = requirement.hard_constraints
        year_constraint = f"{hc.year_min}-{hc.year_max}" if hc.year_min or hc.year_max else "无"
        venue_constraint = ", ".join(hc.venues) if hc.venues else "无"
        author_constraint = hc.author or "无"

        user_content = ROUND1_USER_TEMPLATE.format(
            raw_query=raw_query,
            semantic_reqs_text=semantic_reqs_text,
            concepts=concepts,
            methods=methods,
            topics=topics,
            year_constraint=year_constraint,
            venue_constraint=venue_constraint,
            author_constraint=author_constraint,
        )

        result = llm.chat_json(
            [{"role": "user", "content": user_content}],
            system=ROUND1_SYSTEM,
            temperature=0.2,  # 首轮低温度，追求精度
        )

        return self._parse_llm_result(result, intent_field="intent", default_intent="topic")

    def _generate_round1_with_rules(
        self,
        raw_query: str,
        requirement: ResearchRequirement,
        query_context: Optional[QueryContext],
    ) -> list[PlannedQuery]:
        """ROUND1 规则降级路径。"""
        queries: list[PlannedQuery] = []

        # 1. 主 query（topic, weight=1.0）
        queries.append(PlannedQuery(
            query_text=raw_query.strip(),
            query_type="semantic",
            weight=1.0,
        ))

        # 2. topic 关键词拼接（method, weight=0.8）
        if requirement.topic:
            kw_text = " ".join(requirement.topic[:4])
            if kw_text and kw_text.lower() != raw_query.strip().lower():
                queries.append(PlannedQuery(
                    query_text=kw_text,
                    query_type="keyword",
                    weight=0.8,
                ))

        # 3. 知识扩展 query（concept_expansion, weight=0.6）
        if query_context:
            for concept in query_context.concepts[:2]:
                name = concept.name
                if name and name.lower() not in raw_query.lower():
                    queries.append(PlannedQuery(
                        query_text=name,
                        query_type="semantic",
                        weight=0.6,
                    ))
                    break

        # 去重
        seen = set()
        unique = []
        for q in queries:
            if q.query_text not in seen:
                seen.add(q.query_text)
                unique.append(q)
        return unique

    # ==================== ROUND2 ====================

    def generate_round2(
        self,
        raw_query: str,
        used_queries: list[str],
        positive_snippets: list[str],
        negative_snippets: list[str],
    ) -> list[PlannedQuery]:
        """
        第二轮扩容 Query 生成（temperature=0.7）。

        输入:
            raw_query: 用户原始需求。
            used_queries: 首轮已使用过的 Query 列表（严禁重复）。
            positive_snippets: 首轮 RELEVANT/NEEDS_FULLTEXT 论文摘要（前 2 篇）。
            negative_snippets: 首轮 IRRELEVANT 论文摘要（前 2 篇）。

        输出: list[PlannedQuery]，3 个高多样性新 Query。

        数据库: 无。
        """
        if llm is not None:
            try:
                queries = self._generate_round2_with_llm(
                    raw_query, used_queries, positive_snippets, negative_snippets
                )
                if queries:
                    return queries
            except Exception as e:
                logger.warning("QueryPlanner ROUND2 LLM 调用失败，降级规则: %s", e)
        return self._generate_round2_with_rules(raw_query, used_queries)

    def _generate_round2_with_llm(
        self,
        raw_query: str,
        used_queries: list[str],
        positive_snippets: list[str],
        negative_snippets: list[str],
    ) -> list[PlannedQuery]:
        """ROUND2 LLM 路径（temperature=0.7，更高多样性）。"""
        pos_text = "\n".join(f"- {s[:200]}..." for s in positive_snippets[:2]) if positive_snippets else "（首轮无正例）"
        neg_text = "\n".join(f"- {s[:200]}..." for s in negative_snippets[:2]) if negative_snippets else "（首轮无负例）"
        used_text = "\n".join(f"- {q}" for q in used_queries) if used_queries else "（无）"

        user_content = ROUND2_USER_TEMPLATE.format(
            raw_query=raw_query,
            positive_snippets=pos_text,
            negative_snippets=neg_text,
            used_queries=used_text,
        )

        result = llm.chat_json(
            [{"role": "user", "content": user_content}],
            system=ROUND2_SYSTEM,
            temperature=0.7,  # 第二轮高温度，追求多样性
        )

        # 解析结果 + 过滤已用 Query
        queries = self._parse_llm_result(result, intent_field="intent", default_intent="gap_filling")
        used_set = {q.lower() for q in used_queries}
        return [q for q in queries if q.query_text.lower() not in used_set]

    def _generate_round2_with_rules(
        self,
        raw_query: str,
        used_queries: list[str],
    ) -> list[PlannedQuery]:
        """ROUND2 规则降级：在 raw_query 基础上做简单扩展。"""
        used_set = {q.lower() for q in used_queries}
        queries: list[PlannedQuery] = []

        # 1. +survey / +benchmark / +review 扩展
        for suffix in ["survey", "benchmark", "review", "evaluation"]:
            candidate = f"{raw_query} {suffix}"
            if candidate.lower() not in used_set:
                queries.append(PlannedQuery(
                    query_text=candidate,
                    query_type="semantic",
                    weight=0.9,
                ))
                used_set.add(candidate.lower())

        # 2. OR 变体
        if len(queries) < 3:
            candidate = f"{raw_query} framework OR system"
            if candidate.lower() not in used_set:
                queries.append(PlannedQuery(
                    query_text=candidate,
                    query_type="keyword",
                    weight=0.9,
                ))
                used_set.add(candidate.lower())

        return queries[:3]

    # ==================== 公共解析 ====================

    @staticmethod
    def _parse_llm_result(result, *, intent_field: str, default_intent: str) -> list[PlannedQuery]:
        """
        解析 LLM 返回的 JSON 为 PlannedQuery 列表。

        输入:
            result: llm.chat_json 返回的 dict。
            intent_field: LLM 返回的 intent 字段名（"intent" 或 "query_type"）。
            default_intent: intent 缺失时的默认值。
        输出: list[PlannedQuery]。

        数据库: 无。
        """
        if not isinstance(result, dict) or result.get("_error"):
            return []

        # 找 list 字段
        items: list = []
        for key in ("queries", "data", "planned_queries", "results", "items"):
            v = result.get(key)
            if isinstance(v, list):
                items = v
                break
        if not items and "query_text" in result:
            items = [result]
        if not items:
            return []

        queries: list[PlannedQuery] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            qt = item.get("query_text")
            if not isinstance(qt, str) or not qt.strip():
                continue
            qt = qt.strip()
            if qt in seen:
                continue

            # intent → query_type + weight
            intent = str(item.get(intent_field) or default_intent).strip().lower()
            if intent in ("topic", "method", "application", "concept_expansion", "title_precise", "gap_filling"):
                query_type = "semantic" if intent in ("topic", "application", "concept_expansion", "gap_filling") else "keyword"
            else:
                query_type = "semantic"

            try:
                w = float(item.get("weight", 0.7))
            except (TypeError, ValueError):
                w = 0.7
            w = max(0.0, min(1.0, w))

            seen.add(qt)
            queries.append(PlannedQuery(query_text=qt, query_type=query_type, weight=w))
            if len(queries) >= 5:
                break

        return queries
