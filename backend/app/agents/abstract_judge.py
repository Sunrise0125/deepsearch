"""
AbstractJudge：论文摘要相关性判断 Agent（合并原 Reranker 职责）。

负责人: ScholarSpace Agent 层。
职责: 在搜索流程 Step9 对每个候选论文，依据用户查询 + 语义需求
       + 论文标题/摘要，判定其相关性，输出三档 verdict + score +
       相关性说明 + 结构化不足之处（每个 shortcoming 标注需从哪个章节验证），
       作为 Ranking 阶段的语义打分输入 + DeepVerify 的分 query 召回依据。

结构化 shortcomings 设计:
    shortcomings 从纯文本字符串改为 list[dict]:
        [{"text": "缺少实验对比基线", "section": "results"},
         {"text": "方法描述不充分", "section": "method"}]
    每个 shortcoming 标注需从哪个章节验证，便于:
        1. EvidenceRetriever 按 shortcoming 分 query 分章节召回
        2. Qdrant 按 paper_id + section_type 双重过滤检索
        3. DeepVerifyWorkflow 把 shortcomings 直接传给 EvidenceRetriever

设计原则:
    1. 优先调 DeepSeek LLM 做语义相关性判断（接 llm_gateway 模块级单例）。
    2. LLM 未配置或调用失败时，降级到 token 命中率启发式 mock。
    3. 输出 dict（verdict / score / explanation / shortcomings），
       便于 SearchWorkflow 直接落表 abstract_judgement 与 RankingService
       作为 semantic_score 来源。

调用流程:
    SearchWorkflow Step9 → AbstractJudge.judge(query, semantic_requirements,
                                                paper_title, paper_abstract)
        → dict → AbstractJudgement ORM 落表 + RankingService 读取 score/verdict
        → shortcomings 传给 DeepVerifyWorkflow → EvidenceRetriever 分章节召回

数据库: 无（纯计算 + LLM 调用；落表由调用方负责）。
"""

from __future__ import annotations

import json
import logging
import re
from typing import List, Optional

from app.agents.llm_gateway import llm
from app.agents.requirement_parser import SemanticRequirement

logger = logging.getLogger(__name__)

# 统一的英数 token 提取正则（供关键词子 token 级匹配使用）
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


# Verdict 常量（对外契约，与 ORM enum 对齐）。
VERDICT_IRRELEVANT = "IRRELEVANT"
VERDICT_RELEVANT = "RELEVANT"
VERDICT_NEEDS_FULLTEXT = "NEEDS_FULLTEXT"
_VALID_VERDICTS = {VERDICT_IRRELEVANT, VERDICT_RELEVANT, VERDICT_NEEDS_FULLTEXT}


# Verdict 到 score 范围映射（约束 LLM 输出 + 启发式打分基准）。
_SCORE_RANGE = {
    VERDICT_IRRELEVANT: (0.0, 0.2),
    VERDICT_NEEDS_FULLTEXT: (0.3, 0.7),
    VERDICT_RELEVANT: (0.7, 1.0),
}

# 系统保留的 6 种章节（shortcomings.section 必须为此集合之一）
_VALID_SECTIONS = {"introduction", "method", "results", "discussion", "conclusion", "acknowledgements"}

# Mock 降级：shortcoming 关键词 → 对应章节映射
_SHORTCOMING_SECTION_HINTS = {
    "method": ["method", "approach", "architecture", "model", "algorithm", "framework", "design", "implement"],
    "results": ["experiment", "result", "evaluation", "baseline", "comparison", "performance", "accuracy", "benchmark"],
    "discussion": ["discussion", "limitation", "future", "threat", "analysis"],
    "conclusion": ["conclusion", "summary", "contribute", "implication"],
    "introduction": ["introduction", "background", "motivation", "related", "prior"],
    "acknowledgements": ["acknowledge", "funding", "grant"],
}


# LLM 系统提示词
_LLM_SYSTEM_PROMPT = (
    "你是科研论文摘要相关性判断助手。\n"
    "判断原则：必须以【用户原始查询】+【工作区上下文】+【结构化语义需求点】作为唯一评价锚点，"
    "不要泛化地判断「论文好不好」，而是严格判断「摘要是否能回答用户的每个需求点」。\n"
    "只输出 JSON，不要加代码块或解释。"
)

# LLM 用户提示词模板
_LLM_USER_TEMPLATE = """【工作区上下文】
{workspace_context}

【用户原始查询】
{query}

【结构化语义需求点列表（逐项判断）】
{semantic_reqs_text}

【论文元信息】
标题: {title}
摘要: {abstract}

系统支持的章节类型: introduction / method / results / discussion / conclusion / acknowledgements

判定规则（三档 verdict）:
1. RELEVANT: 摘要明确体现满足所有 high-priority 语义需求，且 medium/low 大部分支持。
   score ∈ [0.7, 1.0]。shortcomings 可空。
2. NEEDS_FULLTEXT: 摘要能看出论文方向匹配但缺少某些需求点的细节，需要查阅原文对应章节。
   （典型场景：摘要只说"我们提出了 XX"但没给实验对比数值，或方法描述不充分、无消融结果）
   score ∈ [0.3, 0.7]。shortcomings 至少 1 个，标注对应的 section 与 req_id。
3. IRRELEVANT: 摘要明确与核心需求无关、或 topic 完全错位。
   score ∈ [0.0, 0.2]。shortcomings 至少 1 个。

输出 JSON 严格按以下结构:
{{
  "verdict": "RELEVANT|IRRELEVANT|NEEDS_FULLTEXT",
  "score": 0.0,
  "explanation": "1-2 句，必须引用摘要中的具体片段说明与需求的对应关系（不能写泛化话）",
  "requirement_coverage": [
    {{
      "req_id": "REQx",
      "verdict": "satisfied|partial|unsupported",
      "reason": "引用摘要中支持/部分支持/不支持的原文片段或具体说明",
      "keywords_hit": ["摘要中实际出现的关键词1", "..."]
    }}
  ],
  "shortcomings": [
    {{"text": "描述 REQx 未被摘要满足的具体缺口", "section": "results", "req_id": "REQx"}}
  ]
}}

约束:
- requirement_coverage 必须一条不落地覆盖所有输入的语义需求（数量一致，req_id 全对上）。
- shortcoming.req_id 必须指向 requirement_coverage 里已声明为 partial/unsupported 的那条。
- section 必须是 6 种之一: introduction/method/results/discussion/conclusion/acknowledgements。
- explanation 不能为空，禁止"符合需求"等空话；必须引用摘要里出现的具体名词/数字/句子。
"""


class AbstractJudge:
    """
    论文摘要相关性判断器（合并原 Reranker 职责）。

    设计目的:
        给定用户查询 + 语义需求 + 论文标题/摘要，输出三档判断:
            - RELEVANT:      摘要明确满足核心语义需求，进入 Ranking 正常打分。
            - IRRELEVANT:    摘要明确不相关，Ranking 阶段给极低负分强制过滤。
            - NEEDS_FULLTEXT: 摘要描述不足以确证，Ranking 阶段正常打分但程度低，
                              并触发异步精细验证流程（DeepVerify）。
        同时给出 0-1 相关性分数、相关性说明、结构化不足之处（每个 shortcoming 标注需从哪个章节验证）。

    降级策略:
        llm_gateway.llm 为 None（LLM_API_KEY 未配置）或调用异常时，
        退化为基于 token 命中率的启发式 mock。
    """

    def judge(
        self,
        query: str,
        semantic_requirements: List[SemanticRequirement],
        paper_title: str,
        paper_abstract: str,
        *,
        workspace_context: Optional[str] = None,
    ) -> dict:
        """
        判断论文摘要是否与查询+语义需求相关。

        输入:
            query: 用户原始查询（raw_query）。
            semantic_requirements: 语义需求列表（来自 RequirementParser）。
                新增可选字段 req_id / priority；若缺 id 将自动分配。
            paper_title: 论文标题。
            paper_abstract: 论文摘要（可空）。
            workspace_context: 工作区上下文（领域方向 + 用户调研关注点）。
                LLM 用于锚定判断视角；为空时使用占位符。

        输出: dict
            verdict: "RELEVANT" | "IRRELEVANT" | "NEEDS_FULLTEXT"
            score: float (0-1) 相关性分数
            explanation: str 相关性简要说明（引用摘要原文片段）
            requirement_coverage: list[dict]
                每项: {req_id, verdict: satisfied/partial/unsupported, reason, keywords_hit}
                覆盖所有 semantic_requirements（数量一一对应）
            shortcomings: list[dict]
                每项: {text, section, req_id}
                仅针对 requirement_coverage 中 partial/unsupported 的需求点生成

        调用流程:
            1. 若 llm 可用 → 调 chat_json 让 DeepSeek 做语义判断。
            2. 否则或 LLM 异常 → 降级到 _judge_mock 启发式判断。

        数据库: 无。
        """
        # 给无 req_id 的需求自动补一个（REQn）
        for i, sr in enumerate(semantic_requirements):
            if not getattr(sr, "req_id", None):
                sr.req_id = f"REQ{i + 1}"

        if llm is not None:
            try:
                return self._judge_with_llm(
                    query, semantic_requirements, paper_title, paper_abstract,
                    workspace_context=workspace_context,
                )
            except Exception as e:
                logger.warning("AbstractJudge LLM 调用失败，降级 mock: %s", e)
        return self._judge_mock(
            query, semantic_requirements, paper_title, paper_abstract,
            workspace_context=workspace_context,
        )

    # ==================== LLM 路径 ====================

    def _judge_with_llm(
        self,
        query: str,
        semantic_requirements: List[SemanticRequirement],
        paper_title: str,
        paper_abstract: str,
        *,
        workspace_context: Optional[str] = None,
    ) -> dict:
        """
        调 DeepSeek LLM 做语义相关性判断，并返回带 requirement_coverage 的结构化输出。

        数据库: 无。
        """
        # 拼接 semantic_requirements 为带 id / priority 的可读文本
        req_lines: list[str] = []
        for sr in semantic_requirements:
            prio = getattr(sr, "priority", "medium") or "medium"
            kws = ", ".join(sr.keywords) if sr.keywords else "(无关键词)"
            req_lines.append(
                f"  [{sr.req_id}] priority={prio}\n"
                f"      描述: {sr.description}\n"
                f"      关键词: {kws}"
            )
        semantic_reqs_text = (
            "\n".join(req_lines)
            if req_lines else "  (无明确语义需求，按用户查询整体判断)"
        )

        user_content = _LLM_USER_TEMPLATE.format(
            workspace_context=workspace_context or "(未提供工作区上下文，以用户查询为核心)",
            query=query or "(无)",
            semantic_reqs_text=semantic_reqs_text,
            title=paper_title or "(无标题)",
            abstract=paper_abstract or "(无摘要)",
        )

        messages = [{"role": "user", "content": user_content}]
        result = llm.chat_json(messages, system=_LLM_SYSTEM_PROMPT, temperature=0.1)

        # 标准化 verdict
        verdict = str(result.get("verdict", VERDICT_NEEDS_FULLTEXT)).strip().upper()
        if verdict not in _VALID_VERDICTS:
            verdict = VERDICT_NEEDS_FULLTEXT

        # 标准化 score
        score_raw = result.get("score")
        try:
            score = float(score_raw) if score_raw is not None else 0.5
        except (TypeError, ValueError):
            score = 0.5
        lo, hi = _SCORE_RANGE[verdict]
        score = max(lo, min(hi, score))
        score = max(0.0, min(1.0, score))

        # 标准化 explanation
        explanation = str(result.get("explanation") or "").strip()
        if not explanation:
            explanation = f"verdict={verdict}, score={score:.2f} (llm 未给说明)"

        # 标准化 requirement_coverage（LLM 可能漏项，用 normalize_requirement_coverage 补全）
        rc = self._normalize_requirement_coverage(
            result.get("requirement_coverage"),
            semantic_requirements,
            paper_title + " " + paper_abstract,
        )

        # 标准化 shortcomings（保证有 req_id 指向有效需求）
        shortcomings = self._normalize_shortcomings(
            result.get("shortcomings"), verdict, rc,
        )

        return {
            "verdict": verdict,
            "score": round(score, 4),
            "explanation": explanation,
            "requirement_coverage": rc,
            "shortcomings": shortcomings,
        }

    # ==================== 标准化 helpers ====================

    @staticmethod
    def _normalize_requirement_coverage(
        raw_rc,
        semantic_requirements: List[SemanticRequirement],
        haystack: str,
    ) -> list[dict]:
        """
        把 LLM / mock 输出的 requirement_coverage 标准化为:
            [{req_id, verdict, reason, keywords_hit} × len(semantic_requirements)]

        - 缺项自动补齐（按 keywords 在 haystack 中的命中推断 verdict）。
        - verdict 非法 → partial。
        - keywords_hit 一律转 list[str]。
        """
        # 把 LLM 返回的结果做成 {req_id: entry} 便于查找
        provided: dict[str, dict] = {}
        if isinstance(raw_rc, list):
            for entry in raw_rc:
                if not isinstance(entry, dict):
                    continue
                rid = str(entry.get("req_id") or "").strip()
                if rid:
                    provided[rid] = entry

        haystack_lower = (haystack or "").lower()
        valid_verdicts = {"satisfied", "partial", "unsupported"}

        result: list[dict] = []
        # 预提取 haystack 里的所有数字（整数/百分比/小数）用于数值概念匹配
        _NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
        haystack_numbers = {m.group().rstrip("%").rstrip(".") for m in _NUM_RE.finditer(haystack_lower or "")}
        # 预提取 haystack 的 subtokens 用于子串级匹配
        haystack_subtokens = {t.lower() for t in _TOKEN_RE.findall(haystack_lower or "") if len(t) >= 2}
        # 词边界版 haystack（含大小写、标点）：统一为"小写 + 非字母数字统一替换为空格"后，做 \b 精确词边界匹配
        _WS_HAYSTACK = re.sub(r"[^a-z0-9]+", " ", (haystack_lower or ""))

        for sr in semantic_requirements:
            rid = sr.req_id
            p = provided.get(rid, {})

            # verdict 标准化
            v = str(p.get("verdict", "")).strip().lower()
            if v not in valid_verdicts:
                # 自动推断：组合四层匹配（精确短语 / 缩写词边界 / 多子 token 联合 / 数字概念级）
                raw_kws = [k for k in (sr.keywords or []) if isinstance(k, str) and k]
                if raw_kws:
                    hit = 0
                    total = len(raw_kws)
                    for kw in raw_kws:
                        k_lower = kw.lower()
                        kw_len = len(k_lower.strip())
                        is_short = kw_len <= 3

                        # 1) 长短语：直接子串包含
                        if not is_short and k_lower in haystack_lower:
                            hit += 1
                            continue

                        # 2) 短缩写 / 短词：用"词边界"匹配，防止 "em" 命中 mechanisms、"act" 命中 exact 等误伤
                        if is_short:
                            # 只看字母数字序列（去掉 % / . / -）
                            kw_core = re.sub(r"[^a-z0-9]+", "", k_lower)
                            if kw_core and re.search(r"\b" + re.escape(kw_core) + r"\b", _WS_HAYSTACK):
                                hit += 1
                                continue
                            # 纯数字 / 百分比（如 "41.5%"）走数字概念匹配
                            if not kw_core and _NUM_RE.search(k_lower):
                                kw_nums = {m.rstrip("%").rstrip(".") for m in _NUM_RE.findall(k_lower)}
                                if kw_nums and (kw_nums & haystack_numbers):
                                    hit += 1
                                    continue
                            continue

                        # 3) 子 token 级联合匹配：拆分 keyword 为英数 tokens，需 ≥2 个 ≥3 字符 tokens 都在 haystack 中命中
                        #    —— 防止 "passage encoder" 仅因 "encoder" 这一个通用词命中而误判
                        k_tokens = {t for t in _TOKEN_RE.findall(k_lower) if len(t) >= 3}
                        inter = k_tokens & haystack_subtokens
                        if len(k_tokens) >= 2 and len(inter) >= 2:
                            hit += 1
                            continue
                        if len(k_tokens) == 1 and len(inter) == 1:
                            # 只有一个 ≥3 字符 token 的 keyword（如 "BM25"）：允许单点命中
                            # 但对 "encoder"/"decoder"/"attention"/"score" 这类极通用词仍需警惕——
                            # 用简单黑名单拦截，避免把通用架构词当成 DPR 专属证据
                            generic = {"encoder", "decoder", "attention", "score", "model",
                                       "network", "neural", "neural", "layer", "vector",
                                       "token", "sequence", "embedding", "representation"}
                            only_tok = next(iter(k_tokens))
                            if only_tok not in generic:
                                hit += 1
                                continue

                        # 4) 数字概念匹配：
                        #    a) keyword 含精确数字（如 41.5%）且 haystack 有同款数字
                        #    b) 或 keyword 是"数值指标类"（含 accuracy/recall/f1/em/percentage/%/top-k），
                        #       且 haystack 中数字 ≥ 5 组 + 同时出现任一指标词（accuracy/recall/f1/em/precision/bleu/error）
                        kw_nums = {m.rstrip("%").rstrip(".") for m in _NUM_RE.findall(k_lower)}
                        if kw_nums and (kw_nums & haystack_numbers):
                            hit += 1
                            continue
                        metric_keywords = {
                            "accuracy", "recall", "f1", "em", "exact", "precision",
                            "percentage", "percent", "bleu", "topk", "top-k", "score",
                        }
                        # 把 keyword 本身（% / 数字 token 也算）判断是否属于数值指标类
                        kw_subtokens = {t for t in _TOKEN_RE.findall(k_lower) if t}
                        if (metric_keywords & kw_subtokens) or "%" in k_lower:
                            if len(haystack_numbers) >= 5:
                                # 且 haystack 里有对应指标词：避免翻译的 BLEU 分数算成 QA 数值
                                haystack_metrics = metric_keywords & haystack_subtokens
                                # 用户要求"准确率 / 召回率 / 具体数值"时，haystack 出现
                                # accuracy/recall/f1/em/precision 之一即算（BLEU 不算 QA 指标）
                                qa_metrics = {"accuracy", "recall", "f1", "em", "exact",
                                              "precision", "error", "hit", "ndcg", "map"}
                                if (qa_metrics & haystack_metrics) and len(haystack_numbers) >= 5:
                                    hit += 1
                                    continue

                    ratio = min(1.0, hit / total) if total else 0.0
                else:
                    # 无 keywords：退化为 description 分词匹配（中文无 token 化，用子串包含）
                    desc_tokens = [t.lower() for t in (sr.description or "").split() if len(t) >= 3]
                    if desc_tokens:
                        h = 0
                        for t in desc_tokens:
                            if re.search(r"[a-z]", t):
                                # 英文 token：词边界匹配
                                if re.search(r"\b" + re.escape(re.sub(r"[^a-z0-9]+", "", t)) + r"\b", _WS_HAYSTACK):
                                    h += 1
                            elif t in haystack_lower:
                                h += 1
                        ratio = h / len(desc_tokens)
                    else:
                        ratio = 0
                if ratio >= 0.7:
                    v = "satisfied"
                elif ratio >= 0.3:
                    v = "partial"
                else:
                    v = "unsupported"

            # reason 标准化
            reason = str(p.get("reason") or "").strip()
            if not reason:
                if v == "satisfied":
                    reason = f"摘要关键词命中 ≥70%（自动 satisfied）"
                elif v == "partial":
                    reason = "摘要关键词部分命中，细节需原文确认（自动 partial）"
                else:
                    reason = "摘要关键词 <30%，无法从摘要支持该需求（自动 unsupported）"

            # keywords_hit 标准化
            kws_hit = p.get("keywords_hit", [])
            if not isinstance(kws_hit, list):
                kws_hit = [str(kws_hit)] if kws_hit else []
            kws_hit = [str(x).strip() for x in kws_hit if x is not None and str(x).strip()]

            result.append({
                "req_id": rid,
                "verdict": v,
                "reason": reason,
                "keywords_hit": kws_hit,
            })

        return result

    @staticmethod
    def _normalize_shortcomings(
        raw_shortcomings,
        verdict: str,
        requirement_coverage: list[dict],
    ) -> list[dict]:
        """
        标准化 shortcomings 为 [{text, section, req_id}] 列表。

        输入:
            raw_shortcomings: LLM / mock 返回的 shortcomings（list / dict / str 均可）。
            verdict: 当前 verdict。
            requirement_coverage: 已标准化的 requirement_coverage（作为 req_id 有效性白名单）。
        输出: list[dict]，每项 {"text": str, "section": str, "req_id": str | None}。

        约束:
            - section 必须是 6 种之一，否则默认 method。
            - req_id 如果存在必须是 requirement_coverage 中的某条，否则设 None。
            - RELEVANT 允许空；NEEDS_FULLTEXT / IRRELEVANT 若为空则用 requirement_coverage 里的
              unsupported/partial 条目自动生成 shortcoming。
        """
        unsupported_req_ids = {
            x["req_id"] for x in requirement_coverage
            if x["verdict"] in {"partial", "unsupported"}
        }

        result: list[dict] = []
        # 字符串兜底
        if isinstance(raw_shortcomings, str):
            raw_shortcomings = [{"text": raw_shortcomings}] if raw_shortcomings.strip() else []
        # 非 list 兜底
        if not isinstance(raw_shortcomings, list):
            raw_shortcomings = []

        for item in raw_shortcomings:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            section = str(item.get("section") or "").strip().lower()
            if section not in _VALID_SECTIONS:
                # 从 text 推断 section
                from_text = AbstractJudge._infer_section(text)
                section = from_text if from_text in _VALID_SECTIONS else "method"
            rid = item.get("req_id")
            if rid is not None and rid not in {x["req_id"] for x in requirement_coverage}:
                rid = None
            # 如果 LLM 没写 req_id 但文本里能匹配到 unsupported 需求描述，对齐
            if rid is None and unsupported_req_ids:
                hit_rid = None
                text_lower = text.lower()
                for entry in requirement_coverage:
                    if entry["req_id"] in unsupported_req_ids:
                        # 简单匹配：description 分词命中 ≥ 20%
                        desc = next(
                            (sr.description for sr in []),
                            "",  # 在 mock 里用 keyword 匹配，这里略
                        )
                        if desc:
                            tokens = [t for t in desc.lower().split() if len(t) >= 3]
                            if tokens and sum(1 for t in tokens if t in text_lower) / len(tokens) >= 0.2:
                                hit_rid = entry["req_id"]
                                break
                rid = hit_rid  # None 也允许
            result.append({"text": text, "section": section, "req_id": rid})

        # NEEDS_FULLTEXT / IRRELEVANT 如果 shortcomings 为空，从 requirement_coverage 生成
        if not result and verdict != VERDICT_RELEVANT:
            for entry in requirement_coverage:
                if entry["verdict"] in {"partial", "unsupported"}:
                    section = AbstractJudge._infer_section(entry["reason"])
                    if section not in _VALID_SECTIONS:
                        section = "method"
                    result.append({
                        "text": f"需求点 {entry['req_id']}: {entry['reason']}",
                        "section": section,
                        "req_id": entry["req_id"],
                    })
                    if len(result) >= 3:
                        break
            # 还为空 → 兜底
            if not result:
                result = [{"text": "摘要不足以判断相关性，需原文验证", "section": "method", "req_id": None}]

        return result

    # ==================== Mock 降级路径 ====================

    def _judge_mock(
        self,
        query: str,
        semantic_requirements: List[SemanticRequirement],
        paper_title: str,
        paper_abstract: str,
        *,
        workspace_context: Optional[str] = None,
    ) -> dict:
        """
        降级 mock：基于 query + semantic_requirements.keywords 与
        title+abstract 的 token 命中率判断 verdict。
        始终输出 requirement_coverage，每条需求点一条。shortcomings 结构化输出并带 req_id。

        数据库: 无。
        """
        text = (paper_title or "") + " " + (paper_abstract or "")
        text_lower = text.lower()

        # Step A. 无论有/无 semantic_requirements，先建 requirement_coverage
        # 无 semantic_requirements 时，合成 1 条 REQ_ALL 表示整体用户查询需求
        if not semantic_requirements:
            fake_req = SemanticRequirement(
                description=query or "满足用户查询",
                keywords=sorted({t for t in (query or "").lower().split() if len(t) >= 2}),
                req_id="REQ_ALL",
                priority="high",
            )
            effective_reqs = [fake_req]
        else:
            effective_reqs = list(semantic_requirements)

        # 建 per-req 命中统计 → 先构造 requirement_coverage
        rc_input: list[dict] = []
        per_req_ratio: dict[str, float] = {}
        for sr in effective_reqs:
            kws = [k.lower() for k in (sr.keywords or [])]
            desc_tokens = [t for t in (sr.description or "").lower().split() if len(t) >= 3]
            if not kws and desc_tokens:
                kws = desc_tokens
            if kws:
                hit = sum(1 for k in kws if k in text_lower)
                ratio = hit / len(kws)
                kws_hit = [k for k in (sr.keywords or []) if k.lower() in text_lower]
            else:
                ratio = 0.0
                kws_hit = []
            per_req_ratio[sr.req_id] = ratio
            rc_input.append({
                "req_id": sr.req_id,
                "keywords_hit": kws_hit,
            })

        # 调用统一标准化函数
        requirement_coverage = AbstractJudge._normalize_requirement_coverage(
            rc_input, effective_reqs, text,
        )

        # Step B. 判定 verdict（考虑 workspace_context 无关的情况——
        # 若 workspace 出现"稠密检索、DPR"等词，而论文文本缺关键词，判 irrelevant 更严）
        high_satisfied = all(
            x["verdict"] == "satisfied"
            for x in requirement_coverage
            if next((sr for sr in effective_reqs if sr.req_id == x["req_id"]), None)
               and (getattr(next((sr for sr in effective_reqs if sr.req_id == x["req_id"]), None), "priority", "medium") == "high"
                    or len(requirement_coverage) == 1)
        )

        any_unsupported = any(x["verdict"] == "unsupported" for x in requirement_coverage)
        all_partial_or_sat = all(x["verdict"] in {"satisfied", "partial"} for x in requirement_coverage)
        any_partial = any(x["verdict"] == "partial" for x in requirement_coverage)

        # 特殊：如果是空摘要 → NEEDS_FULLTEXT
        if not text_lower.strip():
            verdict = VERDICT_NEEDS_FULLTEXT
            score = 0.4
            explanation = "论文标题与摘要均缺失，无法从元数据判断相关性"
        elif high_satisfied:
            verdict = VERDICT_RELEVANT
            avg_r = sum(per_req_ratio.values()) / len(per_req_ratio)
            score = round(0.7 + 0.3 * min(avg_r, 1.0), 4)
            explanation_parts = [
                f"{x['req_id']}={x['verdict']}(命中{len(x['keywords_hit'])})"
                for x in requirement_coverage
            ]
            explanation = "全部需求点 satisfied / 高命中: " + ", ".join(explanation_parts)
        elif any_unsupported and len([x for x in requirement_coverage if x["verdict"] == "unsupported"]) >= 1:
            # unsupported 超过 30% 需求，判 IRRELEVANT；否则 NEEDS_FULLTEXT
            unsupported_frac = (
                sum(1 for x in requirement_coverage if x["verdict"] == "unsupported")
                / len(requirement_coverage)
            )
            if unsupported_frac >= 0.3:
                verdict = VERDICT_IRRELEVANT
                avg_r = sum(per_req_ratio.values()) / len(per_req_ratio)
                score = round(0.0 + 0.2 * min(avg_r, 1.0), 4)
                explanation_parts = [
                    f"{x['req_id']}=unsupported" for x in requirement_coverage if x["verdict"] == "unsupported"
                ]
                explanation = "需求点不支持: " + ", ".join(explanation_parts)
            else:
                verdict = VERDICT_NEEDS_FULLTEXT
                avg_r = sum(per_req_ratio.values()) / len(per_req_ratio)
                score = round(0.3 + 0.4 * min(avg_r, 1.0), 4)
                explanation = "部分需求 unsupported（少量），部分 partial，整体需原文验证"
        elif any_partial and all_partial_or_sat:
            verdict = VERDICT_NEEDS_FULLTEXT
            avg_r = sum(per_req_ratio.values()) / len(per_req_ratio)
            score = round(0.45 + 0.25 * min(avg_r, 1.0), 4)
            explanation = "需求点大多 partial/satisfied，细节需原文确认验证"
        else:
            verdict = VERDICT_NEEDS_FULLTEXT
            avg_r = sum(per_req_ratio.values()) / len(per_req_ratio)
            score = round(0.3 + 0.4 * min(avg_r, 1.0), 4)
            explanation = "综合判定需原文验证"

        # Step C. 构造 raw_shortcomings 给 normalize 处理
        # 从 requirement_coverage 的 partial / unsupported 推导 raw shortcomings
        raw_shortcomings = []
        for entry in requirement_coverage:
            if entry["verdict"] in {"partial", "unsupported"}:
                sr = next((s for s in effective_reqs if s.req_id == entry["req_id"]), None)
                desc = sr.description if sr else entry["req_id"]
                raw_shortcomings.append({
                    "text": (
                        f"{entry['verdict'].upper()} 需求点 {entry['req_id']}: "
                        f"{desc}. 摘要侧: {entry['reason']}"
                    ),
                    "section": AbstractJudge._infer_section(desc + " " + entry.get("reason", "")),
                    "req_id": entry["req_id"],
                })

        shortcomings = AbstractJudge._normalize_shortcomings(
            raw_shortcomings, verdict, requirement_coverage,
        )

        return {
            "verdict": verdict,
            "score": round(max(0.0, min(1.0, score)), 4),
            "explanation": explanation,
            "requirement_coverage": requirement_coverage,
            "shortcomings": shortcomings,
        }

    @staticmethod
    def _infer_section(text: str) -> str:
        """
        从 shortcoming 文本推断对应章节（mock 降级用）。

        输入: shortcoming 描述文本。
        输出: 6 种章节之一。

        调用流程:
            遍历 _SHORTCOMING_SECTION_HINTS，命中关键词则返回对应 section。
            默认返回 method（最常见验证章节）。

        数据库: 无。
        """
        text_lower = text.lower()
        for section, keywords in _SHORTCOMING_SECTION_HINTS.items():
            if any(kw in text_lower for kw in keywords):
                return section
        return "method"
