"""
EvidenceJudge：证据充分性判断 Agent。

负责人: ScholarSpace Agent 层。
职责: EvidenceRetriever 召回证据片段后，结合【用户原始查询】+【结构化语义需求】
      +【AbstractJudge 给出的 shortcomings】，逐条判断"每条证据是否支持了某个需求点"，
      最终输出 sufficient/partial/insufficient 三档结论 + 每个 shortcoming 的逐条归因，
      供前端展示和 Learning 闭环使用。

为什么存在:
    召回的 Top-K 证据片段只是"语义相似"，并不一定"充分支撑需求"。
    EvidenceJudge 综合考虑:
        - 【用户需求锚点】每个 shortcoming.text / semantic_requirement 是唯一的判断标尺
        - 证据语义 vs 需求描述的语义关系（支持 / 无关 / 提到但未证明）
        - 证据来源章节类型（Method/Results 比 Intro 更可信）
        - 关键证据是否覆盖 shortcoming 列表中的 ALL 条目
    给出结构化判断结论。

设计原则:
    1. 优先调 DeepSeek LLM 做语义判断（接 llm_gateway 模块级单例）。
    2. LLM 未配置或调用失败时，降级到"per-shortcoming × chunk 文本相似度"的规则 mock。
    3. 输出 dict 新增强制字段 per_requirement_verdict（每个 shortcoming 一条归因），
       保证 LLM / mock 两路径输出同构。

调用流程:
    EvidenceWorkflow Step6 → EvidenceJudge.judge(query, evidences,
                                                  shortcomings=...,
                                                  semantic_requirements=...)
        → EvidenceJudgement ORM 落表 + DeepEvidenceResponse 拼装

数据库: 无（纯计算 + LLM 调用；落表由调用方负责）。
"""

from __future__ import annotations

import re
import math
from typing import Optional

from app.agents.llm_gateway import llm
from app.agents.requirement_parser import SemanticRequirement

# 章节类型 → 权重（Method/Experiments/Results 证据更可信）
_SECTION_WEIGHT = {
    "method": 1.5,
    "experiments": 1.3,
    "results": 1.3,
    "evaluation": 1.2,
    "conclusion": 1.0,
    "introduction": 0.8,
    "abstract": 0.7,
    "related_work": 0.6,
    "discussion": 0.9,
    "acknowledgements": 0.3,
}

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


# -------------------- LLM Prompt --------------------

_EVJ_SYSTEM = (
    "你是科研论文证据充分性判断助手。\n"
    "判断原则：以【用户原始查询】+【结构化语义需求（REQx）】+【需要验证的不足点（shortcoming）】"
    "为唯一判断标尺。不要泛化判断「证据多不多」，要严格对每个 shortcoming，逐条检查"
    "是否有证据能直接回答它。"
    "只输出 JSON，不要加代码块或解释。"
)

_EVJ_USER_TEMPLATE = """
【用户原始查询】
{query}

【结构化语义需求点 REQx 列表】
{semantic_reqs_text}

【需要验证的不足点 Shortcomings（每条对应一个 REQx）】
{shortcomings_text}

【召回的证据（每条 chunk 都有 section_type）】
{evidences_text}

判断规则:
1. 逐个对每个 shortcoming 做三档判断:
   - satisfied: 至少一条证据（Results/Method 权重更高）直接回答了该不足点
     （例如 shortcoming 问"给出 DPR vs BM25 实验对比"，证据里出现
     "DPR outperforms BM25 on NQ by +9% Recall@20"这类具体结论）。
   - partial: 证据提到了相关主题，但没有给出明确结论 / 数值 / 消融支撑。
   - unsupported: 没有任何一条证据能回答该 shortcoming（证据都在谈别的事）。
2. 整体 verdict:
   - sufficient: 所有 shortcoming 均为 satisfied（可高置信支持用户核心需求）
     confidence ≥ 0.7
   - partial: 部分 satisfied、部分 partial（或少量 unsupported 但非关键）
     confidence 0.3~0.7
   - insufficient: 关键 shortcoming（req_id 在 high-priority REQx 中）为 unsupported
     confidence < 0.4
3. supporting_chunk_ids 必须来自上文证据的 chunk_id（不允许不存在的 id）。

输出 JSON 严格按以下结构:
{{
  "verdict": "sufficient|partial|insufficient",
  "confidence": 0.0,
  "rationale": "2-3 句，引用具体证据的文本片段和 shortcoming 编号说明判断依据（禁止空话）",
  "key_chunk_ids": [1, 2, 3],
  "missing_conditions": ["shortcoming id 列表：仍未充分回答的 Sx 编号与一句话说明"],
  "page_citations": [
    {{"chunk_id": 1, "page": "Results: page 7", "quote": "证据中最关键的原文片段（≤80字）"}}
  ],
  "per_requirement_verdict": [
    {{
      "req_id": "REQ2",
      "shortcoming_text": "缺少实验对比",
      "verdict": "satisfied",
      "confidence": 0.85,
      "supporting_chunk_ids": [1022, 1038],
      "reason": "引用 chunk#1022 中的具体量化结论 DPR outperforms BM25 by significant margin..."
    }}
  ]
}}

约束:
- per_requirement_verdict 的条目数必须与上面的 shortcomings 数量一致，req_id 完全对应。
- supporting_chunk_ids 里的每个 id 都必须在证据列表中实际出现。
- page_citations 只列真实支持 verdict 的关键 3 条以内证据。
- rationale 必须引用证据中的数字/专有名词/原文句子，禁止"符合需求"这类空话。
"""


class EvidenceJudge:
    """
    证据充分性判断器。

    设计目的:
        给定用户需求 + 一组证据片段（含 chunk_id / text / section_type /
        similarity / location），输出:
            - verdict: sufficient / partial / insufficient
            - confidence: 0~1 置信度
            - rationale: 判断理由
            - key_chunk_ids: 关键证据 chunk_id 列表
            - missing_conditions: 缺失条件列表（哪些需求点没被证据覆盖）
            - page_citations: 页码级依据 [{chunk_id, page, quote}]

    降级策略:
        llm_gateway.llm 为 None（LLM_API_KEY 未配置）或调用异常时，
        退化为基于关键词覆盖率 + 章节加权的启发式 mock。
    """

    def judge(
        self,
        query: str,
        evidences: list[dict],
        *,
        shortcomings: Optional[list[dict]] = None,
        semantic_requirements: Optional[list[SemanticRequirement]] = None,
    ) -> dict:
        """
        综合所有召回证据，判断是否足以支撑每个 shortcoming / 需求点。

        输入:
            query: 用户需求文本。
            evidences: 证据 dict 列表，每条建议含
                chunk_id / text / section_type / similarity / location。
            shortcomings: 可选，来自 AbstractJudge 的结构化不足点
                [{"text": str, "section": str, "req_id": str}]。
                若提供，per_requirement_verdict 数量与之严格一一对应。
                若缺失，自动基于 query + semantic_requirements 合成 1 条 S_ALL。
            semantic_requirements: 可选，用户语义需求列表（供 section 和 verdict 权重、
                以及合成 shortcoming 时使用）。

        输出: dict
            verdict: "sufficient" | "partial" | "insufficient"
            confidence: float (0-1)
            rationale: str（含证据引用）
            key_chunk_ids: list[int]
            missing_conditions: list[str]
            page_citations: list[dict]
            per_requirement_verdict: list[dict]
                每项含: req_id, shortcoming_text, verdict, confidence,
                       supporting_chunk_ids, reason

        调用流程:
            1. LLM 可用 → 调 chat_json 让 DeepSeek 逐条对 shortcoming 归因。
            2. 否则或 LLM 异常 → 降级到 _judge_mock 启发式判断。

        数据库: 无。
        """
        # ---------- 预处理：合成 shortcoming 结构 ----------
        # 若未传 semantic_requirements，补空 list
        sem_reqs = list(semantic_requirements) if semantic_requirements else []
        # 给无 req_id 的自动补 REQn
        for i, sr in enumerate(sem_reqs):
            if not getattr(sr, "req_id", None):
                sr.req_id = f"REQ{i + 1}"

        effective_shortcomings: list[dict] = []
        if shortcomings:
            for i, sh in enumerate(shortcomings, start=1):
                req_id = sh.get("req_id")
                if not req_id:
                    req_id = f"REQ{i}"
                effective_shortcomings.append({
                    "idx": i,
                    "label": f"S{i}",
                    "text": sh.get("text", ""),
                    "section": sh.get("section", "method"),
                    "req_id": req_id,
                })
        else:
            # 无 shortcoming：合成一条"整体需求满足性"检查项
            effective_shortcomings.append({
                "idx": 1,
                "label": "S1",
                "text": f"证据是否直接回答用户查询: {query}",
                "section": "results",
                "req_id": "REQ_ALL",
            })

        if llm is not None:
            try:
                out = self._judge_with_llm(
                    query, evidences, effective_shortcomings, sem_reqs,
                )
            except Exception as exc:
                # LLM 调用失败时降级到 mock，保证主流程不中断
                out = self._judge_mock(
                    query, evidences, effective_shortcomings, sem_reqs,
                )
                out["rationale"] = f"[LLM 降级] {exc}: {out['rationale']}"[:200]
        else:
            out = self._judge_mock(
                query, evidences, effective_shortcomings, sem_reqs,
            )

        # 通用安全：引用的 chunk_id 必须实际存在于 evidences 中
        valid = {int(e["chunk_id"]) for e in evidences if isinstance(e, dict) and e.get("chunk_id") is not None}
        out["key_chunk_ids"] = [c for c in out.get("key_chunk_ids", []) if c in valid]
        for pc in out.get("page_citations", []) or []:
            if pc.get("chunk_id") and pc["chunk_id"] not in valid:
                pc["chunk_id"] = 0
        for prv in out.get("per_requirement_verdict", []) or []:
            prv["supporting_chunk_ids"] = [
                c for c in prv.get("supporting_chunk_ids", []) if c in valid
            ]

        return out

    # ==================== LLM 路径 ====================

    def _judge_with_llm(
        self,
        query: str,
        evidences: list[dict],
        shortcomings: list[dict],
        semantic_requirements: list[SemanticRequirement],
    ) -> dict:
        """
        调 DeepSeek LLM 做 per-shortcoming 归因判断。
        """
        if not evidences:
            return self._build_empty_with_prv(
                verdict="insufficient",
                confidence=0.0,
                rationale="no_evidence_retrieved",
                shortcomings=shortcomings,
            )

        # 拼接 semantic_requirements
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
            "\n".join(req_lines) if req_lines else "  (无结构化语义需求，以 shortcomings 为准)"
        )

        # 拼接 shortcomings（带 S 编号与 req_id 对应关系）
        sh_lines: list[str] = []
        for sh in shortcomings:
            sh_lines.append(
                f"  [{sh['label']}] 对应 REQ={sh['req_id']} section={sh['section']}\n"
                f"      不足点描述: {sh['text']}"
            )
        shortcomings_text = "\n".join(sh_lines)

        # 拼接证据（section_type / chunk_id / location + 截断文本）
        ev_lines: list[str] = []
        for i, e in enumerate(evidences, start=1):
            ev_lines.append(self._format_evidence_for_prompt(e))
        evidences_text = "\n\n".join(ev_lines)

        user = _EVJ_USER_TEMPLATE.format(
            query=query or "(无)",
            semantic_reqs_text=semantic_reqs_text,
            shortcomings_text=shortcomings_text,
            evidences_text=evidences_text,
        )
        messages = [{"role": "user", "content": user}]
        result = llm.chat_json(messages, system=_EVJ_SYSTEM, temperature=0.1)

        return self._normalize_result(result, evidences, shortcomings, semantic_requirements)

    # ==================== Mock 降级路径（per-shortcoming × chunk 相似度） ====================

    def _judge_mock(
        self,
        query: str,
        evidences: list[dict],
        shortcomings: list[dict],
        semantic_requirements: list[SemanticRequirement],
    ) -> dict:
        """
        降级 mock：对每个 shortcoming，计算其描述关键词 vs 证据文本的加权相似度。

        算法:
            对每个 shortcoming S:
                tokens(S) = 所有 ≥ 2 char 英文/数字 token + shortcoming.text 分词
                对每条证据 E:
                    coverage = |tokens(S) ∩ tokens(E)| / |tokens(S)|
                    score = coverage × section_weight(E.section_type)
                取 Top-2 证据的加权平均分作为 S 的总得分。

                S 得分 ≥ 0.45 → satisfied
                ≥ 0.20 → partial
                否则 unsupported

        整体 verdict:
            所有 shortcoming satisfied → sufficient
            任一 high-priority shortcoming unsupported → insufficient
            其余 → partial
        """
        if not evidences:
            return self._build_empty_with_prv(
                verdict="insufficient",
                confidence=0.0,
                rationale="no_evidence_retrieved",
                shortcomings=shortcomings,
            )

        req_id_to_priority: dict[str, str] = {
            sr.req_id: (getattr(sr, "priority", "medium") or "medium")
            for sr in semantic_requirements
        }

        per_prv: list[dict] = []
        all_satisfied = True
        any_high_unsupported = False

        for sh in shortcomings:
            # 收集判断 tokens：shortcoming.text 分词 + 对应 semantic_requirement 的关键词
            sh_tokens = [t.lower() for t in _TOKEN_RE.findall(sh["text"] or "") if len(t) >= 2]
            sr = next((x for x in semantic_requirements if x.req_id == sh["req_id"]), None)
            if sr:
                for k in sr.keywords or []:
                    k_lower = k.lower()
                    if k_lower not in sh_tokens and len(k) >= 2:
                        sh_tokens.append(k_lower)
            # query 关键词也加入（作为锚点）
            for qk in _TOKEN_RE.findall(query or ""):
                if len(qk) >= 2 and qk.lower() not in sh_tokens:
                    sh_tokens.append(qk.lower())

            if not sh_tokens:
                # 无法构成判断，判 partial
                per_prv.append({
                    "req_id": sh["req_id"],
                    "shortcoming_text": sh["text"],
                    "verdict": "partial",
                    "confidence": 0.3,
                    "supporting_chunk_ids": [],
                    "reason": "shortcoming 描述无有效词元，无法精确判定（mock partial）",
                })
                all_satisfied = False
                continue

            # 对每条证据打分
            scored: list[tuple[float, dict]] = []
            for e in evidences:
                sec = (e.get("section_type") or "").lower()
                w = _SECTION_WEIGHT.get(sec, 1.0)
                text_lower = ((e.get("text") or "") + " " + (e.get("location") or "")).lower()
                hit = sum(1 for tok in sh_tokens if tok in text_lower)
                coverage = hit / len(sh_tokens)
                score = coverage * w
                scored.append((score, e))

            scored.sort(key=lambda x: x[0], reverse=True)
            top2 = scored[:2]
            avg = sum(s for s, _ in top2) / len(top2)

            # 置信度 + supporting_chunk_ids
            supporting = [
                int(e["chunk_id"]) for s, e in top2
                if s > 0.1 and isinstance(e.get("chunk_id"), int)
            ]
            conf = round(min(1.0, avg / 0.45 if avg > 0 else 0.0), 4)

            if avg >= 0.45:
                verdict = "satisfied"
                reason = (
                    f"mock规则命中Top2证据平均{avg:.2f} ≥ 0.45 satisfied，"
                    f"sh_tokens={len(sh_tokens)} 关键chunk_ids={supporting}"
                )
            elif avg >= 0.2:
                verdict = "partial"
                reason = (
                    f"mock规则命中Top2平均{avg:.2f} 介于0.2~0.45 partial；"
                    f"细节不足，需增加证据或原文。chunk_ids={supporting}"
                )
                all_satisfied = False
            else:
                verdict = "unsupported"
                reason = (
                    f"mock规则命中Top2平均{avg:.2f} < 0.2 unsupported；"
                    f"sh_tokens={sh_tokens[:10]} 在所有证据中几乎未出现。"
                )
                all_satisfied = False
                if req_id_to_priority.get(sh["req_id"], "medium") == "high":
                    any_high_unsupported = True

            per_prv.append({
                "req_id": sh["req_id"],
                "shortcoming_text": sh["text"],
                "verdict": verdict,
                "confidence": conf,
                "supporting_chunk_ids": supporting,
                "reason": reason,
            })

        # 综合 verdict
        if all_satisfied:
            verdict = "sufficient"
            base_conf = min(1.0, sum(p["confidence"] for p in per_prv) / len(per_prv) + 0.1)
        elif any_high_unsupported:
            verdict = "insufficient"
            base_conf = sum(p["confidence"] for p in per_prv) / len(per_prv) * 0.7
        else:
            verdict = "partial"
            base_conf = sum(p["confidence"] for p in per_prv) / len(per_prv)
        confidence = round(max(0.0, min(1.0, base_conf)), 4)

        # Rationale: 每条 shortcoming 总结一句话
        parts = []
        for p, sh in zip(per_prv, shortcomings):
            parts.append(
                f"{sh['label']}({p['req_id']}, {sh['section']})→{p['verdict']}(cf={p['confidence']:.2f})"
            )
        rationale = f"mock规则({verdict}): " + "; ".join(parts)

        # missing_conditions = 非 satisfied 的 label + text
        missing: list[str] = []
        for p, sh in zip(per_prv, shortcomings):
            if p["verdict"] != "satisfied":
                missing.append(f"{sh['label']} {p['verdict']}: {sh['text'][:80]}")

        # key_chunk_ids & page_citations
        all_supporting: list[int] = []
        for p in per_prv:
            for cid in p["supporting_chunk_ids"]:
                if cid not in all_supporting:
                    all_supporting.append(cid)
        key_ids = all_supporting[:5]

        # page_citations: 取 satisfied 的每个 prv 的第一个支持证据
        pcs: list[dict] = []
        ev_by_id = {int(e["chunk_id"]): e for e in evidences if isinstance(e, dict) and e.get("chunk_id") is not None}
        for p in per_prv:
            if p["verdict"] != "satisfied":
                continue
            for cid in p["supporting_chunk_ids"]:
                e = ev_by_id.get(cid)
                if e:
                    pcs.append({
                        "chunk_id": cid,
                        "page": e.get("location"),
                        "quote": (e.get("text") or "")[:80],
                    })
                    break
            if len(pcs) >= 3:
                break

        return {
            "verdict": verdict,
            "confidence": confidence,
            "rationale": rationale,
            "key_chunk_ids": key_ids,
            "missing_conditions": missing,
            "page_citations": pcs,
            "per_requirement_verdict": per_prv,
        }

    # ==================== Helpers ====================

    @staticmethod
    def _build_empty_with_prv(
        *,
        verdict: str,
        confidence: float,
        rationale: str,
        shortcomings: list[dict],
    ) -> dict:
        """空结果带 per_requirement_verdict 结构。"""
        prv = []
        for sh in shortcomings:
            prv.append({
                "req_id": sh["req_id"],
                "shortcoming_text": sh["text"],
                "verdict": "unsupported",
                "confidence": 0.0,
                "supporting_chunk_ids": [],
                "reason": rationale,
            })
        return {
            "verdict": verdict,
            "confidence": round(max(0.0, min(1.0, confidence)), 4),
            "rationale": rationale,
            "key_chunk_ids": [],
            "missing_conditions": [
                f"{sh['label']}: {sh['text'][:80]}" for sh in shortcomings
            ],
            "page_citations": [],
            "per_requirement_verdict": prv,
        }

    @staticmethod
    def _normalize_result(
        result: dict,
        evidences: list[dict],
        shortcomings: list[dict],
        semantic_requirements: list[SemanticRequirement],
    ) -> dict:
        """
        把 LLM 返回的结果标准化为和 mock 完全同构的输出。

        关键约束:
            1. per_requirement_verdict 的数量与 req_id 必须完全对齐全 shortcomings。
            2. 所有 chunk_id 引用必须在 evidences 中存在（否则丢弃 / 置 0）。
            3. verdict / confidence / per-prv verdict / per-prv confidence 都要 clamp。
        """
        valid_chunk_ids = {
            int(e["chunk_id"]) for e in evidences
            if isinstance(e, dict) and e.get("chunk_id") is not None
        }
        req_id_to_priority = {
            sr.req_id: (getattr(sr, "priority", "medium") or "medium")
            for sr in semantic_requirements
        }

        # ---- verdict ----
        verdict = str(result.get("verdict", "partial")).strip().lower()
        if verdict not in {"sufficient", "partial", "insufficient"}:
            verdict = "partial"

        # ---- confidence ----
        try:
            confidence = float(result.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = round(max(0.0, min(1.0, confidence)), 4)

        # ---- rationale ----
        rationale = str(result.get("rationale") or "llm_no_rationale").strip()

        # ---- key_chunk_ids ----
        key_chunk_ids: list[int] = []
        for cid in result.get("key_chunk_ids", []) or []:
            try:
                c = int(cid)
            except (TypeError, ValueError):
                continue
            if c in valid_chunk_ids and c not in key_chunk_ids:
                key_chunk_ids.append(c)

        # ---- missing_conditions ----
        missing: list[str] = []
        for m in result.get("missing_conditions", []) or []:
            if m is None:
                continue
            missing.append(str(m))

        # ---- page_citations ----
        pcs: list[dict] = []
        for pc in result.get("page_citations", []) or []:
            if not isinstance(pc, dict):
                continue
            try:
                cid = int(pc.get("chunk_id") or 0)
            except (TypeError, ValueError):
                cid = 0
            pcs.append({
                "chunk_id": cid if cid in valid_chunk_ids else 0,
                "page": pc.get("page"),
                "quote": str(pc.get("quote", ""))[:100],
            })

        # ---- per_requirement_verdict：按 shortcomings 补齐/修正 ----
        prv_raw = result.get("per_requirement_verdict", []) or []
        prv_by_req: dict[str, dict] = {}
        if isinstance(prv_raw, list):
            for p in prv_raw:
                if not isinstance(p, dict):
                    continue
                rid = str(p.get("req_id") or "").strip()
                if rid:
                    prv_by_req[rid] = p
                else:
                    # 没有 req_id，按 shortcoming_text 匹配
                    st = str(p.get("shortcoming_text") or "").strip()
                    for sh in shortcomings:
                        if sh["text"] and sh["text"][:30] in st:
                            prv_by_req[sh["req_id"]] = p
                            break

        prv_final: list[dict] = []
        any_unsupported_high = False
        all_satisfied = True
        for sh in shortcomings:
            p = prv_by_req.get(sh["req_id"], {})
            v = str(p.get("verdict", "partial")).strip().lower()
            if v not in {"satisfied", "partial", "unsupported"}:
                v = "partial"
            try:
                c = float(p.get("confidence", 0.5))
            except (TypeError, ValueError):
                c = 0.5
            c = round(max(0.0, min(1.0, c)), 4)
            support: list[int] = []
            for cid in p.get("supporting_chunk_ids", []) or []:
                try:
                    ic = int(cid)
                except (TypeError, ValueError):
                    continue
                if ic in valid_chunk_ids and ic not in support:
                    support.append(ic)
            reason = str(p.get("reason") or f"llm未给理由（{v}）").strip()[:200]

            prv_final.append({
                "req_id": sh["req_id"],
                "shortcoming_text": sh["text"],
                "verdict": v,
                "confidence": c,
                "supporting_chunk_ids": support,
                "reason": reason,
            })
            if v != "satisfied":
                all_satisfied = False
            if v == "unsupported" and req_id_to_priority.get(sh["req_id"], "medium") == "high":
                any_unsupported_high = True

        # ---- 全局 verdict 兜底：防止 LLM 给 verdict 与 per-prv 逻辑冲突 ----
        if all_satisfied and verdict == "insufficient":
            verdict = "partial"
        if any_unsupported_high and verdict == "sufficient":
            verdict = "partial"
        if all_satisfied:
            verdict = "sufficient"

    @staticmethod
    def _format_evidence_for_prompt(ev: dict) -> str:
        """把单条证据格式化为 prompt 片段。"""
        chunk_id = ev.get("chunk_id")
        section_type = ev.get("section_type")
        similarity = ev.get("similarity")
        location = ev.get("location")
        text = (ev.get("text") or "")[:500]
        sim_str = f"{float(similarity):.3f}" if similarity is not None else "n/a"
        return (
            f"[Chunk#{chunk_id}] (section={section_type}, "
            f"sim={sim_str}, location={location}):\n{text}"
        )

    @staticmethod
    def _safe_int(value) -> int:
        """安全转 int（向后兼容，保留防止外部依赖）。"""
        if value is None:
            return 0
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

