"""
全链路评测指标计算器。

为什么存在:
    把"系统跑过的数据"转化为"可读的质量指标"。
    覆盖搜索、摘要判断、反馈、证据、排序五大维度。

骨架阶段策略（无真实标注集）:
    用用户反馈（accept/reject）作为代理 ground truth:
        - reject_rate_at_k: Top-K 中被 reject 的比例（越低越好）。
        - misjudge_rate: AbstractJudge 判断与用户反馈不一致的比例。
    未来接入真实标注集后，可补 Recall@K / NDCG@K。

调用流程:
    GET /evaluation → MetricsCalculator.calculate() → 全维度指标 dict

数据库:
    读: search_session / search_candidate / abstract_judgement /
        ranking_result / paper_feedback / feedback_feature_event /
        user_ranking_weight / evidence_requirement / evidence_judgement。
    写: 无（纯只读统计）。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.evidence import EvidenceJudgement, EvidenceRequirement
from app.models.learning import (
    FeedbackFeatureEvent,
    PaperFeedback,
    UserRankingWeight,
)
from app.models.search import (
    AbstractJudgement,
    RankingResult,
    SearchCandidate,
    SearchSession,
)

# 默认权重基线（与 UserRankingWeight 模型 default 对齐）
DEFAULT_WEIGHTS = {
    "semantic": 0.50,
    "venue": 0.15,
    "freshness": 0.10,
    "preference": 0.15,
    "citation": 0.05,
    "influential": 0.05,
}

# UserRankingWeight 字段名 → 指标键名
_W_FIELDS = {
    "w_semantic": "semantic",
    "w_venue": "venue",
    "w_freshness": "freshness",
    "w_preference": "preference",
    "w_citation": "citation",
    "w_influential": "influential",
}


class MetricsCalculator:
    """全链路评测指标计算器。"""

    def __init__(self, db: Session):
        self.db = db

    # ==================== 主入口 ====================

    def calculate(self) -> dict:
        """
        计算全维度评测指标。

        输入: 无（从 DB 历史数据统计）。
        输出: dict 含 search / funnel / abstract_judge / feedback /
              evidence / ranking_proxy / weight_drift 七大维度。

        调用流程:
            依次调用各 _calc_* 方法，汇总返回。

        数据库:
            读: search_session / search_candidate / abstract_judgement /
                ranking_result / paper_feedback / user_ranking_weight /
                evidence_requirement / evidence_judgement。
        """
        return {
            "search": self._calc_search_metrics(),
            "funnel": self._calc_funnel_metrics(),
            "abstract_judge": self._calc_abstract_judge_metrics(),
            "feedback": self._calc_feedback_metrics(),
            "evidence": self._calc_evidence_metrics(),
            "ranking_proxy": self._calc_ranking_proxy_metrics(),
            "weight_drift": self._calc_weight_drift_metrics(),
        }

    # ==================== 1. 搜索质量 ====================

    def _calc_search_metrics(self) -> dict:
        """搜索会话级统计：总数 / 成功率 / 平均耗时 / 平均结果数。

        数据库:
            读: search_session（status / total_latency_ms）、ranking_result（final count）。
        """
        sessions = self.db.execute(
            select(SearchSession)
        ).scalars().all()

        total = len(sessions)
        done = sum(1 for s in sessions if s.status == "done")
        failed = sum(1 for s in sessions if s.status == "failed")

        latencies = [s.total_latency_ms for s in sessions if s.total_latency_ms]
        avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

        # 平均最终结果数
        if done > 0:
            done_ids = [s.id for s in sessions if s.status == "done"]
            final_counts = self.db.execute(
                select(func.count(RankingResult.id)).where(
                    RankingResult.session_id.in_(done_ids)
                ).group_by(RankingResult.session_id)
            ).scalars().all()
            avg_final = round(sum(final_counts) / len(final_counts), 1) if final_counts else 0.0
        else:
            avg_final = 0.0

        return {
            "session_count": total,
            "done_count": done,
            "failed_count": failed,
            "success_rate": round(done / total, 4) if total else 0.0,
            "avg_latency_ms": avg_latency,
            "avg_final_count": avg_final,
        }

    # ==================== 2. 漏斗转化率 ====================

    def _calc_funnel_metrics(self) -> dict:
        """搜索漏斗：候选 → 过滤 → 判断 → 排序 各环节转化率。

        数据库:
            读: search_candidate（passed_filter）、abstract_judgement、ranking_result。
        """
        # 只统计 done session
        done_ids = [
            row[0] for row in self.db.execute(
                select(SearchSession.id).where(SearchSession.status == "done")
            ).all()
        ]
        if not done_ids:
            return {
                "avg_candidate_count": 0.0,
                "avg_passed_count": 0.0,
                "avg_judged_count": 0.0,
                "avg_ranked_count": 0.0,
                "filter_rate": 0.0,
                "judge_rate": 0.0,
                "rank_rate": 0.0,
            }

        # 候选总数 / passed 数（按 session 聚合）
        cand_rows = self.db.execute(
            select(
                SearchCandidate.session_id,
                func.count(SearchCandidate.id).label("total"),
                func.sum(SearchCandidate.passed_filter).label("passed"),
            ).where(
                SearchCandidate.session_id.in_(done_ids)
            ).group_by(SearchCandidate.session_id)
        ).all()

        total_cands = sum(r.total for r in cand_rows)
        total_passed = sum(int(r.passed or 0) for r in cand_rows)

        # 判断数
        judge_rows = self.db.execute(
            select(
                AbstractJudgement.session_id,
                func.count(AbstractJudgement.id).label("cnt"),
            ).where(
                AbstractJudgement.session_id.in_(done_ids)
            ).group_by(AbstractJudgement.session_id)
        ).all()
        total_judged = sum(r.cnt for r in judge_rows)

        # 排序数
        ranked_rows = self.db.execute(
            select(
                RankingResult.session_id,
                func.count(RankingResult.id).label("cnt"),
            ).where(
                RankingResult.session_id.in_(done_ids)
            ).group_by(RankingResult.session_id)
        ).all()
        total_ranked = sum(r.cnt for r in ranked_rows)

        n = len(done_ids)
        return {
            "avg_candidate_count": round(total_cands / n, 1) if n else 0.0,
            "avg_passed_count": round(total_passed / n, 1) if n else 0.0,
            "avg_judged_count": round(total_judged / n, 1) if n else 0.0,
            "avg_ranked_count": round(total_ranked / n, 1) if n else 0.0,
            "filter_rate": round(total_passed / total_cands, 4) if total_cands else 0.0,
            "judge_rate": round(total_judged / total_passed, 4) if total_passed else 0.0,
            "rank_rate": round(total_ranked / total_judged, 4) if total_judged else 0.0,
        }

    # ==================== 3. 摘要判断准确率 ====================

    def _calc_abstract_judge_metrics(self) -> dict:
        """摘要判断统计 + 失误率。

        失误率定义:
            judge=YES 但用户 reject → 假正（false_positive）
            judge=NO 但用户 accept → 假负（false_negative）
            misjudge_rate = (fp + fn) / 有反馈覆盖的判断数

        数据库:
            读: abstract_judgement + paper_feedback（join session_id + paper_id）。
        """
        judgements = self.db.execute(
            select(AbstractJudgement)
        ).scalars().all()

        total = len(judgements)
        yes_count = sum(1 for j in judgements if j.result == "YES")
        no_count = sum(1 for j in judgements if j.result == "NO")
        unknown_count = sum(1 for j in judgements if j.result == "UNKNOWN")

        # 失误率：关联 feedback
        # 通过 candidate_id → search_candidate → paper_id + session_id 关联 feedback
        feedbacks = self.db.execute(
            select(PaperFeedback)
        ).scalars().all()
        # key: (session_id, paper_id) → action
        fb_map: dict[tuple[Optional[int], int], str] = {}
        for fb in feedbacks:
            if fb.session_id is not None and fb.paper_id is not None:
                fb_map[(fb.session_id, fb.paper_id)] = fb.action

        # 加载 candidate → (session_id, paper_id) 映射
        candidates = self.db.execute(
            select(SearchCandidate)
        ).scalars().all()
        cand_map: dict[int, tuple[Optional[int], Optional[int]]] = {}
        for c in candidates:
            cand_map[c.id] = (c.session_id, c.paper_id)

        # 统计失误
        fp = 0  # judge=YES but rejected
        fn = 0  # judge=NO but accepted
        covered = 0  # 有反馈覆盖的判断数

        for j in judgements:
            sid_pid = cand_map.get(j.candidate_id)
            if sid_pid is None:
                continue
            sid, pid = sid_pid
            if pid is None:
                continue
            action = fb_map.get((sid, pid))
            if action is None:
                continue
            covered += 1
            if j.result == "YES" and action == "reject":
                fp += 1
            elif j.result == "NO" and action == "accept":
                fn += 1

        misjudge_rate = round((fp + fn) / covered, 4) if covered else None

        return {
            "total_judgements": total,
            "yes_count": yes_count,
            "no_count": no_count,
            "unknown_count": unknown_count,
            "covered_by_feedback": covered,
            "false_positive": fp,
            "false_negative": fn,
            "misjudge_rate": misjudge_rate,
        }

    # ==================== 4. 反馈闭环 ====================

    def _calc_feedback_metrics(self) -> dict:
        """反馈统计：总数 / accept 率 / 拒绝原因分布。

        数据库:
            读: paper_feedback。
        """
        feedbacks = self.db.execute(
            select(PaperFeedback)
        ).scalars().all()

        total = len(feedbacks)
        accept_count = sum(1 for f in feedbacks if f.action == "accept")
        reject_count = sum(1 for f in feedbacks if f.action == "reject")

        # 拒绝原因分布
        reason_counter: Counter = Counter()
        for f in feedbacks:
            if f.action == "reject" and f.reject_reason:
                reason_counter[f.reject_reason] += 1

        return {
            "feedback_count": total,
            "accept_count": accept_count,
            "reject_count": reject_count,
            "accept_rate": round(accept_count / total, 4) if total else 0.0,
            "reject_reason_dist": dict(reason_counter.most_common()),
        }

    # ==================== 5. 证据验证质量 ====================

    def _calc_evidence_metrics(self) -> dict:
        """证据验证统计：会话数 / verdict 分布 / 平均置信度 / 平均耗时。

        数据库:
            读: evidence_requirement + evidence_judgement。
        """
        requirements = self.db.execute(
            select(EvidenceRequirement)
        ).scalars().all()
        judgements = self.db.execute(
            select(EvidenceJudgement)
        ).scalars().all()

        total_req = len(requirements)
        total_judge = len(judgements)

        verdict_counter: Counter = Counter()
        confidences: list[float] = []
        latencies: list[int] = []

        for j in judgements:
            verdict_counter[j.verdict] += 1
            if j.confidence is not None:
                confidences.append(float(j.confidence))
            if j.latency_ms is not None:
                latencies.append(int(j.latency_ms))

        return {
            "requirement_count": total_req,
            "judgement_count": total_judge,
            "verdict_dist": dict(verdict_counter.most_common()),
            "avg_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        }

    # ==================== 6. 排序代理精度 ====================

    def _calc_ranking_proxy_metrics(self) -> dict:
        """排序代理精度：Top-K 中被 reject 的比例（越低越好）。

        代理 Precision@K = 1 - reject_rate_at_k。
        无真实标注集时，用用户 reject 作为负反馈代理。

        数据库:
            读: ranking_result + paper_feedback（join session_id + paper_id）。
        """
        feedbacks = self.db.execute(
            select(PaperFeedback)
        ).scalars().all()
        # key: (session_id, paper_id) → action
        fb_map: dict[tuple[int, int], str] = {}
        for fb in feedbacks:
            if fb.session_id is not None and fb.paper_id is not None:
                fb_map[(fb.session_id, fb.paper_id)] = fb.action

        ranked = self.db.execute(
            select(RankingResult)
        ).scalars().all()

        total_ranked = len(ranked)
        rejected_in_ranked = 0
        covered = 0

        for r in ranked:
            action = fb_map.get((r.session_id, r.paper_id))
            if action is None:
                continue
            covered += 1
            if action == "reject":
                rejected_in_ranked += 1

        reject_rate = round(rejected_in_ranked / covered, 4) if covered else None
        precision_proxy = round(1 - reject_rate, 4) if reject_rate is not None else None

        return {
            "total_ranked": total_ranked,
            "covered_by_feedback": covered,
            "rejected_in_ranked": rejected_in_ranked,
            "reject_rate_at_k": reject_rate,
            "precision_proxy": precision_proxy,
        }

    # ==================== 7. 权重漂移 ====================

    def _calc_weight_drift_metrics(self) -> dict:
        """用户权重漂移：当前权重 vs 默认基线的差异。

        数据库:
            读: user_ranking_weight。
        """
        weights = self.db.execute(
            select(UserRankingWeight)
        ).scalars().all()

        total = len(weights)
        if total == 0:
            return {
                "user_count": 0,
                "avg_weights": {},
                "default_weights": DEFAULT_WEIGHTS,
                "drift": {},
            }

        # 计算各分项平均权重
        avg_weights: dict[str, float] = {}
        drift: dict[str, float] = {}
        for attr, key in _W_FIELDS.items():
            vals = [float(getattr(w, attr)) for w in weights]
            avg_val = round(sum(vals) / len(vals), 4)
            avg_weights[key] = avg_val
            default_val = DEFAULT_WEIGHTS.get(key, 0.0)
            drift[key] = round(avg_val - default_val, 4)

        return {
            "user_count": total,
            "avg_weights": avg_weights,
            "default_weights": DEFAULT_WEIGHTS,
            "drift": drift,
        }
