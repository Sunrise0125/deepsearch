"""
反馈服务：Learning 闭环的核心。

为什么存在:
    把"用户对论文的反馈"转化为"排序权重的个性化更新"。
    这是 ScholarSpace 自学习能力的入口——系统越用越懂用户偏好。

完整闭环（与用户工程规格一致）:
    1. 写 paper_feedback         —— 记录用户对某论文的 accept/reject + 原因。
    2. 写 feedback_feature_event —— 抓取当时的特征快照，形成 (features, label) LTR 训练样本。
    3. 更新 user_ranking_weight  —— 按 reject_reason 把对应分项权重上调一小步（同步）。
    4. enqueue preference_update —— 异步投递偏好学习任务，由 Worker 调
       PreferenceLearner.learn() → _update_user_preference() 写 user_preference
       （venue/year/topic/evidence 四维度）。不在同步路径执行，避免拖慢 /feedback 响应。

权重更新策略（用户明确要求：不让 LLM 改权重，权重来源=初始化默认+反馈统计）:
    每次拒绝按原因映射到一个分项，权重 delta=+0.02，夹到 [0.01, 1.0]。
    Ranking 阶段已按 wsum 归一（final = Σ w·s / Σ w），所以无需强制六项和=1。
    accept 只记录 + 抓快照，不改权重（正样本由 LTR 模型消费，不直接调权）。

拒绝原因 → 分项映射（设计依据：拒绝原因直接指向"用户在意哪个分项"）:
    too_old        → freshness   （嫌旧 → 提升新鲜度权重）
    venue_poor     → venue       （期刊差 → 提升 venue 权重）
    no_evidence     → influential （缺证据 → 倾向有影响力的论文）
    topic_mismatch  → semantic    （跑题 → 提升语义匹配权重）
    already_known   → preference  （已了解 → 强化个性化偏好）

调用流程:
    POST /feedback → FeedbackService.submit_feedback() → ORM
        (paper_feedback / feedback_feature_event / user_ranking_weight)
        → enqueue("preference_update", user_id, feedback_id)  # 异步投递
    Worker → PreferenceLearner.learn() → _update_user_preference() → user_preference

数据库:
    同步路径 读: paper、ranking_result（抓特征快照）、user_ranking_weight（upsert 前查重）。
    同步路径 写: paper_feedback INSERT、feedback_feature_event INSERT、user_ranking_weight UPSERT。
    异步路径 读: paper_feedback、feedback_feature_event、paper、venue_master、evidence_judgement。
    异步路径 写: user_preference（venue/year/topic/evidence 四维度 UPSERT）。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Callable, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.evidence import EvidenceJudgement
from app.models.learning import (
    FeedbackFeatureEvent,
    PaperFeedback,
    UserPreference,
    UserRankingWeight,
)
from app.models.paper import Paper, VenueMaster
from app.models.search import RankingResult

# 拒绝原因 → (分项名, UserRankingWeight 字段名, 权重增量)
# 字段名与 ORM 列对齐，delta 取 0.02：约 50 次同原因拒绝可使该分项权重翻倍，
# 体现"统计驱动"的渐进个性化。
_REASON_TO_FEATURE: dict[str, tuple[str, str, float]] = {
    "too_old": ("freshness", "w_freshness", 0.02),
    "venue_poor": ("venue", "w_venue", 0.02),
    "no_evidence": ("influential", "w_influential", 0.02),
    "topic_mismatch": ("semantic", "w_semantic", 0.02),
    "already_known": ("preference", "w_preference", 0.02),
}

# 权重夹取范围：下界 0.01 避免某分项完全失效，上界 1.0 防止过度放大。
_W_MIN = 0.01
_W_MAX = 1.0


class FeedbackService:
    """反馈处理领域服务。"""

    def __init__(self, db: Session):
        self.db = db

    # ==================== 主入口 ====================

    def submit_feedback(
        self,
        user_id: int,
        paper_id: int,
        action: str,
        reject_reason: Optional[str] = None,
        session_id: Optional[int] = None,
        rank_at_feedback: Optional[int] = None,
        note: Optional[str] = None,
    ) -> dict:
        """
        处理一条反馈，完成"记录 → 快照 → 调权"三步闭环。

        输入:
            user_id: 当前用户 ID。
            paper_id: 反馈对象论文 ID。
            action: accept / reject。
            reject_reason: 拒绝原因（reject 时必填）。
            session_id: 关联搜索会话 ID（用于抓特征快照）。
            rank_at_feedback: 反馈时排名位置。
            note: 文字备注。

        输出:
            dict 含 feedback_id / feature_event_id / weight_updated / weights / update_reason。

        调用流程:
            Step1: 校验论文存在 → 404。
            Step2: 写 paper_feedback。
            Step3: 抓特征快照 → 写 feedback_feature_event。
            Step4: 若 reject 且原因命中映射 → upsert user_ranking_weight。

        数据库:
            读: paper、ranking_result（抓快照）、user_ranking_weight（upsert 查重）。
            写: paper_feedback、feedback_feature_event、user_ranking_weight。
        """
        # ===== Step1: 校验论文存在 =====
        paper = self.db.execute(
            select(Paper).where(Paper.id == paper_id)
        ).scalar_one_or_none()
        if paper is None:
            return {"error": "paper_not_found", "status_code": 404}

        # ===== Step2: 写 paper_feedback =====
        feedback = PaperFeedback(
            user_id=user_id,
            session_id=session_id,
            paper_id=paper_id,
            action=action,
            reject_reason=reject_reason if action == "reject" else None,
            rank_at_feedback=rank_at_feedback,
            note=note,
        )
        self.db.add(feedback)
        self.db.flush()
        feedback_id = feedback.id

        # ===== Step3: 抓特征快照 → 写 feedback_feature_event =====
        features_snapshot = self._capture_features(session_id, paper_id)
        feature_event = FeedbackFeatureEvent(
            feedback_id=feedback_id,
            user_id=user_id,
            paper_id=paper_id,
            label=action,
            features=json.dumps(features_snapshot, ensure_ascii=False),
            consumed=False,
        )
        self.db.add(feature_event)
        self.db.flush()
        feature_event_id = feature_event.id

        # ===== Step4: 权重更新（仅 reject + 已知原因） =====
        weights: list[dict] = []
        update_reason: Optional[str] = None
        weight_updated = False

        if action == "reject" and reject_reason in _REASON_TO_FEATURE:
            feature_name, attr, delta = _REASON_TO_FEATURE[reject_reason]
            before, after = self._bump_weight(user_id, attr, delta, feedback_id)
            weights.append({
                "feature": feature_name,
                "before": round(before, 4),
                "after": round(after, 4),
                "delta": round(after - before, 4),
            })
            update_reason = (
                f"reject_reason={reject_reason} → {feature_name}_weight +{delta}"
            )
            weight_updated = True

        self.db.commit()

        # ===== Step5: 异步触发用户偏好更新（不阻塞 /feedback 响应） =====
        # 投递 preference_update 任务 → Worker → PreferenceLearner.learn()
        # → _update_user_preference() 写 user_preference 四维度。
        # 反馈主流程已 commit，enqueue 失败不影响已落库的反馈记录与权重更新。
        try:
            from app.tasks.worker import enqueue

            enqueue("preference_update", user_id=user_id, feedback_id=feedback_id)
        except Exception as exc:
            print(f"[Feedback] preference_update enqueue 失败: {exc}")

        return {
            "feedback_id": feedback_id,
            "action": action,
            "feature_event_id": feature_event_id,
            "weight_updated": weight_updated,
            "weights": weights,
            "update_reason": update_reason,
            "status_code": 200,
        }

    # ==================== 内部工具 ====================

    def _capture_features(
        self, session_id: Optional[int], paper_id: int
    ) -> dict:
        """抓取特征快照：优先从 ranking_result 取 6 分项，补 paper 静态特征。

        数据库:
            读: ranking_result（按 session_id + paper_id）、paper（补静态特征）。
        """
        snapshot: dict = {"paper_id": paper_id}

        if session_id is not None:
            rr = self.db.execute(
                select(RankingResult).where(
                    RankingResult.session_id == session_id,
                    RankingResult.paper_id == paper_id,
                )
            ).scalar_one_or_none()
            if rr is not None:
                snapshot.update({
                    "semantic_score": rr.semantic_score,
                    "venue_score": rr.venue_score,
                    "freshness_score": rr.freshness_score,
                    "preference_score": rr.preference_score,
                    "citation_score": rr.citation_score,
                    "influential_score": rr.influential_score,
                    "final_score": rr.final_score,
                    "rank": rr.rank,
                })

        # 补静态特征，即使无 session 也能形成可训练样本
        paper = self.db.execute(
            select(Paper).where(Paper.id == paper_id)
        ).scalar_one_or_none()
        if paper is not None:
            snapshot["year"] = paper.year
            snapshot["citations"] = paper.citations
            snapshot["influential_citations"] = paper.influential_citations
            snapshot["doi"] = paper.doi

        return snapshot

    def _bump_weight(
        self, user_id: int, attr: str, delta: float, feedback_id: int
    ) -> tuple[float, float]:
        """对用户某分项权重 +delta，夹到 [_W_MIN, _W_MAX]，返回 (before, after)。

        数据库:
            读: user_ranking_weight（按 user_id 查重）。
            写: user_ranking_weight INSERT 或 UPDATE。
        """
        row = self.db.execute(
            select(UserRankingWeight).where(UserRankingWeight.user_id == user_id)
        ).scalar_one_or_none()

        if row is None:
            # 新用户：用默认权重初始化一行，再施加 delta
            row = UserRankingWeight(user_id=user_id)
            self.db.add(row)
            self.db.flush()

        before = float(getattr(row, attr))
        after = max(_W_MIN, min(_W_MAX, before + delta))
        setattr(row, attr, after)
        row.version = (row.version or 0) + 1
        row.last_feedback_id = feedback_id
        row.updated_at_weight = datetime.now(timezone.utc)
        return before, after

    # ==================== 用户偏好异步更新 ====================

    def _update_user_preference(self, user_id: int, feedback_id: int) -> None:
        """
        读 feedback + paper + evidence_judgement → 写 user_preference 四维度。

        异步入口:
            submit_feedback() 只 enqueue("preference_update")，不直接调用本方法。
            Worker 消费任务 → PreferenceLearner.learn() → 本方法。
            因此本方法在 Worker 进程的独立 DB Session 中执行，并自行 commit。

        四个维度（与 user_preference.dimension 对齐）:
            venue    ← paper.venue_id → venue_master.canonical_name
                       value = JSON {venue_name: count}
            year     ← paper.year（缺失时回退 feedback_feature_event.features.year）
                       value = JSON {min: N, max: M}（区间随反馈扩张）
            topic    ← paper.keywords（JSON 数组）
                       value = JSON {keyword: count}
            evidence ← evidence_judgement.verdict（取该论文最近一条判定）
                       value = JSON {verdict: count}（如 {sufficient: N, partial: N}）

        每个维度 sample_count += 1, last_feedback_id = feedback_id。
        某维度数据缺失（无 venue / 无 keywords / 无 evidence 判定）时静默跳过该维度。

        输入:
            user_id: 反馈所属用户 ID。
            feedback_id: 触发本次偏好更新的反馈 ID。

        输出: 无（副作用：upsert user_preference 多行并 commit）。

        调用流程:
            PreferenceLearner.learn(user_id, feedback_id)
            → _update_user_preference()
            → _upsert_preference() × 4 维度
            → commit

        数据库:
            读: paper_feedback、feedback_feature_event、paper、venue_master、evidence_judgement。
            写: user_preference（venue/year/topic/evidence 四维度 UPSERT）。
        """
        # ===== 读反馈与特征快照 =====
        feedback = self.db.execute(
            select(PaperFeedback).where(PaperFeedback.id == feedback_id)
        ).scalar_one_or_none()
        if feedback is None:
            return
        paper_id = feedback.paper_id

        # feedback_feature_event 携带当时 ranking_result 的特征快照（含 year 等）
        feature_event = self.db.execute(
            select(FeedbackFeatureEvent).where(
                FeedbackFeatureEvent.feedback_id == feedback_id
            )
        ).scalar_one_or_none()
        features_snapshot: dict = {}
        if feature_event is not None and feature_event.features:
            try:
                features_snapshot = json.loads(feature_event.features) or {}
            except (json.JSONDecodeError, TypeError):
                features_snapshot = {}

        # ===== 读论文 =====
        paper = self.db.execute(
            select(Paper).where(Paper.id == paper_id)
        ).scalar_one_or_none()
        if paper is None:
            return

        # ---- venue 维度：paper.venue_id → venue_master.canonical_name ----
        venue_name: Optional[str] = None
        if paper.venue_id is not None:
            venue = self.db.execute(
                select(VenueMaster).where(VenueMaster.id == paper.venue_id)
            ).scalar_one_or_none()
            if venue is not None and venue.canonical_name:
                venue_name = venue.canonical_name
        if venue_name:
            self._upsert_preference(
                user_id, "venue", {venue_name: 1}, feedback_id,
                FeedbackService._merge_counter,
            )

        # ---- year 维度：优先 paper.year，缺失时回退特征快照 ----
        year_val = paper.year
        if year_val is None:
            year_val = features_snapshot.get("year")
        if year_val is not None:
            try:
                year_int = int(year_val)
            except (TypeError, ValueError):
                year_int = None
            if year_int is not None:
                self._upsert_preference(
                    user_id, "year",
                    {"min": year_int, "max": year_int},
                    feedback_id, FeedbackService._merge_year_range,
                )

        # ---- topic 维度：paper.keywords (JSON 数组) ----
        if paper.keywords:
            try:
                kws = json.loads(paper.keywords)
            except (json.JSONDecodeError, TypeError):
                kws = []
            if isinstance(kws, list):
                for kw in kws:
                    if not isinstance(kw, str):
                        continue
                    kw_clean = kw.strip()
                    if not kw_clean:
                        continue
                    self._upsert_preference(
                        user_id, "topic", {kw_clean: 1}, feedback_id,
                        FeedbackService._merge_counter,
                    )

        # ---- evidence 维度：evidence_judgement.verdict（最近一条） ----
        judgement = self.db.execute(
            select(EvidenceJudgement)
            .where(EvidenceJudgement.paper_id == paper_id)
            .order_by(EvidenceJudgement.id.desc())
            .limit(1)
        ).scalar_one_or_none()
        if judgement is not None and judgement.verdict:
            self._upsert_preference(
                user_id, "evidence", {judgement.verdict: 1}, feedback_id,
                FeedbackService._merge_counter,
            )

        self.db.commit()

    def _upsert_preference(
        self,
        user_id: int,
        dimension: str,
        new_value: dict,
        feedback_id: int,
        merge_fn: Callable[[dict, dict], dict],
    ) -> None:
        """
        按 (user_id, dimension) upsert 一条 UserPreference。

        逻辑:
            - 不存在 → INSERT（value=merge({}, new_value), sample_count=1）。
            - 已存在 → 读旧 value JSON，merge 新值后 UPDATE，sample_count += 1。
            - 任意情况 last_feedback_id = feedback_id。

        输入:
            user_id / dimension: 偏好定位键。
            new_value: 本次反馈新增的偏好片段（如 {"NeurIPS": 1}）。
            feedback_id: 触发本次更新的反馈 ID。
            merge_fn: 维度专属的合并函数 (existing_dict, new_dict) -> merged_dict。

        输出: 无（副作用：INSERT 或 UPDATE user_preference）。

        数据库:
            读: user_preference（按 user_id + dimension 查重）。
            写: user_preference INSERT 或 UPDATE。
        """
        row = self.db.execute(
            select(UserPreference).where(
                UserPreference.user_id == user_id,
                UserPreference.dimension == dimension,
            )
        ).scalar_one_or_none()

        if row is None:
            merged = merge_fn({}, new_value)
            row = UserPreference(
                user_id=user_id,
                dimension=dimension,
                value=json.dumps(merged, ensure_ascii=False),
                sample_count=1,
                last_feedback_id=feedback_id,
            )
            self.db.add(row)
        else:
            try:
                existing = json.loads(row.value) if row.value else {}
            except (json.JSONDecodeError, TypeError):
                existing = {}
            if not isinstance(existing, dict):
                existing = {}
            merged = merge_fn(existing, new_value)
            row.value = json.dumps(merged, ensure_ascii=False)
            row.sample_count = (row.sample_count or 0) + 1
            row.last_feedback_id = feedback_id
        self.db.flush()

    # ---- 维度合并策略 ----

    @staticmethod
    def _merge_counter(existing: dict, new: dict) -> dict:
        """
        计数型合并：用于 venue / topic / evidence 维度。

        把 new 中的 key 计数累加到 existing 上，返回新 dict。
        例: existing={"NeurIPS": 2}, new={"NeurIPS": 1} → {"NeurIPS": 3}。
        """
        out = dict(existing)
        for key, cnt in new.items():
            base = out.get(key, 0) or 0
            try:
                out[key] = base + int(cnt)
            except (TypeError, ValueError):
                out[key] = base
        return out

    @staticmethod
    def _merge_year_range(existing: dict, new: dict) -> dict:
        """
        区间型合并：用于 year 维度。

        把 new 的 {min, max} 与 existing 合并，扩张为更大的年份区间。
        例: existing={"min": 2018, "max": 2021}, new={"min": 2020, "max": 2024}
            → {"min": 2018, "max": 2024}。
        """
        out = dict(existing)
        new_min = new.get("min")
        new_max = new.get("max")
        if new_min is not None:
            out["min"] = new_min if "min" not in out else min(out["min"], new_min)
        if new_max is not None:
            out["max"] = new_max if "max" not in out else max(out["max"], new_max)
        return out
