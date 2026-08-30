"""
RankingService：6 分项加权排序（含 influential_score + AbstractJudge verdict 驱动）。

用户明确要求的新排序逻辑（合并原 Reranker 职责）:
    AbstractJudge 已输出 verdict + score + explanation + shortcomings，
    RankingService 直接复用 score 作为 semantic_score，不再重复计算 token 命中率。
    verdict 决定打分策略:
        - RELEVANT:       score ∈ [0.7,1.0]，正常加权，进入 Top-K。
        - IRRELEVANT:     score ∈ [0.0,0.2]，final_score 直接给极低负分 -1.0，
                          强制排在所有满足条件的候选之后（等价强制过滤）。
        - NEEDS_FULLTEXT: score ∈ [0.3,0.7]，正常加权但因 score 较低自然排在 RELEVANT 之后；
                          这些论文在 Top-K 内时由 SearchWorkflow 自动 enqueue deep_verify。

6 个分项（与 RankingResult ORM 对齐）:
    1. semantic_score    : 来自 AbstractJudge.score（受 verdict 区间约束）
    2. venue_score       : venue_impact 直接用
    3. freshness_score   : 年份新鲜度，用指数衰减
    4. preference_score  : 用户偏好（骨架阶段若没有 user 偏好则置 None，等价中性）
    5. citation_score    : 总引用数 log1p 归一
    6. influential_score : 有影响力引用数 sqrt 归一（用户要求的核心分项）

最终分:
    - IRRELEVANT: final_score = -1.0（极低负分，强制过滤）
    - 其他: final = Σ w_i × score_i / Σ w_i
      w_i 为用户专属权重（user_ranking_weight 表）或默认权重。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.models.learning import UserRankingWeight
from app.retrieval.schemas import CanonicalResult, RankedPaper, SearchRequest

logger = logging.getLogger(__name__)


# 用户未设置权重时的默认 6 分项权重（学习闭环目标：逐步个性化）
DEFAULT_WEIGHTS = {
    "semantic": 0.22,
    "venue": 0.14,
    "freshness": 0.10,
    "preference": 0.12,
    "citation": 0.16,
    "influential": 0.26,  # 用户强调的核心分项，给最高权重
}

# IRRELEVANT 论文的极低负分（用户明确要求"不符合给极低负分"）。
# 这个值要足够低，确保任何加权后都不会高于其他候选的 0 分；
# 同时是负数，前端可识别"负分=不符合"。
_IRRELEVANT_FINAL_SCORE = -1.0

# Verdict 排序优先级（同分时按 verdict 优先级再排，保证 RELEVANT > NEEDS_FULLTEXT > IRRELEVANT）。
_VERDICT_PRIORITY = {
    "RELEVANT": 0,
    "NEEDS_FULLTEXT": 1,
    "IRRELEVANT": 2,
}


@dataclass
class _RankWeights:
    w_semantic: float = DEFAULT_WEIGHTS["semantic"]
    w_venue: float = DEFAULT_WEIGHTS["venue"]
    w_freshness: float = DEFAULT_WEIGHTS["freshness"]
    w_preference: float = DEFAULT_WEIGHTS["preference"]
    w_citation: float = DEFAULT_WEIGHTS["citation"]
    w_influential: float = DEFAULT_WEIGHTS["influential"]


class RankingService:
    """归一化候选 → RankedPaper 列表（接入 AbstractJudge verdict 驱动）。"""

    def __init__(self, db: Optional[Session] = None, current_year: Optional[int] = None):
        self.db = db
        self._current_year = current_year or datetime.now().year

    # ---------- 权重加载 ----------
    def _load_weights(self, user_id: Optional[int]) -> _RankWeights:
        """
        加载用户专属排序权重，无则用默认权重。

        数据库:
            读: user_ranking_weight WHERE user_id=?。
        """
        if self.db is None or user_id is None:
            return _RankWeights()
        from sqlalchemy import select

        row = self.db.execute(
            select(UserRankingWeight).where(UserRankingWeight.user_id == user_id)
        ).scalar_one_or_none()
        if row is None:
            return _RankWeights()
        return _RankWeights(
            w_semantic=float(row.w_semantic),
            w_venue=float(row.w_venue),
            w_freshness=float(row.w_freshness),
            w_preference=float(row.w_preference),
            w_citation=float(row.w_citation),
            w_influential=float(row.w_influential),
        )

    # ---------- 分项计算 ----------
    @staticmethod
    def _venue_score(c: CanonicalResult) -> Optional[float]:
        """venue 影响力分，夹到 [0,1] 防异常值。"""
        if c.canonical_venue_impact is None:
            return None
        return max(0.0, min(1.0, float(c.canonical_venue_impact)))

    def _freshness_score(self, c: CanonicalResult) -> Optional[float]:
        """时间新鲜度分，指数衰减：当年=1，5年=0.61，10年=0.37，20年=0.14。"""
        if c.canonical_year is None:
            return None
        age = self._current_year - int(c.canonical_year)
        if age < 0:
            age = 0
        return math.exp(-age * 0.1)

    @staticmethod
    def _preference_score(
        c: CanonicalResult, pref_venues: Dict[str, float] | None
    ) -> Optional[float]:
        """骨架阶段：若有 venues 偏好（Learning 闭环设置）则按此打分；否则 None。"""
        if not pref_venues or not c.canonical_venue_name:
            return None
        s = pref_venues.get(c.canonical_venue_name.lower())
        if s is None:
            return None
        return max(0.0, min(1.0, float(s)))

    @staticmethod
    def _citation_score(c: CanonicalResult) -> Optional[float]:
        """log1p(citations) 归一至 [0,1]。以 10000 篇常见顶会引用数为参考。"""
        if c.canonical_citations is None:
            return None
        x = max(0, int(c.canonical_citations))
        denom = math.log(1 + 10000)
        return max(0.0, min(1.0, math.log(1 + x) / denom))

    @staticmethod
    def _influential_score(c: CanonicalResult) -> Optional[float]:
        """有影响力引用：sqrt 归一。500 条 influential = 接近满值。"""
        if c.canonical_influential_citations is None:
            return None
        x = max(0, int(c.canonical_influential_citations))
        denom = math.sqrt(500)
        return max(0.0, min(1.0, math.sqrt(x) / denom))

    # ---------- 硬条件强制过滤 ----------
    @staticmethod
    def _hard_constraint_penalty(c: CanonicalResult, filters: Optional["SearchFilters"]) -> float:
        """
        检查候选论文是否满足硬过滤条件。

        输入:
            c: CanonicalResult 候选论文。
            filters: SearchFilters 硬过滤条件。

        输出:
            0.0: 满足所有硬条件（正常排序）。
            -1.0: 不满足硬条件（打负分，强制过滤）。

        数据库: 无。
        """
        if filters is None:
            return 0.0

        # 年份过滤
        if filters.year_min is not None and c.canonical_year is not None:
            if c.canonical_year < filters.year_min:
                return -1.0
        if filters.year_max is not None and c.canonical_year is not None:
            if c.canonical_year > filters.year_max:
                return -1.0

        # venue 过滤
        if filters.venues:
            lset = {v.lower() for v in filters.venues}
            if c.canonical_venue_name and c.canonical_venue_name.lower() not in lset:
                return -1.0

        # author 过滤
        if filters.author and c.canonical_authors:
            author_lower = filters.author.lower()
            authors_str = " ".join(c.canonical_authors).lower()
            if author_lower not in authors_str:
                return -1.0

        # language 过滤
        if filters.language and c.canonical_language:
            if c.canonical_language != filters.language:
                return -1.0

        # 最低引用数过滤
        if filters.min_citations is not None:
            if c.canonical_citations is None or c.canonical_citations < filters.min_citations:
                return -1.0

        # 最低影响力引用过滤
        if filters.min_influential_citations is not None:
            if c.canonical_influential_citations is None or c.canonical_influential_citations < filters.min_influential_citations:
                return -1.0

        # OA 过滤
        if filters.open_access_only and not c.canonical_open_access:
            return -1.0

        return 0.0

    # ---------- 主入口 ----------
    def rank(
        self,
        canonicals: List[CanonicalResult],
        *,
        request: SearchRequest,
        judgements: Optional[Dict[int, dict]] = None,
    ) -> List[RankedPaper]:
        """
        给一组 CanonicalResult 打分，排序后生成 RankedPaper 列表。

        输入:
            canonicals: 归一化后的候选论文列表。
            request: SearchRequest（含 raw_query / filters / user_id 等）。
            judgements: AbstractJudge 输出字典。
                       key: paper_id（与 CanonicalResult.paper_id 对齐），
                       value: dict 含 verdict / score / explanation / shortcomings。
                       无 judgement 视为 verdict 未定（按 NEEDS_FULLTEXT 处理）。

        输出:
            RankedPaper 列表，按 (verdict 优先级, final_score 降序) 排序。
            每个 RankedPaper 含 abstract_verdict / abstract_explanation /
            abstract_shortcomings / is_verifying 字段，供前端论文卡片展示。

        打分策略:
            1. 硬条件不满足 → final_score = -1.0（强制过滤）。
            2. verdict == IRRELEVANT → final_score = -1.0（用户明确要求"不符合给极低负分"）。
            3. 其他 → semantic_score = AbstractJudge.score，正常 6 分项加权。
               因 NEEDS_FULLTEXT 的 score ∈ [0.3,0.7]，自然低于 RELEVANT 的 [0.7,1.0]。

        数据库:
            读: user_ranking_weight（用户专属排序权重）、user_preference（venue 偏好）。
            写: 无（落表由调用方 SearchWorkflow 负责）。
        """
        if not canonicals:
            return []

        w = self._load_weights(request.user_id)

        # 骨架阶段：偏好只有 venue（可从 user_preference 表加载），若 DB 不可用则为空
        pref_venues: Dict[str, float] | None = None
        if self.db is not None and request.user_id is not None:
            from sqlalchemy import select

            from app.models.learning import UserPreference

            rows = self.db.execute(
                select(UserPreference).where(
                    UserPreference.user_id == request.user_id,
                    UserPreference.dimension == "venue",
                )
            ).scalars()
            import json

            for rp in rows:
                try:
                    pref_venues = json.loads(rp.value)
                except Exception:
                    pref_venues = None
                break

        judged_dict = judgements or {}

        scored: List[tuple[float, str, RankedPaper]] = []
        for c in canonicals:
            paper_id = c.paper_id
            judgement = judged_dict.get(paper_id) if paper_id is not None else None

            # 解析 AbstractJudge 输出
            verdict = judgement.get("verdict") if judgement else None
            judge_score = judgement.get("score") if judgement else None
            explanation = judgement.get("explanation") if judgement else None
            shortcomings = judgement.get("shortcomings") if judgement else None

            # ===== 硬条件强制过滤：不满足打负分（相当于强制过滤） =====
            hard_penalty = self._hard_constraint_penalty(c, request.filters)
            if hard_penalty < 0:
                rp = RankedPaper(
                    rank=0,
                    canonical=c,
                    final_score=hard_penalty,
                    abstract_verdict=verdict,
                    abstract_explanation=explanation,
                    abstract_shortcomings=shortcomings,
                )
                scored.append((hard_penalty, verdict or "IRRELEVANT", rp))
                continue

            # ===== IRRELEVANT 直接给极低负分 =====
            if verdict == "IRRELEVANT":
                rp = RankedPaper(
                    rank=0,
                    canonical=c,
                    semantic_score=judge_score,
                    final_score=_IRRELEVANT_FINAL_SCORE,
                    abstract_verdict=verdict,
                    abstract_explanation=explanation,
                    abstract_shortcomings=shortcomings,
                )
                scored.append((_IRRELEVANT_FINAL_SCORE, verdict, rp))
                continue

            # ===== 正常加权（RELEVANT / NEEDS_FULLTEXT / verdict 缺失） =====
            # semantic_score 用 AbstractJudge.score（替代原 token 命中率启发式）
            sem = judge_score
            ven = self._venue_score(c)
            fre = self._freshness_score(c)
            prf = self._preference_score(c, pref_venues)
            cit = self._citation_score(c)
            inf = self._influential_score(c)

            weighted = 0.0
            wsum = 0.0
            for val, weight in (
                (sem, w.w_semantic),
                (ven, w.w_venue),
                (fre, w.w_freshness),
                (prf, w.w_preference),
                (cit, w.w_citation),
                (inf, w.w_influential),
            ):
                if val is None:
                    continue
                weighted += val * weight
                wsum += weight

            final = (weighted / wsum) if wsum > 0 else 0.0

            rp = RankedPaper(
                rank=0,  # 排序后统一回填
                canonical=c,
                semantic_score=sem,
                venue_score=ven,
                freshness_score=fre,
                preference_score=prf,
                citation_score=cit,
                influential_score=inf,
                final_score=final,
                abstract_verdict=verdict,
                abstract_explanation=explanation,
                abstract_shortcomings=shortcomings,
            )
            # 排序 key: (final_score, verdict_priority)
            scored.append((final, verdict or "NEEDS_FULLTEXT", rp))

        # 排序：
        # 1. 先按 verdict 优先级（RELEVANT=0 < NEEDS_FULLTEXT=1 < IRRELEVANT=2）
        # 2. 同 verdict 内按 final_score 降序
        # 3. 同分按 influential_score 再分（用户强调 influential 重要）
        scored.sort(
            key=lambda kv: (
                _VERDICT_PRIORITY.get(kv[1], 3),  # verdict 优先级（越小越靠前）
                -kv[0],  # final_score 降序
                -(kv[2].influential_score or 0.0),
                -(kv[2].canonical.canonical_citations or 0),
            )
        )
        # 回填 rank
        for idx, (_fs, _vd, rp) in enumerate(scored, start=1):
            rp.rank = idx

        return [rp for _, _, rp in scored]
