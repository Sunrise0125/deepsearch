"""
评测响应 Pydantic 模型。

为什么存在:
    定义 GET /evaluation 的响应结构，让前端可以结构化展示全链路质量指标。

谁读取:
    - 前端通过 OpenAPI 文档消费。
"""

from typing import Any, Optional

from pydantic import BaseModel, Field


class SearchMetrics(BaseModel):
    """搜索会话级指标。"""
    session_count: int
    done_count: int
    failed_count: int
    success_rate: float
    avg_latency_ms: float
    avg_final_count: float


class FunnelMetrics(BaseModel):
    """搜索漏斗转化指标。"""
    avg_candidate_count: float
    avg_passed_count: float
    avg_judged_count: float
    avg_ranked_count: float
    filter_rate: float
    judge_rate: float
    rank_rate: float


class AbstractJudgeMetrics(BaseModel):
    """摘要判断准确率指标。"""
    total_judgements: int
    yes_count: int
    no_count: int
    unknown_count: int
    covered_by_feedback: int
    false_positive: int
    false_negative: int
    misjudge_rate: Optional[float] = None


class FeedbackMetrics(BaseModel):
    """反馈闭环指标。"""
    feedback_count: int
    accept_count: int
    reject_count: int
    accept_rate: float
    reject_reason_dist: dict[str, int] = Field(default_factory=dict)


class EvidenceMetrics(BaseModel):
    """证据验证质量指标。"""
    requirement_count: int
    judgement_count: int
    verdict_dist: dict[str, int] = Field(default_factory=dict)
    avg_confidence: float
    avg_latency_ms: float


class RankingProxyMetrics(BaseModel):
    """排序代理精度指标。"""
    total_ranked: int
    covered_by_feedback: int
    rejected_in_ranked: int
    reject_rate_at_k: Optional[float] = None
    precision_proxy: Optional[float] = None


class WeightDriftMetrics(BaseModel):
    """权重漂移指标。"""
    user_count: int
    avg_weights: dict[str, float] = Field(default_factory=dict)
    default_weights: dict[str, float] = Field(default_factory=dict)
    drift: dict[str, float] = Field(default_factory=dict)


class EvaluationResponse(BaseModel):
    """全链路评测响应。"""
    search: SearchMetrics
    funnel: FunnelMetrics
    abstract_judge: AbstractJudgeMetrics
    feedback: FeedbackMetrics
    evidence: EvidenceMetrics
    ranking_proxy: RankingProxyMetrics
    weight_drift: WeightDriftMetrics
