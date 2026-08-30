"""
反馈闭环 Pydantic 模型。

为什么存在:
    定义 POST /feedback 的请求/响应结构，解耦外部 API 与内部 ORM。
    反馈闭环是 ScholarSpace 自学习能力的入口：用户对搜索结果打 accept/reject，
    系统据此更新该用户的排序权重，让排序越用越懂用户。

谁写入:
    - API 层 feedback.py 接收请求时校验。
    - FeedbackService 组装响应时构造。

谁读取:
    - 前端通过 OpenAPI 文档消费。
"""

from typing import Optional

from pydantic import BaseModel, Field, model_validator


# 允许的拒绝原因（与 PaperFeedback.reject_reason 对齐）
REJECT_REASONS = {
    "too_old",        # 太老
    "venue_poor",     # 期刊不合适
    "no_evidence",    # 证据不足
    "topic_mismatch",  # 主题不符
    "already_known",  # 已了解
}


class FeedbackRequest(BaseModel):
    """反馈请求。

    输入:
        paper_id: 反馈对象论文 ID。
        action: 反馈动作 accept / reject。
        session_id: 关联搜索会话 ID（可选，用于抓取特征快照）。
        reject_reason: 拒绝原因（action=reject 时必填）。
            可选值: too_old / venue_poor / no_evidence / topic_mismatch / already_known。
        rank_at_feedback: 反馈时该论文的排名位置（可选，供 LTR 计算 NDCG）。
        note: 用户文字备注（可选）。
    """

    paper_id: int = Field(..., description="论文ID")
    action: str = Field(..., pattern="^(accept|reject)$", description="反馈动作")
    session_id: Optional[int] = Field(None, description="关联搜索会话ID")
    reject_reason: Optional[str] = Field(None, description="拒绝原因")
    rank_at_feedback: Optional[int] = Field(None, ge=1, description="反馈时排名")
    note: Optional[str] = Field(None, max_length=1024, description="备注")

    @model_validator(mode="after")
    def _check_reason(self) -> "FeedbackRequest":
        """reject 必须带 reason，且 reason 必须在白名单内。"""
        if self.action == "reject":
            if not self.reject_reason:
                raise ValueError("reject 动作必须提供 reject_reason")
            if self.reject_reason not in REJECT_REASONS:
                raise ValueError(
                    f"reject_reason 非法，可选: {sorted(REJECT_REASONS)}"
                )
        return self


class WeightItem(BaseModel):
    """单个权重项（反馈后变化展示）。"""
    feature: str
    before: float
    after: float
    delta: float


class FeedbackResponse(BaseModel):
    """反馈响应。

    输出:
        feedback_id: 写入的 paper_feedback.id。
        action: 回显动作。
        feature_event_id: feedback_feature_event.id（特征快照，供 LTR 训练）。
        weight_updated: 是否触发了权重更新（accept 不更新，reject 按原因更新）。
        weights: 权重变化明细（仅 weight_updated=True 时有内容）。
        update_reason: 权重更新原因描述。
    """
    feedback_id: int
    action: str
    feature_event_id: Optional[int] = None
    weight_updated: bool = False
    weights: list[WeightItem] = Field(default_factory=list)
    update_reason: Optional[str] = None
