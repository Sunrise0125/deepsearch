"""
反馈路由模块：POST /feedback。

为什么存在:
    暴露 HTTP 接口接收用户对搜索结果的反馈，触发 Learning 闭环。
    路由只做参数校验与鉴权，业务逻辑下沉到 FeedbackService。

路由列表:
    POST /feedback  提交反馈（accept/reject），触发权重更新闭环

调用流程:
    HTTP Request → FastAPI 路由 → FeedbackService.submit_feedback()
        → ORM (paper_feedback / feedback_feature_event / user_ranking_weight)

数据库:
    写: paper_feedback INSERT、feedback_feature_event INSERT、user_ranking_weight UPSERT。
    读: paper（校验存在）、ranking_result（抓特征快照）、user_ranking_weight（upsert 查重）。
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.user import User
from app.schemas.feedback import FeedbackRequest, FeedbackResponse, WeightItem
from app.services.feedback_service import FeedbackService

router = APIRouter(prefix="/feedback", tags=["feedback"])


@router.post("", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
def submit_feedback(
    payload: FeedbackRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FeedbackResponse:
    """
    提交论文反馈，触发 Learning 闭环。

    输入:
        paper_id: 反馈对象论文 ID。
        action: accept / reject。
        session_id: 关联搜索会话 ID（可选，用于抓取特征快照）。
        reject_reason: 拒绝原因（reject 时必填）。
            可选: too_old / venue_poor / no_evidence / topic_mismatch / already_known。
        rank_at_feedback: 反馈时排名位置（可选）。
        note: 文字备注（可选）。

    输出:
        FeedbackResponse: 含 feedback_id、feature_event_id、权重变化明细。

    调用流程:
        1. FeedbackService.submit_feedback() 执行"记录 → 快照 → 调权"三步。
        2. reject 命中已知原因时按映射上调对应分项权重。

    数据库:
        写: paper_feedback、feedback_feature_event、user_ranking_weight。
        读: paper、ranking_result、user_ranking_weight。
    """
    svc = FeedbackService(db)
    result = svc.submit_feedback(
        user_id=user.id,
        paper_id=payload.paper_id,
        action=payload.action,
        reject_reason=payload.reject_reason,
        session_id=payload.session_id,
        rank_at_feedback=payload.rank_at_feedback,
        note=payload.note,
    )

    # 论文不存在 → 404
    if result.get("status_code") == 404:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=result.get("error", "paper_not_found"),
        )

    return FeedbackResponse(
        feedback_id=result["feedback_id"],
        action=result["action"],
        feature_event_id=result["feature_event_id"],
        weight_updated=result["weight_updated"],
        weights=[WeightItem(**w) for w in result["weights"]],
        update_reason=result["update_reason"],
    )
