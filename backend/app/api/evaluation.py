"""
评测路由模块：GET /evaluation。

为什么存在:
    暴露 HTTP 接口一键查看 ScholarSpace 全链路质量指标。
    路由只做鉴权，业务逻辑下沉到 MetricsCalculator。

路由列表:
    GET /evaluation  全链路评测指标（搜索/漏斗/摘要判断/反馈/证据/排序/权重漂移）

调用流程:
    HTTP Request → FastAPI 路由 → MetricsCalculator.calculate() → EvaluationResponse

数据库:
    读: search_session / search_candidate / abstract_judgement / ranking_result /
        paper_feedback / user_ranking_weight / evidence_requirement / evidence_judgement。
    写: 无（纯只读统计）。
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.user import User
from app.evaluation.metrics import MetricsCalculator
from app.schemas.evaluation import EvaluationResponse

router = APIRouter(tags=["evaluation"])


@router.get("/evaluation", response_model=EvaluationResponse)
def get_evaluation(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationResponse:
    """
    获取全链路评测指标。

    输入: 无（从历史数据统计）。

    输出:
        EvaluationResponse: 含七大维度指标:
            - search: 搜索会话级统计（总数/成功率/平均耗时）。
            - funnel: 漏斗转化率（候选→过滤→判断→排序）。
            - abstract_judge: 摘要判断准确率（失误率）。
            - feedback: 反馈闭环（accept率/拒绝原因分布）。
            - evidence: 证据验证质量（verdict分布/平均置信度）。
            - ranking_proxy: 排序代理精度（reject_rate_at_k）。
            - weight_drift: 权重漂移（用户平均 vs 默认基线）。

    调用流程:
        1. MetricsCalculator.calculate() 从历史 ORM 数据统计。
        2. 返回结构化指标。

    数据库:
        读: 全链路只读统计（search_session / search_candidate / abstract_judgement /
            ranking_result / paper_feedback / user_ranking_weight /
            evidence_requirement / evidence_judgement）。
    """
    calc = MetricsCalculator(db)
    result = calc.calculate()
    return EvaluationResponse(**result)
