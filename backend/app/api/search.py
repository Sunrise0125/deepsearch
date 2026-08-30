"""
搜索路由模块：发起搜索、查看历史搜索详情、查看异步精细验证结果。

为什么存在:
    暴露 HTTP 接口供前端发起搜索 + 查询历史搜索结果 + 查看异步精细验证结果。
    所有路由只做参数校验和结果返回，业务逻辑下沉到 SearchWorkflow。

路由列表:
    POST /search                          发起搜索（同步执行 Step1–Step10 + 自动 enqueue deep_verify）
    GET  /search/{session_id}             查询历史搜索会话详情
    GET  /search/{session_id}/deep-results  查看异步精细验证结果列表（用户点击通知后查看）

调用流程:
    HTTP Request → FastAPI 路由 → SearchWorkflow →
        IntentPlanner / QueryPlanner / SourceRouter / CanonicalResolver / AbstractJudge / Ranking
        全流程产物落 search_session 系列表。
    ranked Top-K 中 verdict=NEEDS_FULLTEXT 的论文 → 自动 enqueue deep_verify →
        Worker 异步批量跑 EvidenceWorkflow → 完成后 is_verifying=False + session.status=verification_done
        → 通知用户 → 用户点击 GET /search/{id}/deep-results 查看结果

数据库:
    写: search_session / search_intent / search_requirement / search_query /
        search_candidate / abstract_judgement / ranking_result / paper / paper_source_record。
    读: workspace、workspace_concept/method/topic、user_ranking_weight、
        ranking_result、evidence_requirement、evidence_requirement_judgement、paper_evidence。
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.search import SearchSession, RankingResult
from app.models.user import User
from app.models.workspace import WorkspaceMember
from app.schemas.search import (
    DeepResultsResponse,
    PaperItem,
    SearchResponseItem,
    SearchRequestItem,
    SearchSessionDetail,
    SearchStatsItem,
)
from app.services.workspace_service import WorkspaceService
from app.workflows.search_workflow import SearchWorkflow

router = APIRouter(prefix="/search", tags=["search"])


@router.post("", response_model=SearchResponseItem)
async def search(
    payload: SearchRequestItem,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SearchResponseItem:
    """
    发起搜索（同步执行完整 10 Step 流程）。

    输入:
        workspace_id: 当前工作空间 ID。
        raw_query: 用户原始需求（≥2 字）。
        top_k: 最终返回 Top-K，默认 20。
        year_min/year_max/min_influential_citations/open_access_only: 可选硬过滤。

    输出:
        SearchResponseItem: {
            session: 搜索统计（intent_type、query_count、provider_count、call_count、
                              raw_candidate_count、canonical_count、passed_filter_count、
                              judged_yes_count、final_result_count、total_latency_ms）。
            results: Top-K PaperItem 列表。
        }

    调用流程:
        1. 校验当前用户是 workspace 成员。
        2. SearchWorkflow.run() 执行 Step1–Step10。
        3. 返回 SearchResponseItem。

    数据库:
        写: search_session 系列 + paper / paper_source_record。
        读: workspace_member、workspace、workspace_concept/method/topic、user_ranking_weight。
    """
    # 鉴权：校验 workspace 成员资格
    ws_svc = WorkspaceService(db)
    role = ws_svc.check_membership(payload.workspace_id, user.id)
    if role is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="not_workspace_member",
        )

    # 执行搜索全流程
    workflow = SearchWorkflow(db)
    try:
        response = await workflow.run(
            user_id=user.id,
            workspace_id=payload.workspace_id,
            raw_query=payload.raw_query,
            top_k=payload.top_k,
            year_min=payload.year_min,
            year_max=payload.year_max,
            venues=payload.venues,
            author=payload.author,
            language=payload.language,
            min_influential_citations=payload.min_influential_citations,
            open_access_only=payload.open_access_only,
        )
    except Exception as exc:
        # 工作流内部已落 failed session，这里转 HTTP 500
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"search_workflow_failed: {exc}",
        )

    return response


@router.get("/{session_id}", response_model=SearchSessionDetail)
def get_session(
    session_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SearchSessionDetail:
    """
    查询历史搜索会话详情。

    输入:
        session_id: 路径参数。

    输出:
        SearchSessionDetail 含 session 元信息 + final_result_count。

    调用流程:
        1. 查 search_session。
        2. 校验当前用户是 workspace 成员（避免越权查看他人搜索）。
        3. 统计 ranking_result 行数。

    数据库:
        读: search_session、ranking_result、workspace_member。
    """
    session = db.execute(
        select(SearchSession).where(SearchSession.id == session_id)
    ).scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="session_not_found",
        )

    # 鉴权：校验 workspace 成员资格（session.workspace_id 可能为空时只允许本人查看）
    if session.workspace_id is not None:
        member = db.execute(
            select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == session.workspace_id,
                WorkspaceMember.user_id == user.id,
            )
        ).scalar_one_or_none()
        if member is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="not_workspace_member",
            )
    elif session.user_id is not None and session.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="not_session_owner",
        )

    final_count = db.execute(
        select(RankingResult).where(RankingResult.session_id == session_id)
    ).scalars().all().__len__()

    return SearchSessionDetail(
        id=session.id,
        workspace_id=session.workspace_id,
        user_id=session.user_id,
        raw_query=session.raw_query,
        top_k=session.top_k,
        status=session.status,
        total_latency_ms=session.total_latency_ms,
        final_result_count=final_count,
    )


@router.get(
    "/{session_id}/deep-results",
    response_model=DeepResultsResponse,
)
def get_deep_results(
    session_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeepResultsResponse:
    """
    查看异步精细验证结果列表（用户点击通知后查看）。

    用户明确要求:
        排在 ranking Top-K 中且需要精细验证的论文异步后台开始精细验证模块，
        结束后通知用户，用户点击查看，返回精细论文的列表。

    输入:
        session_id: 路径参数，搜索会话 ID。

    输出:
        DeepResultsResponse:
            - session_status: session 状态（done / verification_done）
            - verifying_count: 仍在异步验证的论文数
            - done_count: 已完成验证的论文数
            - total_needs_fulltext: 总 NEEDS_FULLTEXT 论文数
            - results: 论文卡片列表，含 abstract_* + evidence_* 字段。
              evidence_* 字段在异步验证未完成时为 None。

    调用流程:
        1. 查 search_session，校验存在。
        2. 校验当前用户是 session.workspace 成员。
        3. 查 ranking_result WHERE session_id AND abstract_verdict='NEEDS_FULLTEXT'。
        4. 对每条 ranking_result，左连 evidence_requirement + evidence_judgement 拿证据判断结果。
        5. 拼装 PaperItem（含 abstract_* + evidence_*）。

    数据库:
        读: search_session、ranking_result、paper、evidence_requirement、
            evidence_requirement_judgement、workspace_member。
    """
    # 校验 session 存在
    session = db.execute(
        select(SearchSession).where(SearchSession.id == session_id)
    ).scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="session_not_found",
        )

    # 鉴权：校验 workspace 成员资格
    if session.workspace_id is not None:
        member = db.execute(
            select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == session.workspace_id,
                WorkspaceMember.user_id == user.id,
            )
        ).scalar_one_or_none()
        if member is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="not_workspace_member",
            )
    elif session.user_id is not None and session.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="not_session_owner",
        )

    # 查 NEEDS_FULLTEXT 的 ranking_result 列表
    ranking_rows = db.execute(
        select(RankingResult).where(
            RankingResult.session_id == session_id,
            RankingResult.abstract_verdict == "NEEDS_FULLTEXT",
        ).order_by(RankingResult.rank)
    ).scalars().all()

    # 延迟 import 避免循环依赖
    from app.models.paper import Paper
    from app.models.evidence import EvidenceJudgement, EvidenceRequirement

    verifying_count = 0
    done_count = 0
    results: list[PaperItem] = []

    for rr in ranking_rows:
        paper = db.execute(
            select(Paper).where(Paper.id == rr.paper_id)
        ).scalar_one_or_none()

        # 统计 is_verifying 状态
        if rr.is_verifying:
            verifying_count += 1
        else:
            # is_verifying=False 不代表验证已完成，可能未触发；
            # 通过是否有 evidence_judgement 判断是否真正完成
            done_count_inner = db.execute(
                select(EvidenceJudgement).where(
                    EvidenceJudgement.paper_id == rr.paper_id,
                    EvidenceJudgement.requirement_id.in_(
                        select(EvidenceRequirement.id).where(
                            EvidenceRequirement.session_id == session_id,
                            EvidenceRequirement.paper_id == rr.paper_id,
                        )
                    ),
                )
            ).scalar_one_or_none()
            if done_count_inner is not None:
                done_count += 1

        # 查最新一次 evidence_requirement + judgement（按时间倒序取首条）
        ev_req = db.execute(
            select(EvidenceRequirement).where(
                EvidenceRequirement.session_id == session_id,
                EvidenceRequirement.paper_id == rr.paper_id,
            ).order_by(EvidenceRequirement.id.desc())
        ).scalar_one_or_none()

        ev_judgement: Optional[EvidenceJudgement] = None
        ev_count = 0
        if ev_req is not None:
            ev_judgement = db.execute(
                select(EvidenceJudgement).where(
                    EvidenceJudgement.requirement_id == ev_req.id,
                )
            ).scalar_one_or_none()
            from app.models.evidence import PaperEvidence
            ev_count = db.execute(
                select(PaperEvidence).where(PaperEvidence.requirement_id == ev_req.id)
            ).scalars().all().__len__()

        results.append(PaperItem(
            rank=rr.rank,
            paper_id=rr.paper_id,
            title=paper.title if paper else "",
            abstract=paper.abstract if paper else None,
            year=paper.year if paper else None,
            doi=paper.doi if paper else None,
            venue_name=None,  # ranking_result 未存 venue 展示名，需从 paper.venue_id 反查；省略
            citations=paper.citations if paper else None,
            influential_citations=paper.influential_citations if paper else None,
            open_access=False,  # 同上，ranking_result 未存
            pdf_url=None,
            source_url=None,
            semantic_score=rr.semantic_score,
            venue_score=rr.venue_score,
            freshness_score=rr.freshness_score,
            preference_score=rr.preference_score,
            citation_score=rr.citation_score,
            influential_score=rr.influential_score,
            final_score=rr.final_score,
            primary_source=None,
            source_providers=[],
            # === AbstractJudge 产物 ===
            abstract_verdict=rr.abstract_verdict,
            relevance_analysis=rr.abstract_explanation,
            shortcomings=rr.abstract_shortcomings,
            is_verifying=rr.is_verifying,
            # === 深度证据验证产物 ===
            evidence_verdict=ev_judgement.verdict if ev_judgement else None,
            evidence_confidence=ev_judgement.confidence if ev_judgement else None,
            evidence_rationale=ev_judgement.rationale if ev_judgement else None,
            evidence_count=ev_count if ev_req is not None else None,
        ))

    return DeepResultsResponse(
        session_id=session_id,
        session_status=session.status,
        verifying_count=verifying_count,
        done_count=done_count,
        total_needs_fulltext=len(ranking_rows),
        results=results,
    )
