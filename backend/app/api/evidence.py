"""
深度证据验证路由模块：POST /search/{session_id}/deep。

为什么存在:
    暴露 HTTP 接口触发对某篇搜索结果论文的深度证据验证。
    路由只做参数校验与鉴权，业务逻辑下沉到 EvidenceWorkflow。

路由列表:
    POST /search/{session_id}/deep  对指定论文跑 RAG 证据验证

调用流程:
    HTTP Request → FastAPI 路由 → EvidenceWorkflow.run()
        → RAG (pdf_parser/section_parser/chunker/embedding/evidence_retriever)
        → EvidenceJudge → ORM (paper_section/chunk/evidence_requirement/evidence/judgement)

数据库:
    读: search_session、paper、paper_section/chunk、paper_asset、workspace_member。
    写: paper_section/chunk、evidence_requirement、paper_evidence、evidence_judgement。
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.search import SearchSession
from app.models.user import User
from app.models.workspace import WorkspaceMember
from app.schemas.evidence import DeepEvidenceRequest, DeepEvidenceResponse, EvidenceItem
from app.services.workspace_service import WorkspaceService
from app.workflows.evidence_workflow import EvidenceWorkflow

router = APIRouter(tags=["evidence"])


@router.post(
    "/search/{session_id}/deep",
    response_model=DeepEvidenceResponse,
    status_code=status.HTTP_200_OK,
)
def deep_evidence(
    session_id: int,
    payload: DeepEvidenceRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeepEvidenceResponse:
    """
    对指定论文执行深度证据验证。

    输入:
        session_id: 路径参数，搜索会话 ID。
        paper_id: 待验证论文 ID。
        requirement_text: 待验证需求（空则取 session.raw_query）。
        expected_chunk_count: 期望召回证据数，默认 5。

    输出:
        DeepEvidenceResponse: 含 verdict（sufficient/partial/insufficient）、
        召回的证据片段列表、章节/chunk 统计、耗时。

    调用流程:
        1. 查 search_session，校验存在。
        2. 校验当前用户是 session.workspace 的成员。
        3. EvidenceWorkflow.run() 执行 RAG 全流程。

    数据库:
        读: search_session、workspace_member。
        写: paper_section/chunk、evidence_requirement、paper_evidence、evidence_judgement。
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
        ws_svc = WorkspaceService(db)
        role = ws_svc.check_membership(session.workspace_id, user.id)
        if role is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="not_workspace_member",
            )
    elif session.user_id is not None and session.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="not_session_owner",
        )

    # 执行证据验证全流程
    workflow = EvidenceWorkflow(db)
    try:
        result = workflow.run(
            session_id=session_id,
            paper_id=payload.paper_id,
            requirement_text=payload.requirement_text,
            expected_chunk_count=payload.expected_chunk_count,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"evidence_workflow_failed: {exc}",
        )

    # 论文不存在
    if result.get("status_code") == 404:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=result.get("error", "not_found"),
        )

    return DeepEvidenceResponse(
        requirement_id=result["requirement_id"],
        session_id=result["session_id"],
        paper_id=result["paper_id"],
        verdict=result["verdict"],
        confidence=result["confidence"],
        rationale=result["rationale"],
        evidences=result["evidences"],
        section_count=result["section_count"],
        chunk_count=result["chunk_count"],
        latency_ms=result["latency_ms"],
    )
