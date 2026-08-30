"""
工作空间路由模块：创建、列表、详情、收藏论文。

为什么存在:
    暴露 HTTP 接口供前端管理工作空间。
    所有路由只做参数校验和结果返回，业务逻辑下沉到 WorkspaceService。

路由列表:
    POST   /workspace                  创建工作空间（触发异步知识初始化）
    GET    /workspace                   列出当前用户参与的工作空间
    GET    /workspace/{workspace_id}    获取工作空间详情
    POST   /workspace/{workspace_id}/papers  收藏论文到工作空间

调用流程:
    HTTP Request → FastAPI 路由 → WorkspaceService → ORM (workspace / workspace_member / workspace_library)
    创建后异步: → tasks.jobs.workspace_init_job → WorkspaceInitWorkflow

数据库:
    create:        写 workspace / workspace_member
    list_for_user: 读 workspace_member JOIN workspace
    get:           读 workspace
    add_paper:     写 workspace_library
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.user import User
from app.schemas.workspace import (
    AddPaperRequest,
    CreateWorkspaceRequest,
    WorkspaceListResponse,
    WorkspaceResponse,
)
from app.services.workspace_service import WorkspaceService

router = APIRouter(prefix="/workspace", tags=["workspace"])


@router.post("", response_model=WorkspaceResponse, status_code=status.HTTP_201_CREATED)
def create_workspace(
    payload: CreateWorkspaceRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WorkspaceResponse:
    """
    创建工作空间。

    输入:
        name: 工作空间名称
        description: 研究方向描述（≥10 字）

    输出:
        WorkspaceResponse：含初始 status='initializing'。
        异步 Worker 随后完成知识抽取并切换 status='active'。

    调用流程:
        1. WorkspaceService.create() 写 workspace + workspace_member。
        2. enqueue workspace_init_job → WorkspaceInitWorkflow 异步执行。

    数据库:
        写: workspace INSERT、workspace_member INSERT。
    """
    svc = WorkspaceService(db)
    ws = svc.create(user_id=user.id, name=payload.name, description=payload.description)

    return WorkspaceResponse(
        id=ws.id,
        name=ws.name,
        description=ws.description,
        owner_id=ws.owner_id,
        status=ws.status,
        knowledge_initialized=ws.knowledge_initialized,
        created_at=ws.created_at,
    )


@router.get("", response_model=list[WorkspaceListResponse])
def list_workspaces(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[WorkspaceListResponse]:
    """
    列出当前用户参与的工作空间。

    输入: 通过 Authorization 头识别当前用户。

    输出:
        WorkspaceListResponse 列表，每项含 role（用户在该空间的角色）。

    调用流程:
        get_current_user → WorkspaceService.list_for_user → workspace_member JOIN workspace。

    数据库:
        读: workspace_member JOIN workspace。
    """
    svc = WorkspaceService(db)
    items = svc.list_for_user(user.id)
    return [WorkspaceListResponse(**item) for item in items]


@router.get("/{workspace_id}", response_model=WorkspaceResponse)
def get_workspace(
    workspace_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WorkspaceResponse:
    """
    获取工作空间详情。

    输入:
        workspace_id: 路径参数

    输出:
        WorkspaceResponse 含完整字段。

    调用流程:
        1. 校验当前用户是该工作空间成员（check_membership）。
        2. WorkspaceService.get() 读 workspace。

    数据库:
        读: workspace_member（校验成员）、workspace（取详情）。
    """
    svc = WorkspaceService(db)

    role = svc.check_membership(workspace_id, user.id)
    if role is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="not_workspace_member",
        )

    ws = svc.get(workspace_id)
    if ws is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="workspace_not_found",
        )

    return WorkspaceResponse(
        id=ws.id,
        name=ws.name,
        description=ws.description,
        owner_id=ws.owner_id,
        status=ws.status,
        knowledge_initialized=ws.knowledge_initialized,
        created_at=ws.created_at,
    )


@router.post(
    "/{workspace_id}/papers",
    status_code=status.HTTP_201_CREATED,
)
def add_paper_to_workspace(
    workspace_id: int,
    payload: AddPaperRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """
    收藏论文到工作空间。

    输入:
        workspace_id: 路径参数
        paper_id: 论文 ID
        note: 可选备注

    输出:
        {"added": True/False}，False 表示论文已在该工作空间（幂等）。

    调用流程:
        1. 校验当前用户是工作空间成员（且角色允许写操作）。
        2. WorkspaceService.add_paper() 写 workspace_library。
        3. enqueue knowledge_update_job → 异步增量更新知识。

    数据库:
        读: workspace_member（校验权限）。
        写: workspace_library INSERT（幂等）。
    """
    svc = WorkspaceService(db)

    role = svc.check_membership(workspace_id, user.id)
    if role is None or role == "viewer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="no_write_permission",
        )

    added = svc.add_paper(workspace_id, payload.paper_id, payload.note)
    return {"added": added}
