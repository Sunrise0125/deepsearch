"""
认证路由模块：登录、注册、登出。

为什么存在:
    暴露 HTTP 接口供前端完成用户身份管理。
    所有路由只做参数校验和结果返回，业务逻辑下沉到 AuthService。

路由列表:
    POST /auth/register  注册新用户
    POST /auth/login     登录获取 access_token
    POST /auth/logout    登出撤销会话

调用流程:
    HTTP Request → FastAPI 路由 → AuthService → ORM (user / user_session / user_ranking_weight)
    登录响应需返回: user + workspaces + ranking_profile（按工程规格要求）

数据库:
    register: 写 user / user_ranking_weight
    login:    写 user_session, 读 user / workspace / user_ranking_weight
    logout:   写 user_session.is_revoked=True
"""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.user import User
from app.schemas.user import (
    LoginRequest,
    LoginResponse,
    RegisterRequest,
    RankingProfile,
    UserBrief,
    WorkspaceBrief,
)
from app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=LoginResponse, status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> LoginResponse:
    """
    注册新用户并直接登录返回 token。

    输入:
        email: 唯一邮箱
        name: 昵称
        password: 明文密码（≥6 位）

    输出:
        与 /auth/login 一致的 LoginResponse（含 access_token、用户、workspace 空、ranking 默认）

    调用流程:
        1. AuthService.register() 写 user + user_ranking_weight。
        2. AuthService.login() 写 user_session 并返回令牌。

    数据库:
        写: user INSERT、user_ranking_weight INSERT、user_session INSERT、user UPDATE last_login_at。
        读: user（查重）、workspace / user_ranking_weight（login 内加载）。
    """
    svc = AuthService(db)
    try:
        svc.register(payload.email, payload.name, payload.password)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )

    # 注册成功后直接登录，返回令牌 + 用户环境
    ip = request.client.host if request.client else None
    result = svc.login(payload.email, payload.password, device="register", ip=ip)

    return _build_login_response(result)


@router.post("/login", response_model=LoginResponse)
def login(
    payload: LoginRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> LoginResponse:
    """
    用户登录。

    输入:
        email: 登录邮箱
        password: 明文密码

    输出:
        access_token: JWT（2h 有效）
        user: 用户基本信息
        workspaces: 用户参与的工作空间列表
        ranking_profile: 用户专属排序权重画像

    调用流程:
        AuthService.login() → 校验密码 → 创建 session → 加载 workspace + ranking_profile。

    数据库:
        读: user、workspace_member + workspace、user_ranking_weight。
        写: user_session INSERT、user UPDATE last_login_at。
    """
    svc = AuthService(db)
    ip = request.client.host if request.client else None

    try:
        result = svc.login(payload.email, payload.password, device="web", ip=ip)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        )

    return _build_login_response(result)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """
    用户登出：撤销当前用户所有有效 session。

    输入: 通过 Authorization 头携带 access_token。

    调用流程:
        get_current_user 校验令牌 → AuthService.logout() → UPDATE user_session.is_revoked=True。

    数据库:
        写: user_session UPDATE is_revoked=True。
    """
    svc = AuthService(db)
    svc.logout(user.id)


# ==================== 内部工具 ====================

def _build_login_response(result: dict) -> LoginResponse:
    """
    组装登录响应。

    输入:
        AuthService.login 返回的 dict（含 access_token / user / workspaces / ranking_profile）。

    输出:
        LoginResponse Pydantic 模型。

    调用流程:
        register/login 调用本函数完成最终响应构造。

    数据库:
        无（仅做 ORM → Pydantic 转换）。
    """
    user: User = result["user"]
    workspaces = result.get("workspaces", [])
    ranking_profile = result.get("ranking_profile", {})

    return LoginResponse(
        access_token=result["access_token"],
        token_type="bearer",
        user=UserBrief(
            id=user.id,
            email=user.email,
            name=user.name,
            role=user.role,
            avatar_url=user.avatar_url,
        ),
        workspaces=[
            WorkspaceBrief(
                id=ws.id,
                name=ws.name,
                status=ws.status,
                knowledge_initialized=ws.knowledge_initialized,
            )
            for ws in workspaces
        ],
        ranking_profile=RankingProfile(**ranking_profile),
    )
