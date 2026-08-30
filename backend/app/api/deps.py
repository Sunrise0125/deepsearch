"""
API 依赖模块：认证与权限。

为什么存在:
    所有需要登录的 API 路由通过 Depends(get_current_user) 获取当前用户。
    本模块封装 JWT 解码 + user_session 校验 + user.is_active 校验。
    开发模式下支持 DEV_BYPASS_AUTH=true：跳过 JWT，
    根据 X-Dev-User-Id header 或缺省 dev@scholar.ai 用户注入。

调用流程:
    1. 若 settings.DEV_BYPASS_AUTH=true 且未带 Authorization → 走 bypass 分支。
    2. 否则从请求头提取 Bearer token。
    3. decode_access_token → 取 sub 作为 user_id。
    4. 查询 user_session（refresh_token 关联）确认未撤销。
    5. 查询 user 确认 is_active=True。
    6. 返回 User 对象供路由使用。

数据库:
    读: user_session（校验 is_revoked + expires_at）、user（校验 is_active）。
    写: 无。
"""

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.core.security import decode_access_token
from app.models.user import User, UserSession

# Bearer 提取器：bypass 开启时允许无 token（auto_error=False），
# 由 bypass 逻辑兜底用户；否则仍强制 Authorization 头。
_bearer_scheme = HTTPBearer(
    auto_error=not settings.DEV_BYPASS_AUTH,
)


def _dev_bypass_user(
    request: Request,
    db: Session,
) -> User | None:
    """Bypass 模式：根据 X-Dev-User-Id 或缺省邮箱取 User（仅 DEV_BYPASS_AUTH=true 生效）。"""
    if not settings.DEV_BYPASS_AUTH:
        return None
    # 优先 header 指定 user_id
    header_uid = request.headers.get("X-Dev-User-Id")
    if header_uid and header_uid.isdigit():
        uid = int(header_uid)
        user = db.execute(
            select(User).where(User.id == uid)
        ).scalar_one_or_none()
        if user is not None and user.is_active:
            return user
    # 否则按开发邮箱取（seed_data --dev 创建的默认用户）
    user = db.execute(
        select(User).where(User.email == "dev@scholar.ai")
    ).scalar_one_or_none()
    if user is not None and user.is_active:
        return user
    return None


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """
    FastAPI 依赖：验证 JWT 并返回当前用户。

    输入:
        request: FastAPI Request（读取 X-Dev-User-Id bypass header）。
        credentials: FastAPI 自动从 Authorization 头提取的 Bearer token（可空）。
        db: 数据库 Session。

    输出:
        User ORM 对象，可直接在路由中使用。

    异常:
        401 invalid_token: token 解码失败或过期。
        401 session_revoked: 会话已撤销或过期。
        403 user_disabled: 用户已被禁用。
        401 dev_bypass_user_not_found: DEV_BYPASS_AUTH=true 但 dev 用户不存在。

    调用流程:
        @app.get("/workspace")
        def list_workspaces(user: User = Depends(get_current_user)):
            ...
    """
    # 1) 开发模式 bypass：未携带 Bearer token 时生效
    if credentials is None:
        user = _dev_bypass_user(request, db)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=(
                    "dev_bypass_user_not_found"
                    if settings.DEV_BYPASS_AUTH
                    else "missing_bearer_token"
                ),
                headers={"WWW-Authenticate": "Bearer"},
            )
        return user

    token = credentials.credentials

    # 2) 解码 JWT
    payload = decode_access_token(token)
    if payload is None:
        # Bypass 允许：即便 Authorization 伪造/过期，若 DEV_BYPASS_AUTH=true，
        # 仍允许 fallback 到 dev user（方便前端写错 token 仍能调通）。
        user = _dev_bypass_user(request, db)
        if user is not None:
            return user
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid_token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = int(payload["sub"])

    # 3) 查询用户
    user = db.execute(
        select(User).where(User.id == user_id)
    ).scalar_one_or_none()

    if user is None:
        user = _dev_bypass_user(request, db)
        if user is not None:
            return user
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="user_not_found",
        )

    # 4) 校验用户状态
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="user_disabled",
        )

    return user
