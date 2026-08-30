"""
认证服务：用户注册、登录、登出。

为什么存在:
    封装用户身份管理的全部业务逻辑，API 层只做参数校验和结果返回。

调用流程:
    API 层 auth.py → AuthService → ORM (user / user_session / user_ranking_weight / workspace / workspace_member)

数据库:
    读: user（查用户）、workspace_member + workspace（加载环境）、user_ranking_weight（加载权重）
    写: user INSERT、user_session INSERT/UPDATE、user_ranking_weight INSERT、user UPDATE last_login_at
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import (
    create_access_token,
    create_refresh_token,
    hash_password,
    hash_token,
    verify_password,
)
from app.models.learning import UserRankingWeight
from app.models.user import User, UserSession
from app.models.workspace import Workspace, WorkspaceMember


class AuthService:
    """认证领域服务。"""

    def __init__(self, db: Session):
        self.db = db

    # ==================== 注册 ====================

    def register(self, email: str, name: str, password: str) -> User:
        """
        用户注册。

        输入:
            email: 唯一邮箱。
            name: 显示昵称。
            password: 明文密码。

        输出:
            创建的 User 对象。

        调用流程:
            1. 检查 email 是否已注册。
            2. 哈希密码。
            3. INSERT user。
            4. INSERT user_ranking_weight（6 项默认权重）。

        数据库:
            读: user（查 email 重复）。
            写: user INSERT、user_ranking_weight INSERT。
        """
        # 查重
        existing = self.db.execute(
            select(User).where(User.email == email)
        ).scalar_one_or_none()
        if existing is not None:
            raise ValueError("email_already_registered")

        # 创建用户
        user = User(
            email=email,
            name=name,
            password_hash=hash_password(password),
            role="researcher",
            is_active=True,
        )
        self.db.add(user)
        self.db.flush()

        # 创建默认排序权重行（6 项，默认值由 ORM 的 default= 提供）
        weights = UserRankingWeight(user_id=user.id)
        self.db.add(weights)

        self.db.commit()
        self.db.refresh(user)
        return user

    # ==================== 登录 ====================

    def login(
        self,
        email: str,
        password: str,
        device: Optional[str] = None,
        ip: Optional[str] = None,
    ) -> dict:
        """
        用户登录。

        输入:
            email: 登录邮箱。
            password: 明文密码。
            device: 可选设备标识。
            ip: 可选登录 IP。

        输出:
            dict: {
                access_token: JWT,
                user: User,
                workspaces: list[Workspace],
                ranking_profile: dict (6 项权重),
            }

        调用流程:
            1. 查 user by email。
            2. verify_password。
            3. 创建 access_token (JWT) + refresh_token。
            4. INSERT user_session (refresh_token_hash)。
            5. UPDATE user.last_login_at。
            6. 加载 workspaces（user → workspace_member → workspace）。
            7. 加载 ranking_profile（user_ranking_weight）。

        数据库:
            读: user、workspace_member + workspace、user_ranking_weight。
            写: user_session INSERT、user UPDATE last_login_at。
        """
        # 1. 查询用户
        user = self.db.execute(
            select(User).where(User.email == email)
        ).scalar_one_or_none()

        if user is None or not verify_password(password, user.password_hash):
            raise ValueError("invalid_credentials")

        if not user.is_active:
            raise PermissionError("user_disabled")

        # 2. 生成令牌
        access_token = create_access_token(user.id, user.role)
        refresh_token = create_refresh_token(user.id)

        # 3. 创建 session
        session = UserSession(
            user_id=user.id,
            refresh_token_hash=hash_token(refresh_token),
            device=device,
            ip=ip,
            is_revoked=False,
            expires_at=datetime.now(timezone.utc) + timedelta(days=30),
        )
        self.db.add(session)

        # 4. 更新 last_login_at
        user.last_login_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(user)

        # 5. 加载用户环境
        workspaces = self._load_workspaces(user.id)
        ranking_profile = self._load_ranking_profile(user.id)

        return {
            "access_token": access_token,
            "user": user,
            "workspaces": workspaces,
            "ranking_profile": ranking_profile,
        }

    # ==================== 登出 ====================

    def logout(self, user_id: int) -> None:
        """
        用户登出：撤销所有有效 session。

        输入:
            user_id: 用户 ID。

        调用流程:
            查 user_session WHERE user_id=? AND is_revoked=False → UPDATE is_revoked=True。

        数据库:
            写: user_session UPDATE is_revoked=True。
        """
        sessions = self.db.execute(
            select(UserSession).where(
                UserSession.user_id == user_id,
                UserSession.is_revoked == False,  # noqa: E712
            )
        ).scalars().all()

        for s in sessions:
            s.is_revoked = True

        self.db.commit()

    # ==================== 工具方法 ====================

    def _load_workspaces(self, user_id: int) -> list[Workspace]:
        """
        加载用户拥有的工作空间列表。

        输入: user_id
        输出: Workspace 列表（通过 workspace_member 关联）。

        数据库:
            读: workspace_member JOIN workspace。
        """
        members = self.db.execute(
            select(Workspace)
            .join(WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id)
            .where(WorkspaceMember.user_id == user_id)
            .order_by(Workspace.updated_at.desc())
        ).scalars().all()
        return list(members)

    def _load_ranking_profile(self, user_id: int) -> dict:
        """
        加载用户排序权重画像。

        输入: user_id
        输出: 6 项权重的 dict，不存在则返回默认值。

        数据库:
            读: user_ranking_weight WHERE user_id=?。
        """
        row = self.db.execute(
            select(UserRankingWeight).where(UserRankingWeight.user_id == user_id)
        ).scalar_one_or_none()

        if row is None:
            # 返回默认权重（与 retrieval/ranking.py DEFAULT_WEIGHTS 对齐）
            return {
                "w_semantic": 0.22,
                "w_venue": 0.14,
                "w_freshness": 0.10,
                "w_preference": 0.12,
                "w_citation": 0.16,
                "w_influential": 0.26,
                "version": 1,
            }

        return {
            "w_semantic": float(row.w_semantic),
            "w_venue": float(row.w_venue),
            "w_freshness": float(row.w_freshness),
            "w_preference": float(row.w_preference),
            "w_citation": float(row.w_citation),
            "w_influential": float(row.w_influential),
            "version": int(row.version),
        }
