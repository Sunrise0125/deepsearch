"""
用户与登录会话 ORM 模型。

为什么存在:
    ScholarSpace 是多用户系统，需要：
        1. 用户基础信息（user 表）承载注册 / 个人资料；
        2. 登录会话（user_session 表）承载 JWT/Refresh Token 状态，
           实现登录态维持、单点登出、风控审计。

为什么拆成两张表:
    把用户"静态资料"和"动态会话"分离，避免 Session 高频写入影响 user 表查询；
    也方便后续接入 OAuth 第三方登录（一个 user 多条 session）。

谁写入:
    - user: AuthService 注册时插入。
    - user_session: AuthService 登录成功时插入，登出时软删除。

谁读取:
    - AuthService、WorkspaceService 查询 user 信息。
    - AuthMiddleware 解析请求 Token 时查询 user_session。
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import BigInteger, Boolean, DateTime, ForeignKey, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, IdMixin, TimestampMixin


class User(Base, IdMixin, TimestampMixin):
    """
    用户表。

    业务定位:
        承载注册用户的基础资料。一个用户可拥有多个 Workspace，
        一个 Workspace 可被多个用户协作（通过 workspace_member）。
    """

    __tablename__ = "user"

    # 登录账号，唯一。注册时由前端传入，AuthService 校验格式后写入。
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True, comment="登录邮箱，唯一")

    # 用户显示昵称，用于 UI 展示，非唯一。
    name: Mapped[str] = mapped_column(String(64), nullable=False, comment="显示昵称")

    # 加密后的密码哈希（bcrypt/argon2）。AuthService 注册时写入，登录时比对。
    # 明文密码绝不入库。
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False, comment="密码哈希值")

    # 头像 URL，可空。第三方登录时从 OAuth Provider 写入。
    avatar_url: Mapped[Optional[str]] = mapped_column(String(512), nullable=True, comment="头像地址")

    # 用户角色，影响可调用接口范围。
    # 取值: admin / researcher / viewer。默认 researcher。
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="researcher", comment="用户角色")

    # 账号是否可用。管理员禁用用户时置为 False。
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, comment="是否启用")

    # 最近一次登录时间，登录成功后更新。用于风控和活跃度统计。
    last_login_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, comment="最近登录时间"
    )


class UserSession(Base, IdMixin, TimestampMixin):
    """
    用户登录会话表。

    业务定位:
        每次登录创建一条 session 记录，记录 refresh token、设备、IP，
        支持多端登录、远程登出、会话审计。

    写入时机:
        AuthService.login() 成功后写入。
    删除时机:
        - 用户主动登出：置 is_revoked=True（软删除，保留审计）。
        - Token 过期：后台清理任务物理删除。
    """

    __tablename__ = "user_session"

    # 关联用户 ID。建索引便于按用户列出全部会话。
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="所属用户ID",
    )

    # Refresh Token 的哈希值。Access Token 短期有效不落库，
    # Refresh Token 长期有效需落库以便撤销。
    refresh_token_hash: Mapped[str] = mapped_column(
        String(255), nullable=False, index=True, comment="Refresh Token 哈希"
    )

    # 登录设备标识，用于"在哪些设备登录过"展示。
    device: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, comment="登录设备")

    # 登录 IP，用于风控审计。
    ip: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, comment="登录IP")

    # 会话是否已撤销。登出或被踢下线时置 True。
    is_revoked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, comment="是否已撤销")

    # 会话过期时间。超过此时间即使未撤销也视为失效。
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, comment="会话过期时间"
    )
