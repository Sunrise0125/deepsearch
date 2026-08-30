"""
用户与认证 Pydantic 模型。

为什么存在:
    API 层需要统一的请求/响应结构，与 ORM 解耦。
    本模块定义登录、注册、用户信息、排序权重的 Pydantic Schema。

谁写入:
    - API 层 auth.py 接收请求时校验。
    - AuthService 组装响应时构造。

谁读取:
    - 前端通过 OpenAPI 文档消费。
"""

from typing import Optional

from pydantic import BaseModel, EmailStr, Field


# ==================== 请求模型 ====================

class LoginRequest(BaseModel):
    """登录请求。

    输入:
        email: 登录邮箱。
        password: 明文密码（HTTPS 传输）。
    """
    email: EmailStr = Field(..., description="登录邮箱")
    password: str = Field(..., min_length=6, max_length=128, description="密码")


class RegisterRequest(BaseModel):
    """注册请求。

    输入:
        email: 唯一邮箱。
        name: 显示昵称。
        password: 密码（≥6 位）。
    """
    email: EmailStr = Field(..., description="注册邮箱")
    name: str = Field(..., min_length=1, max_length=64, description="用户昵称")
    password: str = Field(..., min_length=6, max_length=128, description="密码")


# ==================== 响应模型 ====================

class UserBrief(BaseModel):
    """用户简要信息，嵌入 LoginResponse。"""
    id: int
    email: str
    name: str
    role: str
    avatar_url: Optional[str] = None


class WorkspaceBrief(BaseModel):
    """工作空间简要信息，嵌入 LoginResponse。"""
    id: int
    name: str
    status: str
    knowledge_initialized: bool


class RankingProfile(BaseModel):
    """用户排序权重画像，嵌入 LoginResponse。

    说明:
        6 项权重之和 = 1.0。用于前端展示用户偏好 + 前端排序参考。
    """
    w_semantic: float = 0.22
    w_venue: float = 0.14
    w_freshness: float = 0.10
    w_preference: float = 0.12
    w_citation: float = 0.16
    w_influential: float = 0.26
    version: int = 1


class LoginResponse(BaseModel):
    """登录响应。

    输出:
        access_token: JWT，有效期 2h。
        token_type: 固定 "bearer"。
        user: 用户基本信息。
        workspaces: 用户拥有的工作空间列表。
        ranking_profile: 用户排序权重画像。
    """
    access_token: str
    token_type: str = "bearer"
    user: UserBrief
    workspaces: list[WorkspaceBrief] = Field(default_factory=list)
    ranking_profile: RankingProfile
