"""
安全模块：密码哈希与 JWT 令牌管理。

为什么存在:
    ScholarSpace 需要用户认证。本模块封装两个核心安全能力：
        1. 密码哈希：bcrypt 加盐哈希，明文密码绝不入库。
        2. JWT 令牌：access_token 短期有效（2h），refresh_token 长期有效（30d）。

谁写入:
    - AuthService 注册时调用 hash_password 写入 user.password_hash。
    - AuthService 登录时调用 create_access_token / create_refresh_token 生成令牌。

谁读取:
    - api/deps.py 的 get_current_user 解码 JWT 拿到 user_id。
    - AuthService.login 调用 verify_password 校验密码。
"""

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import bcrypt
import jwt

from app.core.config import settings


# ==================== 密码哈希 ====================

def hash_password(password: str) -> str:
    """
    对明文密码做 bcrypt 加盐哈希。

    输入:
        password: 用户注册时传入的明文密码。

    输出:
        哈希后的字符串（含 salt + 版本前缀），可直接存入 user.password_hash。

    调用流程:
        AuthService.register() → hash_password() → 写入 user.password_hash。
    """
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """
    校验明文密码与哈希值是否匹配。

    输入:
        password: 用户登录时输入的明文密码。
        password_hash: 数据库中存储的 bcrypt 哈希值。

    输出:
        True 表示密码正确，False 表示不匹配。

    调用流程:
        AuthService.login() → verify_password() → 匹配则继续创建 session。
    """
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


# ==================== JWT 令牌 ====================

# JWT 算法与有效期常量
_JWT_ALGORITHM = "HS256"
_ACCESS_TOKEN_EXPIRE_HOURS = 2
_REFRESH_TOKEN_EXPIRE_DAYS = 30


def _get_jwt_secret() -> str:
    """获取 JWT 签名密钥。生产环境必须通过 .env 的 JWT_SECRET 覆盖。"""
    secret = getattr(settings, "JWT_SECRET", None) or "scholar-space-dev-secret-change-in-production"
    if settings.ENV == "prod" and secret.startswith("scholar-space-dev"):
        print("[WARNING] JWT_SECRET 使用默认值，生产环境必须通过 .env 覆盖！")
    return secret


def create_access_token(user_id: int, role: str = "researcher") -> str:
    """
    生成 access_token（短期访问令牌）。

    输入:
        user_id: 用户 ID，作为 JWT 的 sub 声明。
        role: 用户角色，写入 JWT 便于 API 层快速鉴权。

    输出:
        JWT 字符串，有效期 2 小时。

    调用流程:
        AuthService.login() → create_access_token() → 返回给前端。
    数据库:
        不写库。access_token 短期有效，不落库。
    """
    expire = datetime.now(timezone.utc) + timedelta(hours=_ACCESS_TOKEN_EXPIRE_HOURS)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "role": role,
        "exp": expire,
        "iat": datetime.now(timezone.utc),
        "type": "access",
    }
    return jwt.encode(payload, _get_jwt_secret(), algorithm=_JWT_ALGORITHM)


def create_refresh_token(user_id: int) -> str:
    """
    生成 refresh_token（长期刷新令牌）。

    输入:
        user_id: 用户 ID。

    输出:
        随机 hex 字符串（非 JWT），有效期 30 天。

    调用流程:
        AuthService.login() → create_refresh_token() → 哈希后存入 user_session。
    数据库:
        AuthService 将返回值的哈希写入 user_session.refresh_token_hash。
    """
    import secrets
    return secrets.token_hex(32)


def decode_access_token(token: str) -> Optional[dict[str, Any]]:
    """
    解码并验证 access_token。

    输入:
        token: 前端请求头中的 Bearer token。

    输出:
        解码后的 payload 字典（含 sub/role/exp/type）；
        若 token 无效或过期返回 None。

    调用流程:
        api/deps.py get_current_user() → decode_access_token() → 取 sub 作为 user_id。
    """
    try:
        payload = jwt.decode(token, _get_jwt_secret(), algorithms=[_JWT_ALGORITHM])
        if payload.get("type") != "access":
            return None
        return payload
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None


def hash_token(token: str) -> str:
    """
    对 refresh_token 做哈希存储（不入库明文）。

    输入:
        token: create_refresh_token 返回的原始 token。

    输出:
        bcrypt 哈希字符串，存入 user_session.refresh_token_hash。
    """
    return hash_password(token)
