"""
P1 阶段端到端冒烟测试：auth + workspace 路由。

为什么存在:
    验证 P1 完整链路: register → login → create workspace → list workspace → get workspace → logout。
    使用 SQLite 内存库避开 PostgreSQL 依赖，便于本地一键运行。

运行方式:
    cd backend
    python -m scripts.smoke_p1

前置条件:
    已安装: fastapi, bcrypt, PyJWT, email-validator, sqlalchemy
"""

import os
import sys
from pathlib import Path

# 切换到 SQLite 内存库 + StaticPool（线程内共享连接）
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["JWT_SECRET"] = "test-secret-smoke-p1"
os.environ["ENV"] = "test"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 必须在改完环境变量之后再 import app，确保 Settings 单例使用 SQLite
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

import app.core.database as db_mod  # noqa: E402
import app.models  # noqa: E402, F401  触发全部 ORM 注册到 Base.metadata
from app.models.base import Base  # noqa: E402

# 替换 engine 与 SessionLocal，让所有依赖 get_db 的路由拿到 SQLite Session
_test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
    future=True,
)
_test_session_factory = sessionmaker(
    bind=_test_engine,
    autoflush=False,
    expire_on_commit=False,
    future=True,
)
db_mod.engine = _test_engine
db_mod.SessionLocal = _test_session_factory

# 建表
Base.metadata.create_all(bind=_test_engine)

# 重新加载 FastAPI app（使用替换后的 engine）
from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402

app = create_app()
client = TestClient(app)


def main() -> None:
    """执行 P1 冒烟测试。"""
    print("=" * 60)
    print("P1 端到端冒烟测试")
    print("=" * 60)

    # ===== 1. 注册 =====
    print("\n[1] POST /auth/register")
    r = client.post(
        "/auth/register",
        json={
            "email": "alice@example.com",
            "name": "Alice",
            "password": "secret123",
        },
    )
    assert r.status_code == 201, f"register 失败: {r.status_code} {r.text}"
    body = r.json()
    assert "access_token" in body
    assert body["user"]["email"] == "alice@example.com"
    assert body["ranking_profile"]["w_influential"] == 0.26
    print(f"  OK access_token 前 16 位: {body['access_token'][:16]}...")
    token = body["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # ===== 2. 登录 =====
    print("\n[2] POST /auth/login")
    r = client.post(
        "/auth/login",
        json={"email": "alice@example.com", "password": "secret123"},
    )
    assert r.status_code == 200, f"login 失败: {r.status_code} {r.text}"
    body = r.json()
    assert body["user"]["id"] is not None
    print(f"  OK user_id={body['user']['id']} workspaces={len(body['workspaces'])}")

    # ===== 3. 创建工作空间 =====
    print("\n[3] POST /workspace")
    r = client.post(
        "/workspace",
        headers=headers,
        json={
            "name": "LLM Agent Research",
            "description": "大语言模型智能体与工具调用的研究",
        },
    )
    assert r.status_code == 201, f"create workspace 失败: {r.status_code} {r.text}"
    ws = r.json()
    ws_id = ws["id"]
    assert ws["status"] == "initializing"
    assert ws["knowledge_initialized"] is False
    print(f"  OK workspace_id={ws_id} status={ws['status']}")

    # ===== 4. 列出工作空间 =====
    print("\n[4] GET /workspace")
    r = client.get("/workspace", headers=headers)
    assert r.status_code == 200, f"list workspaces 失败: {r.status_code} {r.text}"
    items = r.json()
    assert len(items) == 1
    assert items[0]["id"] == ws_id
    assert items[0]["role"] == "owner"
    print(f"  OK 列出 {len(items)} 个工作空间，role={items[0]['role']}")

    # ===== 5. 获取工作空间详情 =====
    print("\n[5] GET /workspace/{id}")
    r = client.get(f"/workspace/{ws_id}", headers=headers)
    assert r.status_code == 200, f"get workspace 失败: {r.status_code} {r.text}"
    detail = r.json()
    assert detail["id"] == ws_id
    assert detail["name"] == "LLM Agent Research"
    print(f"  OK workspace name={detail['name']}")

    # ===== 6. 非成员访问应被拒 =====
    print("\n[6] 非成员访问工作空间应 403")
    # 注册第二个用户
    r = client.post(
        "/auth/register",
        json={
            "email": "bob@example.com",
            "name": "Bob",
            "password": "secret456",
        },
    )
    bob_token = r.json()["access_token"]
    r = client.get(
        f"/workspace/{ws_id}",
        headers={"Authorization": f"Bearer {bob_token}"},
    )
    assert r.status_code == 403, f"非成员访问应 403: {r.status_code} {r.text}"
    print("  OK 非成员被正确拒绝")

    # ===== 7. 错误密码登录应 401 =====
    print("\n[7] 错误密码登录应 401")
    r = client.post(
        "/auth/login",
        json={"email": "alice@example.com", "password": "wrong123"},
    )
    assert r.status_code == 401, f"错误密码应 401: {r.status_code} {r.text}"
    print("  OK 错误密码被正确拒绝")

    # ===== 8. 登出 =====
    print("\n[8] POST /auth/logout")
    r = client.post("/auth/logout", headers=headers)
    assert r.status_code == 204, f"logout 失败: {r.status_code} {r.text}"
    print("  OK 登出成功")

    # ===== 9. 健康检查 =====
    print("\n[9] GET /health")
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    print(f"  OK {body}")

    print("\n" + "=" * 60)
    print("全部 P1 冒烟测试通过 ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
