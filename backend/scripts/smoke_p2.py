"""
P2 阶段端到端冒烟测试：完整 search 流程。

为什么存在:
    验证 P2 完整链路:
        register → login → create workspace（异步初始化收录论文）→ search → 查看搜索详情。
    使用 SQLite 内存库避开 PostgreSQL 依赖，便于本地一键运行。

运行方式:
    cd backend
    python -m scripts.smoke_p2

前置条件:
    已安装: fastapi, bcrypt, PyJWT, email-validator, sqlalchemy
"""

import os
import sys
from pathlib import Path

# 切换到 SQLite 内存库 + StaticPool
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["JWT_SECRET"] = "test-secret-smoke-p2"
os.environ["ENV"] = "test"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

import app.core.database as db_mod  # noqa: E402
import app.models  # noqa: E402, F401  触发全部 ORM 注册
from app.models.base import Base  # noqa: E402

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

Base.metadata.create_all(bind=_test_engine)

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402

app = create_app()
client = TestClient(app)


def main() -> None:
    """执行 P2 冒烟测试。"""
    print("=" * 60)
    print("P2 端到端冒烟测试")
    print("=" * 60)

    # ===== 1. 注册 + 登录 =====
    print("\n[1] 注册用户")
    r = client.post(
        "/auth/register",
        json={
            "email": "alice@example.com",
            "name": "Alice",
            "password": "secret123",
        },
    )
    assert r.status_code == 201, f"register 失败: {r.status_code} {r.text}"
    token = r.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    print(f"  OK access_token 前 16 位: {token[:16]}...")

    # ===== 2. 创建工作空间（触发异步初始化） =====
    print("\n[2] 创建工作空间")
    r = client.post(
        "/workspace",
        headers=headers,
        json={
            "name": "LLM Agent Research",
            "description": "大语言模型智能体与工具调用的研究综述",
        },
    )
    assert r.status_code == 201, f"create workspace 失败: {r.status_code} {r.text}"
    ws_id = r.json()["id"]
    print(f"  OK workspace_id={ws_id}")

    # ===== 3. 发起搜索 =====
    print("\n[3] POST /search")
    r = client.post(
        "/search",
        headers=headers,
        json={
            "workspace_id": ws_id,
            "raw_query": "LLM agent tool use survey",
            "top_k": 10,
            "year_min": 2020,
        },
    )
    assert r.status_code == 200, f"search 失败: {r.status_code} {r.text}"
    body = r.json()
    stats = body["session"]
    results = body["results"]

    print(f"  OK session_id={stats['session_id']} status={stats['status']}")
    print(f"     intent_type={stats['intent_type']}")
    print(f"     query_count={stats['query_count']} provider_count={stats['provider_count']}")
    print(f"     call_count={stats['call_count']}")
    print(f"     raw_candidate={stats['raw_candidate_count']} canonical={stats['canonical_count']}")
    print(f"     passed_filter={stats['passed_filter_count']}")
    print(f"     judged_yes={stats['judged_yes_count']} judged_unknown={stats['judged_unknown_count']}")
    print(f"     final_result={stats['final_result_count']} latency_ms={stats['total_latency_ms']}")

    # 断言流程跑通
    assert stats["status"] == "done", "session 必须 done"
    assert stats["query_count"] >= 1, "至少 1 个扩展 query"
    assert stats["call_count"] >= stats["query_count"], "矩阵式调用次数 >= query 数"
    assert stats["raw_candidate_count"] > 0, "应有召回候选"
    assert stats["canonical_count"] > 0, "应有归一化结果"
    assert stats["final_result_count"] > 0, "应有最终结果"
    assert stats["total_latency_ms"] is not None

    # ===== 4. 校验结果结构 =====
    print("\n[4] 校验 PaperItem 结构")
    first = results[0]
    assert first["rank"] == 1
    assert first["title"]
    assert first["primary_source"] in {"semantic_scholar", "arxiv", "local"}
    assert "source_providers" in first
    assert isinstance(first["source_providers"], list)
    assert "final_score" in first
    print(f"  OK rank=1 title={first['title'][:60]}...")
    print(f"     final_score={first['final_score']}")
    print(f"     influential_score={first['influential_score']}")
    print(f"     primary_source={first['primary_source']}")
    print(f"     providers={first['source_providers']}")

    # ===== 5. 查看历史搜索详情 =====
    print("\n[5] GET /search/{session_id}")
    session_id = stats["session_id"]
    r = client.get(f"/search/{session_id}", headers=headers)
    assert r.status_code == 200, f"get session 失败: {r.status_code} {r.text}"
    detail = r.json()
    assert detail["id"] == session_id
    assert detail["status"] == "done"
    assert detail["final_result_count"] == stats["final_result_count"]
    print(f"  OK session={session_id} status={detail['status']} result_count={detail['final_result_count']}")

    # ===== 6. 非成员访问搜索应 403 =====
    print("\n[6] 非成员搜索应 403")
    r = client.post(
        "/auth/register",
        json={
            "email": "bob@example.com",
            "name": "Bob",
            "password": "secret456",
        },
    )
    bob_token = r.json()["access_token"]
    r = client.post(
        "/search",
        headers={"Authorization": f"Bearer {bob_token}"},
        json={
            "workspace_id": ws_id,
            "raw_query": "test",
        },
    )
    assert r.status_code == 403, f"非成员搜索应 403: {r.status_code} {r.text}"
    print("  OK 非成员被正确拒绝")

    # ===== 7. 短 query 应 422 =====
    print("\n[7] 短 query 应 422")
    r = client.post(
        "/search",
        headers=headers,
        json={
            "workspace_id": ws_id,
            "raw_query": "a",
        },
    )
    assert r.status_code == 422, f"短 query 应 422: {r.status_code} {r.text}"
    print("  OK 校验生效")

    print("\n" + "=" * 60)
    print("全部 P2 冒烟测试通过 ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
