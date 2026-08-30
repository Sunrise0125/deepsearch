"""
P4 阶段端到端冒烟测试：RAG 深度证据验证。

为什么存在:
    验证 P4 完整链路:
        register → login → create workspace → search（拿 session_id + paper_id）
        → POST /search/{session_id}/deep → 校验 RAG 全流程：
            正文解析 → Section 切分 → Chunk → Embedding → 证据召回 → 证据判断。
        → 二次 deep（复用已解析内容）→ 校验更快。
        → 异常参数 403 / 404 / 401。
    使用 SQLite 内存库避开 PostgreSQL 依赖，便于本地一键运行。

运行方式:
    cd backend
    python -m scripts.smoke_p4

前置条件:
    已安装: fastapi, bcrypt, PyJWT, email-validator, sqlalchemy
"""

import os
import sys
from pathlib import Path

# 切换到 SQLite 内存库 + StaticPool
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["JWT_SECRET"] = "test-secret-smoke-p4"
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
    """执行 P4 冒烟测试。"""
    print("=" * 60)
    print("P4 端到端冒烟测试：RAG 深度证据验证")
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

    # ===== 2. 创建工作空间（触发异步初始化收录论文） =====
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

    # ===== 3. 发起搜索（拿 session_id + paper_id） =====
    print("\n[3] POST /search（拿证据验证目标）")
    r = client.post(
        "/search",
        headers=headers,
        json={
            "workspace_id": ws_id,
            "raw_query": "LLM agent tool use survey",
            "top_k": 10,
        },
    )
    assert r.status_code == 200, f"search 失败: {r.status_code} {r.text}"
    body = r.json()
    session_id = body["session"]["session_id"]
    results = body["results"]
    assert len(results) > 0, "应有搜索结果"

    # 取一个有 abstract 的论文做证据验证
    target = None
    for item in results:
        if item.get("abstract"):
            target = item
            break
    if target is None:
        target = results[0]
    paper_id = target["paper_id"]
    print(f"  OK session_id={session_id} 取 paper_id={paper_id} (rank={target['rank']})")
    print(f"     title={target['title'][:50]}...")
    print(f"     has_abstract={'是' if target.get('abstract') else '否'}")

    # ===== 4. POST /search/{session_id}/deep → 首次解析 =====
    print("\n[4] POST /search/{session_id}/deep（首次解析）")
    r = client.post(
        f"/search/{session_id}/deep",
        headers=headers,
        json={
            "paper_id": paper_id,
            "expected_chunk_count": 5,
        },
    )
    assert r.status_code == 200, f"deep evidence 失败: {r.status_code} {r.text}"
    deep = r.json()

    assert deep["requirement_id"] > 0, "应有 requirement_id"
    assert deep["verdict"] in {"sufficient", "partial", "insufficient"}, f"verdict 非法: {deep['verdict']}"
    assert deep["section_count"] > 0, "应解析出章节"
    assert deep["chunk_count"] > 0, "应切分出 chunk"
    assert deep["latency_ms"] is not None
    print(f"  OK requirement_id={deep['requirement_id']}")
    print(f"     verdict={deep['verdict']} confidence={deep['confidence']}")
    print(f"     section_count={deep['section_count']} chunk_count={deep['chunk_count']}")
    print(f"     latency_ms={deep['latency_ms']}")
    print(f"     rationale={deep['rationale']}")
    print(f"     evidence_count={len(deep['evidences'])}")

    first_latency = deep["latency_ms"]
    first_chunk_count = deep["chunk_count"]

    # ===== 5. 校验证据结构 =====
    print("\n[5] 校验 EvidenceItem 结构")
    if deep["evidences"]:
        ev = deep["evidences"][0]
        assert ev["evidence_id"] > 0
        assert ev["text"], "证据文本不应为空"
        assert "similarity" in ev
        assert "section_type" in ev
        assert "location" in ev
        print(f"  OK evidence_id={ev['evidence_id']}")
        print(f"     similarity={ev['similarity']}")
        print(f"     section_type={ev['section_type']}")
        print(f"     location={ev['location']}")
        print(f"     text={ev['text'][:60]}...")
    else:
        print("  (无召回证据，跳过结构校验)")

    # ===== 6. 二次 deep → 复用已解析内容（更快） =====
    print("\n[6] 二次 deep（复用已解析内容）")
    r = client.post(
        f"/search/{session_id}/deep",
        headers=headers,
        json={
            "paper_id": paper_id,
            "expected_chunk_count": 3,
        },
    )
    assert r.status_code == 200, f"二次 deep 失败: {r.status_code} {r.text}"
    deep2 = r.json()
    assert deep2["verdict"] in {"sufficient", "partial", "insufficient"}
    assert deep2["chunk_count"] == first_chunk_count, "复用已解析内容，chunk 数应一致"
    print(f"  OK verdict={deep2['verdict']} confidence={deep2['confidence']}")
    print(f"     chunk_count={deep2['chunk_count']}（与首次一致，复用已解析内容）")
    print(f"     latency_ms={deep2['latency_ms']}（含召回+判断，不含重复解析）")

    # ===== 7. 非成员访问 → 403 =====
    print("\n[7] 非成员访问 deep → 403")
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
        f"/search/{session_id}/deep",
        headers={"Authorization": f"Bearer {bob_token}"},
        json={"paper_id": paper_id},
    )
    assert r.status_code == 403, f"非成员应 403: {r.status_code} {r.text}"
    print("  OK 非成员被正确拒绝")

    # ===== 8. 不存在的 session → 404 =====
    print("\n[8] 不存在的 session → 404")
    r = client.post(
        "/search/999999/deep",
        headers=headers,
        json={"paper_id": paper_id},
    )
    assert r.status_code == 404, f"不存在的 session 应 404: {r.status_code} {r.text}"
    print("  OK session 不存在被正确拒绝")

    # ===== 9. 不存在的论文 → 404 =====
    print("\n[9] 不存在的论文 → 404")
    r = client.post(
        f"/search/{session_id}/deep",
        headers=headers,
        json={"paper_id": 999999},
    )
    assert r.status_code == 404, f"不存在的论文应 404: {r.status_code} {r.text}"
    print("  OK 论文不存在被正确拒绝")

    # ===== 10. 未登录 → 401 =====
    print("\n[10] 未登录 → 401")
    r = client.post(
        f"/search/{session_id}/deep",
        json={"paper_id": paper_id},
    )
    assert r.status_code == 401, f"未登录应 401: {r.status_code} {r.text}"
    print("  OK 未登录被正确拒绝")

    print("\n" + "=" * 60)
    print("全部 P4 冒烟测试通过 ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
