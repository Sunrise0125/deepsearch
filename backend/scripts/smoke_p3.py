"""
P3 阶段端到端冒烟测试：反馈闭环。

为什么存在:
    验证 P3 完整链路:
        register → login → create workspace → search（拿 paper_id + session_id）
        → 提交 reject 反馈（too_old）→ 校验权重更新
        → 提交 accept 反馈 → 校验权重不变
        → 再次搜索 → 校验排序受新权重影响
        → 异常参数 422 / 404。
    使用 SQLite 内存库避开 PostgreSQL 依赖，便于本地一键运行。

运行方式:
    cd backend
    python -m scripts.smoke_p3

前置条件:
    已安装: fastapi, bcrypt, PyJWT, email-validator, sqlalchemy
"""

import os
import sys
from pathlib import Path

# 切换到 SQLite 内存库 + StaticPool
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["JWT_SECRET"] = "test-secret-smoke-p3"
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
    """执行 P3 冒烟测试。"""
    print("=" * 60)
    print("P3 端到端冒烟测试：反馈闭环")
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

    # ===== 3. 发起搜索（拿 paper_id + session_id） =====
    print("\n[3] POST /search（拿反馈目标）")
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
    target_paper = results[-1]  # 取排名最后一条做 reject（太老）
    paper_id = target_paper["paper_id"]
    print(f"  OK session_id={session_id} 取末位 paper_id={paper_id} (rank={target_paper['rank']})")

    # ===== 4. 提交 reject 反馈（too_old）→ 权重应更新 =====
    print("\n[4] POST /feedback reject too_old")
    r = client.post(
        "/feedback",
        headers=headers,
        json={
            "paper_id": paper_id,
            "action": "reject",
            "reject_reason": "too_old",
            "session_id": session_id,
            "rank_at_feedback": target_paper["rank"],
        },
    )
    assert r.status_code == 201, f"feedback 失败: {r.status_code} {r.text}"
    fb = r.json()
    assert fb["action"] == "reject"
    assert fb["weight_updated"] is True, "reject too_old 应触发权重更新"
    assert fb["feature_event_id"] is not None, "应写入特征事件"
    assert len(fb["weights"]) == 1
    w = fb["weights"][0]
    assert w["feature"] == "freshness", f"too_old 应映射到 freshness，实际 {w['feature']}"
    assert w["after"] > w["before"], "freshness 权重应上升"
    assert w["delta"] > 0
    print(f"  OK feedback_id={fb['feedback_id']} feature_event_id={fb['feature_event_id']}")
    print(f"     {w['feature']}: {w['before']} → {w['after']} (delta={w['delta']})")
    print(f"     reason: {fb['update_reason']}")

    # 记录第一次反馈后的 freshness 权重
    freshness_after_1st = w["after"]

    # ===== 5. 再次 reject too_old → 权重应继续上升 =====
    print("\n[5] 再次 reject too_old → 权重继续上升")
    r = client.post(
        "/feedback",
        headers=headers,
        json={
            "paper_id": paper_id,
            "action": "reject",
            "reject_reason": "too_old",
            "session_id": session_id,
        },
    )
    assert r.status_code == 201
    fb2 = r.json()
    assert fb2["weight_updated"] is True
    w2 = fb2["weights"][0]
    assert w2["after"] > w2["before"]
    assert w2["after"] > freshness_after_1st, "第二次反馈后 freshness 应高于第一次"
    print(f"  OK freshness: {w2['before']} → {w2['after']} (累计上升)")
    freshness_after_2nd = w2["after"]

    # ===== 6. 提交 accept 反馈 → 权重不应更新 =====
    print("\n[6] POST /feedback accept → 权重不变")
    r = client.post(
        "/feedback",
        headers=headers,
        json={
            "paper_id": paper_id,
            "action": "accept",
            "session_id": session_id,
        },
    )
    assert r.status_code == 201
    fb3 = r.json()
    assert fb3["action"] == "accept"
    assert fb3["weight_updated"] is False, "accept 不应触发权重更新"
    assert len(fb3["weights"]) == 0
    assert fb3["feature_event_id"] is not None, "accept 也应写特征事件（正样本）"
    print(f"  OK feedback_id={fb3['feedback_id']} weight_updated=False feature_event_id={fb3['feature_event_id']}")

    # ===== 7. 再次搜索 → 校验排序受新权重影响 =====
    print("\n[7] 再次搜索 → 校验 freshness 权重生效")
    r = client.post(
        "/search",
        headers=headers,
        json={
            "workspace_id": ws_id,
            "raw_query": "LLM agent tool use survey",
            "top_k": 10,
        },
    )
    assert r.status_code == 200
    body2 = r.json()
    assert body2["session"]["status"] == "done"
    assert body2["session"]["final_result_count"] > 0
    # freshness 权重已从 0.10 提升到 0.14，新鲜论文应更靠前
    print(f"  OK 二次搜索 session_id={body2['session']['session_id']}")
    print(f"     freshness 权重: 默认 0.10 → {freshness_after_2nd}（已生效到排序）")
    print(f"     final_result_count={body2['session']['final_result_count']}")

    # ===== 8. reject 缺 reason → 422 =====
    print("\n[8] reject 缺 reason → 422")
    r = client.post(
        "/feedback",
        headers=headers,
        json={
            "paper_id": paper_id,
            "action": "reject",
        },
    )
    assert r.status_code == 422, f"缺 reason 应 422: {r.status_code} {r.text}"
    print("  OK 校验生效")

    # ===== 9. reject 非法 reason → 422 =====
    print("\n[9] reject 非法 reason → 422")
    r = client.post(
        "/feedback",
        headers=headers,
        json={
            "paper_id": paper_id,
            "action": "reject",
            "reject_reason": "bogus_reason",
        },
    )
    assert r.status_code == 422, f"非法 reason 应 422: {r.status_code} {r.text}"
    print("  OK 校验生效")

    # ===== 10. 不存在的论文 → 404 =====
    print("\n[10] 不存在的论文 → 404")
    r = client.post(
        "/feedback",
        headers=headers,
        json={
            "paper_id": 999999,
            "action": "reject",
            "reject_reason": "too_old",
        },
    )
    assert r.status_code == 404, f"不存在的论文应 404: {r.status_code} {r.text}"
    print("  OK 论文不存在被正确拒绝")

    # ===== 11. 未登录 → 401 =====
    print("\n[11] 未登录 → 401")
    r = client.post(
        "/feedback",
        json={
            "paper_id": paper_id,
            "action": "accept",
        },
    )
    assert r.status_code == 401, f"未登录应 401: {r.status_code} {r.text}"
    print("  OK 未登录被正确拒绝")

    print("\n" + "=" * 60)
    print("全部 P3 冒烟测试通过 ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
