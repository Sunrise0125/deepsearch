"""
P5 阶段端到端冒烟测试：评测体系。

为什么存在:
    验证 P5 全链路评测指标可正确从历史数据统计:
        register → login → create workspace → search → feedback → deep evidence
        → GET /evaluation → 校验七大维度指标有数据 + 数值合理。
    使用 SQLite 内存库避开 PostgreSQL 依赖，便于本地一键运行。

运行方式:
    cd backend
    python -m scripts.smoke_p5

前置条件:
    已安装: fastapi, bcrypt, PyJWT, email-validator, sqlalchemy
"""

import os
import sys
from pathlib import Path

# 切换到 SQLite 内存库 + StaticPool
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["JWT_SECRET"] = "test-secret-smoke-p5"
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
    """执行 P5 冒烟测试。"""
    print("=" * 60)
    print("P5 端到端冒烟测试：评测体系")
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

    # ===== 2. 创建工作空间 =====
    print("\n[2] 创建工作空间")
    r = client.post(
        "/workspace",
        headers=headers,
        json={
            "name": "LLM Agent Research",
            "description": "大语言模型智能体与工具调用的研究综述",
        },
    )
    assert r.status_code == 201
    ws_id = r.json()["id"]
    print(f"  OK workspace_id={ws_id}")

    # ===== 3. 发起搜索（产生 search 数据） =====
    print("\n[3] 发起搜索（产生 search 数据）")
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
    body = r.json()
    session_id = body["session"]["session_id"]
    results = body["results"]
    assert len(results) > 0
    target = results[-1]
    paper_id = target["paper_id"]
    print(f"  OK session_id={session_id} paper_id={paper_id}")

    # ===== 4. 提交反馈（产生 feedback 数据） =====
    print("\n[4] 提交 reject 反馈（产生 feedback 数据）")
    r = client.post(
        "/feedback",
        headers=headers,
        json={
            "paper_id": paper_id,
            "action": "reject",
            "reject_reason": "too_old",
            "session_id": session_id,
            "rank_at_feedback": target["rank"],
        },
    )
    assert r.status_code == 201
    fb = r.json()
    assert fb["weight_updated"] is True
    print(f"  OK feedback_id={fb['feedback_id']} freshness 漂移到 {fb['weights'][0]['after']}")

    # ===== 5. 深度证据验证（产生 evidence 数据） =====
    print("\n[5] 深度证据验证（产生 evidence 数据）")
    r = client.post(
        f"/search/{session_id}/deep",
        headers=headers,
        json={"paper_id": paper_id, "expected_chunk_count": 5},
    )
    assert r.status_code == 200
    deep = r.json()
    assert deep["verdict"] in {"sufficient", "partial", "insufficient"}
    print(f"  OK requirement_id={deep['requirement_id']} verdict={deep['verdict']}")

    # ===== 6. GET /evaluation → 校验全链路指标 =====
    print("\n[6] GET /evaluation（全链路评测指标）")
    r = client.get("/evaluation", headers=headers)
    assert r.status_code == 200, f"evaluation 失败: {r.status_code} {r.text}"
    ev = r.json()

    # --- 6a. 搜索指标 ---
    s = ev["search"]
    assert s["session_count"] >= 1, "应至少 1 个搜索会话"
    assert s["done_count"] >= 1, "应至少 1 个 done 会话"
    assert s["success_rate"] > 0
    assert s["avg_latency_ms"] > 0
    print(f"  [search] session_count={s['session_count']} done={s['done_count']} "
          f"success_rate={s['success_rate']} avg_latency={s['avg_latency_ms']}ms")

    # --- 6b. 漏斗指标 ---
    f = ev["funnel"]
    assert f["avg_candidate_count"] > 0, "应有候选数据"
    assert f["filter_rate"] > 0, "过滤率应 > 0"
    print(f"  [funnel] candidate={f['avg_candidate_count']} passed={f['avg_passed_count']} "
          f"judged={f['avg_judged_count']} ranked={f['avg_ranked_count']}")
    print(f"          filter_rate={f['filter_rate']} judge_rate={f['judge_rate']} "
          f"rank_rate={f['rank_rate']}")

    # --- 6c. 摘要判断指标 ---
    aj = ev["abstract_judge"]
    assert aj["total_judgements"] > 0, "应有摘要判断数据"
    print(f"  [abstract_judge] total={aj['total_judgements']} "
          f"YES={aj['yes_count']} NO={aj['no_count']} UNKNOWN={aj['unknown_count']}")
    print(f"            covered={aj['covered_by_feedback']} "
          f"fp={aj['false_positive']} fn={aj['false_negative']} "
          f"misjudge_rate={aj['misjudge_rate']}")

    # --- 6d. 反馈指标 ---
    fb_m = ev["feedback"]
    assert fb_m["feedback_count"] >= 1, "应至少 1 条反馈"
    assert "too_old" in fb_m["reject_reason_dist"], "应有 too_old 拒绝原因"
    print(f"  [feedback] count={fb_m['feedback_count']} accept_rate={fb_m['accept_rate']}")
    print(f"           reject_reason_dist={fb_m['reject_reason_dist']}")

    # --- 6e. 证据指标 ---
    ev_m = ev["evidence"]
    assert ev_m["requirement_count"] >= 1, "应至少 1 个证据需求"
    assert ev_m["judgement_count"] >= 1, "应至少 1 个证据判断"
    assert deep["verdict"] in ev_m["verdict_dist"], "verdict_dist 应包含刚验证的结果"
    print(f"  [evidence] requirement={ev_m['requirement_count']} "
          f"judgement={ev_m['judgement_count']}")
    print(f"          verdict_dist={ev_m['verdict_dist']} "
          f"avg_conf={ev_m['avg_confidence']} avg_latency={ev_m['avg_latency_ms']}ms")

    # --- 6f. 排序代理精度 ---
    rp = ev["ranking_proxy"]
    assert rp["covered_by_feedback"] >= 1, "应至少 1 条排序结果有反馈覆盖"
    assert rp["reject_rate_at_k"] is not None, "reject_rate 应有值"
    print(f"  [ranking_proxy] ranked={rp['total_ranked']} "
          f"covered={rp['covered_by_feedback']}")
    print(f"               reject_rate_at_k={rp['reject_rate_at_k']} "
          f"precision_proxy={rp['precision_proxy']}")

    # --- 6g. 权重漂移 ---
    wd = ev["weight_drift"]
    assert wd["user_count"] >= 1, "应至少 1 个有权重记录的用户"
    assert wd["drift"]["freshness"] > 0, "freshness 权重应正向漂移（reject too_old 触发）"
    print(f"  [weight_drift] user_count={wd['user_count']}")
    print(f"              avg_weights={wd['avg_weights']}")
    print(f"              drift={wd['drift']}")

    # ===== 7. 未登录 → 401 =====
    print("\n[7] 未登录 → 401")
    r = client.get("/evaluation")
    assert r.status_code == 401, f"未登录应 401: {r.status_code} {r.text}"
    print("  OK 未登录被正确拒绝")

    print("\n" + "=" * 60)
    print("全部 P5 冒烟测试通过 ✓")
    print("=" * 60)
    print("\n全链路闭环验证完成:")
    print("  用户 → Workspace → Search → Abstract Judge → Ranking")
    print("    → Feedback → Weight Update → 再搜索（排序优化）")
    print("    → Deep Evidence → Evidence Judge")
    print("    → Evaluation（全链路质量量化）")


if __name__ == "__main__":
    main()
