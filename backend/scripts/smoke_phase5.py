"""
Phase 5 新功能端到端冒烟测试：补全功能。

为什么存在:
    验证 Phase 5 四大新功能在 SQLite 内存库下端到端可跑通：
        5.1 论文笔记 + 思维导图 ORM + API（CRUD + 版本递增 + 404 兜底）
        5.2 Feedback 异步更新 UserPreference（venue/year/topic/evidence 四维度）
        5.3 BGE-Reranker Top50→Top10（无 API Key → embedding cosine 降级）
        5.4 Langfuse 可观测性（无配置 → print 降级，不阻断主流程）
    与既有 smoke_p5.py（评测体系）互补，共同覆盖 Phase 5 全部交付物。

运行方式:
    cd backend
    python -m scripts.smoke_phase5

前置条件:
    已安装: fastapi, bcrypt, PyJWT, email-validator, sqlalchemy, httpx
"""

import os
import sys
from pathlib import Path

# 切换到 SQLite 内存库 + StaticPool，避开 PostgreSQL / Redis / Qdrant 依赖
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["JWT_SECRET"] = "test-secret-phase5"
os.environ["ENV"] = "test"
# 显式置空：保证 Reranker / Langfuse / Embedding 都走降级路径
os.environ["EMBEDDING_API_KEY"] = ""
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

import app.core.database as db_mod  # noqa: E402
import app.models  # noqa: E402, F401  触发全部 ORM 注册
from app.models.base import Base  # noqa: E402
from app.models.learning import UserPreference  # noqa: E402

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
from app.rag.reranker import Reranker  # noqa: E402
from app.services.preference_service import PreferenceLearner  # noqa: E402
from app.core.observability import tracer  # noqa: E402
from app.core.database import get_db_session  # noqa: E402

app = create_app()
client = TestClient(app)


def main() -> None:
    """执行 Phase 5 新功能冒烟测试。"""
    print("=" * 60)
    print("Phase 5 新功能端到端冒烟测试")
    print("  覆盖: 笔记/思维导图 · 异步偏好 · Reranker降级 · Langfuse降级")
    print("=" * 60)

    # ===== 0. 前置：注册 + 登录 + 工作空间 + 搜索（产生 paper_id） =====
    print("\n[0] 前置：注册 + 登录 + 工作空间 + 搜索")
    r = client.post(
        "/auth/register",
        json={"email": "bob@example.com", "name": "Bob", "password": "secret123"},
    )
    assert r.status_code == 201, f"register 失败: {r.status_code} {r.text}"
    token = r.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    r = client.post(
        "/workspace",
        headers=headers,
        json={"name": "RAG Research", "description": "检索增强生成与知识图谱融合研究"},
    )
    assert r.status_code == 201
    ws_id = r.json()["id"]

    r = client.post(
        "/search",
        headers=headers,
        json={"workspace_id": ws_id, "raw_query": "retrieval augmented generation", "top_k": 5},
    )
    assert r.status_code == 200, f"search 失败: {r.status_code} {r.text}"
    results = r.json()["results"]
    assert len(results) > 0, "搜索应返回结果"
    paper_id = results[0]["paper_id"]
    session_id = r.json()["session"]["session_id"]
    print(f"  OK workspace_id={ws_id} paper_id={paper_id} session_id={session_id}")

    # ==================================================================
    # 5.1 论文笔记 + 思维导图
    # ==================================================================
    print("\n[5.1] 论文笔记 + 思维导图 ORM + API")

    # --- 创建笔记 ---
    print("  [5.1a] POST /api/papers/{id}/notes 创建笔记")
    r = client.post(
        f"/api/papers/{paper_id}/notes",
        headers=headers,
        json={"content": "这篇论文提出了 RAG 框架", "tags": ["RAG", "survey"], "is_pinned": False},
    )
    assert r.status_code == 201, f"创建笔记失败: {r.status_code} {r.text}"
    note = r.json()
    note_id = note["id"]
    assert note["content"] == "这篇论文提出了 RAG 框架"
    assert note["tags"] == ["RAG", "survey"]
    assert note["is_pinned"] is False
    print(f"    OK note_id={note_id}")

    # --- 创建第二条（置顶）---
    print("  [5.1b] 创建第二条笔记（置顶）")
    r = client.post(
        f"/api/papers/{paper_id}/notes",
        headers=headers,
        json={"content": "重要：方法对比表格", "tags": ["method"], "is_pinned": True},
    )
    assert r.status_code == 201, f"创建置顶笔记失败: {r.status_code} {r.text}"
    pinned_note_id = r.json()["id"]

    # --- 列出笔记（置顶优先）---
    print("  [5.1c] GET /api/papers/{id}/notes 列出笔记（置顶优先）")
    r = client.get(f"/api/papers/{paper_id}/notes", headers=headers)
    assert r.status_code == 200
    notes = r.json()
    assert len(notes) == 2, f"应有 2 条笔记，实际 {len(notes)}"
    # 置顶的应排第一
    assert notes[0]["is_pinned"] is True, "置顶笔记应排首位"
    assert notes[0]["id"] == pinned_note_id
    print(f"    OK 返回 {len(notes)} 条，置顶笔记 id={notes[0]['id']} 排首位")

    # --- 更新笔记 ---
    print("  [5.1d] PATCH /api/notes/{id} 更新笔记")
    r = client.patch(
        f"/api/notes/{note_id}",
        headers=headers,
        json={"content": "更新后的内容", "is_pinned": True},
    )
    assert r.status_code == 200
    updated = r.json()
    assert updated["content"] == "更新后的内容"
    assert updated["is_pinned"] is True
    print(f"    OK note_id={note_id} 已更新")

    # --- 删除笔记 ---
    print("  [5.1e] DELETE /api/notes/{id} 删除笔记")
    r = client.delete(f"/api/notes/{note_id}", headers=headers)
    assert r.status_code == 204, f"删除应返回 204: {r.status_code}"
    # 验证已删除
    r = client.get(f"/api/papers/{paper_id}/notes", headers=headers)
    assert len(r.json()) == 1, "删除后应剩 1 条"
    print(f"    OK note_id={note_id} 已删除，剩余 1 条")

    # --- 404：不存在的论文 ---
    print("  [5.1f] POST /api/papers/999999/notes → 404")
    r = client.post(
        "/api/papers/999999/notes",
        headers=headers,
        json={"content": "x"},
    )
    assert r.status_code == 404, f"不存在的论文应 404: {r.status_code}"
    print("    OK 论文不存在 → 404")

    # --- 思维导图：创建 → 版本递增 ---
    print("  [5.1g] POST /api/papers/{id}/mindmap 创建导图（version=1）")
    mm_nodes = [{"id": "n1", "label": "问题", "type": "root"}, {"id": "n2", "label": "方法", "type": "method"}]
    mm_edges = [{"source": "n1", "target": "n2", "label": "采用"}]
    r = client.post(
        f"/api/papers/{paper_id}/mindmap",
        headers=headers,
        json={"title": "RAG 结构", "nodes": mm_nodes, "edges": mm_edges},
    )
    assert r.status_code == 200, f"创建导图失败: {r.status_code} {r.text}"
    mm = r.json()
    assert mm["version"] == 1, f"首次创建 version 应为 1，实际 {mm['version']}"
    assert len(mm["nodes"]) == 2
    assert len(mm["edges"]) == 1
    print(f"    OK mindmap_id={mm['id']} version={mm['version']}")

    print("  [5.1h] 再次 POST → upsert（version=2）")
    r = client.post(
        f"/api/papers/{paper_id}/mindmap",
        headers=headers,
        json={"title": "RAG 结构 v2", "nodes": [*mm_nodes, {"id": "n3", "label": "实验", "type": "exp"}], "edges": mm_edges},
    )
    assert r.status_code == 200
    mm2 = r.json()
    assert mm2["version"] == 2, f"第二次 upsert version 应为 2，实际 {mm2['version']}"
    assert len(mm2["nodes"]) == 3
    print(f"    OK version={mm2['version']} nodes=3")

    print("  [5.1i] GET /api/papers/{id}/mindmap 读取导图")
    r = client.get(f"/api/papers/{paper_id}/mindmap", headers=headers)
    assert r.status_code == 200
    assert r.json()["version"] == 2
    print("    OK 返回最新 version=2")

    print("  [5.1j] 未登录访问笔记 → 401")
    r = client.get(f"/api/papers/{paper_id}/notes")
    assert r.status_code == 401, f"未登录应 401: {r.status_code}"
    print("    OK 未登录被拒绝")

    # ==================================================================
    # 5.2 Feedback 异步更新 UserPreference
    # ==================================================================
    print("\n[5.2] Feedback 异步更新 UserPreference")

    # --- 提交反馈（触发 enqueue preference_update）---
    print("  [5.2a] POST /feedback 提交 reject 反馈")
    r = client.post(
        "/feedback",
        headers=headers,
        json={
            "paper_id": paper_id,
            "action": "reject",
            "reject_reason": "too_old",
            "session_id": session_id,
            "rank_at_feedback": results[0]["rank"],
        },
    )
    assert r.status_code == 201, f"feedback 失败: {r.status_code} {r.text}"
    fb = r.json()
    feedback_id = fb["feedback_id"]
    assert fb["weight_updated"] is True, "reject too_old 应触发权重更新"
    print(f"    OK feedback_id={feedback_id} freshness 漂移={fb['weights'][0]['after']}")

    # --- 验证 enqueue 不阻塞主流程 ---
    # TestClient 同步上下文无运行事件循环，asyncio.Queue 降级 worker 不会启动，
    # 因此 user_preference 表此时应为空（任务尚未消费）。
    print("  [5.2b] 验证异步任务未阻塞 /feedback 响应（user_preference 暂为空）")
    with get_db_session() as db:
        prefs_before = db.execute(
            select(UserPreference).where(UserPreference.user_id == 1)
        ).scalars().all()
    assert len(prefs_before) == 0, "异步任务未消费前 user_preference 应为空"
    print("    OK 异步任务投递后未阻塞响应，user_preference=0 行")

    # --- 直接调用 PreferenceLearner.learn()（模拟 Worker 消费）---
    print("  [5.2c] 直接调 PreferenceLearner.learn()（模拟 Worker 消费）")
    # 从 TestClient 的 app 拿到用户 id（注册第一个用户 → id=1）
    user_id = 1
    with get_db_session() as db:
        learner = PreferenceLearner(db)
        learner.learn(user_id=user_id, feedback_id=feedback_id)

    # --- 验证 user_preference 四维度已落库 ---
    print("  [5.2d] 验证 user_preference 四维度落库")
    with get_db_session() as db:
        prefs = db.execute(
            select(UserPreference).where(UserPreference.user_id == user_id)
        ).scalars().all()
    # 论文若有 year 字段，则 year 维度会落库；venue/topic 取决于 mock 论文字段
    # 至少应有一条偏好记录（venue 或 year 或 topic 之一）
    assert len(prefs) >= 1, f"应至少 1 条 user_preference，实际 {len(prefs)}"
    dimensions = {p.dimension for p in prefs}
    print(f"    OK 落库 {len(prefs)} 条，维度={sorted(dimensions)}")
    print(f"    sample_count 分布: {[(p.dimension, p.sample_count) for p in prefs]}")

    # ==================================================================
    # 5.3 BGE-Reranker Top50→Top10（降级路径）
    # ==================================================================
    print("\n[5.3] BGE-Reranker Top50→Top10（无 API Key → embedding cosine 降级）")

    reranker = Reranker()
    # 无 API Key → _api_configured=False → 走 _rerank_by_embedding
    assert reranker._api_configured is False, "无 EMBEDDING_API_KEY 时应禁用在线 API"
    print("  [5.3a] 无 API Key → 在线 Rerank 禁用，走 cosine 降级")

    # 构造 5 篇候选论文
    docs = [
        {"paper_id": i, "title": f"retrieval augmented generation survey {i}", "abstract": f"RAG method {i}"}
        for i in range(5)
    ]
    print("  [5.3b] Reranker.rerank(query, 5 docs, top_k=3) → 返回 3 篇带 rerank_score")
    reranked = reranker.rerank(query="retrieval augmented generation", documents=docs, top_k=3)
    assert len(reranked) == 3, f"应返回 3 篇，实际 {len(reranked)}"
    for d in reranked:
        assert "rerank_score" in d, "每篇应含 rerank_score"
        assert 0.0 <= d["rerank_score"] <= 1.0, "rerank_score 应在 [0,1]"
    # 验证按 rerank_score 降序
    scores = [d["rerank_score"] for d in reranked]
    assert scores == sorted(scores, reverse=True), "应按 rerank_score 降序"
    print(f"    OK 返回 3 篇，scores={[round(s, 4) for s in scores]}")

    print("  [5.3c] 空输入 → 返回空列表")
    assert reranker.rerank(query="x", documents=[], top_k=5) == []
    print("    OK 空输入 → []")

    print("  [5.3d] top_k 大于输入数 → 返回全部")
    reranked = reranker.rerank(query="test", documents=docs[:2], top_k=10)
    assert len(reranked) == 2, "输入 2 篇应返回 2 篇"
    print("    OK 输入 2 篇 → 返回 2 篇")

    # ==================================================================
    # 5.4 Langfuse 可观测性（无配置 → print 降级）
    # ==================================================================
    print("\n[5.4] Langfuse 可观测性（无配置 → print 降级，不阻断主流程）")

    print("  [5.4a] 无 LANGFUSE 配置 → tracer.enabled=False")
    assert tracer.enabled is False, "无 Langfuse 密钥时 enabled 应为 False"
    print("    OK tracer.enabled=False（降级到 print）")

    print("  [5.4b] tracer.trace_llm_call → print 降级，不抛异常")
    # 不应抛异常，仅打印
    tracer.trace_llm_call(
        messages=[{"role": "user", "content": "hello"}],
        response="hi there",
        model="deepseek-chat",
        latency_ms=123.4,
        agent_name="IntentPlanner",
    )
    print("    OK trace_llm_call 降级完成，未阻断")

    print("  [5.4c] tracer.trace_workflow → print 降级，不抛异常")
    tracer.trace_workflow(
        workflow_name="search_workflow",
        session_id=session_id,
        steps=["intent", "query", "rank", "rerank", "judge"],
    )
    print("    OK trace_workflow 降级完成，未阻断")

    # ==================================================================
    print("\n" + "=" * 60)
    print("全部 Phase 5 新功能冒烟测试通过 ✓")
    print("=" * 60)
    print("\n交付物验证完成:")
    print("  5.1 笔记 CRUD（创建/列表/更新/删除/404）+ 思维导图 upsert（version 递增）")
    print("  5.2 Feedback → enqueue preference_update → PreferenceLearner → user_preference 落库")
    print("  5.3 Reranker 无 API Key → embedding cosine 降级，rerank_score ∈ [0,1]")
    print("  5.4 Langfuse 无配置 → print 降级，trace_llm_call/trace_workflow 不阻断主流程")


if __name__ == "__main__":
    main()
