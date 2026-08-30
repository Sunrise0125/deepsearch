"""
平台召回质量评测脚本。

为什么存在:
    评测各 Provider（semantic_scholar / arxiv / local / openalex / pubmed）
    在真实搜索中的召回质量，收集以下指标：
        - raw_count        每平台原始召回数
        - effective_count  该平台论文出现在最终 Top-K 结果中的数量
        - 召回贡献率       effective / raw
        - 召回贡献占比     该平台 effective / 全平台 effective total
    以及本地论文库（local provider）从 Q1→Q20 的召回贡献率变化趋势。

流程:
    1. 注册新用户（或复用已有）
    2. 创建工作空间（领域"人工智能"），等待异步初始化完成
    3. 逐个搜索 golden_test.json 的 20 个 query（POST /search, top_k=10）
    4. 每个 query 记录 Top-10 结果 + 查 DB search_candidate 表获取 per-provider raw_count
    5. 汇总输出每平台平均指标 + local 趋势

使用方式:
    cd backend
    python -m scripts.eval_platform_metrics
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests

HERE = Path(__file__).parent.parent.resolve()
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

GOLDEN_TEST_PATH = (HERE.parent / "golden_test.json").resolve()
REPORT_DIR = HERE / "logs" / "eval"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 领域描述
AI_DOMAIN_DESCRIPTION = (
    "人工智能（Artificial Intelligence）研究如何使计算机系统具备感知、"
    "学习、推理、决策、生成和自主执行任务的能力。"
    "该领域涵盖机器学习、深度学习、自然语言处理、计算机视觉、"
    "知识表示与推理、强化学习、生成式人工智能、大语言模型、"
    "多模态学习、智能体以及人工智能安全与可信性等方向。"
)


def _request(method: str, url: str, *, headers: dict, json_body: Any = None, timeout: int = 600) -> tuple[int, Any]:
    """HTTP 请求封装，返回 (status, parsed_json)。"""
    resp = requests.request(method, url, headers=headers, json=json_body, timeout=timeout)
    parsed = None
    try:
        parsed = resp.json()
    except Exception:
        pass
    return resp.status_code, parsed


def _register_user(base_url: str, email: str, name: str, password: str) -> dict:
    """POST /auth/register 注册新用户，返回 LoginResponse。"""
    status, payload = _request(
        "POST", f"{base_url}/auth/register",
        headers={"Content-Type": "application/json"},
        json_body={"email": email, "name": name, "password": password},
    )
    if status == 201 and isinstance(payload, dict):
        return payload
    # 可能已注册，尝试登录
    status2, payload2 = _request(
        "POST", f"{base_url}/auth/login",
        headers={"Content-Type": "application/json"},
        json_body={"email": email, "password": password},
    )
    if status2 == 200 and isinstance(payload2, dict):
        return payload2
    raise RuntimeError(f"注册/登录失败: register={status}, login={status2}")


def _create_workspace(base_url: str, token: str, name: str, description: str) -> dict:
    """POST /workspace 创建工作空间。"""
    status, payload = _request(
        "POST", f"{base_url}/workspace",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json_body={"name": name, "description": description},
    )
    if status == 201 and isinstance(payload, dict):
        return payload
    raise RuntimeError(f"创建工作空间失败: {status} {payload}")


def _get_workspace(base_url: str, token: str, workspace_id: int) -> dict:
    """GET /workspace/{id} 获取工作空间详情（含 status）。"""
    status, payload = _request(
        "GET", f"{base_url}/workspace/{workspace_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    if status == 200 and isinstance(payload, dict):
        return payload
    raise RuntimeError(f"获取工作空间失败: {status}")


def _wait_workspace_active(base_url: str, token: str, workspace_id: int, max_s: int = 300) -> dict:
    """轮询工作空间状态，直到 status='active' 或超时。"""
    deadline = time.time() + max_s
    last = {}
    while time.time() < deadline:
        last = _get_workspace(base_url, token, workspace_id)
        status = last.get("status")
        if status == "active":
            print(f"  工作空间已激活（{max_s - int(deadline - time.time())}s）")
            return last
        print(f"  [{time.strftime('%H:%M:%S')}] workspace status={status}，等待初始化...")
        time.sleep(10)
    print(f"  [警告] 工作空间初始化超时（{max_s}s），当前 status={last.get('status')}")
    return last


def _search(base_url: str, auth_headers: dict, workspace_id: int, query: str, top_k: int = 10) -> dict:
    """POST /search 发起搜索，返回完整响应。

    auth_headers 可为 {"Authorization": "Bearer xxx"} 或 {"X-Dev-User-Id": "6"}。
    """
    headers = {**auth_headers, "Content-Type": "application/json"}
    status, payload = _request(
        "POST", f"{base_url}/search",
        headers=headers,
        json_body={"workspace_id": workspace_id, "raw_query": query, "top_k": top_k},
        timeout=600,
    )
    if status == 200 and isinstance(payload, dict):
        return payload
    raise RuntimeError(f"搜索失败: HTTP {status} detail={payload.get('detail') if isinstance(payload, dict) else payload}")


def _query_raw_count_per_provider(session_id: int) -> dict[str, int]:
    """查数据库 search_candidate 表，返回 {provider: raw_count}。"""
    from app.core.database import SessionLocal
    from sqlalchemy import text
    db = SessionLocal()
    rows = db.execute(text(
        "SELECT provider, COUNT(*) as cnt FROM search_candidate "
        "WHERE session_id = :sid GROUP BY provider ORDER BY cnt DESC"
    ), {"sid": session_id}).mappings().all()
    db.close()
    return {r["provider"]: int(r["cnt"]) for r in rows}


def _compute_effective_count(results: list[dict]) -> dict[str, int]:
    """从 Top-K 结果的 source_providers 归因 effective_count per provider。

    一篇论文的 source_providers 可能含多个平台，每个平台都 +1
    （因为它确实贡献了这篇论文到最终结果）。
    """
    effective = defaultdict(int)
    for paper in results:
        providers = paper.get("source_providers") or []
        for p in providers:
            effective[p] += 1
    return dict(effective)


def _compute_metrics(raw: dict[str, int], effective: dict[str, int]) -> dict[str, dict]:
    """计算每平台的指标。"""
    all_providers = set(list(raw.keys()) + list(effective.keys()))
    total_effective = sum(effective.values())
    metrics = {}
    for p in sorted(all_providers):
        r = raw.get(p, 0)
        e = effective.get(p, 0)
        metrics[p] = {
            "raw_count": r,
            "effective_count": e,
            "recall_rate": round(e / r, 4) if r > 0 else 0.0,
            "contribution_share": round(e / total_effective, 4) if total_effective > 0 else 0.0,
        }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="平台召回质量评测脚本")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001", help="后端服务地址")
    parser.add_argument("--top-k", type=int, default=10, help="每个 query 返回 Top-K（默认 10）")
    parser.add_argument("--email", default=f"eval_{int(time.time())}@scholar.ai", help="评测用户邮箱")
    parser.add_argument("--workspace-id", type=int, default=None, help="复用已有 workspace（跳过创建+初始化）")
    parser.add_argument("--dev-user-id", type=int, default=None,
                        help="DEV_BYPASS_AUTH 模式：跳过注册，直接用 X-Dev-User-Id 头（需配合 --workspace-id）")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    top_k = args.top_k

    # ===== 1. 加载 golden_test.json =====
    print("=" * 60)
    print("平台召回质量评测")
    print("=" * 60)
    with open(GOLDEN_TEST_PATH, encoding="utf-8") as f:
        golden = json.load(f)
    print(f"加载 golden_test.json: {len(golden)} 个 query")

    # ===== 2. 注册/复用用户 =====
    if args.dev_user_id is not None:
        # DEV_BYPASS_AUTH 模式：跳过注册，用 X-Dev-User-Id 头
        user_id = args.dev_user_id
        token = None  # 无需 JWT
        auth_headers = {"X-Dev-User-Id": str(user_id)}
        print(f"\n[1/4] DEV_BYPASS_AUTH 模式：复用用户 ID={user_id}")
    else:
        print(f"\n[1/4] 注册评测用户: {args.email}")
        login_resp = _register_user(base_url, args.email, "Eval User", "eval123456")
        token = login_resp.get("access_token")
        user = login_resp.get("user", {})
        user_id = user.get("id")
        auth_headers = {"Authorization": f"Bearer {token}"}
        print(f"  用户 ID={user_id}, token 已获取")

    # ===== 3. 创建/复用工作空间 =====
    if args.workspace_id is not None:
        workspace_id = args.workspace_id
        print(f"\n[2/4] 复用已有工作空间 id={workspace_id}")
    elif args.dev_user_id is not None:
        raise ValueError("DEV_BYPASS_AUTH 模式必须配合 --workspace-id 使用")
    else:
        print(f"\n[2/4] 创建工作空间: 人工智能")
        ws = _create_workspace(base_url, token, "人工智能评测", AI_DOMAIN_DESCRIPTION)
        workspace_id = ws["id"]
        print(f"  workspace_id={workspace_id}, status={ws['status']}")
        print("  等待异步初始化（论文检索→入库→向量化→知识抽取）...")
        _wait_workspace_active(base_url, token, workspace_id, max_s=600)

    # ===== 4. 逐个搜索 golden_test 的 20 个 query =====
    print(f"\n[3/4] 开始逐个搜索 {len(golden)} 个 query（top_k={top_k}）")
    print("-" * 60)

    per_query_records = []         # 每个 query 的完整记录
    provider_accumulator = defaultdict(lambda: {"raw": 0, "effective": 0, "queries": 0})
    local_trend = []               # local 平台 Q1→Q20 趋势

    for i, sample in enumerate(golden):
        qid = sample["query_id"]
        raw_query = sample["raw_query"]
        category = sample.get("category", "")
        print(f"\n  [{i+1}/{len(golden)}] {qid} ({category}): {raw_query[:60]}...")

        # 搜索
        try:
            search_resp = _search(base_url, auth_headers, workspace_id, raw_query, top_k=top_k)
        except Exception as e:
            print(f"    [错误] {e}")
            continue

        session = search_resp.get("session", {})
        results = search_resp.get("results", [])
        session_id = session.get("session_id", 0)
        status = session.get("status")
        latency = session.get("total_latency_ms")
        print(f"    session_id={session_id} status={status} results={len(results)} latency={latency}ms")

        # 从 DB 查 per-provider raw_count
        raw_counts = _query_raw_count_per_provider(session_id)

        # 从 results 的 source_providers 归因 effective_count
        effective_counts = _compute_effective_count(results)

        # 计算指标
        metrics = _compute_metrics(raw_counts, effective_counts)

        # 记录每平台累加值
        for p, m in metrics.items():
            provider_accumulator[p]["raw"] += m["raw_count"]
            provider_accumulator[p]["effective"] += m["effective_count"]
            provider_accumulator[p]["queries"] += 1

        # local 趋势
        local_raw = raw_counts.get("local", 0)
        local_eff = effective_counts.get("local", 0)
        local_rate = round(local_eff / local_raw, 4) if local_raw > 0 else 0.0
        local_trend.append({
            "query_id": qid,
            "query": raw_query[:60],
            "local_raw": local_raw,
            "local_effective": local_eff,
            "local_recall_rate": local_rate,
        })
        print(f"    local: raw={local_raw} effective={local_eff} rate={local_rate}")
        for p, m in metrics.items():
            print(f"    {p}: raw={m['raw_count']} eff={m['effective_count']} rate={m['recall_rate']} share={m['contribution_share']}")

        # 保存单条记录
        per_query_records.append({
            "query_id": qid,
            "raw_query": raw_query,
            "category": category,
            "session_id": session_id,
            "status": status,
            "latency_ms": latency,
            "results": [
                {
                    "rank": p.get("rank"),
                    "paper_id": p.get("paper_id"),
                    "title": (p.get("title") or "")[:100],
                    "year": p.get("year"),
                    "doi": p.get("doi"),
                    "source_providers": p.get("source_providers"),
                    "primary_source": p.get("primary_source"),
                    "abstract_verdict": p.get("abstract_verdict"),
                    "final_score": round(p.get("final_score", 0), 4) if p.get("final_score") else None,
                }
                for p in results[:top_k]
            ],
            "platform_metrics": metrics,
        })

    # ===== 5. 汇总输出 =====
    print("\n" + "=" * 60)
    print("[4/4] 汇总报告")
    print("=" * 60)

    # 每平台平均指标
    provider_summary = {}
    print("\n--- 每平台平均指标 ---")
    print(f"{'平台':<20} {'平均raw':>8} {'平均eff':>8} {'平均贡献率':>10} {'平均贡献占比':>12} {'覆盖query数':>12}")
    print("-" * 75)
    for p, acc in sorted(provider_accumulator.items()):
        q_count = acc["queries"]
        avg_raw = round(acc["raw"] / q_count, 1) if q_count > 0 else 0
        avg_eff = round(acc["effective"] / q_count, 1) if q_count > 0 else 0
        avg_rate = round(acc["effective"] / acc["raw"], 4) if acc["raw"] > 0 else 0.0
        total_eff_all = sum(a["effective"] for a in provider_accumulator.values())
        avg_share = round(acc["effective"] / total_eff_all, 4) if total_eff_all > 0 else 0.0
        provider_summary[p] = {
            "avg_raw_count": avg_raw,
            "avg_effective_count": avg_eff,
            "avg_recall_rate": avg_rate,
            "avg_contribution_share": avg_share,
            "total_raw": acc["raw"],
            "total_effective": acc["effective"],
            "query_coverage": q_count,
        }
        print(f"{p:<20} {avg_raw:>8} {avg_eff:>8} {avg_rate:>10} {avg_share:>12} {q_count:>12}")

    # local 趋势
    print("\n--- 本地论文库召回贡献率趋势（Q1→Q20）---")
    print(f"{'Query':<8} {'raw':>6} {'eff':>6} {'rate':>8}")
    print("-" * 32)
    for t in local_trend:
        print(f"{t['query_id']:<8} {t['local_raw']:>6} {t['local_effective']:>6} {t['local_recall_rate']:>8}")

    # 保存完整报告
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "user_email": args.email,
        "workspace_id": workspace_id,
        "top_k": top_k,
        "total_queries": len(golden),
        "successful_queries": len(per_query_records),
        "provider_summary": provider_summary,
        "local_trend": local_trend,
        "per_query_records": per_query_records,
    }
    report_path = REPORT_DIR / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整报告已保存: {report_path}")


if __name__ == "__main__":
    main()
