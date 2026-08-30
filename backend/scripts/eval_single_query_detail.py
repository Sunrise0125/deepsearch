"""
单 Query 完整检索流程详细输出脚本。

职责描述:
    对指定 query 发起一次完整搜索，输出：
        1. 原始 query 内容
        2. 检索过程中各平台（provider）的原始召回论文数量
        3. 最终返回的 Top-K 论文列表（含 title / doi / arxiv_id / provider / verdict）

调用流程:
    python -m scripts.eval_single_query_detail --query "retrieval-augmented generation survey" --workspace-id 5 --dev-user-id 6
    或复用 golden_test.json 的第 N 个:
    python -m scripts.eval_single_query_detail --golden-index 0 --workspace-id 5 --dev-user-id 6

数据库:
    读: search_candidate（按 session_id + provider 分组统计）、search_session
    无写。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
from sqlalchemy import text as sql_text

# 确保能 import app.*
_BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND_DIR))
os.chdir(_BACKEND_DIR)

from app.core.database import SessionLocal  # noqa: E402

GOLDEN_TEST_PATH = _BACKEND_DIR.parent / "golden_test.json"


def _search(base_url: str, dev_user_id: int, workspace_id: int, query: str, top_k: int = 10) -> dict:
    """POST /search 发起搜索。"""
    headers = {"X-Dev-User-Id": str(dev_user_id), "Content-Type": "application/json"}
    resp = requests.post(
        f"{base_url}/search",
        headers=headers,
        json={"workspace_id": workspace_id, "raw_query": query, "top_k": top_k},
        timeout=600,
    )
    resp.raise_for_status()
    return resp.json()


def _query_provider_counts(session_id: int) -> dict[str, dict]:
    """
    从 search_candidate 表按 provider 分组统计。

    返回:
        {provider: {"raw": count, "candidates": [title_snapshot, ...]}}
    """
    db = SessionLocal()
    try:
        rows = db.execute(
            sql_text(
                "SELECT provider, COUNT(*) AS cnt, "
                "STRING_AGG(DISTINCT COALESCE(title_snapshot, 'N/A'), ' || ') AS titles "
                "FROM search_candidate WHERE session_id = :sid "
                "GROUP BY provider ORDER BY cnt DESC"
            ),
            {"sid": session_id},
        ).fetchall()
        result = {}
        for row in rows:
            result[row[0]] = {
                "raw_count": row[1],
                "title_samples": (row[2] or "")[:200],
            }
        return result
    finally:
        db.close()


def _query_paper_details(session_id: int) -> list[dict]:
    """
    从 search_candidate JOIN paper 获取每篇候选论文的详细信息。

    返回: [{provider, title, doi, arxiv_id}, ...]
    """
    db = SessionLocal()
    try:
        rows = db.execute(
            sql_text(
                "SELECT sc.provider, sc.title_snapshot, p.doi, p.arxiv_id, "
                "sc.passed_filter, sc.filter_reason "
                "FROM search_candidate sc "
                "LEFT JOIN paper p ON sc.paper_id = p.id "
                "WHERE sc.session_id = :sid "
                "ORDER BY sc.id",
            ),
            {"sid": session_id},
        ).fetchall()
        result = []
        for row in rows:
            result.append({
                "provider": row[0],
                "title": row[1],
                "doi": row[2],
                "arxiv_id": row[3],
                "passed_filter": row[4],
                "filter_reason": row[5],
            })
        return result
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="单 Query 完整检索流程详细输出")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--query", default=None, help="直接指定 query 文本")
    parser.add_argument("--golden-index", type=int, default=None, help="使用 golden_test.json 第 N 个 query（0-based）")
    parser.add_argument("--workspace-id", type=int, required=True)
    parser.add_argument("--dev-user-id", type=int, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    # 获取 query 文本
    if args.query is not None:
        raw_query = args.query
        query_id = "custom"
    elif args.golden_index is not None:
        with open(GOLDEN_TEST_PATH, encoding="utf-8") as f:
            golden = json.load(f)
        sample = golden[args.golden_index]
        raw_query = sample["raw_query"]
        query_id = sample.get("query_id", f"golden_{args.golden_index}")
    else:
        parser.error("必须指定 --query 或 --golden-index")

    print("=" * 80)
    print("单 Query 完整检索流程详细输出")
    print("=" * 80)

    # 1. 输出 query
    print(f"\n[Query ID] {query_id}")
    print(f"[原始查询] {raw_query}")
    print(f"[工作空间] workspace_id={args.workspace_id}")
    print(f"[Top-K] {args.top_k}")

    # 2. 发起搜索
    print(f"\n[发起搜索] ...")
    t0 = time.time()
    resp = _search(args.base_url, args.dev_user_id, args.workspace_id, raw_query, args.top_k)
    elapsed = time.time() - t0

    session = resp.get("session", {})
    session_id = session.get("session_id", 0)
    results = resp.get("results", [])
    round2_triggered = resp.get("round2_triggered", False)
    final_latency = resp.get("final_latency_ms", 0)

    print(f"[Session] id={session_id}, status={session.get('status')}")
    print(f"[耗时] {elapsed:.1f}s (API报 latency={final_latency}ms)")
    print(f"[Round2] triggered={round2_triggered}")
    print(f"[最终结果] {len(results)} 篇论文")

    # 3. 各平台原始召回数量
    print(f"\n{'=' * 80}")
    print("[各平台召回数量] (search_candidate 表按 provider 分组)")
    print(f"{'=' * 80}")
    provider_counts = _query_provider_counts(session_id)
    total_raw = 0
    for prov, info in provider_counts.items():
        cnt = info["raw_count"]
        total_raw += cnt
        print(f"  {prov:20s}  raw={cnt:4d}  标题样本: {info['title_samples'][:80]}")
    print(f"  {'TOTAL':20s}  raw={total_raw:4d}")

    # 4. 最终 Top-K 论文列表（含 DOI）
    print(f"\n{'=' * 80}")
    print(f"[最终 Top-{len(results)} 论文列表] (含 DOI / arXiv ID)")
    print(f"{'=' * 80}")
    for i, paper in enumerate(results, 1):
        title = paper.get("title", "N/A")
        doi = paper.get("doi") or "—"
        arxiv_id = paper.get("arxiv_id") or "—"
        providers = paper.get("source_providers") or []
        primary = paper.get("primary_source") or "—"
        verdict = paper.get("abstract_verdict") or "—"
        score = paper.get("ranking_score")
        score_str = f"{score:.4f}" if score is not None else "—"
        print(f"\n  [{i:2d}] {title}")
        print(f"       DOI: {doi}")
        print(f"       arXiv: {arxiv_id}")
        print(f"       Provider: {primary} (全部: {', '.join(providers) if providers else '—'})")
        print(f"       Verdict: {verdict}  Score: {score_str}")

    # 5. 数据库中所有候选论文的详细信息（含 DOI）
    print(f"\n{'=' * 80}")
    print("[数据库候选论文详情] (search_candidate JOIN paper)")
    print(f"{'=' * 80}")
    details = _query_paper_details(session_id)
    for i, d in enumerate(details, 1):
        title = (d["title"] or "N/A")[:70]
        doi = d["doi"] or "—"
        arxiv = d["arxiv_id"] or "—"
        passed = "PASS" if d["passed_filter"] else "FILTERED"
        reason = d["filter_reason"] or ""
        print(f"  [{i:3d}] {d['provider']:18s} {passed:8s} doi={doi:30s} arxiv={arxiv:18s} | {title}")
        if reason:
            print(f"        filter_reason: {reason}")

    # 6. 保存为 JSON
    output_dir = _BACKEND_DIR / "logs" / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_qid = query_id.replace(" ", "_")[:30]
    out_path = output_dir / f"detail_{safe_qid}_{ts}.json"

    report = {
        "query_id": query_id,
        "raw_query": raw_query,
        "workspace_id": args.workspace_id,
        "session_id": session_id,
        "top_k": args.top_k,
        "round2_triggered": round2_triggered,
        "latency_ms": final_latency,
        "provider_counts": provider_counts,
        "total_raw": total_raw,
        "final_results": [
            {
                "rank": i,
                "title": p.get("title"),
                "doi": p.get("doi"),
                "arxiv_id": p.get("arxiv_id"),
                "primary_source": p.get("primary_source"),
                "source_providers": p.get("source_providers"),
                "abstract_verdict": p.get("abstract_verdict"),
                "ranking_score": p.get("ranking_score"),
            }
            for i, p in enumerate(results, 1)
        ],
        "all_candidates_detail": details,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n[报告已保存] {out_path}")


if __name__ == "__main__":
    main()
