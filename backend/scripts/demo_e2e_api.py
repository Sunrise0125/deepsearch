"""
端到端 API 演示脚本：通过真实 HTTP 接口演示 ScholarSpace 搜索 + 深度验证闭环。

为什么存在:
    之前的验证方式都是在测试脚本里直接 import Workflow 调用（脱离 API 层），
    用户希望"通过 API 方式访问，数据库跨轮保存真实数据"，此脚本模拟外部客户端，
    依次调用:
        1. GET  /health                 确认服务存活
        2. GET  /workspace              获取当前用户工作空间列表（默认取 Demo Workspace）
        3. POST /search                 发起完整搜索（Step1~10 + enqueue deep_verify）
        4. GET  /search/{id}            轮询 session 状态（跨轮持久化校验）
        5. GET  /search/{id}/deep-results  轮询深度验证结果

调用前置:
    - ScholarSpace 服务已启动（推荐 start.bat）。
    - backend/.env 中 DEV_BYPASS_AUTH=true（默认注入 dev@scholar.ai 身份）。
    - 或显式携带 JWT: 设置环境变量 SCHOLAR_TOKEN="Bearer xxx..." 。

使用方式:
    cd backend
    python -m scripts.demo_e2e_api                                    # 使用默认 query
    python -m scripts.demo_e2e_api --query "DPR vs BM25 on QA"        # 自定义 query
    python -m scripts.demo_e2e_api --workspace 1 --top-k 10           # 指定 workspace + Top-K
    python -m scripts.demo_e2e_api --base-url http://127.0.0.1:8000   # 指定服务地址
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# requests 非 requirements 强依赖；若缺失走 urllib 兜底
try:
    import requests  # type: ignore
    _HAS_REQUESTS = True
except Exception:  # noqa: BLE001
    _HAS_REQUESTS = False
    import urllib.parse
    import urllib.request


HERE = Path(__file__).parent.parent.resolve()
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _request(method: str, url: str, *, headers: dict, json_body: Any = None, timeout: int = 30) -> tuple[int, str, dict | list | None]:
    """HTTP 请求抽象：优先 requests，缺失则 urllib。"""
    if _HAS_REQUESTS:
        import requests as _rq
        resp = _rq.request(method, url, headers=headers, json=json_body, timeout=timeout)
        parsed = None
        try:
            parsed = resp.json()
        except Exception:  # noqa: BLE001
            parsed = None
        return resp.status_code, resp.text, parsed
    import urllib.parse as _up
    import urllib.request as _ur
    data = None
    hdr = dict(headers)
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        hdr.setdefault("Content-Type", "application/json")
    req = _ur.Request(url, data=data, headers=hdr, method=method.upper())
    try:
        with _ur.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            parsed = None
            try:
                parsed = json.loads(body)
            except Exception:  # noqa: BLE001
                parsed = None
            return resp.status, body, parsed
    except Exception as exc:  # noqa: BLE001
        body = str(exc)
        return 599, body, None


def _default_headers() -> dict[str, str]:
    """构造默认请求头：优先环境变量 SCHOLAR_TOKEN，否则依赖 bypass。"""
    headers = {"Accept": "application/json"}
    token = os.environ.get("SCHOLAR_TOKEN")
    if token:
        if not token.lower().startswith("bearer "):
            token = f"Bearer {token}"
        headers["Authorization"] = token
    dev_uid = os.environ.get("SCHOLAR_DEV_USER_ID")
    if dev_uid:
        headers["X-Dev-User-Id"] = dev_uid
    return headers


def _choose_workspace_id(base_url: str, headers: dict, prefer_id: int | None) -> int:
    """GET /workspace 获取当前用户 workspace 列表，返回合适的 workspace_id。"""
    status, _, payload = _request("GET", f"{base_url}/workspace", headers=headers)
    if status != 200 or not isinstance(payload, list):
        raise RuntimeError(f"获取工作空间列表失败: status={status}, body={payload}")
    if not payload:
        raise RuntimeError(
            "当前用户没有任何工作空间。请先运行 `python -m scripts.seed_data --dev`。"
        )
    if prefer_id is not None:
        for w in payload:
            if int(w.get("id", -1)) == int(prefer_id):
                print(f"[demo] 使用指定 workspace id={prefer_id}（name='{w.get('name')}'）。")
                return int(prefer_id)
    # 优先 Demo Workspace，其次任意 workspace
    for w in payload:
        if w.get("name") == "Demo Workspace":
            print(f"[demo] 使用 Demo Workspace id={w.get('id')}。")
            return int(w["id"])
    fallback = payload[0]
    print(f"[demo] 未找到 Demo Workspace，回退到第一个 workspace id={fallback.get('id')}。")
    return int(fallback["id"])


def _pretty_print_search_results(resp_json: dict) -> None:
    """打印 POST /search 返回的响应摘要。"""
    session = resp_json.get("session", {})
    results = resp_json.get("results", [])
    print("\n==== 搜索结果摘要 ====")
    print(f"  session_id={session.get('session_id')}  status={session.get('status')}")
    stats_fields = [
        ("query_count", "query"),
        ("provider_count", "平台"),
        ("raw_candidate_count", "原始候选"),
        ("canonical_count", "去重后"),
        ("passed_filter_count", "硬过滤后"),
        ("judged_yes_count", "Abstract通过"),
        ("final_result_count", "最终TopK"),
        ("total_latency_ms", "总耗时(ms)"),
        ("round_count", "轮次"),
        ("round2_triggered", "触发二轮"),
    ]
    for key, label in stats_fields:
        if key in session and session[key] is not None:
            print(f"  {label}: {session[key]}")
    print(f"\n  返回论文 {len(results)} 篇（按 final_score 降序）：")
    for i, paper in enumerate(results[:10], 1):
        verdict = paper.get("abstract_verdict")
        score = paper.get("final_score")
        title = (paper.get("title") or "")[:80]
        year = paper.get("year")
        need = paper.get("is_verifying") or verdict == "NEEDS_FULLTEXT"
        mark = " [DEEP]" if need else ""
        print(f"    {i:>2}. [{verdict or '?':<14}] score={score:.3f}  {year or '----'}  {title}{mark}")
    if len(results) > 10:
        print(f"    ... 其余 {len(results) - 10} 篇省略。")


def _wait_session_completed(base_url: str, headers: dict, session_id: int, max_s: int = 15) -> dict:
    """GET /search/{id} 轮询 session，直到 status != processing 或超时。"""
    deadline = time.time() + max_s
    last = {}
    while time.time() < deadline:
        status, _, payload = _request(
            "GET", f"{base_url}/search/{session_id}", headers=headers, timeout=10,
        )
        if status == 200 and isinstance(payload, dict):
            last = payload
            st = payload.get("status", "")
            if st and st != "processing":
                return last
        time.sleep(1)
    return last


def _poll_deep_results(
    base_url: str, headers: dict, session_id: int, max_s: int = 600,
) -> dict:
    """轮询 GET /search/{id}/deep-results，直到 verifying_count=0 或超时。"""
    print(f"\n==== 轮询深度验证结果（session_id={session_id}，最长 {max_s}s） ====")
    deadline = time.time() + max_s
    last: dict = {}
    while time.time() < deadline:
        status, _, payload = _request(
            "GET", f"{base_url}/search/{session_id}/deep-results",
            headers=headers, timeout=20,
        )
        if status != 200 or not isinstance(payload, dict):
            print(f"  [{time.strftime('%H:%M:%S')}] 请求 deep-results 失败：status={status}")
        else:
            last = payload
            total = int(payload.get("total_needs_fulltext") or 0)
            verifying = int(payload.get("verifying_count") or 0)
            done = int(payload.get("done_count") or 0)
            session_status = payload.get("session_status")
            print(
                f"  [{time.strftime('%H:%M:%S')}] session_status={session_status}  "
                f"total={total}  verifying={verifying}  done={done}"
            )
            if total > 0 and verifying == 0:
                print("  深度验证全部完成（verifying_count=0）。")
                break
        time.sleep(5)
    return last


def _pretty_print_deep(resp: dict) -> None:
    """打印深验结果摘要。"""
    results = resp.get("results") or []
    print("\n==== 深度验证结果摘要 ====")
    print(f"  session_status={resp.get('session_status')}")
    print(f"  total_needs_fulltext={resp.get('total_needs_fulltext')}  "
          f"verifying={resp.get('verifying_count')}  done={resp.get('done_count')}")
    for i, p in enumerate(results, 1):
        title = (p.get("title") or "")[:80]
        print(f"  {i}. {title}")
        print(f"     abstract_verdict={p.get('abstract_verdict')}  "
              f"final_score={p.get('final_score'):.3f}" if p.get("final_score") is not None else "")
        ev = p.get("evidence_verdict")
        if ev:
            print(f"     evidence_verdict={ev}  confidence={p.get('evidence_confidence')}  "
                  f"evidence_count={p.get('evidence_count')}")
            rat = (p.get("evidence_rationale") or "")[:240]
            if rat:
                print(f"     rationale: {rat}")
        elif resp.get("verifying_count", 0) or resp.get("done_count", 0):
            print(f"     evidence_verdict=null（深验未完成，仍在进行中）")
        else:
            print(f"     evidence_verdict=null（无深验任务，或 worker 未消费任务）")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ScholarSpace 端到端 API 演示脚本（通过真实 HTTP 接口调用）",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8001", help="后端服务地址")
    parser.add_argument(
        "--query",
        default="Does DPR perform better than BM25 on open-domain QA?",
        help="用户原始需求（raw_query）",
    )
    parser.add_argument("--top-k", type=int, default=10, help="最终返回 Top-K（默认 10）")
    parser.add_argument("--workspace", type=int, default=None, help="指定 workspace_id（不指定则用 Demo Workspace）")
    parser.add_argument("--no-deep", action="store_true", help="跳过深验轮询（仅跑搜索同步部分）")
    parser.add_argument("--deep-timeout", type=int, default=600, help="深验轮询最大等待秒数（默认 600s）")
    parser.add_argument(
        "--save",
        action="store_true",
        help="将搜索响应和深验响应写入 backend/logs/demo_e2e/ 目录",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    headers = _default_headers()

    print(f"[demo] base_url={base_url}  query='{args.query}'  top_k={args.top_k}")
    if "Authorization" in headers:
        print("[demo] 使用 SCHOLAR_TOKEN 身份。")
    else:
        print("[demo] 未检测到 SCHOLAR_TOKEN，依赖后端 DEV_BYPASS_AUTH=true 自动注入 dev 身份。")

    # 1) 健康检查
    print("\n[demo] 1/5 健康检查 ...")
    status, _, payload = _request("GET", f"{base_url}/health", headers=headers, timeout=10)
    if status != 200:
        raise RuntimeError(f"健康检查失败: HTTP {status}. 请先运行 start.bat 启动服务。")
    print(f"  /health -> {json.dumps(payload, ensure_ascii=False)}")

    # 2) 选择 workspace
    print("\n[demo] 2/5 获取工作空间列表 ...")
    workspace_id = _choose_workspace_id(base_url, headers, args.workspace)

    # 3) 发起搜索
    print(f"\n[demo] 3/5 POST /search（workspace_id={workspace_id}, raw_query='{args.query}'）...")
    req_body = {
        "workspace_id": workspace_id,
        "raw_query": args.query,
        "top_k": args.top_k,
    }
    status, _, search_resp = _request(
        "POST", f"{base_url}/search", headers=headers, json_body=req_body, timeout=600,
    )
    if status != 200 or not isinstance(search_resp, dict):
        print(f"[错误] 搜索失败: HTTP {status}")
        if isinstance(search_resp, dict) and "detail" in search_resp:
            print(f"  detail: {search_resp['detail']}")
        sys.exit(1)
    _pretty_print_search_results(search_resp)
    session_id = int(search_resp.get("session", {}).get("session_id", 0))
    if session_id <= 0:
        print("[警告] session_id 无效，无法继续查询深验。")
        return

    if args.save:
        save_dir = HERE / "logs" / "demo_e2e"
        save_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        p = save_dir / f"search_{session_id}_{ts}.json"
        p.write_text(json.dumps(search_resp, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[demo] 搜索响应已保存: {p}")

    # 4) 轮询 session 状态（确认数据库跨轮保存正常）
    print(f"\n[demo] 4/5 GET /search/{session_id} 校验 session 持久化 ...")
    sess = _wait_session_completed(base_url, headers, session_id, max_s=15)
    if sess:
        print(f"  session status={sess.get('status')}  final_result_count={sess.get('final_result_count')}  "
              f"top_k={sess.get('top_k')}  workspace_id={sess.get('workspace_id')}")
    else:
        print("  [警告] 无法读取 session，可能鉴权失败或路由异常。")

    if args.no_deep:
        print("\n[demo] 已跳过深度验证轮询（--no-deep）。")
        return

    # 5) 轮询深验结果
    deep = _poll_deep_results(base_url, headers, session_id, max_s=args.deep_timeout)
    _pretty_print_deep(deep)

    if args.save and deep:
        save_dir = HERE / "logs" / "demo_e2e"
        save_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        p = save_dir / f"deep_{session_id}_{ts}.json"
        p.write_text(json.dumps(deep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[demo] 深验响应已保存: {p}")


if __name__ == "__main__":
    main()
