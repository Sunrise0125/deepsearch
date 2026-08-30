"""RED 测试：deep_verify 日志三侧 + 真实链路冒烟。

TDD 阶段：先写失败测试 → 再实现 → 再跑通。
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE))

from app.agents.abstract_judge import (
    VERDICT_RELEVANT,
    VERDICT_NEEDS_FULLTEXT,
    VERDICT_IRRELEVANT,
)
from app.retrieval.search_logger import SearchLogger


# ==================== Mock helpers ====================


class FakePQ:
    def __init__(self, t, tp, w, r=''):
        self.query_text = t
        self.query_type = tp
        self.weight = w
        self.rationale = r


class FakeC:
    def __init__(self, title, abs_, doi, link, paper_id=None, pdf_url=None):
        self.canonical_title = title
        self.canonical_abstract = abs_
        self.canonical_doi = doi
        self.canonical_source_url = link
        self.canonical_pdf_url = pdf_url
        self.paper_id = paper_id


class FakeRP:
    def __init__(self, rank, title, abs_, doi, link, verdict, score,
                 vf, paper_id=None, pdf_url=None):
        self.rank = rank
        self.canonical = FakeC(title, abs_, doi, link, paper_id=paper_id, pdf_url=pdf_url)
        self.abstract_verdict = verdict
        self.final_score = score
        self.is_verifying = vf


# ==================== T1: Logger deep_verify 新字段结构 ====================


def test_deep_verify_logger_fields():
    tmp = tempfile.mkdtemp(prefix="sl_dv_")
    slog = SearchLogger("Need deep verify RAG", workspace_id=1,
                        log_root=pathlib.Path(tmp))
    slog.record_input(requirement=None, query_context=None,
                      planned_queries_r1=[FakePQ("Retrieval Augmented Generation",
                                                 "topic", 0.9, "核心对象")])
    slog.record_round(round_num=1,
                      per_query_platform_counts={"Retrieval Augmented Generation": {"arxiv": 10}},
                      raw_candidate_count=10, canonical_count=8, passed_filter_count=7,
                      verdict_counts={VERDICT_RELEVANT: 2, VERDICT_NEEDS_FULLTEXT: 2, VERDICT_IRRELEVANT: 3})
    slog.record_checkpoint(checkpoint1_blocked=False, checkpoint2_trigger_round2=False)

    # 真实调用顺序（与 SearchWorkflow 一致）：先 record_output → 再 enqueue 记 deep_verify
    papers = [
        FakeRP(1, "RAG survey 2024", "We review RAG methods.",
               "10.1000/rag", "https://arxiv.org/abs/2401.0001",
               VERDICT_RELEVANT, 0.9, False, paper_id=99),
        FakeRP(2, "DPR: Dense Passage Retrieval", "A dual-encoder dense retriever.",
               "10.1000/dpr", "https://arxiv.org/abs/2004.04906",
               VERDICT_NEEDS_FULLTEXT, 0.85, True, paper_id=101,
               pdf_url="https://arxiv.org/pdf/2004.04906.pdf"),
        FakeRP(3, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
               "The original RAG paper.", "10.1000/rag-orig", "https://arxiv.org/abs/2005.11401",
               VERDICT_NEEDS_FULLTEXT, 0.8, True, paper_id=102,
               pdf_url="https://arxiv.org/pdf/2005.11401.pdf"),
    ]
    slog.record_output(top_k_ranked=papers, final_total_latency_ms=12_000,
                       round_count=1, round2_triggered=False)

    # --- 以下是新增的 deep_verify 调用（待实现的 interface）---
    # process:deep_verify 阶段 1 - enqueue 触发
    enqueue_status = slog.record_deep_verify_enqueue(
        paper_ids=[101, 102],
        need_fulltext_count=2,
        verdict_count_total={VERDICT_RELEVANT: 2, VERDICT_NEEDS_FULLTEXT: 2, VERDICT_IRRELEVANT: 3},
        session_id=42,
    )
    _ = enqueue_status  # type: ignore[assignment]  # 目前返回 None，保留占位
    p = slog.flush()

    assert p, "flush 应返回路径"
    with open(p, encoding='utf-8') as f:
        j = json.load(f)

    # --- 断言 structure ---
    assert "deep_verify" in j["process"], "process 侧必须有 deep_verify 节点"
    dv = j["process"]["deep_verify"]
    assert dv["enqueued"] is True
    assert set(dv["enqueued_paper_ids"]) == {101, 102}
    assert dv["need_fulltext_count_in_topk"] == 2
    assert dv["session_id"] == 42
    assert "enqueue_ts" in dv

    # output 侧必须新增 deep_verify 元信息
    assert "deep_verify" in j["output"], "output 侧必须有 deep_verify 节点"
    odv = j["output"]["deep_verify"]
    assert odv["status"] == "pending"  # enqueue 后，worker 尚未完成时 = pending
    assert odv["total"] == 2
    assert odv["succeeded"] == 0
    assert odv["failed"] == 0
    assert odv["per_paper"] is not None and len(odv["per_paper"]) == 2
    pp = odv["per_paper"]
    assert pp[0]["paper_id"] in (101, 102)
    assert pp[0]["status"] == "pending"
    assert pp[0]["title"].startswith("DPR") or pp[0]["title"].startswith("Retrieval-Aug")

    # 每个 top_k_paper 需新增 deep_verify_link（详情 JSON 的文件名，便于前端定位日志）
    assert j["output"]["deep_verify_log_ref"] is not None

    # schema 版本
    assert j["schema_version"] >= "1.1"

    print("[T1] deep_verify 新字段结构: PASSED")


# ==================== T2: Worker 完成后回填 deep_verify 结果 ====================


def test_deep_verify_worker_result_backfill():
    tmp = tempfile.mkdtemp(prefix="sl_dv_bk_")
    slog = SearchLogger("DV backfill test", workspace_id=1,
                        log_root=pathlib.Path(tmp))
    slog.record_input(requirement=None, query_context=None, planned_queries_r1=[])
    slog.record_round(round_num=1, per_query_platform_counts={},
                      raw_candidate_count=0, canonical_count=0, passed_filter_count=0,
                      verdict_counts={})
    slog.record_checkpoint(checkpoint1_blocked=False, checkpoint2_trigger_round2=False)
    slog.record_deep_verify_enqueue(paper_ids=[101], need_fulltext_count=1,
                                    verdict_count_total={}, session_id=7)
    papers = [FakeRP(1, "DPR", "...", "10.1000/dpr", "",
                     VERDICT_NEEDS_FULLTEXT, 0.85, True, paper_id=101)]
    slog.record_output(top_k_ranked=papers, final_total_latency_ms=100,
                       round_count=1, round2_triggered=False)

    # 模拟 worker 跑完后回填 per-paper 详细结果
    results = [
        {
            "paper_id": 101,
            "status": "succeeded",
            "verdict": "RELEVANT",
            "confidence": 0.82,
            "evidence_count": 3,
            "rationale": "方法章节描述了 dual-encoder 训练过程",
            "steps": {
                "pdf_download": {"ok": True, "bytes": 1_200_000, "ms": 820, "source": "arxiv_pdf_url"},
                "pdf_parse":    {"ok": True, "sections": 7, "bytes": 42_000, "ms": 310},
                "chunking":     {"ok": True, "chunks": 65, "ms": 80},
                "embedding":    {"ok": True, "vector_dim": 1024, "used_model": "mock-stable-hash-v1", "ms": 150},
                "qdrant_write": {"ok": True, "points_written": 65, "collection": "scholar_chunks", "ms": 50},
                "evidence_retrieve": {"ok": True, "top_k_recall": 5, "ms": 110},
                "evidence_judge":    {"ok": True, "verdict": "RELEVANT", "ms": 2050},
            },
            "section_counts": {"abstract": 1, "introduction": 1, "method": 2, "experiments": 1, "results": 1, "conclusion": 1},
            "error": None,
        }
    ]
    batch = {
        "session_id": 7,
        "total": 1,
        "succeeded": 1,
        "failed": 0,
        "results": results,
        "latency_ms": 3520,
    }
    slog.record_deep_verify_result(batch)
    p = slog.flush()
    with open(p, encoding='utf-8') as f:
        j = json.load(f)

    assert j["output"]["deep_verify"]["status"] == "done"
    assert j["output"]["deep_verify"]["succeeded"] == 1
    assert j["output"]["deep_verify"]["failed"] == 0
    assert j["output"]["deep_verify"]["latency_ms"] == 3520
    pp = j["output"]["deep_verify"]["per_paper"][0]
    assert pp["status"] == "succeeded"
    assert pp["verdict"] == "RELEVANT"
    assert pp["evidence_count"] == 3
    # steps 完整链路 7 步都有
    assert set(pp["steps"].keys()) == {
        "pdf_download", "pdf_parse", "chunking", "embedding",
        "qdrant_write", "evidence_retrieve", "evidence_judge",
    }
    assert pp["steps"]["pdf_download"]["ok"] is True
    assert pp["section_counts"]["method"] == 2
    print("[T2] worker 回填 deep_verify 结果: PASSED")


# ==================== T3: 异常情况 enqueue 失败也要记 ====================


def test_deep_verify_enqueue_failure_recorded():
    tmp = tempfile.mkdtemp(prefix="sl_dv_err_")
    slog = SearchLogger("DV fail test", workspace_id=1,
                        log_root=pathlib.Path(tmp))
    slog.record_input(requirement=None, query_context=None, planned_queries_r1=[])
    slog.record_round(round_num=1, per_query_platform_counts={},
                      raw_candidate_count=0, canonical_count=0, passed_filter_count=0,
                      verdict_counts={})
    slog.record_checkpoint(checkpoint1_blocked=False, checkpoint2_trigger_round2=False)
    # enqueue 失败的专门接口
    slog.record_deep_verify_enqueue_failed(
        paper_ids=[101, 102],
        session_id=100,
        error="RedisError: Connection refused",
    )
    slog.record_output(top_k_ranked=[], final_total_latency_ms=100,
                       round_count=1, round2_triggered=False)
    p = slog.flush()
    with open(p, encoding='utf-8') as f:
        j = json.load(f)
    assert j["process"]["deep_verify"]["enqueued"] is False
    assert j["process"]["deep_verify"]["enqueue_error"] == "RedisError: Connection refused"
    assert j["output"]["deep_verify"]["status"] == "enqueue_failed"
    assert j["output"]["deep_verify"]["error"] == "RedisError: Connection refused"
    print("[T3] enqueue 失败日志: PASSED")


# ==================== runner ====================


if __name__ == "__main__":
    passed = 0
    for name, fn in [
        ("T1", test_deep_verify_logger_fields),
        ("T2", test_deep_verify_worker_result_backfill),
        ("T3", test_deep_verify_enqueue_failure_recorded),
    ]:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"\n[{name}] FAILED: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()
            print("——期望 TDD RED: 上述错误是因为 deep_verify 新字段尚未实现，属正常 RED。")
            sys.exit(1)
    print("\n=== ALL TESTS PASSED (3/3) ===")
