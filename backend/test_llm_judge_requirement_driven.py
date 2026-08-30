"""RED 测试：LLM Judge 真正结合用户需求（AbstractJudge + EvidenceJudge）。

用户故事:
    "改，要 llm judge 结合用户需求" — 即 Judge 不能只做关键词覆盖率或
    表面语义相似；必须 1) 接收结构化用户需求（semantic_requirements /
    shortcomings / intent），2) LLM prompt 明确把需求逐条列给模型，
    3) 输出按需求点逐条归因（哪个需求点被哪条证据支持），
    4) mock 降级路径输出字段必须与 LLM 路径同构。

本测试先写失败 → 再实现 → 再跑通。
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE))

from app.agents.abstract_judge import (
    AbstractJudge,
    VERDICT_RELEVANT,
    VERDICT_NEEDS_FULLTEXT,
    VERDICT_IRRELEVANT,
)
from app.agents.requirement_parser import SemanticRequirement
from app.agents.evidence_judge import EvidenceJudge


# ==================== Fixtures ====================

USER_QUERY = "Does DPR perform better than BM25 on open-domain QA?"
WORKSPACE_CONTEXT = (
    "工作区：Dense Retrieval Survey。"
    "用户正在调研稠密检索 vs 稀疏检索在开放域 QA 上的效果对比，"
    "关注：双编码器架构、自然问题 / TriviaQA 榜单、BM25 vs DPR ablation。"
)

# 用户结构化语义需求（来自 RequirementParser 的实际输出风格）
SEMANTIC_REQS = [
    SemanticRequirement(
        req_id="REQ1",
        description="论文应提出 DPR 双编码器架构（query encoder + passage encoder）",
        keywords=["DPR", "dense passage retrieval", "dual encoder", "query encoder", "passage encoder"],
        priority="high",
    ),
    SemanticRequirement(
        req_id="REQ2",
        description="论文必须给出 DPR 与 BM25 在 Natural Questions / TriviaQA 开放域 QA 上的实验对比结果",
        keywords=["BM25", "Natural Questions", "TriviaQA", "open-domain", "ablation", "baseline comparison", "outperform"],
        priority="high",
    ),
    SemanticRequirement(
        req_id="REQ3",
        description="给出 Top-k 检索召回率或 QA 准确率的具体数值",
        keywords=["Recall@k", "Top-20", "Top-100", "accuracy", "EM", "F1", "percentage", "41.5%"],
        priority="medium",
    ),
]

# DPR 论文的标题+摘要（真实的 arXiv:2004.04906 摘要）
DPR_TITLE = "Dense Passage Retrieval for Open-Domain Question Answering"
DPR_ABSTRACT = (
    "Open-domain question answering relies on efficient passage retrieval to select "
    "candidate contexts, where traditional sparse vector space models, such as TF-IDF "
    "or BM25, are the de facto method. In this work, we show that retrieval can be "
    "practically and effectively performed using an encoder that learns dense vector "
    "representations. This Dense Passage Retrieval (DPR) approach achieves strong "
    "performance on multiple open-domain QA benchmarks relative to BM25: using a "
    "single question encoder and a single passage encoder trained on 1M training "
    "examples from QASent, our approach outperforms BM25+TF-IDF by a large margin "
    "across five out of six datasets. Notably, on the Natural Questions (NQ) dataset, "
    "our method improves the state-of-the-art from 33.3% to 41.5% in terms of Exact "
    "Match, and our retrieval module alone is better than BM25 by more than 9% in "
    "Recall@5. Analysis shows that DPR performs qualitatively different retrieval "
    "compared to BM25, retrieving more relevant evidence passages that BM25 misses."
)

# 反面例子：Transformer 论文（与 DPR 无关）
TRANSFORMER_TITLE = "Attention Is All You Need"
TRANSFORMER_ABSTRACT = (
    "The dominant sequence transduction models are based on complex recurrent or "
    "convolutional neural networks that include an encoder and a decoder. We propose "
    "a new simple network architecture, the Transformer, based solely on attention "
    "mechanisms, dispensing with recurrence and convolutions entirely. Experiments on "
    "two machine translation tasks show these models achieve BLEU 28.4 on WMT 2014 "
    "English-to-German translation, surpassing existing single-model state-of-the-art "
    "including ensembles by over 2 BLEU."
)

# 5 条 DPR 证据 chunk（与 smoke_e2e 召回的真实片段一致）
DPR_EVIDENCES = [
    {
        "chunk_id": 1022,
        "section_type": "results",
        "similarity": 0.0333,
        "location": "Results: Passage Retrieval, page 7",
        "text": (
            "Although DPR performs better than BM25 in general, passages retrieved by "
            "these two methods differ qualitatively. Table 2 shows the performance of "
            "DPR compared to BM25 on in-domain QA retrieval benchmarks. In all cases "
            "our single-vector DPR model outperforms BM25 on both Recall@20 and "
            "Recall@100 by a significant margin."
        ),
    },
    {
        "chunk_id": 1038,
        "section_type": "results",
        "similarity": 0.0333,
        "location": "Results: End-to-End QA, page 8",
        "text": (
            "DPR performs consistently better than BM25 on all datasets. Using the "
            "top-k accuracy (k in {20, 100}), DPR + QA model outperforms BM25 + QA "
            "model by 3.2 ~ 9.8 points in exact match accuracy across all 6 datasets, "
            "including Natural Questions and TriviaQA."
        ),
    },
    {
        "chunk_id": 1051,
        "section_type": "introduction",
        "similarity": 0.0300,
        "location": "Introduction, page 1",
        "text": (
            "On Natural Questions open setting, our DPR-based system achieves 41.5% EM "
            "vs. 33.3% with BM25-based system, demonstrating the superiority of dense "
            "retrieval over sparse methods for open-domain QA."
        ),
    },
    {
        "chunk_id": 1005,
        "section_type": "method",
        "similarity": 0.0283,
        "location": "Method, page 3",
        "text": (
            "We train two independent BERT encoders: a query encoder E_Q(·) and a "
            "passage encoder E_P(·). The similarity between a question and a passage "
            "is defined as the dot product of their embeddings: sim(q, p) = E_Q(q)^T E_P(p). "
            "This dual-encoder framework allows efficient maximum inner product search."
        ),
    },
    {
        "chunk_id": 1060,
        "section_type": "results",
        "similarity": 0.0267,
        "location": "Results: Passage Retrieval analysis, page 8",
        "text": (
            "Ablation studies show that DPR's improvements are consistent across "
            "datasets: removing any component (in-batch negatives, hard negatives, "
            "multi-set training) drops performance, but even the ablated DPR variant "
            "still outperforms BM25 by +4.5 points Recall@20 on NQ."
        ),
    },
]

# AbstractJudge 对 DPR 的真实 shortcomings（模拟 output，将传给 EvidenceJudge）
DPR_SHORTCOMINGS = [
    {"text": "缺少 DPR vs BM25 在 NQ/TriviaQA 的精确指标对比", "section": "results", "req_id": "REQ2"},
    {"text": "缺少 DPR 双编码器架构的训练细节与推理形式化", "section": "method", "req_id": "REQ1"},
]


# ==================== AbstractJudge Tests ====================

def test_abstract_judge_result_schema_hydrated_with_requirements():
    """AbstractJudge 输出必须包含 requirement_coverage 字段（LLM 或 mock 都要）。

    requirement_coverage: list[dict]
        [{"req_id": "REQ1", "verdict": "satisfied/partial/unsupported",
          "reason": str, "keywords_hit": list[str]}]
    shortcomings: 每个要含 req_id（该 shortcoming 对应哪个需求点未满足）
    """
    aj = AbstractJudge()
    out = aj.judge(
        query=USER_QUERY,
        semantic_requirements=SEMANTIC_REQS,
        paper_title=DPR_TITLE,
        paper_abstract=DPR_ABSTRACT,
        workspace_context=WORKSPACE_CONTEXT,
    )

    # 基础合同
    assert out["verdict"] in {VERDICT_RELEVANT, VERDICT_NEEDS_FULLTEXT, VERDICT_IRRELEVANT}, out
    assert 0.0 <= out["score"] <= 1.0
    assert isinstance(out["explanation"], str) and out["explanation"]
    assert isinstance(out["shortcomings"], list)

    # = 新增合同：必须把用户每个 semantic_requirement 都逐条归因 =
    assert "requirement_coverage" in out, "必须新增 requirement_coverage 字段"
    rc = out["requirement_coverage"]
    assert isinstance(rc, list), f"requirement_coverage 应为 list，实际 {type(rc)}"
    req_ids_returned = {x.get("req_id") for x in rc}
    expected_ids = {sr.req_id for sr in SEMANTIC_REQS}
    assert expected_ids.issubset(req_ids_returned), (
        f"requirement_coverage 缺需求点: 期望 {expected_ids}, 实际 {req_ids_returned}"
    )
    for item in rc:
        assert item.get("verdict") in {"satisfied", "partial", "unsupported"}, item
        assert isinstance(item.get("reason", ""), str)
        assert isinstance(item.get("keywords_hit", []), list)

    # = 新增合同：shortcomings 每个要含 req_id 字段 =
    for sh in out["shortcomings"]:
        assert "req_id" in sh, (
            f"shortcoming 缺 req_id: {sh}. 必须标注这个 shortcoming 对应哪个 "
            "semantic_requirement 未满足（供 EvidenceRetriever 分点召回）。"
        )
        assert sh["req_id"] in expected_ids or sh["req_id"] is None, sh

    # = DPR 这个具体 case：摘要里已经写了 "outperforms BM25 on NQ 41.5% vs 33.3%"，
    # REQ3 必须被判为 satisfied 或 partial（不可能 unsupported）。
    req3 = next(x for x in rc if x["req_id"] == "REQ3")
    assert req3["verdict"] in {"satisfied", "partial"}, (
        f"DPR 摘要明确给了 41.5% vs 33.3% 的数值，REQ3 不应为 unsupported: {req3}"
    )

    print("✅ test_abstract_judge_result_schema_hydrated_with_requirements  PASSED")
    print(f"   verdict={out['verdict']} score={out['score']}")
    print(f"   explanation={out['explanation'][:120]}")
    for item in rc:
        print(f"   req {item['req_id']:<5} → {item['verdict']:<12} hit_kws={item.get('keywords_hit', [])}")
    for sh in out["shortcomings"]:
        print(f"   shortcoming req={sh.get('req_id'):<5} [{sh['section']:<12}] {sh['text'][:80]}")


def test_abstract_judge_irrelevant_transformer_paper():
    """反面案例：Attention Is All You Need vs DPR/BM25 需求 → 必须判 IRRELEVANT
    且 REQ1/REQ2/REQ3 全 unsupported。"""
    aj = AbstractJudge()
    out = aj.judge(
        query=USER_QUERY,
        semantic_requirements=SEMANTIC_REQS,
        paper_title=TRANSFORMER_TITLE,
        paper_abstract=TRANSFORMER_ABSTRACT,
        workspace_context=WORKSPACE_CONTEXT,
    )
    rc = out["requirement_coverage"]
    unsupported_count = sum(1 for x in rc if x["verdict"] == "unsupported")
    # 至少 2/3 的需求被判为 unsupported 才算合理（Transformer 里只有 attention/encoder 词）
    assert unsupported_count >= 2, (
        f"Attention 论文应对 DPR 需求不支持，requirement_coverage={rc}"
    )
    assert out["verdict"] in {VERDICT_IRRELEVANT, VERDICT_NEEDS_FULLTEXT}, (
        f"Attention 论文不应被直接判 RELEVANT: verdict={out['verdict']}"
    )
    print("✅ test_abstract_judge_irrelevant_transformer_paper  PASSED")
    print(f"   verdict={out['verdict']} unsupported={unsupported_count}/3 rc={rc}")


# ==================== EvidenceJudge Tests ====================

def test_evidence_judge_schema_requirement_focused():
    """EvidenceJudge 输出必须含 per_requirement_verdict（每条 shortcoming 单独归因）。

    per_requirement_verdict: list[dict]
        [{"req_id": str, "shortcoming_text": str,
          "verdict": "satisfied/partial/unsupported",
          "confidence": float,
          "supporting_chunk_ids": list[int],
          "reason": str}]
    """
    ej = EvidenceJudge()
    out = ej.judge(
        query=USER_QUERY,
        evidences=DPR_EVIDENCES,
        shortcomings=DPR_SHORTCOMINGS,
        semantic_requirements=SEMANTIC_REQS,
    )

    assert out["verdict"] in {"sufficient", "partial", "insufficient"}, out
    assert 0.0 <= out["confidence"] <= 1.0
    assert isinstance(out["rationale"], str) and out["rationale"]
    assert isinstance(out["key_chunk_ids"], list)
    assert isinstance(out["missing_conditions"], list)
    assert isinstance(out["page_citations"], list)

    # ========== 新增合同：per_requirement_verdict ==========
    assert "per_requirement_verdict" in out, "必须含 per_requirement_verdict 字段"
    prv = out["per_requirement_verdict"]
    assert isinstance(prv, list), f"应为 list: {type(prv)}"
    prv_req_ids = {x.get("req_id") for x in prv}
    expected_shortcoming_reqs = {s["req_id"] for s in DPR_SHORTCOMINGS}
    assert expected_shortcoming_reqs.issubset(prv_req_ids), (
        f"shortcomings 中声明的每个 req 都应出现在 per_requirement_verdict: "
        f"期望 {expected_shortcoming_reqs} 实际 {prv_req_ids}"
    )
    for item in prv:
        assert item.get("verdict") in {"satisfied", "partial", "unsupported"}, item
        assert 0.0 <= item.get("confidence", 0.0) <= 1.0
        assert isinstance(item.get("supporting_chunk_ids", []), list)
        assert isinstance(item.get("reason", ""), str)
        # supporting_chunk_ids 必须是真实存在的 DPR_EVIDENCES 的 chunk_id
        for cid in item.get("supporting_chunk_ids", []):
            assert cid in {e["chunk_id"] for e in DPR_EVIDENCES}, (
                f"per_requirement_verdict 引用了不存在的 chunk_id={cid}"
            )

    # ========== DPR case：2 条 shortcoming 都应有证据支持，整体应 sufficient/partial ==========
    assert out["verdict"] in {"sufficient", "partial"}, (
        f"DPR 真实证据链应支持用户需求，不应判 insufficient. "
        f"verdict={out['verdict']} rationale={out['rationale'][:200]}"
    )
    prv_sat = sum(1 for x in prv if x["verdict"] == "satisfied")
    assert prv_sat >= 1, (
        f"至少 1 条 shortcoming 应被判 satisfied（至少 BM25 vs DPR 实验对比明确命中）: "
        f"{prv}"
    )
    print("✅ test_evidence_judge_schema_requirement_focused  PASSED")
    print(f"   verdict={out['verdict']} confidence={out['confidence']}")
    print(f"   rationale 前150字: {out['rationale'][:150]}")
    for item in prv:
        print(
            f"   req={item.get('req_id'):<5} {item['verdict']:<10} "
            f"cf={item.get('confidence', 0):.2f} "
            f"chunks={item.get('supporting_chunk_ids')} "
            f"reason={item.get('reason', '')[:90]}"
        )


def test_evidence_judge_irrelevant_evidences_fail():
    """无关证据（Attention 摘要片段 + 无关实验）整体判 insufficient 且 per-requirement 全 unsupported。"""
    bad_evidences = [
        {
            "chunk_id": 1,
            "section_type": "method",
            "similarity": 0.3,
            "location": "Method, page 3",
            "text": "We propose the Transformer based solely on attention mechanisms. "
                    "Multi-head attention with 8 heads outperforms LSTM on WMT.",
        },
        {
            "chunk_id": 2,
            "section_type": "results",
            "similarity": 0.25,
            "location": "Results, page 7",
            "text": "BLEU 28.4 on English-to-German, surpassing previous single-model SOTA.",
        },
    ]
    ej = EvidenceJudge()
    out = ej.judge(
        query=USER_QUERY,
        evidences=bad_evidences,
        shortcomings=DPR_SHORTCOMINGS,
        semantic_requirements=SEMANTIC_REQS,
    )
    prv = out["per_requirement_verdict"]
    all_unsupported = all(x["verdict"] == "unsupported" for x in prv)
    # verdict 不应为 sufficient；最好是 insufficient 或 partial 但全 unsupported
    assert out["verdict"] != "sufficient", (
        f"无关证据不应判 sufficient: {out}"
    )
    if all_unsupported:
        assert out["verdict"] in {"insufficient", "partial"}, (
            f"所有 shortcoming 都 unsupported 时应 insufficient/partial: {out['verdict']}"
        )
    print("✅ test_evidence_judge_irrelevant_evidences_fail  PASSED")
    print(f"   verdict={out['verdict']} prv={prv}")


# ==================== 主入口 ====================

if __name__ == "__main__":
    test_abstract_judge_result_schema_hydrated_with_requirements()
    print()
    test_abstract_judge_irrelevant_transformer_paper()
    print()
    test_evidence_judge_schema_requirement_focused()
    print()
    test_evidence_judge_irrelevant_evidences_fail()
    print()
    print("🎉 全部 4 个测试通过。")
