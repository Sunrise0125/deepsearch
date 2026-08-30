"""
EvidenceRetriever：论文 Chunk 级 Hybrid Retrieval（BM25 + Qdrant Dense + RRF 融合）。

责任描述：
    在指定论文的 Chunk 空间内，从"需求文本"召回与 query 最相关的 Top-K 证据片段，
    供 Evidence Judge 评估是否构成对需求的有效证据。

    本模块负责"召回"（recall + rank），不负责"判定"（judge）。
    召回采用双通道混合检索：
        - Dense 通道：Qdrant paper_chunks collection 做向量检索（语义召回）。
        - BM25 通道：内存 BM25 在该论文 Chunk 文本上做关键词召回（词面召回）。
        - RRF 融合：按 Reciprocal Rank Fusion 公式合并两路排名，取 Top-K。

    Qdrant 不可用时，Dense 通道降级到"paper_chunk 表读文本 + embedding 余弦"的内存实现，
    保证链路在开发/单机环境仍可跑通。

设计目的:
    - Hybrid Retrieval：单纯向量检索对低频专有名词（模型名、数据集名）召回差，
      单纯 BM25 对同义不同词召回差；二者 RRF 融合兼顾语义相似与词面命中。
    - 限定论文范围：Deep Verification 场景下只在指定 paper_id 的 Chunk 空间检索，
      避免跨论文噪声。
    - 接口稳定：上层 Evidence Workflow 只调 retrieve(paper_id, query, top_k)，
      内部检索策略切换（Qdrant/内存、融合算法）不影响调用方。

调用流程:
    EvidenceWorkflow → EvidenceRetriever.retrieve(paper_id, query, top_k) → list[dict]

数据库:
    读: paper_chunk（按 paper_id 加载该论文全部 Chunk 文本 + chunk_index）
    读: paper_section（回溯 section_type，用于证据加权）
    Qdrant: search_chunks（Dense 通道，paper_id 作为 payload filter）
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.paper_content import PaperChunk, PaperSection
from app.rag import embedding
from app.rag.qdrant_client import qdrant


# 简单 tokenizer：与 BM25Retriever 保持一致的切词规则（英文论文领域足够）
_TOKEN_RE = re.compile(r"[a-z0-9]+", flags=re.IGNORECASE)


def _tokenize(text: str) -> List[str]:
    """切词：按 [a-z0-9]+ 切分并小写。"""
    if not text:
        return []
    return [m.group().lower() for m in _TOKEN_RE.finditer(text)]


def _bm25_scores(query: str, docs: List[tuple[int, str]]) -> dict[int, float]:
    """
    内存版 BM25 打分（小库足够用，与 Provider 是否在线无关）。

    输入:
        query: 查询文本。
        docs: [(id, text)] 待打分文档。

    输出:
        {id: bm25_score}，仅包含 score>0 的文档。

    调用流程:
        1. tokenize query（去掉单字符噪声）。
        2. 对每篇 doc tokenize，统计 df / avgdl / tf。
        3. 用标准 BM25 公式（k1=1.5, b=0.75）累加每个 query token 的贡献。

    数据库: 无（纯内存计算）。
    """
    q_tokens = [t for t in _tokenize(query) if len(t) > 1]
    if not q_tokens or not docs:
        return {}

    tokenized: dict[int, List[str]] = {
        pid: _tokenize(txt) for pid, txt in docs if txt
    }
    if not tokenized:
        return {}

    df: Counter = Counter()
    for toks in tokenized.values():
        uniq = set(toks)
        for t in q_tokens:
            if t in uniq:
                df[t] += 1

    N = len(tokenized)
    avgdl = sum(len(v) for v in tokenized.values()) / N if N else 1.0
    k1, b = 1.5, 0.75

    scores: dict[int, float] = {}
    for pid, toks in tokenized.items():
        if not toks:
            continue
        dl = len(toks)
        tf = Counter(toks)
        score = 0.0
        for t in q_tokens:
            f = tf.get(t, 0)
            if f <= 0:
                continue
            idf = math.log((N - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5) + 1.0)
            numerator = f * (k1 + 1)
            denominator = f + k1 * (1 - b + b * dl / max(avgdl, 1.0))
            score += idf * (numerator / denominator)
        if score > 0:
            scores[pid] = score
    return scores


class EvidenceRetriever:
    """
    论文证据 Hybrid 检索器。

    设计目的:
        在指定论文 Chunk 级别融合 Dense（向量）与 Sparse（BM25）两路召回，
        用 RRF 算法合并排名，输出 Top-K 证据片段。

    检索策略:
        1. Dense Retrieval:
           - 优先走 Qdrant search_chunks（payload filter paper_id，限制论文范围）。
           - Qdrant 不可用 → 降级：paper_chunk 表读文本 + embedding 余弦相似度（内存）。
        2. BM25 Retrieval:
           - 从 paper_chunk 表加载该论文全部 Chunk 文本，内存 BM25 打分。
        3. RRF 融合:
           - dense_rank / bm25_rank 各自从 0 起。
           - rrf_score = 1/(K+dense_rank) + 1/(K+bm25_rank)。
           - 按 rrf_score 降序取 Top-K。

    降级:
        - Qdrant 不可用：Dense 走内存余弦（纯 BM25 + 内存余弦混合）。
        - 单通道空结果：RRF 退化为另一通道的 1/(K+rank)。
        - 两通道均空：返回 []。
    """

    # RRF 平滑常数（标准取值 60）
    RRF_K: int = 60

    def __init__(self, db: Session):
        """
        输入:
            db: SQLAlchemy Session，用于读取 paper_chunk / paper_section。
        """
        self.db = db

    def _load_chunks(
        self, paper_id: int
    ) -> List[tuple[int, str, Optional[str], int]]:
        """
        加载该论文全部 Chunk，回溯 section_type。

        输入:
            paper_id: 论文 ID。

        输出:
            [(chunk_id, text, section_type, chunk_index)]，按 chunk_id 升序。

        调用流程:
            1. 从 paper_chunk 按 paper_id 加载 Chunk 文本 + chunk_index。
            2. outerjoin paper_section 回溯 section_type（无匹配时为 None）。

        数据库:
            读: paper_chunk WHERE paper_id=? JOIN paper_section。
        """
        stmt = (
            select(
                PaperChunk.id,
                PaperChunk.text,
                PaperSection.section_type,
                PaperChunk.chunk_index,
            )
            .outerjoin(PaperSection, PaperChunk.section_id == PaperSection.id)
            .where(PaperChunk.paper_id == paper_id)
            .order_by(PaperChunk.id)
        )
        return [
            (int(r[0]), r[1] or "", r[2], int(r[3]))
            for r in self.db.execute(stmt).all()
        ]

    def _dense_via_qdrant(
        self,
        query_vec: List[float],
        paper_id: int,
        top_k: int,
        section_types: Optional[List[str]] = None,
    ) -> List[tuple[int, float]]:
        """
        Qdrant Dense 检索（首选路径）。

        输入:
            query_vec: 查询向量。
            paper_id: 限定论文范围。
            top_k: 返回数量。
            section_types: 可选，限定章节范围（如 ["method"]）。

        输出:
            [(chunk_id, score)]，按 score 降序（Qdrant 已排序）。

        调用流程:
            1. 检查 qdrant.available。
            2. 调 qdrant.search_chunks(query_vec, paper_id, section_types, top_k)。
            3. 异常或不可用 → 返回 []。

        数据库:
            Qdrant: search_chunks（非 PostgreSQL）。
        """
        if not qdrant.available:
            return []
        try:
            results = qdrant.search_chunks(
                query_vec, paper_id=paper_id, section_types=section_types, top_k=top_k
            )
        except Exception as exc:
            print(f"[EvidenceRetriever] Qdrant search_chunks 失败，降级内存: {exc}")
            return []

        ranked: List[tuple[int, float]] = []
        for r in results:
            cid = r.get("chunk_id")
            if cid is None:
                continue
            ranked.append((int(cid), float(r.get("score") or 0.0)))
        return ranked  # Qdrant 返回已按 score 降序

    def _dense_via_memory(
        self,
        query_vec: List[float],
        chunks: List[tuple[int, str, Optional[str], int]],
        top_k: int,
    ) -> List[tuple[int, float]]:
        """
        内存余弦 Dense 检索（Qdrant 不可用时的降级路径）。

        输入:
            query_vec: 查询向量。
            chunks: [(chunk_id, text, section_type, chunk_index)]。
            top_k: 返回数量。

        输出:
            [(chunk_id, similarity)]，按 similarity 降序，截断 top_k。

        调用流程:
            1. 批量 embed 全部 chunk 文本（embed_batch 减少 API 调用）。
            2. 对每个 chunk 与 query_vec 做余弦相似度。
            3. 排序取 Top-K。

        数据库: 无（chunk 文本已由调用方从 DB 加载）。
        """
        if not chunks:
            return []
        texts = [txt for _, txt, _, _ in chunks]
        vecs = embedding.embed_batch(texts)
        scored: List[tuple[int, float]] = []
        for (cid, _, _, _), v in zip(chunks, vecs):
            sim = embedding.cosine(query_vec, v)
            scored.append((cid, float(sim)))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:top_k]

    def _bm25_search(
        self,
        query: str,
        chunks: List[tuple[int, str, Optional[str], int]],
        top_k: int,
    ) -> List[tuple[int, float]]:
        """
        内存 BM25 chunk 级检索。

        输入:
            query: 查询文本。
            chunks: [(chunk_id, text, section_type, chunk_index)]。
            top_k: 返回数量。

        输出:
            [(chunk_id, bm25_score)]，按 score 降序，截断 top_k。

        调用流程:
            1. 取 (chunk_id, text) 喂给 _bm25_scores。
            2. 按 score 降序排序取 Top-K。

        数据库: 无（chunk 文本已由调用方从 DB 加载）。
        """
        docs = [(cid, txt) for cid, txt, _, _ in chunks if txt]
        scores = _bm25_scores(query, docs)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [(cid, score) for cid, score in ranked[:top_k]]

    def retrieve(
        self,
        paper_id: int,
        query: str,
        top_k: int = 10,
        shortcomings: Optional[List[dict]] = None,
    ) -> List[dict]:
        """
        从论文 Chunk 召回与 query 最相关的 Top-K 证据（Hybrid Retrieval）。

        输入:
            paper_id: 论文 ID（限定检索范围）。
            query: 需求文本（用户原始 query 或 Intent 提炼的需求）。
            top_k: 召回数。
            shortcomings: 可选，结构化不足之处列表（来自 AbstractJudge）
                [{"text": "缺少实验对比", "section": "results"}, ...]
                提供时按每个 shortcoming 分 query 分章节召回，合并后取 Top-K。
                不提供时退化为单 query 全论文检索。

        输出:
            list[dict]，每项结构：
                {
                    "chunk_id": int,
                    "text": str,
                    "similarity": float,   # RRF 融合分，用于排序
                    "section_type": str,   # 可能 None
                    "location": str,        # 形如 "chunk#{index}"
                    "matched_shortcoming": Optional[str],  # 匹配的 shortcoming text（None=全局召回）
                }
            按 similarity 降序。

        调用流程:
            有 shortcomings:
                对每个 shortcoming:
                    1. shortcoming.text 向量化。
                    2. 加载该论文全部 Chunk（含 section_type 回溯）。
                    3. Dense 通道：Qdrant search_chunks(section_types=[shortcoming.section])。
                    4. BM25 通道：内存 BM25（只在该 section 的 chunks 上）。
                    5. RRF 融合两路排名。
                合并所有 shortcoming 的召回结果，chunk_id 去重取 max(score)，取 Top-K。
            无 shortcomings:
                退化为单 query 全论文检索（原逻辑）。

        数据库:
            读: paper_chunk（按 paper_id 加载全部 Chunk）。
            读: paper_section（outerjoin 回溯 section_type）。
            Qdrant: search_chunks（Dense 通道，含 section_type filter）。
        """
        chunks = self._load_chunks(paper_id)
        if not chunks:
            return []

        # chunk_id → (text, section_type, chunk_index)，用于最终输出拼装
        chunk_meta: dict[int, tuple[str, Optional[str], int]] = {
            cid: (txt, sec, cidx) for cid, txt, sec, cidx in chunks
        }

        # 召回两倍 Top-K，给 RRF 留足融合空间
        fetch_k = max(top_k * 2, top_k)

        # === 有 shortcomings：分 query 分章节召回 ===
        if shortcomings:
            return self._retrieve_by_shortcomings(
                paper_id, chunks, chunk_meta, shortcomings, top_k, fetch_k
            )

        # === 无 shortcomings：单 query 全论文检索（原逻辑） ===
        return self._retrieve_single_query(
            paper_id, query, chunks, chunk_meta, top_k, fetch_k
        )

    def _retrieve_single_query(
        self,
        paper_id: int,
        query: str,
        chunks: List[tuple[int, str, Optional[str], int]],
        chunk_meta: dict,
        top_k: int,
        fetch_k: int,
    ) -> List[dict]:
        """单 query 全论文检索（无 shortcomings 时的降级路径）。"""
        query_vec = embedding.embed(query)

        # 1. Dense 通道
        dense_ranked = self._dense_via_qdrant(query_vec, paper_id, fetch_k)
        if not dense_ranked:
            dense_ranked = self._dense_via_memory(query_vec, chunks, fetch_k)

        # 安全过滤：丢弃 Qdrant 返回的已过期 chunk_id（不在当前 DB chunk_meta 中）
        valid_ids = set(chunk_meta.keys())
        dense_ranked = [(cid, s) for cid, s in dense_ranked if cid in valid_ids]

        # 2. BM25 通道
        bm25_ranked = self._bm25_search(query, chunks, fetch_k)

        # 3. RRF 融合
        merged = self._rrf_fuse(dense_ranked, bm25_ranked)

        results: List[dict] = []
        for cid, score in merged[:top_k]:
            text, sec_type, cidx = chunk_meta.get(cid, ("", None, 0))
            results.append({
                "chunk_id": cid,
                "text": text,
                "similarity": round(float(score), 4),
                "section_type": sec_type,
                "location": f"chunk#{cidx}",
                "matched_shortcoming": None,
            })
        return results

    def _retrieve_by_shortcomings(
        self,
        paper_id: int,
        chunks: List[tuple[int, str, Optional[str], int]],
        chunk_meta: dict,
        shortcomings: List[dict],
        top_k: int,
        fetch_k: int,
    ) -> List[dict]:
        """
        按 shortcoming 分 query 分章节召回。

        调用流程:
            对每个 shortcoming:
                1. shortcoming.text 向量化。
                2. Dense 通道: Qdrant search_chunks(section_types=[section])。
                3. BM25 通道: 只在该 section 的 chunks 上跑。
                4. RRF 融合。
            合并所有召回结果: chunk_id 去重取 max(score)，记录 matched_shortcoming。
            取 Top-K 返回。

        数据库:
            读: paper_chunk / paper_section（已加载到 chunks）。
            Qdrant: search_chunks（含 section_type filter）。
        """
        # chunk_id → 最大 RRF 分数（跨 shortcoming 合并）
        valid_ids = set(chunk_meta.keys())
        merged_scores: dict[int, float] = {}
        # chunk_id → 匹配的 shortcoming text
        matched_shortcomings: dict[int, str] = {}

        # 每个 shortcoming 的召回数（均分 top_k）
        per_shortcoming_k = max(fetch_k // len(shortcomings), 3) if shortcomings else fetch_k

        for sc in shortcomings:
            sc_text = sc.get("text", "")
            sc_section = sc.get("section", "method")
            if not sc_text:
                continue

            query_vec = embedding.embed(sc_text)

            # Dense 通道：Qdrant 按章节过滤检索
            dense_ranked = self._dense_via_qdrant(
                query_vec, paper_id, per_shortcoming_k,
                section_types=[sc_section],
            )
            if not dense_ranked:
                # 降级内存余弦：只在该 section 的 chunks 上
                section_chunks = [
                    (cid, txt, sec, cidx) for cid, txt, sec, cidx in chunks
                    if sec == sc_section
                ]
                dense_ranked = self._dense_via_memory(
                    query_vec, section_chunks, per_shortcoming_k,
                )

            # BM25 通道：只在该 section 的 chunks 上
            section_chunks = [
                (cid, txt, sec, cidx) for cid, txt, sec, cidx in chunks
                if sec == sc_section
            ]
            bm25_ranked = self._bm25_search(sc_text, section_chunks, per_shortcoming_k)

            # RRF 融合
            fused = self._rrf_fuse(dense_ranked, bm25_ranked)

            # 安全过滤：丢弃过期 chunk_id
            fused = [(cid, s) for cid, s in fused if cid in valid_ids]

            # 合并到全局结果（chunk_id 去重取 max score）
            for cid, score in fused:
                if cid not in merged_scores or score > merged_scores[cid]:
                    merged_scores[cid] = score
                    matched_shortcomings[cid] = sc_text

        if not merged_scores:
            return []

        # 按 score 降序，取 Top-K
        sorted_results = sorted(merged_scores.items(), key=lambda kv: kv[1], reverse=True)

        results: List[dict] = []
        for cid, score in sorted_results[:top_k]:
            text, sec_type, cidx = chunk_meta.get(cid, ("", None, 0))
            results.append({
                "chunk_id": cid,
                "text": text,
                "similarity": round(float(score), 4),
                "section_type": sec_type,
                "location": f"chunk#{cidx}",
                "matched_shortcoming": matched_shortcomings.get(cid),
            })
        return results

    def _rrf_fuse(
        self,
        dense_ranked: List[tuple[int, float]],
        bm25_ranked: List[tuple[int, float]],
    ) -> List[tuple[int, float]]:
        """
        RRF 融合 Dense + BM25 两路排名。

        输入:
            dense_ranked: [(chunk_id, score)] Dense 通道排名（按 score 降序）。
            bm25_ranked: [(chunk_id, score)] BM25 通道排名（按 score 降序）。
        输出:
            [(chunk_id, rrf_score)] RRF 融合后排名（按 rrf_score 降序）。

        调用流程:
            1. 构造 rank 映射: chunk_id → 排名位置（0-based）。
            2. RRF: score = Σ 1/(k + rank)，k=60。
            3. 按 RRF 分数降序返回。

        数据库: 无。
        """
        dense_rank = {cid: i for i, (cid, _) in enumerate(dense_ranked)}
        bm25_rank = {cid: i for i, (cid, _) in enumerate(bm25_ranked)}

        all_ids = set(dense_rank) | set(bm25_rank)
        if not all_ids:
            return []

        rrf: List[tuple[int, float]] = []
        for cid in all_ids:
            score = 0.0
            if cid in dense_rank:
                score += 1.0 / (self.RRF_K + dense_rank[cid])
            if cid in bm25_rank:
                score += 1.0 / (self.RRF_K + bm25_rank[cid])
            rrf.append((cid, score))
        rrf.sort(key=lambda kv: kv[1], reverse=True)
        return rrf
