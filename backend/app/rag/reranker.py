"""
Reranker：论文级重排序（Top50 → Top10）。

为什么存在:
    ScholarSpace 的检索流程在 RankingService 6 分项加权后给出 Top-K。
    但 6 分项加权主要基于元数据（年份/venue/引用数）和浅层 token 命中，
    对 query 与论文标题/摘要的"深层语义相关性"建模较弱。
    Reranker 用 BGE-Reranker-v2-m3 在线 API 对候选论文做 cross-encoder 重排序，
    把"元数据排序"和"语义精排"解耦，让最终 Top-10 既考虑元数据价值，
    又保证语义相关性。

技术选型（用户明确指定）:
    - 模型：BAAI/bge-reranker-v2-m3（多语言 cross-encoder reranker）。
    - 在线 API：硅基流动 SiliconFlow（与 Embedding 同一 Provider）。
    - HTTP 客户端：httpx（rerank API 不兼容 OpenAI SDK 格式，必须直接 HTTP 调用）。

降级策略（保证骨架阶段/无网络环境链路可跑通）:
    1. 若 EMBEDDING_API_KEY 未配置 → 用 embedding.cosine 做轻量 rerank：
       即对 query 和每篇论文做 embedding，按余弦相似度排序。
    2. 若在线 rerank API 调用失败 → 返回原始顺序（不打断主流程）。

调用流程:
    SearchWorkflow.Step10 RankingService.rank() 之后 →
    Reranker.rerank(query, ranked_documents, top_k) →
    返回 rerank_score 已更新的 Top-K 列表。

数据库: 无（纯 API 调用 + 内存排序）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.rag import embedding

# Reranker 模型名（用户指定 BGE-Reranker-v2-m3）。
# 硅基流动 SiliconFlow 提供 BGE-Reranker 在线 API。
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# 硅基流动 rerank 接口路径。基址与 Embedding 共用 settings.EMBEDDING_BASE_URL。
_RERANK_PATH = "/rerank"

# 单次 rerank 请求的文档数上限。SiliconFlow 对单次 rerank 文档数有限制，
# 上限取保守值 50（与 Top-50 输入对齐），超出截断以避免 4xx。
_MAX_DOCS_PER_CALL = 50


def _is_api_configured() -> bool:
    """检查在线 Reranker API 是否已配置可用。

    复用 EMBEDDING_API_KEY：硅基流动同一 Key 同时授权 Embedding 与 Rerank API。
    """
    return bool(settings.EMBEDDING_API_KEY)


def _build_doc_text(doc: Dict[str, Any]) -> str:
    """从候选论文 dict 拼接 rerank 输入文本。

    输入约定（与 SearchWorkflow 集成处对齐）:
        doc 含 paper_id / title / abstract 等字段。

    输出:
        拼接后的字符串，title 在前、abstract 在后，二者缺一可降级。
    """
    title = (doc.get("title") or "").strip()
    abstract = (doc.get("abstract") or "").strip()
    if title and abstract:
        return f"{title}\n{abstract}"
    return title or abstract or ""


def _call_rerank_api(query: str, doc_texts: List[str]) -> Optional[List[Dict[str, Any]]]:
    """调硅基流动在线 Rerank API。

    输入:
        query: 用户查询文本。
        doc_texts: 论文文本列表（已拼接 title+abstract）。

    输出:
        [{index: int, relevance_score: float}]，按 relevance_score 降序。
        失败时返回 None，由上层走降级路径。

    调用流程:
        1. httpx.Post https://api.siliconflow.cn/v1/rerank
        2. body: {"model": "BAAI/bge-reranker-v2-m3", "query": query, "documents": doc_texts}
        3. 解析 response.results，按 relevance_score 降序。

    数据库: 无。
    """
    try:
        import httpx

        base_url = (settings.EMBEDDING_BASE_URL or "").rstrip("/")
        url = f"{base_url}{_RERANK_PATH}"

        headers = {
            "Authorization": f"Bearer {settings.EMBEDDING_API_KEY}",
            "Content-Type": "application/json",
        }
        body = {
            "model": RERANKER_MODEL_NAME,
            "query": query,
            "documents": doc_texts,
        }

        # 同步 httpx 调用：rerank 在 SearchWorkflow 内联调用，与 RankingService 一致走同步路径。
        # 超时 30s：rerank 通常 1-3s 返回，给足余量避免大文档超时。
        with httpx.Client(timeout=30.0) as client:
            response = client.post(url, json=body, headers=headers)
            response.raise_for_status()
            data = response.json()

        results = data.get("results") or []
        # 按 relevance_score 降序，便于上层直接取前 top_k
        scored: List[Dict[str, Any]] = []
        for item in results:
            idx = item.get("index")
            score = item.get("relevance_score")
            if idx is None or score is None:
                continue
            scored.append({"index": int(idx), "relevance_score": float(score)})
        scored.sort(key=lambda x: x["relevance_score"], reverse=True)
        return scored
    except Exception as exc:
        print(f"[Reranker] 在线 API 调用失败，降级原始顺序: {exc}")
        return None


def _rerank_by_embedding(query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """降级方案 1：用 embedding.cosine 做轻量 rerank。

    输入:
        query: 用户查询文本。
        documents: 候选论文列表，dict 含 title/abstract 字段。

    输出:
        [{"index": int, "relevance_score": float}]，
        按 query 与 doc 文本的余弦相似度降序。score 已归一到 [0,1] 区间（cosine 范围）。

    调用流程:
        1. embed(query) → query 向量。
        2. 对每个 doc 拼接文本并 embed → doc 向量。
        3. cosine(query_vec, doc_vec) 作为 relevance_score。

    数据库: 无。
    """
    if not documents:
        return []

    query_vec = embedding.embed(query)
    doc_texts = [_build_doc_text(d) for d in documents]
    # 批量 embed 减少 API 调用次数
    doc_vecs = embedding.embed_batch(doc_texts)

    scored: List[Dict[str, Any]] = []
    for idx, dv in enumerate(doc_vecs):
        score = embedding.cosine(query_vec, dv)
        scored.append({"index": idx, "relevance_score": float(score)})
    scored.sort(key=lambda x: x["relevance_score"], reverse=True)
    return scored


class Reranker:
    """论文级 Reranker（Top50 → Top10）。

    设计目的:
        在 SearchWorkflow 的 RankingService.rank() 之后，
        对 Top-K（实际传入 Top-50）候选论文做 cross-encoder 重排序，
        最终返回 Top-10。rerank_score 会回写到 ranking_result 用于评测与前端展示。

    调用方约定:
        - 输入 documents 已按 ranking final_score 降序排列。
        - 输出 list[dict] 元素与输入元素字段一致，额外注入 rerank_score 字段。
        - 输出长度为 min(len(documents), top_k)。

    降级路径:
        1. EMBEDDING_API_KEY 未配置 → 走 _rerank_by_embedding（轻量 cosine）。
        2. 在线 rerank API 调用失败 → 返回原始顺序（保留输入 ranking 结果）。
    """

    def __init__(self) -> None:
        """初始化 Reranker。

        当前无内部状态，构造轻量。
        API Key / Base URL / Model 全部从 settings 读取，便于环境切换。
        """
        # 是否启用在线 rerank API
        self._api_configured = _is_api_configured()

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        对候选论文重排序。

        输入:
            query: 用户查询文本（通常为 raw_query）。
            documents: [{paper_id, title, abstract, ...}] 候选论文列表，
                       一般为 RankingService.rank() 的输出 Top-50。
            top_k: 最终返回数量，默认 10。

        输出:
            [{paper_id, rerank_score, ...原字段}] 重排序后的列表，长度 <= top_k。
            rerank_score 为 BGE-Reranker-v2-m3 给出的相关性分（[0,1] 区间），
            降级模式下为 cosine 相似度（[-1,1] 区间，已夹到 [0,1]）。

        调用流程:
            1. 截断输入到 _MAX_DOCS_PER_CALL，避免单次 API 调用超限。
            2. 若 API 已配置 → _call_rerank_api 在线重排。
            3. 若 API 未配置 → _rerank_by_embedding 轻量 cosine 重排。
            4. 在线 API 失败 → 回退原始顺序（即按输入顺序，相当于跳过 rerank）。
            5. 把 score 回填到原始 doc 字段，截断到 top_k。

        数据库: 无。
        """
        if not documents:
            return []

        # 截断：单次 API 调用文档数上限
        capped_docs = documents[:_MAX_DOCS_PER_CALL]

        # 在线 API 路径
        scored: Optional[List[Dict[str, Any]]] = None
        if self._api_configured:
            doc_texts = [_build_doc_text(d) for d in capped_docs]
            # 若所有 doc 文本都为空，跳过 API 调用走降级
            if any(t for t in doc_texts):
                scored = _call_rerank_api(query, doc_texts)

        # 降级路径 1：embedding cosine
        if scored is None and not self._api_configured:
            scored = _rerank_by_embedding(query, capped_docs)

        # 降级路径 2：API 调用失败 → 原始顺序（score 全部置 0，保留输入序）
        if scored is None:
            scored = [
                {"index": i, "relevance_score": 0.0} for i in range(len(capped_docs))
            ]

        # 把 score 回填到原始 doc 字段
        reranked: List[Dict[str, Any]] = []
        for item in scored:
            idx = item["index"]
            if idx < 0 or idx >= len(capped_docs):
                continue
            doc = dict(capped_docs[idx])  # 浅拷贝避免污染输入
            # cosine 输出范围 [-1,1]，夹到 [0,1] 与 rerank API 输出对齐
            raw_score = item["relevance_score"]
            doc["rerank_score"] = max(0.0, min(1.0, float(raw_score)))
            reranked.append(doc)

        return reranked[:top_k]
