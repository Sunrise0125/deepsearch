"""
Embedding：文本 → 向量（在线 BGE-M3 API）。

为什么存在:
    证据检索、论文级向量检索、ProfileBuilder 都需要把文本转成向量做余弦相似度。
    本模块统一封装向量化逻辑。

实现策略（真实版）:
    调硅基流动 SiliconFlow 在线 Embedding API（BGE-M3 模型）：
        - 多语言（中英文论文都能 embed）
        - 1024 维 dense 向量
        - 支持 long text（论文摘要/章节）
    用 openai SDK 调用（SiliconFlow 兼容 OpenAI API 格式）。

缓存策略:
    同一文本重复 embed 浪费 API 调用。用进程内 LRU 缓存（开发阶段），
    后续可替换为 Redis 缓存。

降级策略:
    若 EMBEDDING_API_KEY 未配置或 API 不可达，回退到稳定伪向量，
    保证骨架阶段/测试环境链路可跑通。

调用流程:
    ProfileBuilder / EvidenceRetriever / VectorRetriever → embedding.embed(text) → list[float]

数据库: 无（纯 API 调用 + 缓存）。
"""

from __future__ import annotations

import hashlib
import math
import random
from functools import lru_cache
from typing import List, Optional

from app.core.config import settings

# BGE-M3 向量维度
DEFAULT_DIM = 1024

# 写入 paper_chunk.embedding_model 的模型标识
EMBEDDING_MODEL_NAME = "bge-m3-siliconflow-v1"

# 降级标识：API 不可达时用伪向量
_FALLBACK_MODEL_NAME = "mock-stable-hash-v1"


def _is_api_configured() -> bool:
    """检查在线 Embedding API 是否已配置可用。"""
    return bool(settings.EMBEDDING_API_KEY)


def _stable_embedding(text: str, dim: int = DEFAULT_DIM, seed: str = "scholar") -> List[float]:
    """
    降级方案：基于内容 + 种子生成稳定伪向量。

    为什么保留:
        EMBEDDING_API_KEY 未配置或网络不可达时，链路仍需可跑通。
        伪向量保证 same-input→same-vector，但语义相似不保证。
    """
    if not text:
        return [0.0] * dim
    base = hashlib.sha256(f"{seed}::{text}".encode("utf-8")).digest()
    rnd = random.Random(int.from_bytes(base, "big"))
    vec = [rnd.uniform(-1.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _call_api(text: str) -> Optional[List[float]]:
    """调硅基流动在线 Embedding API。"""
    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=settings.EMBEDDING_API_KEY,
            base_url=settings.EMBEDDING_BASE_URL,
            timeout=30,
        )
        response = client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=text,
        )
        return response.data[0].embedding
    except Exception as exc:
        print(f"[Embedding] API 调用失败，降级伪向量: {exc}")
        return None


@lru_cache(maxsize=2048)
def embed(text: str, dim: int = DEFAULT_DIM, seed: str = "scholar") -> List[float]:
    """
    文本 → 向量。

    优先级:
        1. 若 EMBEDDING_API_KEY 已配置 → 调在线 BGE-M3 API。
        2. API 调用失败或未配置 → 降级稳定伪向量。

    输入:
        text: 文本。
        dim: 向量维度（API 模式忽略此参数，由模型决定；降级模式用此参数）。
        seed: 降级伪向量的种子前缀。

    输出:
        list[float]，API 模式为 1024 维，降级模式为 dim 维（默认 1024）。

    数据库: 无。
    """
    if not text or not text.strip():
        return [0.0] * dim

    # 优先走在线 API
    if _is_api_configured():
        vec = _call_api(text)
        if vec is not None:
            return vec

    # 降级：稳定伪向量
    return _stable_embedding(text, dim=dim, seed=seed)


def cosine(a: List[float], b: List[float]) -> float:
    """余弦相似度（输入已归一化时等于内积）。"""
    if not a or not b:
        return 0.0
    # 若维度不一致，截取较短的
    min_len = min(len(a), len(b))
    return sum(x * y for x, y in zip(a[:min_len], b[:min_len]))


def embed_batch(texts: List[str]) -> List[List[float]]:
    """
    批量文本 → 向量（减少 API 调用次数）。

    输入: texts 文本列表。
    输出: list[list[float]]，与输入顺序一致。

    调用流程:
        若 API 可用：单次 API 调用批量 embed。
        否则：逐条调 embed()。

    数据库: 无。
    """
    if not texts:
        return []

    if _is_api_configured():
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=settings.EMBEDDING_API_KEY,
                base_url=settings.EMBEDDING_BASE_URL,
                timeout=60,
            )
            response = client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=texts,
            )
            # 按 index 排序保证顺序
            sorted_data = sorted(response.data, key=lambda x: x.index)
            return [d.embedding for d in sorted_data]
        except Exception as exc:
            print(f"[Embedding] 批量 API 调用失败，逐条降级: {exc}")

    # 降级：逐条
    return [embed(t) for t in texts]
