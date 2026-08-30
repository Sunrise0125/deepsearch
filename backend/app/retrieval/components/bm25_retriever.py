"""
LocalProvider 组件 2：BM25Retriever。

为什么存在:
    本地库已有完整的 paper.title / paper.abstract / paper_author.name 等文本字段，
    纯结构化 MetadataFilter 抓不到"关键词长尾"（如 exact method name 出现在摘要中）。
    这里提供一个**与外部 Provider 一致的全文检索抽象**：
        - 优先使用 paper_search_profile.search_text（预拼接的 title+abstract+keywords）。
        - 若未建索引则回退到 Python 端轻量 BM25：tokenize query + IDF/TF 打分。
    对外部 Provider 的语义：语义相同=外部 Provider 的 keyword 搜索接口。

三级检索架构定位:
    本组件工作在 Level 1 Paper Retrieval。
    优先在 paper_search_profile.search_text 上做 BM25（预计算拼接文本，无需运行时拼 title+abstract）。
    若 filters.workspace_id 存在，先通过 workspace_ids 缩小范围。

依赖:
    SQLAlchemy Session + paper_search_profile / paper 表。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.models.paper import Paper, PaperAuthor, PaperSearchProfile
from app.retrieval.components.metadata_filter import MetadataFilter
from app.retrieval.schemas import SearchFilters


_TOKEN_RE = re.compile(r"[a-z0-9]+", flags=re.IGNORECASE)


def _tokenize(text: str) -> List[str]:
    """简单 tokenizer：按 [a-z0-9]+ 切词并小写。英文 paper 领域足够用。"""
    if not text:
        return []
    return [m.group().lower() for m in _TOKEN_RE.finditer(text)]


class BM25Retriever:
    """
    本地 BM25 关键词检索通道。

    策略优先级:
        1. 优先用 paper_search_profile.search_text（预拼接文本，含 workspace 领域过滤）。
        2. 若 profile 不存在，回退到 paper.title + paper.abstract ILIKE + 内存 BM25。
        3. 返回 (paper_id, score)，score 仅用于三通道融合。
    """

    def __init__(self, db: Session):
        self.db = db

    # ----- 简易子串打分（无外部索引时的 fallback） -----
    @staticmethod
    def _fallback_bm25(query: str, texts: Iterable[Tuple[int, str]]) -> List[Tuple[int, float]]:
        """
        内存版 BM25（fallback，小库足够使用，与 Provider 无关）。
        保证即使 Postgres 没有 GIN 也能返回结果。
        """
        q_tokens = [t for t in _tokenize(query) if len(t) > 1]
        if not q_tokens:
            return []
        docs: Dict[int, List[str]] = {pid: _tokenize(txt) for pid, txt in texts if txt}
        if not docs:
            return []

        # 文档频率：多少文档包含 token
        df = Counter()
        for toks in docs.values():
            uniq = set(toks)
            for t in q_tokens:
                if t in uniq:
                    df[t] += 1
        N = len(docs)
        avgdl = sum(len(v) for v in docs.values()) / N if N else 1.0
        k1, b = 1.5, 0.75

        results: List[Tuple[int, float]] = []
        for pid, toks in docs.items():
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
                results.append((pid, score))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def _search_via_profile(
        self, query: str, filters: SearchFilters, top_k: int
    ) -> List[Tuple[int, float]]:
        """通过 paper_search_profile.search_text 做 BM25（优先路径）。

        两步一体（PostgreSQL 原生能力）:
            1. JOIN Paper 表 + 元数据 WHERE（year/venue/author/language 等）
               —— 数据库层一步完成"先过滤元数据再关键词检索"，
               不再需要独立 MetadataFilter 并行通道。
            2. ILIKE '%keyword%' 在 search_text 上预过滤
               —— PG 走 pg_trgm GIN 索引 O(log N)，SQLite 退化为全表扫。

        数据库:
            读: paper_search_profile JOIN paper（元数据过滤 + ILIKE 预过滤）。
        """
        # 提取 query 关键词用于 ILIKE 预过滤
        keywords = [w for w in (query or "").lower().split() if len(w) >= 2]
        if not keywords:
            keywords = [query.lower()] if query else []

        # SQL 层：JOIN Paper + 元数据 WHERE + ILIKE 关键词预过滤（一步到位）
        stmt = select(
            PaperSearchProfile.paper_id,
            PaperSearchProfile.search_text,
            PaperSearchProfile.workspace_ids,
        ).join(
            Paper, Paper.id == PaperSearchProfile.paper_id
        ).where(PaperSearchProfile.search_text.isnot(None))

        # 元数据硬条件过滤（数据库原生过滤，复用 MetadataFilter 条件构造）
        meta_conds = MetadataFilter.build_paper_conditions(filters)
        if meta_conds:
            stmt = stmt.where(*meta_conds)

        # 用 OR ILIKE 缩小候选集（任一关键词命中即可）
        if keywords:
            like_conds = []
            for kw in keywords[:10]:  # 限制关键词数避免 SQL 过长
                like_conds.append(PaperSearchProfile.search_text.ilike(f"%{kw}%"))
            stmt = stmt.where(or_(*like_conds))

        rows = self.db.execute(stmt).all()

        # workspace 领域过滤
        if filters.workspace_id is not None:
            ws_id = filters.workspace_id
            filtered = []
            for pid, st, ws_json in rows:
                if not ws_json:
                    continue
                try:
                    ws_ids = json.loads(ws_json)
                    if ws_id in ws_ids:
                        filtered.append((pid, st))
                except (json.JSONDecodeError, TypeError):
                    continue
            texts = filtered
        else:
            texts = [(int(r[0]), r[1] or "") for r in rows]

        scored = self._fallback_bm25(query, texts)
        return scored[:top_k]

    def search(
        self,
        query: str,
        filters: SearchFilters,
        *,
        top_k: int,
    ) -> List[Tuple[int, float]]:
        """
        BM25 检索：优先 paper_search_profile.search_text，否则回退 paper 表。

        调用流程:
            1. 先尝试 profile 路径（含 workspace 领域过滤）。
            2. 若 profile 无结果，回退到 paper.title + abstract ILIKE + 内存 BM25。
        """
        # 优先路径：paper_search_profile
        profile_results = self._search_via_profile(query, filters, top_k)
        if profile_results:
            return profile_results

        # 回退路径：paper 表（向后兼容，无 profile 时仍可工作）
        q_tokens = [t for t in _tokenize(query) if len(t) > 1]
        if not q_tokens:
            return []

        like_conds = [
            or_(
                func.lower(Paper.title).ilike(f"%{t}%"),
                func.lower(Paper.abstract).ilike(f"%{t}%"),
            )
            for t in q_tokens
        ]
        author_subq = (
            select(PaperAuthor.paper_id).where(
                or_(*[func.lower(PaperAuthor.name).ilike(f"%{t}%") for t in q_tokens])
            )
        ).subquery()
        like_conds.append(Paper.id.in_(select(author_subq.c.paper_id)))

        # 元数据硬条件过滤（复用 MetadataFilter 条件构造，一步到位）
        meta_conds = MetadataFilter.build_paper_conditions(filters)

        stmt = (
            select(Paper.id, Paper.title, Paper.abstract)
            .where(or_(*like_conds), *meta_conds)
            .limit(max(top_k * 10, 500))
        )
        rows = self.db.execute(stmt).all()
        texts = [(int(r[0]), f"{r[1] or ''} {r[2] or ''}") for r in rows]
        scored = self._fallback_bm25(query, texts)
        return scored[:top_k]
