"""
CanonicalResolver：多来源论文归一化。

解决的问题：
    同一论文可能来自多个 Provider（DOI 相同）或标题高度相似但 DOI 不同（预印本 vs 正式版）。
    先归一再进入 Ranking，否则同论文会在 UI 出现多次、引用/影响力被分摊计算。

两级去重规则（与用户需求一致）：
    第一级：DOI 精确匹配。
        - 两个候选都有 DOI 且规范化后相同 → 合并。
    第二级：标题相似度。
        - 若 DOI 无法归一（如 arXiv 无 DOI、S2 缺失 DOI），
          对"同 year ±1 的候选"做标题快速相似度比较，
          相似度 >= 阈值（默认 0.88）→ 合并。

合并字段策略：
    元数据：取"最完整来源"，优先级：有 DOI 者 > 有 venue 者 > 有 PDF 者 > provider_score 高者。
    引用数 / 有影响力引用数：取最大值，避免新来源比老来源落后。
    sources：保留所有来源的 (provider, source_paper_id) 元组。
    provider_scores：保留所有来源的 provider_score，便于 Ranking 融合。
"""

from __future__ import annotations

import difflib
import re
from typing import Dict, List, Optional

from app.retrieval.schemas import CanonicalResult, PaperCandidate


_DOI_NORMALIZE_RE = re.compile(r"^https?://(?:dx\.)?doi\.org/", flags=re.IGNORECASE)
_TITLE_STRIP_RE = re.compile(r"[^a-z0-9]+")


def _normalize_doi(doi: Optional[str]) -> Optional[str]:
    """
    DOI 规范化。
    - 去前缀 http(s)://doi.org/ / dx.doi.org/
    - 去首尾空白
    - 全部小写
    """
    if not doi:
        return None
    s = _DOI_NORMALIZE_RE.sub("", doi.strip()).lower()
    return s or None


def _normalize_title(t: Optional[str]) -> str:
    """标题规范化：小写 + 去非字母数字字符。用于 difflib 更稳定的相似度比较。"""
    if not t:
        return ""
    return _TITLE_STRIP_RE.sub(" ", t.lower()).strip()


def _completeness_score(cand: PaperCandidate) -> tuple:
    """
    候选"完整度"：用来选"主来源(primary_source)"。
    返回 tuple，按元组序比较越大越完整。
    """
    s1 = 0
    if _normalize_doi(cand.doi):
        s1 += 100
    if cand.venue_name:
        s1 += 10
    if cand.pdf_url:
        s1 += 5
    if cand.abstract:
        s1 += 3
    s2 = cand.provider_score or 0.0
    s3 = cand.citations or 0
    return (s1, s2, s3)


class CanonicalResolver:
    """
    多来源论文归一化器（支持跨轮次去重）。

    设计变更（支持两阶段检索）:
        原先是无状态的纯函数 merge。为了"第二轮扩容检索不重复召回首轮已见过的论文"，
        引入 seen_ids 跨轮次共享池。SearchWorkflow 在 ROUND1 后保留同一个 resolver 实例，
        ROUND2 调用 merge 时会自动过滤 seen_ids 里已有的论文。

        去重键优先级：DOI 归一化 > arXiv ID > title 归一化（三者都存，任一命中即视为已见）。
    """

    def __init__(self, *, title_similarity_threshold: float = 0.88):
        """
        :param title_similarity_threshold: 标题相似度阈值 [0,1]。
            0.88 经过经验验证：一般"同论文标题不同大小写/带尾版本号"能命中，
            但"相关但不同的论文"不会误合并。
        """
        self.title_sim_th = title_similarity_threshold
        # 跨轮次去重池：存唯一键（doi:xxx / arxiv:xxx / title:xxx）
        self.seen_ids: set[str] = set()

    def reset(self) -> None:
        """清空跨轮次去重池（测试或新会话开始时调用）。"""
        self.seen_ids.clear()

    @staticmethod
    def _make_unique_keys(cand: "PaperCandidate") -> set[str]:
        """
        为候选论文生成多个唯一键集合（DOI / arXiv ID / title）。

        规则:
            - doi:{归一化DOI}  ← 最可靠
            - arxiv:{arxiv_id}  ← 预印本特有
            - title:{归一化标题} ← 兜底

        输入: PaperCandidate。
        输出: set[str]，可能为空（罕见情况：所有标识都缺失）。
        """
        keys: set[str] = set()
        nd = _normalize_doi(cand.doi)
        if nd:
            keys.add(f"doi:{nd}")
        if cand.arxiv_id:
            keys.add(f"arxiv:{cand.arxiv_id.strip()}")
        nt = _normalize_title(cand.title)
        if nt and len(nt) > 4:  # 太短的标题容易碰撞（如"Survey"）
            keys.add(f"title:{nt}")
        return keys

    @staticmethod
    def _canonical_keys(c: "CanonicalResult") -> set[str]:
        """从 CanonicalResult 生成唯一键集合。"""
        keys: set[str] = set()
        nd = _normalize_doi(c.canonical_doi)
        if nd:
            keys.add(f"doi:{nd}")
        if c.canonical_arxiv_id:
            keys.add(f"arxiv:{c.canonical_arxiv_id.strip()}")
        nt = _normalize_title(c.canonical_title)
        if nt and len(nt) > 4:
            keys.add(f"title:{nt}")
        return keys

    # --- 主入口 ---
    def merge(self, candidates: List[PaperCandidate]) -> List[CanonicalResult]:
        """
        把一个候选列表合并为归一化的 CanonicalResult 列表。

        跨轮次去重逻辑:
            1. 先用 seen_ids 过滤 candidates，排除已见过的论文。
            2. 对剩余候选执行 DOI 分桶 + 标题聚类 + 组合并。
            3. 合并后的 canonicals 其唯一键写入 seen_ids，供下一轮使用。

        算法（剩余部分）:
            1) 先按 DOI 建组，同一 DOI 的候选合并成一条。
            2) 对"DOI 归一失败"的候选（DOI 为 None 或唯一）做"标题+year"相似度聚类，
               同标题高度相似的合并为一组。
            3) 最后每组产出一条 CanonicalResult。

        输入: List[PaperCandidate]。
        输出: List[CanonicalResult]（已与 seen_ids 去重后，再 merge）。
        """
        if not candidates:
            return []

        # 跨轮次去重：过滤 seen_ids 中已有的候选
        new_candidates: List[PaperCandidate] = []
        for c in candidates:
            cand_keys = self._make_unique_keys(c)
            if cand_keys & self.seen_ids:
                # 已见过，跳过
                continue
            new_candidates.append(c)

        # 全部是已见过的，直接返回空
        if not new_candidates:
            return []

        # 步骤 1: DOI 分桶（使用已过滤 seen_ids 的 new_candidates）
        doi_groups: Dict[str, List[PaperCandidate]] = {}
        no_doi_cands: List[PaperCandidate] = []
        for c in new_candidates:
            nd = _normalize_doi(c.doi)
            if nd:
                doi_groups.setdefault(nd, []).append(c)
            else:
                no_doi_cands.append(c)

        partial: List[List[PaperCandidate]] = []
        for group in doi_groups.values():
            partial.append(group)

        # 步骤 2: 无 DOI 候选按 "标题相似度 + year ±1" 聚类
        title_groups = self._cluster_by_title(no_doi_cands)
        partial.extend(title_groups)

        # 步骤 3: 每组转为 CanonicalResult
        results: List[CanonicalResult] = []
        for group in partial:
            results.append(self._group_to_canonical(group))

        # 按引用 + influential 排序，便于调试与后续 Ranking
        results.sort(
            key=lambda c: (
                -(c.canonical_citations or 0) * 1
                + -(c.canonical_influential_citations or 0) * 5
            ),
        )

        # 把本轮新 merge 出来的 canonicals 写入 seen_ids（跨轮次去重池）
        for c in results:
            self.seen_ids.update(self._canonical_keys(c))

        # ---- 修复 seen_ids 写入不足的 BUG -------------------------------------------
        # 原始逻辑：只写 final canonicals 的键 → 会漏掉「DOI 分桶时被合并、但
        # 没被选为 canonical best title」的候选的其他标题键。
        #
        # 反例: ROUND1 两篇同 DOI, title_A + title_B, merge 选 title_A 为 best。
        #       seen_ids 只含 title_A。ROUND2 一个新候选: doi=None, title=title_B。
        #       因为无 DOI 且 title_B 不在 seen_ids 里，被当作新论文。这是同一篇论文！
        #
        # 修复：seen_ids 里不仅写入 final canonicals 的键，还要写入「本轮真正参与
        #       merge 计算的所有 new_candidates」的所有唯一键。
        #       这样即使 DOI 分桶合并时，某篇候选的标题没被选为 best，它的标题键
        #       仍然会被记录，避免跨轮被识别为"新论文"。
        # ---------------------------------------------------------------------------
        for cand in new_candidates:
            self.seen_ids.update(self._make_unique_keys(cand))

        return results

    # --- 标题聚类 ---
    def _cluster_by_title(self, cands: List[PaperCandidate]) -> List[List[PaperCandidate]]:
        """
        标题相似度聚类。

        算法采用简单的"并查"式增量分桶：
            - 顺序遍历每个候选，若与已存在桶的代表候选标题相似度 >= 阈值且 year 接近，
              则并入该桶；否则开新桶。
        复杂度 O(N × K)，N 为候选数、K 为桶数（一般远小于 N）。
        """
        buckets: List[List[PaperCandidate]] = []
        # 每个桶的代表候选（标题规范化字符串）
        bucket_reprs: List[str] = []
        bucket_years: List[Optional[int]] = []

        for c in cands:
            title_norm = _normalize_title(c.title)
            yr = c.year
            merged = False
            for i, rep in enumerate(bucket_reprs):
                # 长度相差悬殊直接跳过，加速
                if abs(len(title_norm) - len(rep)) > max(12, 0.35 * min(len(title_norm), len(rep)) + 1):
                    continue
                sim = difflib.SequenceMatcher(None, title_norm, rep).ratio()
                if sim < self.title_sim_th:
                    continue
                # year 检查：都有 year 时必须 ±1
                byear = bucket_years[i]
                if yr is not None and byear is not None and abs(yr - byear) > 1:
                    continue
                buckets[i].append(c)
                merged = True
                break
            if not merged:
                buckets.append([c])
                bucket_reprs.append(title_norm)
                bucket_years.append(yr)
        return buckets

    # --- 组 → CanonicalResult 合并 ---
    def _group_to_canonical(self, group: List[PaperCandidate]) -> CanonicalResult:
        # 先选主来源：完整度最高的候选（后续字段基于它优先填充）
        primary = max(group, key=_completeness_score)
        src_tuples: List[tuple[str, str]] = []
        provider_scores: Dict[str, float] = {}
        local_paper_id: Optional[int] = None

        citations_max = None
        influ_max = None
        keywords_set = set()
        pdf_url = None
        src_url = None

        seen_src: set[tuple[str, str]] = set()
        for c in group:
            # 去重 (provider, source_paper_id)：同一 provider 多个扩展 query 命中同一篇论文时
            # 只保留一条 source_tuple，避免下游 _upsert_paper 在 autoflush=False 会话里
            # 重复 INSERT 触发 uq_paper_source 唯一约束冲突。
            src_key = (c.source_provider, c.source_paper_id)
            if src_key not in seen_src:
                seen_src.add(src_key)
                src_tuples.append(src_key)
            if c.provider_score is not None:
                # 同一 provider 多次命中（如不同扩展 query）取最高分
                prev = provider_scores.get(c.source_provider, -1e9)
                if c.provider_score > prev:
                    provider_scores[c.source_provider] = c.provider_score
            if c.paper_id is not None:
                local_paper_id = int(c.paper_id) if local_paper_id is None else local_paper_id

            if c.citations is not None:
                citations_max = c.citations if citations_max is None else max(citations_max, c.citations)
            if c.influential_citations is not None:
                influ_max = (
                    c.influential_citations
                    if influ_max is None
                    else max(influ_max, c.influential_citations)
                )
            for kw in c.keywords or []:
                if kw:
                    keywords_set.add(kw)
            if c.pdf_url and not pdf_url:
                pdf_url = c.pdf_url
            if c.source_url and not src_url:
                src_url = c.source_url

        def _first_not_none(attr):
            for c in sorted(group, key=_completeness_score, reverse=True):
                v = getattr(c, attr)
                if v is not None and v != "" and v != []:
                    return v
            return None

        return CanonicalResult(
            canonical_title=primary.title,
            canonical_abstract=primary.abstract or _first_not_none("abstract"),
            canonical_authors=list(primary.authors) if primary.authors else _first_not_none("authors") or [],
            canonical_year=primary.year if primary.year is not None else _first_not_none("year"),
            canonical_publish_date=primary.publish_date if primary.publish_date else _first_not_none("publish_date"),
            canonical_doi=_first_not_none("doi"),
            canonical_arxiv_id=primary.arxiv_id or _first_not_none("arxiv_id"),
            canonical_venue_name=primary.venue_name or _first_not_none("venue_name"),
            canonical_venue_type=primary.venue_type or _first_not_none("venue_type"),
            canonical_venue_impact=primary.venue_impact if primary.venue_impact is not None else _first_not_none("venue_impact"),
            canonical_citations=citations_max,
            canonical_influential_citations=influ_max,
            canonical_open_access=any(c.open_access for c in group),
            canonical_pdf_url=pdf_url,
            canonical_source_url=src_url or primary.source_url,
            canonical_language=primary.language or "en",
            canonical_keywords=sorted(keywords_set),
            paper_id=local_paper_id,
            source_tuples=src_tuples,
            provider_scores=provider_scores,
            primary_source=primary.source_provider,
        )
