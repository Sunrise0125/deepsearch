"""
检索层（Provider / SourceRouter / Canonical / Ranking）共享的 Schema。

为什么存在:
    Search Workflow 中不同阶段传递的数据结构必须稳定：
        - Provider → SourceRouter：统一的 PaperCandidate（论文候选快照）。
        - Metadata Filter：SearchFilters 作为过滤条件集合。
        - Canonical Paper：合并后的 CanonicalResult（携带来源集合）。
        - Ranking 产出：RankedPaper（携带分项分数和最终排名）。
    用 Pydantic 模型定义这些结构，保证：
        1. Provider/Stub/Local 三方输出一致，SearchService 不关心来源。
        2. 字段显式声明，避免 dict 传参引起的键名漂移。
        3. 每个字段的"为什么存在 / 谁写入 / 谁读取"一目了然。
"""

from datetime import date
from typing import Any, Optional, Literal
from typing import List

from pydantic import BaseModel, Field


# =========================================================
# 过滤条件：所有 Provider 的 filters 统一用该结构
# Metadata Filter 和 SourceRouter 共享
# =========================================================
class SearchFilters(BaseModel):
    """
    论文检索过滤器。

    谁写入:
        Query Planner / Intent Planner 根据用户需求生成。
    谁读取:
        1. LocalProvider 的 MetadataFilter（数据库端过滤）。
        2. External Provider Stub / 真实 Provider（server-side 过滤或客户端兜底）。
        3. Canonical / Ranking 前置过滤入口。
    """

    # 年份下界（含），None 表示不限
    year_min: Optional[int] = Field(default=None, description="发表年份下界，含")
    # 年份上界（含），None 表示不限
    year_max: Optional[int] = Field(default=None, description="发表年份上界，含")
    # 作者关键词（模糊匹配任一作者即可），None 表示不限
    author: Optional[str] = Field(default=None, description="作者关键词")
    # 白名单 venue 名称（大小写不敏感，可匹配 venue_master.canonical_name 或 aliases）
    venues: Optional[List[str]] = Field(default=None, description="venue 白名单")
    # 论文类型: journal / conference / preprint / review
    publication_types: Optional[List[str]] = Field(default=None, description="出版物类型")
    # 最低总引用数，None 表示不限
    min_citations: Optional[int] = Field(default=None, description="最低总引用数")
    # 最低有影响力引用数，用户明确要求的硬过滤
    min_influential_citations: Optional[int] = Field(default=None, description="最低有影响力引用数")
    # 是否仅 Open Access（含 PDF）
    open_access_only: bool = Field(default=False, description="是否仅开放获取")
    # 语言
    language: Optional[str] = Field(default=None, description="语言代码，如 en/zh")
    # 返回 Top-K（单个 Provider 不截断更多，交给 Canonical+Ranking）
    top_k: int = Field(default=50, description="单个 Provider 期望返回 Top-K")
    # 工作空间 ID（领域过滤入口：先缩小范围再检索，避免全库扫描）
    workspace_id: Optional[int] = Field(default=None, description="工作空间ID，用于领域过滤")


# =========================================================
# Provider 统一返回：PaperCandidate
# =========================================================
class PaperCandidate(BaseModel):
    """
    Provider 返回的论文候选快照。

    设计原则:
        - 不依赖 ORM：Provider 可能未入库（外部 Provider Stub），
          因此不返回 Paper ORM，而是返回快照对象。
        - 字段覆盖"去重 / 过滤 / 排序 / 入库"所需全部信息。
        - source_provider / source_paper_id 标识来源，用于 Canonical 合并时保留出处。

    谁写入:
        1. LocalProvider：从 Paper ORM + venue_master 字段快照构造。
        2. SemanticScholarProvider / arXiv Provider stub：从 mock 数据构造。
        3. 未来真实外部 Provider：从 S2/OpenAlex API 响应构造。
    谁读取:
        SourceRouter 汇总 -> Canonical 归一化 -> MetadataFilter 二次过滤 -> Ranking。
    """

    # 来源: local / semantic_scholar / arxiv / openalex / crossref
    source_provider: str = Field(..., description="来源 Provider 名称")
    # Provider 内部的论文 ID（如 S2 paperId / arXiv id），与 source_provider 合一起源
    source_paper_id: str = Field(..., description="Provider 源站论文 ID")

    # 若候选已存在于本地 paper 表，填充 paper_id，用于后续入库跳过 / 关联 WorkspaceLibrary
    paper_id: Optional[int] = Field(default=None, description="本地 paper.id，已入库时填")

    # 核心元数据（用于去重 / 过滤 / 排序）
    title: str = Field(..., description="论文标题")
    abstract: Optional[str] = Field(default=None, description="摘要")
    authors: List[str] = Field(default_factory=list, description="作者列表，顺序保留")
    year: Optional[int] = Field(default=None, description="发表年份")
    publish_date: Optional[date] = Field(default=None, description="精确发表日期")
    doi: Optional[str] = Field(default=None, description="DOI，归一化主键")
    arxiv_id: Optional[str] = Field(default=None, description="arXiv ID")

    # venue 信息：标准化名（若匹配到 venue_master.canonical_name 则填）与展示名
    venue_name: Optional[str] = Field(default=None, description="venue 展示名")
    venue_type: Optional[str] = Field(default=None, description="venue 类型: conference/journal/preprint")
    # venue_master.impact_score，便于 Ranking 直接计算 venue_score 不回查 DB
    venue_impact: Optional[float] = Field(default=None, description="venue 影响力分 [0,1]")

    # 影响力指标：Ranking 的 citation_score / influential_score 数据源
    citations: Optional[int] = Field(default=None, description="总引用数")
    influential_citations: Optional[int] = Field(default=None, description="有影响力引用数")

    # 可用性
    open_access: bool = Field(default=False, description="是否开放获取")
    pdf_url: Optional[str] = Field(default=None, description="PDF 直链，可空")
    source_url: Optional[str] = Field(default=None, description="论文 Landing 页 URL")

    # 语言
    language: str = Field(default="en", description="语言代码")
    # 关键词列表，可空
    keywords: List[str] = Field(default_factory=list, description="关键词列表")

    # 该候选在"单个 Provider 内部"的召回分数（仅相对比较），用于内部排序；
    # 不同 Provider 的召回分数不可直接比较
    provider_score: Optional[float] = Field(default=None, description="Provider 内部召回分数")

    # 额外字段：Provider 可写入自有扩展信息，统一用 dict 保存
    extra: dict[str, Any] = Field(default_factory=dict, description="Provider 扩展字段")


# =========================================================
# Canonical Result：归一化后"同一论文合并的多来源快照"
# =========================================================
class CanonicalResult(BaseModel):
    """
    归一化后的论文结果。

    为什么存在:
        同一篇论文可能被多个 Provider 召回（DOI 相同或标题高度相似）。
        Canonical Paper 把它们合并为一条：
            - 元数据字段取"最完整来源"（优先有 DOI 的）。
            - 保留所有 source_provider + source_paper_id 用于溯源。
            - 引用数取各来源的最大值，避免新老来源导致引用数回退。
        Search Workflow 的后续（Ranking / UI）只看 CanonicalResult。

    谁写入:
        CanonicalResolver.merge(candidates)。
    谁读取:
        Ranking、UI、入库 Paper 流程。
    """

    # 合并后的元数据（最完整来源填充），字段与 PaperCandidate 对齐
    canonical_title: str = Field(..., description="归一化标题")
    canonical_abstract: Optional[str] = Field(default=None)
    canonical_authors: List[str] = Field(default_factory=list)
    canonical_year: Optional[int] = Field(default=None)
    canonical_publish_date: Optional[date] = Field(default=None)
    canonical_doi: Optional[str] = Field(default=None)
    canonical_arxiv_id: Optional[str] = Field(default=None)
    canonical_venue_name: Optional[str] = Field(default=None)
    canonical_venue_type: Optional[str] = Field(default=None)
    canonical_venue_impact: Optional[float] = Field(default=None)
    canonical_citations: Optional[int] = Field(default=None)
    canonical_influential_citations: Optional[int] = Field(default=None)
    canonical_open_access: bool = Field(default=False)
    canonical_pdf_url: Optional[str] = Field(default=None)
    canonical_source_url: Optional[str] = Field(default=None)
    canonical_language: str = Field(default="en")
    canonical_keywords: List[str] = Field(default_factory=list)

    # 若命中本地 paper 表，填充
    paper_id: Optional[int] = Field(default=None)

    # 合并来源的集合：[(provider, provider_paper_id), ...]，便于审计 / 入库 paper_source_record
    source_tuples: List[tuple[str, str]] = Field(default_factory=list)

    # 各来源的 provider_score 集合：按 source 存储
    provider_scores: dict[str, float] = Field(default_factory=dict)

    # 合并策略说明：用于调试"为什么这条 DOI 归一和这个 primary_source 绑定"
    primary_source: str = Field(..., description="作为主来源的 Provider 名")


# =========================================================
# RankedPaper：排序后最终输出
# =========================================================
class RankedPaper(BaseModel):
    """
    Ranking 阶段产物。

    设计:
        在 CanonicalResult 基础上附加每个分项分数与最终分数，
        以及 AbstractJudge 的 verdict / explanation / shortcomings，
        和异步精细验证状态 is_verifying。
        对应 ORM 的 ranking_result 字段（含 abstract_* 与 is_verifying）。

    谁写入:
        RankingService.rank(canonicals, request, judgements)。
    谁读取:
        SearchService（写入 ranking_result ORM）+ 前端 UI（论文卡片展示）。
    """

    # 最终排名（1-based）
    rank: int

    # 归一化论文快照（字段全部继承自 CanonicalResult）
    canonical: CanonicalResult

    # === 分项分数（0~1，或 None 表示缺项） ===
    # Query 与摘要/标题的语义匹配（来自 AbstractJudge.score，受 verdict 区间约束）
    semantic_score: Optional[float] = None
    # Venue 影响力
    venue_score: Optional[float] = None
    # 时间新鲜度
    freshness_score: Optional[float] = None
    # 用户偏好匹配
    preference_score: Optional[float] = None
    # 引用热度：总引用数经 log1p 归一
    citation_score: Optional[float] = None
    # 有影响力引用：用户明确要求的排序参数，核心分项
    influential_score: Optional[float] = None

    # === 最终加权分 ===
    # 注: IRRELEVANT 论文 RankingService 直接给极低负分强制过滤；
    # NEEDS_FULLTEXT 论文正常加权但程度低（因 AbstractJudge.score ∈ [0.3,0.7]）。
    final_score: Optional[float] = None

    # === AbstractJudge verdict 产物（合并原 Reranker 后的语义相关性） ===
    # RELEVANT / IRRELEVANT / NEEDS_FULLTEXT，驱动前端展示与异步精细验证触发。
    abstract_verdict: Optional[str] = None
    # 相关性简要说明（前端论文卡片展示）
    abstract_explanation: Optional[str] = None
    # 不足之处（结构化: [{"text": "缺少实验对比", "section": "results"}]，前端展示 + EvidenceRetriever 分章节召回）
    abstract_shortcomings: Optional[List[dict]] = None

    # === 异步精细验证状态 ===
    # True: 已 enqueue deep_verify 任务，正在后台验证。
    # False/None: 未触发或已完成。
    # 用户明确要求：ranked Top-K 中 verdict=NEEDS_FULLTEXT 的论文自动触发异步验证。
    is_verifying: Optional[bool] = None


# =========================================================
# 上层 Search Workflow 的入/出结构
# =========================================================
class PlannedQuery(BaseModel):
    """
    Query Planner 产出的单个扩展 Query。

    注意：按修正后的架构，PlannedQuery 上**不再绑定单一 provider**。
    每个扩展 query 都会对 SourceRouter 中"所有已启用的 Provider"并发执行。
    这与 paperfinder 旧代码一致：enabled_sources 列表对每个扩展 query 都做矩阵式并行。
    """

    query_text: str = Field(..., description="扩展后的 query 文本")
    query_type: Literal["semantic", "keyword", "author", "venue_expand"] = Field(
        default="semantic", description="扩展类型，用于 Provider 内部是否选 BM25/Vector 通道"
    )
    weight: float = Field(default=1.0, description="该扩展 query 的语义权重，影响最终排序")


class SearchRequest(BaseModel):
    """
    SearchService.search 的统一入参。

    与 paperfinder/SearchSchema 对齐，修正架构后核心字段：
        - enabled_providers: 白名单 provider 名；None 表示用全部 enabled provider。
        - queries: Query Planner 扩展出的 1~N 个 PlannedQuery。
        - filters: 统一的硬过滤。

    SourceRouter 执行规模：
        T = len(queries) × (len([provider for p in providers if p.enabled AND name in enabled_providers]))
    """

    # 原始用户需求文本（用于 Evidence/Judge 阶段保留）
    raw_query: str = Field(..., description="原始用户需求")
    # Query Planner 扩展后的 PlannedQuery 列表（至少 1 个）
    planned_queries: List[PlannedQuery] = Field(..., description="Query Planner 产物")
    # 硬过滤条件
    filters: SearchFilters = Field(default_factory=SearchFilters, description="过滤条件")
    # 启用的 Provider 白名单（字符串名）。None=用所有 enabled provider
    enabled_providers: Optional[List[str]] = Field(default=None, description="启用的Provider白名单")
    # 最终返回 Top-K（在 Ranking 后截断）
    top_k: int = Field(default=20, description="最终返回Top-K")
    # 工作空间/用户上下文：Ranking 阶段加载 user_preference / weights 使用
    user_id: Optional[int] = None
    workspace_id: Optional[int] = None


class SearchResponse(BaseModel):
    """SearchService.search 的统一出参。"""
    # 排序后最终结果
    results: List[RankedPaper]
    # 本次搜索实际参与的 Provider 数
    provider_count: int
    # 总共执行的 search 调用数 (N_queries × M_providers)
    call_count: int
    # 召回候选总数（去重前）
    raw_candidate_count: int
    # 归一化后论文总数（去重后）
    canonical_count: int

