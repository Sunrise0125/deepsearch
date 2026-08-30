"""
搜索路由 Pydantic 模型。

为什么存在:
    定义 /search 路由的请求/响应结构，与 retrieval/schemas 的内部结构解耦：
        - retrieval/schemas.PaperCandidate / RankedPaper 是检索内部数据结构。
        - 本文件的 SearchRequestItem / PaperItem 是 HTTP API 对外结构。
    这样 retrieval 内部 schema 变化不会破坏前端契约。

谁写入:
    - API 层 search.py 接收请求时校验。
    - SearchWorkflow / SearchService 组装响应时构造。

谁读取:
    - 前端通过 OpenAPI 文档消费。
"""

from datetime import date
from typing import List, Optional

from pydantic import BaseModel, Field


# ==================== 请求模型 ====================

class SearchRequestItem(BaseModel):
    """搜索请求。

    输入:
        workspace_id: 当前工作空间 ID（用于加载领域知识 + 排序权重）。
        raw_query: 用户自然语言需求。
        top_k: 最终返回 Top-K，默认 20。
        year_min / year_max / venues / author / language / min_citations: 可选硬过滤。
        这些硬过滤条件在 MetadataFilter 和 Ranking 阶段强制执行，
        不满足的候选直接打负分过滤。
    """
    workspace_id: int = Field(..., description="工作空间ID")
    raw_query: str = Field(..., min_length=2, description="用户原始需求")
    top_k: int = Field(default=20, ge=1, le=100, description="最终返回Top-K")
    # 可选硬过滤
    year_min: Optional[int] = Field(default=None, description="发表年份下界")
    year_max: Optional[int] = Field(default=None, description="发表年份上界")
    # 期刊/会议白名单（大小写不敏感）
    venues: Optional[List[str]] = Field(default=None, description="期刊/会议白名单")
    # 第一作者名（模糊匹配）
    author: Optional[str] = Field(default=None, description="第一作者名")
    # 语言过滤（如 en/zh）
    language: Optional[str] = Field(default=None, description="语言代码")
    min_influential_citations: Optional[int] = Field(
        default=None, description="最低有影响力引用数"
    )
    open_access_only: bool = Field(default=False, description="是否仅OA")


# ==================== 响应模型 ====================

class PaperItem(BaseModel):
    """单条排序后的论文展示项（前端论文卡片数据来源）。

    用户明确要求论文卡片必须包含:
        - 论文与需求的相关性分析（abstract_explanation）
        - ranking 总分数（final_score）
        - 不足的地方（abstract_shortcomings）
        - 是否正在精细验证（is_verifying）
        - verdict（符合/不符合/需原文判断）
    """
    rank: int
    paper_id: Optional[int] = None
    title: str
    abstract: Optional[str] = None
    year: Optional[int] = None
    doi: Optional[str] = None
    venue_name: Optional[str] = None
    citations: Optional[int] = None
    influential_citations: Optional[int] = None
    open_access: bool = False
    pdf_url: Optional[str] = None
    source_url: Optional[str] = None
    # 分项分数（评测/前端展示用）
    semantic_score: Optional[float] = None
    venue_score: Optional[float] = None
    freshness_score: Optional[float] = None
    preference_score: Optional[float] = None
    citation_score: Optional[float] = None
    influential_score: Optional[float] = None
    final_score: Optional[float] = None
    # 来源（多 Provider 归并）
    primary_source: Optional[str] = None
    source_providers: list[str] = Field(default_factory=list)

    # === AbstractJudge 产物（合并原 Reranker 后的语义相关性） ===
    # verdict: RELEVANT / IRRELEVANT / NEEDS_FULLTEXT
    abstract_verdict: Optional[str] = Field(
        default=None, description="摘要判断verdict"
    )
    # 相关性分析（前端论文卡片展示）
    relevance_analysis: Optional[str] = Field(
        default=None, description="相关性分析(摘要说明)",
    )
    # 不足的地方（前端论文卡片展示）
    shortcomings: Optional[str] = Field(
        default=None, description="不足之处/需原文验证点",
    )
    # 是否正在异步精细验证（True 时前端展示"正在精细验证"标记）
    is_verifying: Optional[bool] = Field(
        default=None, description="是否正在异步精细验证",
    )

    # === 深度证据验证产物（来自 evidence_requirement_judgement，异步验证完成后填充） ===
    # 仅在 GET /search/{id}/deep-results 接口中填充，POST /search 时为 None。
    # 证据判断结论: sufficient(充分) / partial(部分) / insufficient(不足)
    evidence_verdict: Optional[str] = Field(
        default=None, description="证据判断结论sufficient/partial/insufficient",
    )
    # 证据判断置信度 [0,1]
    evidence_confidence: Optional[float] = Field(
        default=None, description="证据置信度",
    )
    # 证据判断理由（LLM 生成，含关键证据说明）
    evidence_rationale: Optional[str] = Field(
        default=None, description="证据判断理由",
    )
    # 召回的证据片段数量
    evidence_count: Optional[int] = Field(
        default=None, description="证据片段数量",
    )


class SearchStatsItem(BaseModel):
    """搜索统计信息（便于前端展示召回质量）。"""
    session_id: int
    status: str
    intent_type: Optional[str] = None
    query_count: int = 0
    provider_count: int = 0
    call_count: int = 0
    raw_candidate_count: int = 0
    canonical_count: int = 0
    passed_filter_count: int = 0
    judged_yes_count: int = 0
    judged_unknown_count: int = 0
    final_result_count: int = 0
    total_latency_ms: Optional[int] = None
    # ===== 两阶段检索新增字段 =====
    round_count: int = 1  # 实际执行了几轮检索
    round2_triggered: bool = False  # 是否触发了第二轮扩容


class SearchResponseItem(BaseModel):
    """搜索响应。"""
    session: SearchStatsItem
    results: list[PaperItem]


class DeepResultsResponse(BaseModel):
    """异步精细验证结果列表响应（GET /search/{id}/deep-results）。

    用户明确要求:
        异步精细验证完成后通知用户，用户点击查看，
        返回精细论文的列表（含精细验证结果）。
    本响应承载该列表 + 状态汇总。
    """
    session_id: int
    # SearchSession.status：done / verification_done / 其他
    session_status: str
    # 正在验证中的论文数（is_verifying=True 的）
    verifying_count: int
    # 已完成验证的论文数（有 evidence_judgement 的）
    done_count: int
    # 总需验证论文数（verdict=NEEDS_FULLTEXT 的）
    total_needs_fulltext: int
    # 论文卡片列表（含 abstract_* 与 evidence_* 字段）
    results: list[PaperItem]


# ==================== 详情 ====================

class SearchSessionDetail(BaseModel):
    """搜索会话详情，便于前端回看历史搜索。"""
    id: int
    workspace_id: Optional[int]
    user_id: Optional[int]
    raw_query: str
    top_k: int
    status: str
    total_latency_ms: Optional[int] = None
    final_result_count: int = 0
