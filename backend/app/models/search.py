"""
搜索 Workflow ORM 模型。

为什么存在:
    搜索是 ScholarSpace 主流程，链路较长：
        User Query -> Intent Planner -> Query Planner -> Provider Router
        -> Metadata Filter -> Abstract Judge -> Ranking
    把每一步的产物落表，可以：
        1. 流程可观测：每一步都能查到中间状态，便于 Debug 和评测。
        2. 流程可重放：基于 search_session 重跑某一步骤而不丢失上下文。
        3. 评测可量化：Recall@K / Precision@K / NDCG 等指标依赖完整产物链。

为什么拆成六张表:
    - search_session:    一次搜索的根节点，承载用户输入和 workspace 上下文。
    - search_intent:     Intent Planner 解析的搜索意图（找方法/找综述/找数据集）。
    - search_requirement: 从意图细化的硬约束（年份范围、venue、作者）。
    - search_query:      Query Planner 生成的多个扩展 query。
    - search_candidate:  Provider 抓回的候选论文，未排序。
    - ranking_result:    经过 Ranking 的最终有序结果。

谁写入:
    - 全部由 SearchService 在 Workflow 各阶段写入。
谁读取:
    - 前端列表展示（ranking_result）、评测脚本、Learning 闭环。
"""

import json
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, validates

from app.models.base import Base, IdMixin, TimestampMixin


def _coerce_json_str(value: Any) -> Optional[str]:
    """将 list/dict 序列化位 JSON 字符串，str 原样保留，None 保留。

    为什么存在:
        PostgreSQL 的 Text 列无法直接接受 dict/list 参数（psycopg 报 cannot adapt type 'dict'）。
        很多 ORM 调用方容易忘记 json.dumps(...)，通过 @validates 在模型层兜底。
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


class SearchSession(Base, IdMixin, TimestampMixin):
    """
    搜索会话表。

    业务定位:
        一次"用户搜索"的根节点，所有后续表都通过 session_id 关联回本表。
        承载用户原始输入、所属 Workspace、调用者用户、整体状态。
    """

    __tablename__ = "search_session"

    # 发起搜索的用户ID。可空（匿名搜索时）。
    user_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("user.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="发起用户ID",
    )

    # 搜索所属 Workspace。加载知识上下文使用。
    workspace_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("workspace.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="所属工作空间ID",
    )

    # 用户原始自然语言需求。
    raw_query: Mapped[str] = mapped_column(Text, nullable=False, comment="原始需求")

    # 期望返回 Top-K，影响 Provider 抓取数量和排序截断。
    top_k: Mapped[int] = mapped_column(Integer, nullable=False, default=20, comment="期望返回数量")

    # 会话状态: planning / fetching / judging / ranking / done / failed。
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="planning", comment="会话状态"
    )

    # 失败时的错误信息，便于排查。
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="错误信息")

    # 整体耗时（毫秒），done 状态写入，用于延迟评测。
    total_latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="总耗时ms")

    # 完成时间，done/failed 状态写入。
    finished_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, comment="完成时间"
    )


class SearchIntent(Base, IdMixin, TimestampMixin):
    """
    搜索意图表。

    业务定位:
        Intent Planner 阶段产物。解析用户自然语言需求，
        输出意图类型和关键词，供 Query Planner 据此生成扩展 query。

    常见 intent_type:
        find_method(找方法) / find_dataset(找数据集) / find_survey(找综述) /
        find_baseline(找基线) / open_exploration(开放探索)
    """

    __tablename__ = "search_intent"

    # 所属搜索会话ID。
    session_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("search_session.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="所属会话ID",
    )

    # 意图类型，见类注释。
    intent_type: Mapped[str] = mapped_column(String(64), nullable=False, comment="意图类型")

    # 意图描述（LLM 生成的人类可读说明）。
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="意图描述")

    # 提取的关键词（JSON 字符串数组）。
    keywords: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="关键词JSON")

    # 置信度 [0,1]，Intent Planner 自评。
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="置信度")


class SearchRequirement(Base, IdMixin, TimestampMixin):
    """
    搜索硬约束表。

    业务定位:
        从 Intent 细化出的可执行硬约束（年份范围、venue、作者、语言），
        Metadata Filter 阶段据此过滤候选论文。

    为什么独立表:
        约束字段为多值（venue_ids 数组），且未来可能扩展更多约束维度，
        独立表便于扩展且不污染 search_intent。
    """

    __tablename__ = "search_requirement"

    # 所属搜索会话ID。
    session_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("search_session.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="所属会话ID",
    )

    # 年份下界，可空表示无下界。
    year_min: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="年份下界")

    # 年份上界，可空表示无上界。
    year_max: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="年份上界")

    # venue ID 列表（JSON 字符串数组），限定 venue 范围。
    venue_ids: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="venueID列表JSON")

    # 限定作者名关键词。
    author_keywords: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="作者关键词")

    # 限定语言。
    language: Mapped[Optional[str]] = mapped_column(String(16), nullable=True, comment="语言限定")

    # 是否要求开放获取。影响 Provider 路由。
    open_access_only: Mapped[bool] = mapped_column(
        default=False, comment="是否仅OA"
    )


class SearchQuery(Base, IdMixin, TimestampMixin):
    """
    扩展 Query 表。

    业务定位:
        Query Planner 阶段产物。一次意图可能扩展为多个 query，
        每个 query 指定由哪个 Provider 执行。

    为什么多个 query:
        例如意图"找 LLM Agent 综述" 可能扩展为:
            1. "large language model agent survey" (arxiv)
            2. "LLM agent review" (semantic_scholar)
        多 query 提高召回率。
    """

    __tablename__ = "search_query"

    # 所属搜索会话ID。
    session_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("search_session.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="所属会话ID",
    )

    # 扩展后的 query 文本。
    query_text: Mapped[str] = mapped_column(Text, nullable=False, comment="Query文本")

    # 指定执行 Provider: arxiv / semantic_scholar / openalex / all。
    provider: Mapped[str] = mapped_column(String(32), nullable=False, default="all", comment="执行Provider")

    # 执行状态: pending / running / done / failed。
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", comment="执行状态"
    )

    # 该 query 抓回候选论文数，done 后写入。
    candidate_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="候选数")

    # 该 query 执行耗时（毫秒）。
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="耗时ms")


class SearchCandidate(Base, IdMixin, TimestampMixin):
    """
    搜索候选论文表。

    业务定位:
        Provider Router 抓回、尚未排序的候选论文。
        可能命中 paper 表（已入库），也可能仅是 Provider 原始数据（待去重入库）。

    为什么允许 paper_id 为空:
        Provider 抓回的数据可能尚未归并到 paper 表，
        此时只存 provider_payload 供后续去重入库。
    """

    __tablename__ = "search_candidate"

    # 所属搜索会话ID。
    session_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("search_session.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="所属会话ID",
    )

    # 触发本候选的 query ID。
    query_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("search_query.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="触发QueryID",
    )

    # 命中的全库 paper ID，未归并时为空。
    paper_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="命中论文ID",
    )

    # Provider 名。
    provider: Mapped[str] = mapped_column(String(32), nullable=False, comment="Provider")

    # Provider 内部论文原始 ID。
    provider_paper_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, comment="源站ID")

    # 临时标题（即使未归并到 paper 表也能展示）。
    title_snapshot: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True, comment="标题快照")

    # Provider 原始 JSON，供去重入库使用。
    raw_payload: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="原始JSON")

    # 是否通过了 Metadata Filter。
    passed_filter: Mapped[bool] = mapped_column(default=False, comment="是否通过过滤")

    # 过滤失败原因，便于评测 Provider 召回质量。
    filter_reason: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, comment="过滤原因")


class RankingResult(Base, IdMixin, TimestampMixin):
    """
    排序结果表。

    业务定位:
        Ranking 阶段产物。对通过 Abstract Judge 的候选做最终打分排序，
        本表保留每个候选的分项分数和最终排名，是评测指标的主要数据源。

    分项分数设计:
        - semantic_score:  Query 与论文语义匹配度。
        - venue_score:     论文 venue 影响力。
        - freshness_score: 时间新鲜度。
        - preference_score: 用户长期偏好匹配度。
        - final_score:     上述分项加权得到的最终分数。
    """

    __tablename__ = "ranking_result"

    def __init__(self, **kwargs: Any) -> None:
        """显式覆盖构造：强制 abstract_shortcomings 序列化。"""
        v = kwargs.get("abstract_shortcomings")
        if v is not None and not isinstance(v, str):
            kwargs["abstract_shortcomings"] = json.dumps(v, ensure_ascii=False)
        super().__init__(**kwargs)

    # 所属搜索会话ID。
    session_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("search_session.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="所属会话ID",
    )

    # 排序后的论文ID。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 最终排名，从 1 开始。
    rank: Mapped[int] = mapped_column(Integer, nullable=False, comment="最终排名")

    # 语义匹配分 [0,1]。
    semantic_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="语义分")

    # venue 影响力分 [0,1]。
    venue_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="venue分")

    # 时间新鲜度分 [0,1]。
    freshness_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="新鲜度分")

    # 用户偏好匹配分 [0,1]。
    preference_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="偏好分")

    # 引用归一化分 [0,1]，log1p(citations) 计算。GAP-1 补齐。
    citation_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="引用分")

    # 有影响力引用分 [0,1]，sqrt(influential_citations) 计算。GAP-1 补齐。
    influential_score: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True, comment="有影响力引用分"
    )

    # 加权最终分 [0,1]，按此字段降序即为最终排序。
    # 注: IRRELEVANT 论文 RankingService 会直接给负值（极低负分）以强制过滤。
    final_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="最终分")

    # Abstract Judge verdict（合并原 Reranker 职责后的产物）。
    # RELEVANT / IRRELEVANT / NEEDS_FULLTEXT，决定 Ranking 语义分项打分逻辑。
    abstract_verdict: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True,
        comment="摘要判断verdict:RELEVANT/IRRELEVANT/NEEDS_FULLTEXT",
    )

    # Abstract Judge 给出的相关性简要说明（用于前端论文卡片展示）。
    abstract_explanation: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="摘要相关性简要说明",
    )

    # Abstract Judge 给出的不足之处（哪些需求点未在摘要体现/需原文验证）。
    abstract_shortcomings: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="摘要不足之处/需原文验证点",
    )

    @validates("abstract_shortcomings")
    def _validate_abstract_shortcomings(self, key: str, value: Any) -> Optional[str]:
        """兜底：list/dict 自动序列化为 JSON 字符串，防止 psycopg 适配错误。"""
        return _coerce_json_str(value)

    # 是否正在异步精细验证（DeepVerifyWorkflow）。
    # True: 已 enqueue deep_verify 任务，正在后台验证，前端展示"正在精细验证"标记。
    # False/None: 未触发或已完成（evidence_judgement 表有结果即视为已完成）。
    # 用户明确要求：ranked Top-K 中 verdict=NEEDS_FULLTEXT 的论文自动触发异步验证，
    #              完成后通知用户，用户点击查看精细验证结果列表。
    is_verifying: Mapped[Optional[bool]] = mapped_column(
        nullable=True, comment="是否正在异步精细验证",
    )


class AbstractJudgement(Base, IdMixin, TimestampMixin):
    """
    摘要判断表（Step9 产物，合并原 Reranker 职责）。

    业务定位:
        在 Ranking 之前，对每个通过 Metadata Filter 的候选论文，
        由 AbstractJudge（合并原 Reranker）基于 query + semantic_requirements
        + 论文标题/摘要输出三档 verdict（RELEVANT / IRRELEVANT / NEEDS_FULLTEXT）。
        verdict 直接驱动 Ranking 的语义分项打分：
            - RELEVANT:       正常加权（score ∈ [0.7,1.0]）
            - IRRELEVANT:     极低负分强制过滤（score ∈ [0.0,0.2]）
            - NEEDS_FULLTEXT: 程度较低的加权（score ∈ [0.3,0.7]），
                              并触发异步精细验证流程（DeepVerify）。
        explanation + shortcomings 供前端展示"为什么推荐/不推荐这篇论文"。

    与 search_candidate 关系:
        一个 candidate 对应一条 abstract_judgement（唯一约束）。

    谁写入:
        AbstractJudge.judge() 在 Step9 写入（SearchWorkflow 落表）。
    谁读取:
        - Step10 RankingService 读取 verdict + score 决定语义分项与是否触发异步验证。
        - 前端展示论文卡片时读取 explanation + shortcomings。
    """

    __tablename__ = "abstract_judgement"
    __table_args__ = (
        # 唯一约束：一个候选只有一条摘要判断。
        # 注：用 UniqueConstraint 而非外键唯一，保证可重判时新增版本。
    )

    # 关联候选 ID。
    candidate_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("search_candidate.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
        comment="关联候选ID",
    )

    # 关联搜索会话 ID（冗余，便于按 session 聚合统计）。
    session_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("search_session.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="关联会话ID",
    )

    # 判断结果: RELEVANT(符合) / IRRELEVANT(不符合) / NEEDS_FULLTEXT(需要原文判断)。
    # 原 YES/NO/UNKNOWN 已废弃（合并 Reranker 后用三档 verdict 替代）。
    verdict: Mapped[str] = mapped_column(
        String(32), nullable=False,
        comment="判断结果RELEVANT/IRRELEVANT/NEEDS_FULLTEXT",
    )

    # 相关性分数 [0,1]，受 verdict 区间约束（详见 AbstractJudge._SCORE_RANGE）。
    score: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="相关性分数")

    # 相关性简要说明（LLM 生成），便于前端展示和评测。
    explanation: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="相关性简要说明",
    )

    # 不足之处（哪些需求点未在摘要体现 / 需要原文验证），便于前端展示"为什么需要精细验证"。
    shortcomings: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="不足之处/需原文验证的需求点",
    )

    def __init__(self, **kwargs: Any) -> None:
        """显式覆盖构造：在任何路径写入前强制 shortcomings/explanation 序列化。

        为什么不依赖 @validates 兜底:
            部分环境下（如 SQLAlchemy 2.x + autoflush=False bulk 会话），
            validates setattr 路径偶发不触发，导致 psycopg 直接接收到 list/dict 参数
            抛 ProgrammingError。这里在构造入口就规范化，100% 保证字段类型。
        """
        for key in ("shortcomings", "explanation"):
            v = kwargs.get(key)
            if v is not None and not isinstance(v, str):
                kwargs[key] = json.dumps(v, ensure_ascii=False)
        super().__init__(**kwargs)

    @validates("shortcomings")
    def _validate_shortcomings(self, key: str, value: Any) -> Optional[str]:
        """兜底：list/dict 自动序列化为 JSON 字符串，防止 psycopg 适配错误。"""
        return _coerce_json_str(value)

    @validates("explanation")
    def _validate_explanation(self, key: str, value: Any) -> Optional[str]:
        """explanation 若意外传入 list/dict 也兜底。"""
        if value is None:
            return None
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False)
