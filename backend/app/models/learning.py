"""
Learning 模块 ORM 模型（自学习闭环）。

为什么存在:
    ScholarSpace 的核心差异点是"自学习"——用户对搜索结果的反馈
    会沉淀为偏好、更新排序权重、记忆 query，并统计 Provider 召回质量，
    让系统越用越懂用户。

为什么拆成六张表:
    - paper_feedback:        用户对某次搜索结果中某论文的反馈（接受/拒绝/原因）。
    - feedback_feature_event: 反馈触发的"特征事件"，记录反馈时的特征快照，
                              供 Learning-to-Rank 模型训练。
    - user_preference:       用户长期偏好（venue 偏好/年份偏好/语言偏好等）。
    - user_ranking_weight:   用户专属排序权重（语义分/venue分/新鲜度分/偏好分 的权重）。
    - query_memory:          query 历史，用于 query 改写和复现。
    - provider_statistics:   Provider 召回质量统计，影响 Provider 路由策略。

谁写入:
    - paper_feedback: 前端用户对结果点"接受/拒绝"时写入。
    - feedback_feature_event: 反馈处理任务解析反馈时写入。
    - user_preference / user_ranking_weight: 反馈处理任务更新。
    - query_memory: 每次搜索后写入。
    - provider_statistics: 反馈处理任务按 Provider 聚合更新。

谁读取:
    - Ranking: 加载 user_ranking_weight 做加权；加载 user_preference 计算 preference_score。
    - Provider Router: 加载 provider_statistics 决定路由权重。
    - Query Planner: 加载 query_memory 做 query 改写。
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, IdMixin, TimestampMixin


class PaperFeedback(Base, IdMixin, TimestampMixin):
    """
    论文反馈表。

    业务定位:
        用户对某次搜索结果中某篇论文的反馈，是 Learning 闭环的入口。
        反馈类型分两类:
            - accept: 用户接受论文（收藏或阅读）。
            - reject: 用户拒绝论文，并给出拒绝原因。

    常见 reject_reason:
        too_old(太老) / venue_poor(期刊不合适) / no_evidence(证据不足) /
        topic_mismatch(主题不符) / already_known(已了解)
    """

    __tablename__ = "paper_feedback"

    # 反馈用户ID。
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="用户ID",
    )

    # 反馈关联的搜索会话ID。
    session_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("search_session.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="关联会话ID",
    )

    # 反馈对象论文ID。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 反馈动作: accept / reject。
    action: Mapped[str] = mapped_column(String(16), nullable=False, comment="反馈动作")

    # 拒绝原因（仅 reject 时填）。
    reject_reason: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, comment="拒绝原因")

    # 反馈时的排名位置，便于 Learning-to-Rank 计算 NDCG 梯度。
    rank_at_feedback: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="反馈时排名")

    # 用户文字备注，可空。
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="备注")


class FeedbackFeatureEvent(Base, IdMixin, TimestampMixin):
    """
    反馈特征事件表。

    为什么存在:
        Learning-to-Rank 需要训练样本 (features, label)。
        本表在用户给出反馈的瞬间，把当时用于排序的特征向量快照下来，
        形成 (特征, 标签=accept/reject) 训练样本，避免事后无法重建特征。

    特征快照:
        JSON 字符串，记录当时的 semantic_score / venue_score / freshness_score / preference_score
        以及 venue_id / year / paper_id 等离散特征。
    """

    __tablename__ = "feedback_feature_event"

    # 关联反馈ID。
    feedback_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper_feedback.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="关联反馈ID",
    )

    # 关联用户ID（冗余，便于按用户聚合训练集）。
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="用户ID",
    )

    # 关联论文ID（冗余）。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 标签: accept / reject，与 feedback.action 一致。
    label: Mapped[str] = mapped_column(String(16), nullable=False, comment="标签")

    # 特征快照 JSON。
    features: Mapped[str] = mapped_column(Text, nullable=False, comment="特征快照JSON")

    # 是否已参与训练（避免重复训练同一样本）。
    consumed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, comment="是否已训练")


class UserPreference(Base, IdMixin, TimestampMixin):
    """
    用户偏好表。

    业务定位:
        承载用户的长期偏好，是 preference_score 的数据源。
        按 dimension 维度组织，便于增量更新单个维度而不影响其他。

    常见 dimension:
        venue(venue偏好) / year(年份偏好) / language(语言偏好) /
        author(作者偏好) / topic(主题偏好)

    value 结构:
        venue 维度存 venue_id->score 的 JSON；
        year 维度存 {min, max, center} JSON。
    """

    __tablename__ = "user_preference"
    __table_args__ = (
        # 同一用户同一维度只保留最新一条。
        # 注：此处不建唯一约束而是用 (user_id, dimension) 普通索引，
        # 因为可能保留历史版本；如需单值请在 Service 层 upsert。
    )

    # 偏好所属用户ID。
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="用户ID",
    )

    # 偏好维度。
    dimension: Mapped[str] = mapped_column(String(32), nullable=False, comment="偏好维度")

    # 偏好值（JSON 字符串，结构依 dimension 而定）。
    value: Mapped[str] = mapped_column(Text, nullable=False, comment="偏好值JSON")

    # 该维度样本数，用于判断偏好可信度。
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="样本数")

    # 最近一次更新该偏好的反馈ID。
    last_feedback_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("paper_feedback.id", ondelete="SET NULL"),
        nullable=True,
        comment="最近反馈ID",
    )


class UserRankingWeight(Base, IdMixin, TimestampMixin):
    """
    用户专属排序权重表。

    业务定位:
        Ranking 阶段对四个分项分数加权求和得到 final_score：
            final_score = w_semantic * semantic_score
                        + w_venue * venue_score
                        + w_freshness * freshness_score
                        + w_preference * preference_score
        本表存每个用户的专属权重，由 Learning 闭环按反馈更新。

    默认权重:
        新用户使用全局默认权重，反馈累积后逐步个性化。
    """

    __tablename__ = "user_ranking_weight"

    # 所属用户ID，唯一。
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        comment="用户ID",
    )

    # 语义分权重。GAP-2 调整：默认值从 0.4 → 0.22（6 项总和 = 1.0）。
    w_semantic: Mapped[float] = mapped_column(Float, nullable=False, default=0.22, comment="语义分权重")

    # venue 分权重。GAP-2 调整：0.2 → 0.14。
    w_venue: Mapped[float] = mapped_column(Float, nullable=False, default=0.14, comment="venue分权重")

    # 新鲜度分权重。GAP-2 调整：0.2 → 0.10。
    w_freshness: Mapped[float] = mapped_column(Float, nullable=False, default=0.10, comment="新鲜度权重")

    # 偏好分权重。GAP-2 调整：0.2 → 0.12。
    w_preference: Mapped[float] = mapped_column(Float, nullable=False, default=0.12, comment="偏好分权重")

    # 引用分权重。GAP-2 新增，默认 0.16。
    w_citation: Mapped[float] = mapped_column(Float, nullable=False, default=0.16, comment="引用分权重")

    # 有影响力引用分权重。GAP-2 新增，默认 0.26（核心分项，权重最高）。
    w_influential: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.26, comment="有影响力引用分权重"
    )

    # 权重版本号，每次更新自增。
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, comment="权重版本")

    # 最近一次更新该权重的反馈ID。
    last_feedback_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("paper_feedback.id", ondelete="SET NULL"),
        nullable=True,
        comment="最近反馈ID",
    )

    # 最近一次权重更新时间。
    updated_at_weight: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, comment="权重更新时间"
    )


class QueryMemory(Base, IdMixin, TimestampMixin):
    """
    Query 历史记忆表。

    业务定位:
        记录用户历史 query 和对应意图，供 Query Planner 做 query 改写、
        以及在用户重复搜索时复用历史结果加速。

    使用场景:
        - 检测重复 query 直接复用历史 ranking_result。
        - 基于历史 query 做上下文改写（如"再搜一些用 LoRA 的"）。
    """

    __tablename__ = "query_memory"

    # 所属用户ID。
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="用户ID",
    )

    # 关联搜索会话ID。
    session_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("search_session.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="关联会话ID",
    )

    # 原始 query 文本。
    raw_query: Mapped[str] = mapped_column(Text, nullable=False, comment="原始query")

    # Intent Planner 当时解析出的意图。
    intent_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, comment="意图类型")

    # Query Planner 当时生成的扩展 query（JSON 数组）。
    expanded_queries: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="扩展queryJSON")

    # 该次搜索的命中数（ranking_result 行数）。
    hit_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="命中数")


class ProviderStatistics(Base, IdMixin, TimestampMixin):
    """
    Provider 召回质量统计表。

    业务定位:
        按 Provider 聚合反馈信号，统计每个 Provider 的:
            - 召回论文被接受率
            - 召回论文被拒绝率
            - 各类拒绝原因占比
        Provider Router 据此动态调整路由权重。

    更新时机:
        每条反馈处理完成后异步聚合更新。
    """

    __tablename__ = "provider_statistics"

    # Provider 名: arxiv / semantic_scholar / openalex。
    provider: Mapped[str] = mapped_column(String(32), nullable=False, unique=True, comment="Provider")

    # 该 Provider 累计召回论文数。
    total_candidates: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="总召回数")

    # 被接受数。
    accepted_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="接受数")

    # 被拒绝数。
    rejected_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="拒绝数")

    # 接受率 [0,1]。
    accept_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="接受率")

    # 拒绝原因分布（JSON: {reason: count}）。
    reject_reason_dist: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="拒绝原因分布JSON")

    # 最近一次更新时间。
    last_updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, comment="最近更新时间"
    )

    # 当前路由权重 [0,1]，Provider Router 读取。
    routing_weight: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="路由权重")
