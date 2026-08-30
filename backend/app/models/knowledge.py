"""
Knowledge 模块 ORM 模型。

为什么存在:
    Knowledge 是 ScholarSpace"自学习"能力的载体。
    Workspace 在创建时由 Domain Initializer 抽取初始知识（Concept/Method/Topic/Representative Paper），
    后续每篇新论文入库又可触发知识增量更新。
    这些知识作为 Query Planner 和个性化排序的领域上下文，让系统越用越懂用户研究方向。

为什么拆成五张表:
    - workspace_concept:        工作空间沉淀的"核心概念"（如 Attention）。
    - workspace_method:        工作空间沉淀的"方法"（如 LoRA）。
    - workspace_topic:         工作空间沉淀的"研究方向"（如 长上下文 LLM）。
    - workspace_paper_relation: 论文与 Concept/Method 的多对多关系。
    - knowledge_snapshot:      知识快照，记录某时刻知识状态，用于回滚和评测。

谁写入:
    - Domain Initializer Agent 初始化 Workspace 时写入。
    - KnowledgeService.update_from_paper() 增量更新时写入。
谁读取:
    - Query Planner: 加载 Concept/Method 生成扩展 query。
    - 个性化排序: 按知识判断论文与研究方向相关度。
    - 前端 Workspace 知识图谱展示。
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, IdMixin, TimestampMixin


# =========================================================
# 论文知识卡片：单篇论文的结构化理解中间产物
# =========================================================
class PaperKnowledgeCard(Base, IdMixin, TimestampMixin):
    """
    论文知识卡片表。

    业务定位:
        Knowledge Extraction 的中间层产物。
        不直接从 Paper → WorkspaceConcept，而是 Paper → PaperKnowledgeCard → Knowledge Merge → WorkspaceConcept。
        保留单篇论文的结构化理解结果，便于：
            1. Entity Resolution 前的中间存储
            2. Workspace Overview 展示代表论文
            3. 知识回滚时重新合并

    谁写入: KnowledgeExtractor（LLM 抽取）
    谁读取: EntityResolver / Workspace Overview 展示
    """

    __tablename__ = "paper_knowledge_card"
    __table_args__ = (
        UniqueConstraint("workspace_id", "paper_id", name="uq_knowledge_card_ws_paper"),
    )

    # 所属工作空间ID
    workspace_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("workspace.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="工作空间ID",
    )

    # 论文ID
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 一句话总结（用户展示 + 知识合并的核心字段）
    summary: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="一句话总结"
    )

    # 贡献描述
    contribution: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="贡献描述"
    )

    # 问题陈述
    problem_statement: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="问题陈述"
    )

    # 抽取的概念列表（JSON 数组）
    extracted_concepts: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="抽取概念JSON"
    )

    # 抽取的方法列表（JSON 数组）
    extracted_methods: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="抽取方法JSON"
    )

    # 抽取的研究方向列表（JSON 数组）
    extracted_topics: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="抽取方向JSON"
    )

    # 是否已合并到 Workspace 知识库
    is_merged: Mapped[bool] = mapped_column(
        Integer, default=0, comment="是否已合并到知识库"
    )


class WorkspaceConcept(Base, IdMixin, TimestampMixin):
    """
    工作空间核心概念表。

    业务定位:
        沉淀工作空间研究方向的"核心概念"。
        一个概念可被多篇论文关联（通过 workspace_paper_relation）。

    常见概念: Attention / Transformer / RLHF / Retrieval-Augmented。
    """

    __tablename__ = "workspace_concept"
    __table_args__ = (
        # 同一 Workspace 下概念名唯一，避免重复抽取。
        UniqueConstraint("workspace_id", "name", name="uq_workspace_concept"),
    )

    # 所属工作空间ID。
    workspace_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("workspace.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="工作空间ID",
    )

    # 概念规范化名称。
    name: Mapped[str] = mapped_column(String(128), nullable=False, comment="概念名")

    # 概念描述，由 LLM 生成或人工填写。
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="概念描述")

    # 概念别名（JSON 数组），便于模糊匹配。
    aliases: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="别名JSON")

    # 概念在 Workspace 中的重要度 [0,1]，影响排序和展示顺序。
    importance: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="重要度")

    # 概念首次出现论文ID。
    first_seen_paper_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="SET NULL"),
        nullable=True,
        comment="首次出现论文ID",
    )

    # 概念的 Embedding 向量（JSON 数组，用于 Query Context Retrieval 的语义检索）
    embedding: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="概念Embedding JSON"
    )

    # 支持该概念的论文数（importance 计算依据之一）
    paper_count: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True, default=0, comment="支持论文数"
    )

    # 置信度 [0,1]，由 Entity Resolution 的 LLM 判断或聚合计算
    confidence: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True, default=0.5, comment="置信度"
    )


class WorkspaceMethod(Base, IdMixin, TimestampMixin):
    """
    工作空间方法表。

    业务定位:
        沉淀工作空间方向的"具体方法/技术"。
        方法比概念更具体（如 LoRA 是 PEFT 下的具体方法）。

    与 Concept 区别:
        Concept 是抽象概念，Method 是可落地实施的具体技术。
    """

    __tablename__ = "workspace_method"
    __table_args__ = (
        UniqueConstraint("workspace_id", "name", name="uq_workspace_method"),
    )

    # 所属工作空间ID。
    workspace_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("workspace.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="工作空间ID",
    )

    # 方法名。
    name: Mapped[str] = mapped_column(String(128), nullable=False, comment="方法名")

    # 方法描述。
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="方法描述")

    # 方法所属父概念ID（如 LoRA 父概念是 PEFT）。
    parent_concept_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("workspace_concept.id", ondelete="SET NULL"),
        nullable=True,
        comment="父概念ID",
    )

    # 方法的重要度。
    importance: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="重要度")

    # 方法的 Embedding 向量（JSON 数组，用于 Query Context Retrieval）
    embedding: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="方法Embedding JSON"
    )

    # 支持该方法的论文数
    paper_count: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True, default=0, comment="支持论文数"
    )


class WorkspaceTopic(Base, IdMixin, TimestampMixin):
    """
    工作空间研究方向表。

    业务定位:
        沉淀工作空间方向的"研究主题/方向"。
        Topic 比 Concept/Method 更宏观，常作为 Query Planner 的扩展维度。

    常见 Topic: 长上下文 LLM / 多模态对齐 / 高效推理。
    """

    __tablename__ = "workspace_topic"
    __table_args__ = (
        UniqueConstraint("workspace_id", "name", name="uq_workspace_topic"),
    )

    # 所属工作空间ID。
    workspace_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("workspace.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="工作空间ID",
    )

    # 主题名。
    name: Mapped[str] = mapped_column(String(255), nullable=False, comment="主题名")

    # 主题描述。
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="主题描述")

    # 主题热度（论文数），由聚合任务回填。
    heat: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="热度")

    # 主题关联代表论文ID。
    representative_paper_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="SET NULL"),
        nullable=True,
        comment="代表论文ID",
    )

    # 主题的 Embedding 向量（JSON 数组，用于 Query Context Retrieval）
    embedding: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="主题Embedding JSON"
    )

    # 增长率（近期新增论文的增速，用于热门研究方向排序）
    growth_rate: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True, default=0.0, comment="增长率"
    )


class WorkspacePaperRelation(Base, IdMixin, TimestampMixin):
    """
    论文与知识实体关系表。

    业务定位:
        把论文与 Concept/Method/Topic 的多对多关系显式落表，
        便于按 Concept/Method 反查论文，或按论文聚合其涉及的知识。

    关系类型 relation_type:
        concept / method / topic
    """

    __tablename__ = "workspace_paper_relation"

    # 所属工作空间ID。
    workspace_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("workspace.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="工作空间ID",
    )

    # 关联论文ID。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 关系类型: concept / method / topic。
    relation_type: Mapped[str] = mapped_column(String(32), nullable=False, comment="关系类型")

    # 关联实体ID（根据 relation_type 指向不同表）。
    entity_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="实体ID")

    # 关联强度 [0,1]，影响排序和重要度。
    strength: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="关联强度")

    # 抽取来源: domain_init / paper_ingest / manual。
    source: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, comment="抽取来源")


class KnowledgeSnapshot(Base, IdMixin, TimestampMixin):
    """
    知识快照表。

    业务定位:
        记录某时刻 Workspace 的知识状态（Concept/Method/Topic 摘要），
        用于：
            1. 知识回滚：增量更新出错时回到历史快照。
            2. 评测：对比不同时间点知识演化。
            3. 查询记忆：作为 Query Planner 的快照上下文。

    快照内容:
        序列化后的知识摘要（JSON），不存全量数据避免膨胀。
    """

    __tablename__ = "knowledge_snapshot"

    # 所属工作空间ID。
    workspace_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("workspace.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="工作空间ID",
    )

    # 快照时间。
    snapshot_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, comment="快照时间"
    )

    # 快照内容（JSON：包含当时 Concept/Method/Topic 的摘要）。
    payload: Mapped[str] = mapped_column(Text, nullable=False, comment="快照内容JSON")

    # 触发快照的事件: domain_init / paper_ingest / manual。
    trigger: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, comment="触发事件")

    # 触发快照的论文ID（paper_ingest 时填）。
    trigger_paper_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="SET NULL"),
        nullable=True,
        comment="触发论文ID",
    )

    # Concept 数量，便于快照对比。
    concept_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="Concept数")

    # Method 数量。
    method_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="Method数")

    # Topic 数量。
    topic_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="Topic数")
