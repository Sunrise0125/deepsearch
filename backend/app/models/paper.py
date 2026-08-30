"""
论文资产 ORM 模型。

为什么存在:
    论文是 ScholarSpace 的核心实体。本模块承载论文的"元数据 + 作者 + 来源 + 媒体资产"，
    是搜索、Evidence、Knowledge、Learning 全部上层流程的数据基础。

为什么拆成五张表:
    - paper:               论文核心元数据（标题/摘要/年份/venue），全库唯一去重。
    - paper_author:       作者列表，单独建表支持多作者和作者检索。
    - venue_master:       期刊/会议"标准化主表"，避免同一 venue 在 paper 表里出现多种写法，
                          影响排序质量打分。
    - paper_source_record: 论文在不同 Provider（arXiv/SemanticScholar/OpenAlex）的原始抓取记录，
                          用于溯源和增量更新，与 paper 解耦。
    - paper_asset:        论文关联的物理资产（PDF、解析JSON），独立表便于 MinIO 引用和增量更新。

谁写入:
    - paper / paper_author / paper_source_record: Provider Router 抓取后由 Search Service 入库。
    - venue_master: seed_data 初始化 + 后续 admin 维护。
    - paper_asset: RAG Worker 下载 PDF 后入库。

谁读取:
    - 搜索候选展示、Evidence 检索、Knowledge 抽取、Learning 排序权重计算。
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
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


class VenueMaster(Base, IdMixin, TimestampMixin):
    """
    期刊/会议标准化主表。

    为什么存在:
        同一会议（如 NeurIPS）在不同 Provider 可能写成 "NeurIPS" / "NIPS" / "Conference on Neural Information Processing Systems"。
        若直接写入 paper.venue，会导致排序时 venue 质量打分错乱。
        本表提供标准化 venue 词典，paper 通过 venue_id 外键引用。

    谁写入:
        - 初始化: scripts/seed_data.py 录入常见 venue。
        - 运营: admin 接口补录新 venue。

    谁读取:
        - 入库流程: Provider 抓取的原始 venue 名做模糊匹配后写入 paper.venue_id。
        - 排序流程: Ranking 按本表 impact_score 计算 venue_score。
    """

    __tablename__ = "venue_master"

    # 标准化后的 venue 名称，作为展示和匹配主键。
    canonical_name: Mapped[str] = mapped_column(
        String(255), unique=True, nullable=False, comment="标准化名称"
    )

    # venue 类型: conference / journal / workshop / preprint。
    venue_type: Mapped[str] = mapped_column(String(32), nullable=False, comment="venue类型")

    # 全称，便于展示和匹配。
    full_name: Mapped[Optional[str]] = mapped_column(String(512), nullable=True, comment="全称")

    # 影响力分数 [0,1]，由人工或公开指标赋值，用于 Ranking 的 venue_score。
    impact_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="影响力分数")

    # 该 venue 常见别名（JSON 字符串），用于模糊匹配归一化。
    aliases: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="别名JSON")


class Paper(Base, IdMixin, TimestampMixin):
    """
    论文核心元数据表。

    业务定位:
        全库唯一去重的论文记录，承载标题/摘要/年份等核心字段，
        是 search_candidate、paper_evidence、workspace_paper_relation 等表的关联中心。

    去重策略:
        - 优先按 DOI 去重，无 DOI 时按 (title, year) 去重。
        - 通过 paper_source_record 关联多个 Provider 的原始 ID。
    """

    __tablename__ = "paper"

    # 论文标题。建普通索引便于前缀检索。
    title: Mapped[str] = mapped_column(String(1024), nullable=False, index=True, comment="论文标题")

    # 摘要原文，用于 Abstract Judge 和 Embedding。
    abstract: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="摘要")

    # 发表年份。Index 便于按年份过滤。
    year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True, comment="发表年份")

    # 发表日期（精确到日），可空。
    publish_date: Mapped[Optional[datetime]] = mapped_column(
        Date, nullable=True, comment="发表日期"
    )

    # DOI，唯一可空。有 DOI 论文用 DOI 去重。
    doi: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True, comment="DOI")

    # arXiv ID，可空。无 DOI 论文常用 arXiv ID 作为辅助去重键。
    arxiv_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True, comment="arXiv ID")

    # 关联标准化 venue。无 venue 信息时为空。
    venue_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("venue_master.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="venue主表ID",
    )

    # 关键词列表（JSON 字符串），由 Provider 或抽取流程写入。
    keywords: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="关键词JSON")

    # 论文语言，影响 Embedding 模型选择。默认 en。
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="en", comment="语言")

    # 是否已有可用 PDF 资产。RAG 流程据此决定是否触发下载。
    has_pdf: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, comment="是否有PDF资产")

    # PDF 是否已完成解析（Section/Chunk）。RAG 流程据此决定是否触发解析。
    content_parsed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, comment="正文是否已解析"
    )

    # 总引用数：来自 Provider（S2/OpenAlex/Crossref）的 citationCount/cited_by_count。
    # 用于展示热度 + Ranking 的 citation_score。
    citations: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="总引用数")

    # 有影响力引用数：S2 的 influentialCitationCount 等字段。
    # 是 Ranking 中 influential_score 的核心数据源，也是用户新需求的过滤维度。
    influential_citations: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True, comment="有影响力引用数"
    )


class PaperAuthor(Base, IdMixin, TimestampMixin):
    """
    论文作者表。

    业务定位:
        一个 paper 对应多个作者。本表承载作者姓名和顺序。
        暂未引入独立的 author 主表，避免过度规范化，
        后续若需要"按作者检索其全部论文"再抽出 author 表。
    """

    __tablename__ = "paper_author"

    # 所属论文ID。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 作者显示名。
    name: Mapped[str] = mapped_column(String(255), nullable=False, comment="作者姓名")

    # 作者顺序，从 1 开始。
    order: Mapped[int] = mapped_column(Integer, nullable=False, default=1, comment="作者顺序")

    # 作者机构，可空。
    affiliation: Mapped[Optional[str]] = mapped_column(String(512), nullable=True, comment="机构")


class PaperSourceRecord(Base, IdMixin, TimestampMixin):
    """
    论文来源记录表。

    为什么存在:
        同一论文可能被多个 Provider（arXiv/SemanticScholar/OpenAlex）收录，
        每个 Provider 有自己的原始 ID 和元数据字段差异。
        本表保留每个 Provider 的原始抓取记录，用于：
            1. 溯源：发现数据异常时回查原始来源。
            2. 增量更新：按 provider + 原始ID 定位记录做刷新。
            3. 去重：通过 provider 原始 ID 判断是否已抓取。

    与 paper 关系:
        一个 paper 可对应多条 source_record（多来源）。
    """

    __tablename__ = "paper_source_record"
    __table_args__ = (
        # 唯一约束：(provider, provider_paper_id) 全局唯一，避免重复抓取。
        UniqueConstraint("provider", "provider_paper_id", name="uq_paper_source"),
    )

    # 关联论文ID。可能为空（抓取后未成功归并到 paper 时）。
    paper_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="关联论文ID",
    )

    # Provider 名: arxiv / semantic_scholar / openalex。
    provider: Mapped[str] = mapped_column(String(32), nullable=False, comment="数据源")

    # Provider 内部论文原始 ID。
    provider_paper_id: Mapped[str] = mapped_column(String(128), nullable=False, comment="源站论文ID")

    # Provider 返回的原始 JSON（完整快照），用于溯源和字段补齐。
    raw_payload: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="原始JSON快照")

    # 抓取时的来源 URL。
    source_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True, comment="来源URL")

    # 最近一次抓取时间，用于增量更新调度。
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, comment="抓取时间"
    )


class PaperAsset(Base, IdMixin, TimestampMixin):
    """
    论文资产表。

    业务定位:
        承载论文的物理资产引用（PDF 文件、解析后的 JSON），
        实际文件存储在 MinIO，本表只存路径和校验信息。

    为什么独立表:
        一个 paper 可能存在多版本 PDF（如 arXiv v1/v2），
        且未来可能存储其他格式（HTML、LaTeX），独立表便于扩展。
    """

    __tablename__ = "paper_asset"

    # 所属论文ID。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 资产类型: pdf / parsed_json / supplementary。
    asset_type: Mapped[str] = mapped_column(String(32), nullable=False, comment="资产类型")

    # MinIO 上的对象路径（bucket/key）。
    storage_path: Mapped[str] = mapped_column(String(512), nullable=False, comment="存储路径")

    # 文件大小（字节），用于展示和限流。
    size_bytes: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True, comment="文件大小")

    # 内容哈希（sha256），用于去重和完整性校验。
    content_hash: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, comment="内容哈希")

    # 是否为当前生效版本。多版本 PDF 中只有一条 is_current=True。
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, comment="是否当前版本")


class PaperSearchProfile(Base, IdMixin, TimestampMixin):
    """
    论文级检索索引表（Paper-level Search Profile）。

    为什么存在:
        LocalProvider 的核心设计原则：**不在 chunk 空间做候选发现**。
        本表是论文级"搜索引擎索引"，将标题/摘要/关键词的语义向量预计算并存储，
        让 Paper Level Vector Search 是"查已算好的向量"而非"实时算"。
        与 paper 表分离：paper 是业务数据，本表是检索优化数据（类似搜索引擎 index）。

    三级检索架构:
        Level 1 Paper Retrieval（本表）→ Level 2 Section Retrieval（paper_section_profile）
        → Level 3 Chunk Retrieval（paper_chunk，仅 Deep Evidence 触发）

    谁写入:
        ProfileBuilder 在 WorkspaceInitializer 收录论文后构建。
    谁读取:
        LocalProvider 的三通道（MetadataFilter / BM25Retriever / VectorRetriever）。
    """

    __tablename__ = "paper_search_profile"

    # 关联论文ID（一对一）。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
        comment="关联论文ID",
    )

    # 所属 workspace ID 列表（JSON 数组，反范式化便于快速过滤）。
    # 避免每次检索都 JOIN workspace_library，直接在本表按 workspace_id 缩小范围。
    workspace_ids: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="所属workspaceID列表JSON"
    )

    # 领域标签（JSON 数组，如 ["LLM","Agent","Memory"]）。
    domain_tags: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="领域标签JSON"
    )

    # 研究方向（JSON 数组，来自 WorkspaceTopic）。
    research_topics: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="研究方向JSON"
    )

    # 关键词（JSON 数组，用于 BM25 + 关键词向量）。
    keywords: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="关键词JSON"
    )

    # 拼接后的检索文本（title + abstract + keywords），供 BM25 使用。
    search_text: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="BM25检索文本"
    )

    # === 预计算向量（JSON 数组，骨架阶段用 mock；生产用真实模型 / Qdrant） ===

    # 标题向量。
    title_embedding: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="标题向量JSON"
    )

    # 摘要向量（最重要的论文级语义向量）。
    abstract_embedding: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="摘要向量JSON"
    )

    # 关键词向量。
    keyword_embedding: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="关键词向量JSON"
    )

    # 概念向量（来自 WorkspaceConcept，可空）。
    concept_embedding: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="概念向量JSON"
    )

    # 引用特征向量（citation + influential_citations 编码，可空）。
    citation_embedding: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="引用特征向量JSON"
    )

    # 向量模型名（标识用哪种模型生成的，便于后续切换时批量重建）。
    embedding_model: Mapped[str] = mapped_column(
        String(64), nullable=False, default="mock-stable-hash-v1", comment="向量模型名"
    )

    # 最近一次索引构建时间。
    last_indexed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, comment="最近索引时间"
    )


class PaperSectionProfile(Base, IdMixin, TimestampMixin):
    """
    章节级检索索引表（Section-level Search Profile）。

    为什么存在:
        用户问"这篇论文有没有提出新模型"时，不用搜全文 chunk。
        先搜 Method section 的摘要，定位章节，再决定是否进 chunk 级 RAG。
        本表存储每个章节的摘要 + 向量，让 Section Level Retrieval 快速定位。

    与 paper_section 的区别:
        paper_section 存全文正文（解析产物），本表存摘要 + 向量（检索索引）。
        类似 paper vs paper_search_profile 的分离。

    谁写入:
        ProfileBuilder 在论文解析后（content_parsed=True）构建。
    谁读取:
        Evidence Workflow 的 Section Retrieval 阶段（未来扩展）。
    """

    __tablename__ = "paper_section_profile"

    # 关联论文ID。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="关联论文ID",
    )

    # 章节名称。
    section_name: Mapped[str] = mapped_column(
        String(255), nullable=False, comment="章节名称"
    )

    # 章节类型: abstract / introduction / method / experiments / results / conclusion。
    section_type: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True, comment="章节类型"
    )

    # 章节摘要（截取前 N 字或 LLM 生成，供快速检索）。
    section_summary: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="章节摘要"
    )

    # 章节向量（JSON 数组）。
    embedding: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="章节向量JSON"
    )

    # 章节顺序。
    order: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, comment="章节顺序"
    )

