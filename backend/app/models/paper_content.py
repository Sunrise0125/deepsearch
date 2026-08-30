"""
论文正文内容 ORM 模型。

为什么存在:
    Abstract Judge 只能基于摘要判断论文相关性，
    要做 Section-aware RAG 和 Evidence Retrieval，
    必须把论文正文拆成 Section 和 Chunk 两层：
        - Section: 论文结构性章节（Abstract/Introduction/Method/...），
                   保留章节标题和层级，便于 Evidence Judge 定位证据出现的章节。
        - Chunk:   Section 内进一步切片的检索单元，
                   附加 embedding 并入 Qdrant，供向量检索召回。

为什么两张表:
    Section 是"逻辑结构"，Chunk 是"检索单元"，分开后：
        1. 一个 Section 对应多个 Chunk，便于按 Section 聚合证据；
        2. Chunk 表只存文本和向量引用，结构清晰；
        3. 重新切分 Chunk 时不必动 Section。

谁写入:
    - paper_section / paper_chunk: RAG Worker 解析 PDF 后写入。

谁读取:
    - Section-aware RAG: 按 chunk 向量召回 -> 回溯 section 元信息。
    - Evidence Judge: 按 section 类型给证据加权（Method/Results 章节证据权重更高）。
"""

from typing import Optional

from sqlalchemy import BigInteger, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, IdMixin, TimestampMixin


class PaperSection(Base, IdMixin, TimestampMixin):
    """
    论文章节表。

    业务定位:
        承载论文的结构性章节信息。Section 类型影响 Evidence 加权策略。

    常见 section_type:
        abstract / introduction / related_work / method /
        experiments / results / discussion / conclusion / references
    """

    __tablename__ = "paper_section"

    # 所属论文ID。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 章节类型，用于 Evidence 加权。见类注释。
    section_type: Mapped[str] = mapped_column(String(64), nullable=False, comment="章节类型")

    # 章节标题（原文）。
    title: Mapped[Optional[str]] = mapped_column(String(512), nullable=True, comment="章节标题")

    # 章节在论文中的顺序，从 1 开始。
    order: Mapped[int] = mapped_column(Integer, nullable=False, default=1, comment="章节顺序")

    # 章节层级（1=一级标题，2=二级标题）。
    level: Mapped[int] = mapped_column(Integer, nullable=False, default=1, comment="章节层级")

    # 章节正文文本。Chunk 从此字段切分得到。
    text: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="章节正文")


class PaperChunk(Base, IdMixin, TimestampMixin):
    """
    论文 Chunk 表。

    业务定位:
        RAG 检索的最小单元。每个 Chunk 对应 Qdrant 中一条向量记录，
        通过 chunk_id 关联回本表拿到原文和 Section 上下文。

    写入时机:
        RAG Worker 对 paper_section.text 切分后批量写入，
        同时异步向 Qdrant 写入 (embedding, payload={chunk_id, section_id, paper_id})。
    """

    __tablename__ = "paper_chunk"

    # 所属论文ID。Index 便于按论文批量删除/查询。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 所属 Section ID。用于回溯章节类型做 Evidence 加权。
    section_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper_section.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="所属章节ID",
    )

    # Chunk 在 Section 内的顺序，从 1 开始。
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, comment="Chunk顺序")

    # Chunk 文本。向量检索召回后取此字段拼装 Evidence。
    text: Mapped[str] = mapped_column(Text, nullable=False, comment="Chunk文本")

    # Chunk 字符数，用于评估切片均匀度。
    char_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="字符数")

    # 在 Qdrant 中的点 ID（字符串形式），用于反向定位。
    qdrant_point_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, comment="Qdrant点ID")

    # Embedding 模型名，便于多模型并存时区分。
    embedding_model: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, comment="Embedding模型")

    # 缓存相似度分数（最近一次查询命中时），便于排序缓存，可空。
    last_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="最近相似度分数")
