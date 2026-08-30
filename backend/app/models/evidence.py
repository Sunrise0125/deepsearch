"""
Evidence 模块 ORM 模型。

为什么存在:
    仅有 Abstract Judge 还不够精确——摘要可能夸大、遗漏关键细节。
    Evidence 模块基于 Section-aware RAG 从论文正文召回片段，
    再由 Evidence Judge 判断"这篇论文是否真有支撑用户需求的证据"。
    本模块承载该流程的输入、证据、判断三层产物。

为什么三张表:
    - evidence_requirement: 一次证据检索请求（针对哪个候选论文、验证什么需求）。
    - paper_evidence:        从论文正文召回的具体证据片段（chunk）。有必要保存到数据库吗？有，便于前端展示、评测 Evidence Accuracy、Learning 闭环。
    - evidence_judgement:   对一条候选论文所有证据的综合判断结论。 

谁写入:
    - evidence_requirement: SearchService 在 Abstract Judge 后触发 Evidence 流程时写入。
    - paper_evidence:        RAG Worker 向量检索召回后写入。
    - evidence_judgement:   Evidence Judge（LLM）综合判断后写入。

谁读取:
    - 前端论文详情页展示证据片段。
    - Learning 闭环把"证据不足"作为 Feedback 类别更新偏好。
    - 评测 Evidence Accuracy。
"""

import json
from typing import Any, Optional

from sqlalchemy import BigInteger, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, validates

from app.models.base import Base, IdMixin, TimestampMixin


def _coerce_json_str(value: Any) -> Optional[str]:
    """将 list/dict 序列化为 JSON 字符串，str 原样保留，None 保留。

    为什么存在:
        PostgreSQL 的 Text 列无法直接接受 dict/list 参数（psycopg 报 cannot adapt type 'dict'）。
        ORM 调用方若忘记 json.dumps(...)，会在 flush 阶段抛错，这里在模型层兜底。
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


class EvidenceRequirement(Base, IdMixin, TimestampMixin):
    """
    证据检索请求表。

    业务定位:
        针对一条候选论文发起的"证据检索请求"，
        承载待验证的需求和目标论文，是 paper_evidence 的父节点。

    触发时机:
        Abstract Judge 判定候选论文"摘要层面相关"后，
        进入 Evidence 流程时由 SearchService 创建本记录。
    """

    __tablename__ = "evidence_requirement"

    # 所属搜索会话ID，便于按 session 聚合证据。
    session_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("search_session.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="所属会话ID",
    )

    # 待验证论文ID。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="待验证论文ID",
    )

    # 待验证需求文本（可能是用户原始 query 或 Intent Planner 提炼的需求）。
    requirement_text: Mapped[str] = mapped_column(Text, nullable=False, comment="待验证需求")

    # 期望召回的 chunk 数量。
    expected_chunk_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=5, comment="期望召回数"
    )

    # 实际召回的 chunk 数量，检索完成后回填。
    actual_chunk_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="实际召回数")

    # 检索耗时（毫秒）。
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="耗时ms")


class PaperEvidence(Base, IdMixin, TimestampMixin):
    """
    论文证据片段表。

    业务定位:
        Evidence Retrieval 阶段从论文正文召回的具体证据片段。
        一条 evidence_requirement 对应多条 evidence（多 chunk 召回）。

    与 paper_chunk 关系:
        evidence 引用 chunk_id，回溯可拿到 Section 上下文。
    """

    __tablename__ = "paper_evidence"

    # 所属证据请求ID。
    requirement_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("evidence_requirement.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="所属证据请求ID",
    )

    # 关联论文ID（冗余，便于直接按论文查证据）。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 关联 chunk ID，回溯拿到 Section 上下文。
    chunk_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("paper_chunk.id", ondelete="SET NULL"),
        nullable=True,
        comment="关联ChunkID",
    )

    # 证据文本（chunk 内容快照，避免每次回查 chunk 表）。
    text: Mapped[str] = mapped_column(Text, nullable=False, comment="证据文本")

    # 召回相似度分数，按此降序排列证据。
    similarity: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="相似度")

    # 证据来源章节类型（method/results/...），用于 Evidence 加权。
    section_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, comment="章节类型")

    # 证据在论文中的位置标识（如"第3章第5段"），便于前端展示。
    location: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, comment="位置标识")


class EvidenceJudgement(Base, IdMixin, TimestampMixin):
    """
    证据判断结论表。

    业务定位:
        Evidence Judge（LLM）综合一条候选论文所有召回的证据后，
        给出"是否证据充分"的判断。一条 evidence_requirement 对应一条 judgement。

    输出影响:
        - 证据充分：提升该论文在 Ranking 中的可信度。
        - 证据不足：Feedback 闭环可记录"证据不足"类别。
    """

    __tablename__ = "evidence_requirement_judgement"

    def __init__(self, **kwargs: Any) -> None:
        """显式覆盖构造：强制 JSON 字段序列化。"""
        for key in ("key_chunk_ids", "missing_conditions", "page_citations", "per_requirement_verdict"):
            v = kwargs.get(key)
            if v is not None and not isinstance(v, str):
                kwargs[key] = json.dumps(v, ensure_ascii=False)
        super().__init__(**kwargs)

    # 关联证据请求ID。唯一约束避免重复判断。
    requirement_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("evidence_requirement.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        comment="关联证据请求ID",
    )

    # 关联论文ID（冗余，便于按论文聚合判断历史）。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 判断结论: sufficient(充分) / partial(部分) / insufficient(不足)。
    verdict: Mapped[str] = mapped_column(String(32), nullable=False, comment="判断结论")

    # 置信度 [0,1]。
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="置信度")

    # 判断理由（LLM 生成），用于前端展示和评测。
    rationale: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="判断理由")

    # 命中的关键证据 chunk ID 列表（JSON），便于复现。
    key_chunk_ids: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="关键证据ChunkID")

    # 判断耗时（毫秒）。
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, comment="耗时ms")

    # 缺失条件列表（JSON: list[str]）。
    missing_conditions: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="缺失条件列表（JSON list[str]）",
    )

    # 关键引用页（JSON: list[{chunk_id,page,quote}]）。
    page_citations: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="页码级证据引用列表（JSON）",
    )

    # 每个需求点 / shortcoming 的逐条归因结果（JSON: list[dict]）。
    # 每项含 req_id / shortcoming_text / verdict / confidence /
    # supporting_chunk_ids / reason。
    per_requirement_verdict: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="每个 shortcoming 的逐条归因 verdict（JSON）",
    )

    @validates("key_chunk_ids", "missing_conditions", "page_citations", "per_requirement_verdict")
    def _validate_json_fields(self, key: str, value: Any) -> Optional[str]:
        """兜底：list/dict 自动序列化为 JSON 字符串。"""
        return _coerce_json_str(value)
