"""
Evidence Pydantic 模型。

为什么存在:
    定义 POST /search/{session_id}/deep 的请求/响应结构，
    解耦外部 API 与内部 RAG 流水线。

谁写入:
    - API 层 evidence.py 接收请求时校验。
    - EvidenceWorkflow 组装响应时构造。

谁读取:
    - 前端通过 OpenAPI 文档消费。
"""

from typing import Optional

from pydantic import BaseModel, Field


class DeepEvidenceRequest(BaseModel):
    """深度证据验证请求。

    输入:
        paper_id: 待验证论文 ID。
        requirement_text: 待验证需求（可空，默认取 session.raw_query）。
        expected_chunk_count: 期望召回证据数，默认 5。
    """
    paper_id: int = Field(..., description="待验证论文ID")
    requirement_text: Optional[str] = Field(None, description="待验证需求")
    expected_chunk_count: int = Field(default=5, ge=1, le=20, description="期望召回数")


class EvidenceItem(BaseModel):
    """单条召回证据。"""
    evidence_id: int
    chunk_id: Optional[int] = None
    text: str
    similarity: Optional[float] = None
    section_type: Optional[str] = None
    location: Optional[str] = None


class DeepEvidenceResponse(BaseModel):
    """深度证据验证响应。"""
    requirement_id: int
    session_id: int
    paper_id: int
    verdict: str  # sufficient / partial / insufficient
    confidence: Optional[float] = None
    rationale: Optional[str] = None
    evidences: list[EvidenceItem] = Field(default_factory=list)
    section_count: int = 0
    chunk_count: int = 0
    latency_ms: Optional[int] = None
