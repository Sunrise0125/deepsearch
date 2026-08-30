"""
EvidenceWorkflow：深度证据验证全流程编排。

为什么存在:
    把 Evidence 的完整 RAG 流水线串起来：
    论文正文获取 → Section 识别 → Chunk 切片 → 向量化 → 证据召回 → 证据判断。
    每步产物落表，保证流程可观测 / 可重放 / 可评测。

完整流程（与用户工程规格一致）:
    Step1: 校验 session + paper 存在。
    Step2: 若 paper.content_parsed=False：
           PdfParser.parse → SectionParser.parse → Chunker.chunk
           → 写 paper_section / paper_chunk → 标记 content_parsed=True。
    Step3: 创建 evidence_requirement。
    Step4: EvidenceRetriever.retrieve → 召回 Top-K 证据。
    Step5: 回溯 section_type → 写 paper_evidence。
    Step6: EvidenceJudge.judge → 写 evidence_judgement。
    Step7: 回填 requirement.actual_chunk_count + latency → 返回响应。

调用流程:
    POST /search/{session_id}/deep → EvidenceWorkflow.run()

数据库:
    读: search_session、paper、paper_section、paper_chunk、paper_asset。
    写: paper_section、paper_chunk、evidence_requirement、paper_evidence、evidence_judgement。
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.evidence_judge import EvidenceJudge
from app.models.evidence import (
    EvidenceJudgement,
    EvidenceRequirement,
    PaperEvidence,
)
from app.models.paper import Paper
from app.models.paper_content import PaperChunk, PaperSection
from app.models.search import SearchSession
from app.rag.chunker import Chunker
from app.rag.evidence_retriever import EvidenceRetriever
from app.rag.pdf_parser import PdfParser
from app.rag.section_parser import SectionParser
from app.schemas.evidence import DeepEvidenceResponse, EvidenceItem


class EvidenceWorkflow:
    """深度证据验证全流程编排器。"""

    def __init__(self, db: Session):
        self.db = db
        self.pdf_parser = PdfParser(db)
        self.section_parser = SectionParser()
        self.chunker = Chunker()
        self.retriever = EvidenceRetriever(db)
        self.judge = EvidenceJudge()

    # ==================== 主入口 ====================

    def run(
        self,
        session_id: int,
        paper_id: int,
        *,
        requirement_text: Optional[str] = None,
        expected_chunk_count: int = 5,
        shortcomings: Optional[list[dict]] = None,
        semantic_requirements: Optional[list] = None,
    ) -> dict:
        """
        执行一次深度证据验证。

        输入:
            session_id: 搜索会话 ID。
            paper_id: 待验证论文 ID。
            requirement_text: 待验证需求（空则取 session.raw_query）。
            expected_chunk_count: 期望召回数。
            shortcomings: 可选，结构化不足之处（来自 AbstractJudge）
                [{"text": "缺少实验对比", "section": "results", "req_id": "REQ2"}, ...]
                提供时：
                  - EvidenceRetriever 按 shortcoming 分 query 分章节召回；
                  - EvidenceJudge 逐条对 shortcoming 归因输出 per_requirement_verdict。
            semantic_requirements: 可选，用户语义需求（SemanticRequirement 列表）。
                传入时：EvidenceJudge 会按需求 priority 决定 insufficient 的严格度，
                以及补充每个 shortcoming 的判断锚点关键词。

        输出:
            dict 含响应字段 或 {"error": ..., "status_code": ...}。

        调用流程:
            Step1–Step7 依次执行，每步产物落表。

        数据库:
            读: search_session / paper / paper_section / paper_chunk / paper_asset。
            写: paper_section / paper_chunk / evidence_requirement /
                paper_evidence / evidence_judgement。
        """
        t_start = time.perf_counter()

        # ===== Step1: 校验 session + paper =====
        session = self.db.execute(
            select(SearchSession).where(SearchSession.id == session_id)
        ).scalar_one_or_none()
        if session is None:
            return {"error": "session_not_found", "status_code": 404}

        paper = self.db.execute(
            select(Paper).where(Paper.id == paper_id)
        ).scalar_one_or_none()
        if paper is None:
            return {"error": "paper_not_found", "status_code": 404}

        # 需求文本：优先传入，否则取 session.raw_query
        req_text = requirement_text or session.raw_query

        # ===== Step2: 论文正文解析（若未解析） =====
        section_count, chunk_count = self._ensure_parsed(paper)

        # ===== Step3: 创建 evidence_requirement =====
        requirement = EvidenceRequirement(
            session_id=session_id,
            paper_id=paper_id,
            requirement_text=req_text,
            expected_chunk_count=expected_chunk_count,
        )
        self.db.add(requirement)
        self.db.flush()
        requirement_id = requirement.id

        try:
            # ===== Step4: EvidenceRetriever 召回（有 shortcomings 时分 query 分章节召回） =====
            retrieved = self.retriever.retrieve(
                paper_id=paper_id,
                query=req_text,
                top_k=expected_chunk_count,
                shortcomings=shortcomings,
            )

            # ===== Step5: 写 paper_evidence（EvidenceRetriever 已返回 section_type） =====
            evidence_items: list[EvidenceItem] = []
            for ev in retrieved:
                sec_type = ev.get("section_type")

                pe = PaperEvidence(
                    requirement_id=requirement_id,
                    paper_id=paper_id,
                    chunk_id=ev.get("chunk_id"),
                    text=ev.get("text", ""),
                    similarity=ev.get("similarity", 0.0),
                    section_type=sec_type,
                    location=ev.get("location"),
                )
                self.db.add(pe)
                self.db.flush()

                evidence_items.append(EvidenceItem(
                    evidence_id=pe.id,
                    chunk_id=ev.get("chunk_id"),
                    text=ev.get("text", ""),
                    similarity=ev.get("similarity", 0.0),
                    section_type=sec_type,
                    location=ev.get("location"),
                ))

            self.db.flush()

            # ===== Step6: EvidenceJudge 判断 → 写 evidence_judgement =====
            # 给 judge 传带 section_type 的证据（dict 形式）
            judged_evidences = [
                {
                    "chunk_id": e.chunk_id or 0,
                    "text": e.text,
                    "similarity": e.similarity or 0.0,
                    "section_type": e.section_type,
                    "location": e.location,
                }
                for e in evidence_items
            ]
            judgement = self.judge.judge(
                req_text,
                judged_evidences,
                shortcomings=shortcomings,
                semantic_requirements=semantic_requirements,
            )

            t_end = time.perf_counter()
            latency_ms = int((t_end - t_start) * 1000)

            self.db.add(EvidenceJudgement(
                requirement_id=requirement_id,
                paper_id=paper_id,
                verdict=judgement["verdict"],
                confidence=judgement["confidence"],
                rationale=judgement["rationale"],
                key_chunk_ids=json.dumps(judgement["key_chunk_ids"]),
                missing_conditions=json.dumps(judgement.get("missing_conditions") or [], ensure_ascii=False),
                page_citations=json.dumps(judgement.get("page_citations") or [], ensure_ascii=False),
                per_requirement_verdict=json.dumps(judgement.get("per_requirement_verdict") or [], ensure_ascii=False),
                latency_ms=latency_ms,
            ))

            # 回填 requirement
            requirement.actual_chunk_count = len(evidence_items)
            requirement.latency_ms = latency_ms

            self.db.commit()

            return {
                "requirement_id": requirement_id,
                "session_id": session_id,
                "paper_id": paper_id,
                "verdict": judgement["verdict"],
                "confidence": judgement["confidence"],
                "rationale": judgement["rationale"],
                "evidences": evidence_items,
                "section_count": section_count,
                "chunk_count": chunk_count,
                "latency_ms": latency_ms,
                "missing_conditions": judgement.get("missing_conditions") or [],
                "page_citations": judgement.get("page_citations") or [],
                "per_requirement_verdict": judgement.get("per_requirement_verdict") or [],
                "has_pdf": bool(paper.has_pdf),
                "content_parsed": bool(paper.content_parsed),
                "status_code": 200,
            }

        except Exception as exc:
            self.db.rollback()
            # 落 failed requirement（与 search_workflow 一致的兜底策略）
            try:
                fail_req = EvidenceRequirement(
                    session_id=session_id,
                    paper_id=paper_id,
                    requirement_text=req_text,
                    expected_chunk_count=expected_chunk_count,
                )
                self.db.add(fail_req)
                self.db.commit()
            except Exception:
                pass
            raise

    # ==================== 内部工具 ====================

    def _ensure_parsed(self, paper: Paper) -> tuple[int, int]:
        """确保论文正文已解析为 Section + Chunk，返回 (section_count, chunk_count)。

        若 paper.content_parsed=True 则直接统计已有数量；
        否则跑 PdfParser → SectionParser → Chunker 全流程并落表。

        数据库:
            读: paper_section / paper_chunk（统计）、paper_asset（PdfParser 内部）。
            写: paper_section / paper_chunk INSERT、paper.content_parsed UPDATE。
        """
        if paper.content_parsed:
            sec_count = self.db.execute(
                select(PaperSection).where(PaperSection.paper_id == paper.id)
            ).scalars().all().__len__()
            chk_count = self.db.execute(
                select(PaperChunk).where(PaperChunk.paper_id == paper.id)
            ).scalars().all().__len__()
            return sec_count, chk_count

        # 解析正文
        parsed = self.pdf_parser.parse(paper)
        sections = self.section_parser.parse(parsed.full_text)

        sec_count = 0
        chk_count = 0

        for sec in sections:
            clean_text = (sec.text or "").replace("\x00", "")
            clean_title = (sec.title or "").replace("\x00", "")
            ps = PaperSection(
                paper_id=paper.id,
                section_type=sec.section_type,
                title=clean_title,
                order=sec.order,
                level=1,
                text=clean_text,
            )
            self.db.add(ps)
            self.db.flush()
            sec_count += 1

            # 切分 Chunk
            chunks = self.chunker.chunk_section(sec)
            for ch in chunks:
                clean_ch = (ch.text or "").replace("\x00", "")
                self.db.add(PaperChunk(
                    paper_id=paper.id,
                    section_id=ps.id,
                    chunk_index=ch.chunk_index,
                    text=clean_ch,
                    char_count=len(clean_ch),
                    embedding_model="mock-stable-hash-v1",
                ))
                chk_count += 1

        self.db.flush()

        # 标记已解析
        paper.content_parsed = True
        self.db.flush()

        return sec_count, chk_count

    def _load_section_map(self, paper_id: int) -> dict[int, str]:
        """加载 paper_id 的 section_id → section_type 映射。

        数据库:
            读: paper_section WHERE paper_id=?。
        """
        rows = self.db.execute(
            select(PaperSection.id, PaperSection.section_type).where(
                PaperSection.paper_id == paper_id
            )
        ).all()
        return {int(sid): stype for sid, stype in rows}
