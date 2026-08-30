"""
DeepVerifyWorkflow：批量异步精细验证编排（自动触发版）。

为什么存在:
    EvidenceWorkflow 是"单篇论文深度验证"的同步 API 版本（POST /search/{id}/deep）。
    但用户明确要求"系统自动决定的流程得有"：
        - ranking 完成后，对 ranked Top-K 中 verdict=NEEDS_FULLTEXT 的论文，
          自动 enqueue deep_verify 任务到异步队列；
        - Worker 消费后调用本 workflow 批量跑 EvidenceWorkflow；
        - 完成后通知用户（更新 is_verifying 标记 + SearchSession.status），
          用户点击查看返回精细验证结果列表。
    本类是 batch 包装：循环调用 EvidenceWorkflow.run() 处理多篇论文，
    每篇独立 try/except，单篇失败不阻塞其他。

日志闭环:
    Worker 执行完所有论文后，调用 SearchLogger.update_deep_verify_in_log()
    将 per-paper verdict / steps / section_counts 回填到 SearchWorkflow 已落盘的
    JSON 日志中，实现 enqueue → worker → 日志闭环。

shortcomings 传递:
    - ranking_result.abstract_shortcomings 存储结构化 shortcomings 的 JSON 字符串。
    - 本 workflow 读取后 json.loads 反序列化为 list[dict]，
      传给 EvidenceWorkflow.run(shortcomings=...) → EvidenceRetriever 按 shortcoming
      分 query 分章节召回（每个 shortcoming.text → 对应 section 的 chunks）。

调用流程:
    SearchWorkflow Step10.5 (自动 enqueue)
        → tasks/worker.py @register("deep_verify")
        → DeepVerifyWorkflow.run(session_id, paper_ids)
        → 读取 ranking_result.abstract_shortcomings → json.loads
        → 循环 EvidenceWorkflow.run(session_id, paper_id, shortcomings=shortcomings)
        → 更新 RankingResult.is_verifying + SearchSession.status
        → SearchLogger.update_deep_verify_in_log(session_id, result)

数据库:
    读: search_session、ranking_result。
    写: ranking_result.is_verifying、search_session.status，
        以及 EvidenceWorkflow 内部所有写入（paper_section/chunk/evidence_requirement/evidence/judgement）。
"""

from __future__ import annotations

import json
import logging
import time
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.search import RankingResult, SearchSession
from app.retrieval.search_logger import SearchLogger
from app.workflows.evidence_workflow import EvidenceWorkflow

logger = logging.getLogger(__name__)


class DeepVerifyWorkflow:
    """批量异步精细验证编排器（自动触发版）。"""

    def __init__(self, db: Session):
        self.db = db
        # 复用单篇 EvidenceWorkflow（PdfParser/SectionParser/Chunker/Retriever/Judge）
        self.evidence_workflow = EvidenceWorkflow(db)

    async def run(
        self,
        session_id: int,
        paper_ids: Optional[list[int]] = None,
    ) -> dict:
        """
        批量执行精细验证。

        输入:
            session_id: 搜索会话 ID。
            paper_ids: 待验证论文 ID 列表。
                      为空时从 ranking_result 自动取 verdict=NEEDS_FULLTEXT 的论文。

        输出:
            dict 含 session_id / total / succeeded / failed / results。

        调用流程:
            1. 校验 session 存在，拿 raw_query 作为 requirement_text。
            2. paper_ids 为空时从 ranking_result 取 NEEDS_FULLTEXT 的 paper_id 列表。
            3. 对每个 paper_id:
               a. 标记 ranking_result.is_verifying=True（前端展示"正在精细验证"）。
               b. 调 EvidenceWorkflow.run(session_id, paper_id, requirement_text=raw_query)。
               c. 成功: 标记 is_verifying=False（验证完成）。
               d. 失败: 标记 is_verifying=False，记录失败原因，不阻塞其他论文。
            4. 全部完成后更新 search_session.status="verification_done"（通知信号）。

        数据库:
            读: search_session、ranking_result。
            写: ranking_result.is_verifying、search_session.status。
        """
        # ===== Step1: 校验 session =====
        session = self.db.execute(
            select(SearchSession).where(SearchSession.id == session_id)
        ).scalar_one_or_none()
        if session is None:
            return {
                "session_id": session_id,
                "total": 0,
                "succeeded": 0,
                "failed": 0,
                "results": [],
                "error": "session_not_found",
            }

        requirement_text = session.raw_query

        # ===== Step2: 解析 paper_ids =====
        if not paper_ids:
            # 自动取 NEEDS_FULLTEXT verdict 的 ranking_result
            rows = self.db.execute(
                select(RankingResult.paper_id).where(
                    RankingResult.session_id == session_id,
                    RankingResult.abstract_verdict == "NEEDS_FULLTEXT",
                )
            ).scalars().all()
            paper_ids = list(rows)

        if not paper_ids:
            # 无待验证论文，直接标记完成
            session.status = "verification_done"
            self.db.commit()
            return {
                "session_id": session_id,
                "total": 0,
                "succeeded": 0,
                "failed": 0,
                "results": [],
            }

        results: list[dict] = []
        succeeded = 0
        failed = 0

        t_batch_start = time.perf_counter()

        # ===== Step3: 循环跑 EvidenceWorkflow =====
        for paper_id in paper_ids:
            # 标记正在验证
            self._update_is_verifying(session_id, paper_id, is_verifying=True)

            # 读取该论文的结构化 shortcomings（来自 AbstractJudge）
            rr = self.db.execute(
                select(RankingResult).where(
                    RankingResult.session_id == session_id,
                    RankingResult.paper_id == paper_id,
                )
            ).scalar_one_or_none()

            shortcomings: Optional[list[dict]] = None
            if rr and rr.abstract_shortcomings:
                try:
                    shortcomings = json.loads(rr.abstract_shortcomings)
                except (json.JSONDecodeError, TypeError):
                    shortcomings = None

            t_paper_start = time.perf_counter()
            try:
                result = self.evidence_workflow.run(
                    session_id=session_id,
                    paper_id=paper_id,
                    requirement_text=requirement_text,
                    shortcomings=shortcomings,
                )
                t_paper_ms = int((time.perf_counter() - t_paper_start) * 1000)

                if result.get("status_code") == 200:
                    succeeded += 1
                    missing_conds = result.get("missing_conditions") or []
                    page_cits = result.get("page_citations") or []
                    prv = result.get("per_requirement_verdict") or []
                    results.append({
                        "paper_id": paper_id,
                        "verdict": result.get("verdict"),
                        "confidence": result.get("confidence"),
                        "rationale": result.get("rationale"),
                        "missing_conditions": missing_conds,
                        "page_citations": page_cits,
                        "per_requirement_verdict": prv,
                        "evidence_count": len(result.get("evidences") or []),
                        "status": "succeeded",
                        "steps": {
                            "ingest": {
                                "has_pdf": result.get("has_pdf", False),
                                "content_parsed": result.get("content_parsed", False),
                                "chunk_count": result.get("chunk_count", 0),
                            },
                            "evidence_retrieve": {
                                "evidence_count": len(result.get("evidences") or []),
                                "latency_ms": result.get("latency_ms"),
                            },
                            "evidence_judge": {
                                "verdict": result.get("verdict"),
                                "confidence": result.get("confidence"),
                                "missing_conditions": missing_conds,
                                "page_citations": page_cits,
                                "per_requirement_verdict": prv,
                                "latency_ms": t_paper_ms,
                            },
                        },
                        "section_counts": result.get("section_counts"),
                        "latency_ms": t_paper_ms,
                    })
                else:
                    failed += 1
                    results.append({
                        "paper_id": paper_id,
                        "status": "failed",
                        "error": result.get("error", "unknown_error"),
                        "steps": {},
                        "section_counts": None,
                        "latency_ms": t_paper_ms,
                    })
                    logger.warning(
                        "DeepVerify paper_id=%s 失败: %s",
                        paper_id, result.get("error"),
                    )
            except Exception as exc:
                t_paper_ms = int((time.perf_counter() - t_paper_start) * 1000)
                failed += 1
                results.append({
                    "paper_id": paper_id,
                    "status": "failed",
                    "error": str(exc)[:200],
                    "steps": {},
                    "section_counts": None,
                    "latency_ms": t_paper_ms,
                })
                logger.exception("DeepVerify paper_id=%s 异常: %s", paper_id, exc)

            # 不管成功失败都标记验证结束（is_verifying=False）
            self._update_is_verifying(session_id, paper_id, is_verifying=False)

        # ===== Step4: 通知信号（更新 session.status） =====
        session.status = "verification_done"
        self.db.commit()

        total_latency_ms = int((time.perf_counter() - t_batch_start) * 1000)

        # ===== Step5: 日志闭环 — 回填到 SearchLogger 已落盘的 JSON =====
        batch_result = {
            "session_id": session_id,
            "total": len(paper_ids),
            "succeeded": succeeded,
            "failed": failed,
            "latency_ms": total_latency_ms,
            "results": results,
        }
        try:
            SearchLogger.update_deep_verify_in_log(session_id, batch_result)
        except Exception as log_exc:
            logger.warning("SearchLogger deep_verify 回填失败（不影响主流程）: %s", log_exc)

        return batch_result

    # ==================== 内部工具 ====================

    def _update_is_verifying(
        self, session_id: int, paper_id: int, *, is_verifying: bool
    ) -> None:
        """更新 ranking_result.is_verifying 字段。

        数据库:
            读: 无。
            写: ranking_result.is_verifying UPDATE。
        """
        rr = self.db.execute(
            select(RankingResult).where(
                RankingResult.session_id == session_id,
                RankingResult.paper_id == paper_id,
            )
        ).scalar_one_or_none()
        if rr is not None:
            rr.is_verifying = is_verifying
            self.db.flush()
