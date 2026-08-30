"""
检索实验日志系统。

责任:
    - 每次完整搜索（SearchWorkflow.run()）生成一份独立 JSON 实验记录。
    - 文件名: `{清洗后的query前40字}_{YYYYMMDD_HHMMSS}.json`，
      存放于 `{BACKEND_ROOT}/logs/search/`（目录不存在则自动创建）。
    - 日志记录三部分：输入侧 / 过程侧 / 输出侧，便于事后离线做 AB 测试、
      Query 质量评测、平台召回差异分析、错误回溯。

为什么独立成文件:
    - 与 logging 模块的流式 INFO/ERROR 日志解耦：前者给运维监控，
      本文件给实验复盘与论文工作答辩数据展示。
    - SearchWorkflow 的 10 个关键步骤会在 SearchLogger 上"打桩"
      记录中间数字，run() 结束时 flush 成结构化 JSON。

三侧定义（严格对应用户需求）:
    输入侧 (input):
        raw_query: 用户原话（完整）。
        requirement: ResearchRequirement（topic + 硬约束 + 语义需求 + 证据需求）。
        query_context: QueryContextRetriever 返回的 Top Concepts/Methods/Topics。
        planned_queries_round1: ROUND1 的 3 个 query（含类型/权重/说明）。
        planned_queries_round2: ROUND2 的 3 个 query（触发则有，否则 null）。

    过程侧 (process):
        rounds[1..n]: 每轮的
            per_query_platform_counts: {query_text: {provider_name: 返回候选数}}。
            raw_candidate_count: 所有 Provider 返回的原始候选总数。
            canonical_count: merge 后归一化论文数。
            passed_filter_count: 硬过滤通过数（检查点 1 的输入）。
            verdict_counts: AbstractJudge 后三类 verdict 计数。

        checkpoints:
            checkpoint1_blocked: 检查点 1 是否触发（硬过滤=0 直接返回空）。
            checkpoint2_trigger_round2: 检查点 2 是否触发扩容第二轮。

    输出侧 (output):
        top_k_papers: 最终展示给用户的 Top-K 论文卡片
            [rank, title, abstract_300, link, doi, verdict, final_score, is_verifying]
        final_total_latency_ms: 总耗时。
        round_count: 实际执行了几轮检索。
        round2_triggered: 是否触发了第二轮。
        filename / log_path: 本日志文件自身的名称与绝对路径（便于引用）。

数据库: 无（纯内存 + 本地文件）。
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# 默认日志根目录：{backend}/logs/search/
_DEFAULT_LOG_ROOT = Path(__file__).resolve().parent.parent.parent / "logs" / "search"
_ABSTRACT_TRUNCATE = 300  # 输出侧摘要截断字数（防止 JSON 太大）
_QUERY_NAME_LIMIT = 40    # 文件名里 query 最大保留字符数


# ---------- 工具 ----------

_sanitize_re = re.compile(r'[\\/:*?"<>|\s]+')


def _sanitize_filename(text: str) -> str:
    """
    清洗字符串以用作文件名：非法字符和空白替换为 '_'，截断到指定长度。

    输入: 任意字符串（可能含中文、标点、换行）。
    输出: 安全的文件名片段（非空时至少 1 字符）。
    数据库: 无。
    """
    if not text:
        return "empty"
    s = text.strip().replace("\n", " ").replace("\r", "")
    s = _sanitize_re.sub("_", s)
    s = s.strip("_")
    if not s:
        s = "empty"
    if len(s) > _QUERY_NAME_LIMIT:
        s = s[:_QUERY_NAME_LIMIT]
    return s


class SearchLogger:
    """
    单次搜索实验记录器。

    典型用法（SearchWorkflow 内）:
        slog = SearchLogger(raw_query, workspace_id)
        slog.record_input(requirement=rr, query_context=qc,
                          planned_queries_r1=planned_queries_r1)

        # ROUND1 结束
        slog.record_round(round_num=1,
                          per_query_platform_counts={...},
                          raw_candidate_count=...,
                          canonical_count=...,
                          passed_filter_count=...,
                          verdict_counts={...})

        # 检查点
        slog.record_checkpoint(checkpoint1_blocked=False, checkpoint2_trigger_round2=True)

        # ROUND2 结束（可选）
        slog.record_round(round_num=2, ...)
        slog.record_planned_queries_round2(planned_queries_r2)

        # Ranking 完成
        slog.record_output(top_k_papers=[...],
                           final_total_latency_ms=...,
                           round_count=2,
                           round2_triggered=True)

        path = slog.flush()  # 写 JSON 文件，返回路径
    """

    def __init__(
        self,
        raw_query: str,
        workspace_id: int,
        *,
        log_root: Optional[Path] = None,
    ):
        """
        初始化一次实验记录。

        输入:
            raw_query: 用户原始需求（完整）。
            workspace_id: 工作空间 ID（写入元数据）。
            log_root: 可选自定义日志根目录，默认 backend/logs/search。
        状态初始化: 记录 time_start、构造三侧初始空 dict。
        数据库: 无（可能触发 mkdir 创建日志目录）。
        """
        self.raw_query = raw_query
        self.workspace_id = workspace_id
        self.time_start: float = time.perf_counter()
        self.started_at: str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.time_end: Optional[float] = None

        self.log_root: Path = log_root if log_root is not None else _DEFAULT_LOG_ROOT
        self.log_root.mkdir(parents=True, exist_ok=True)

        # 三侧结构
        self.input: Dict[str, Any] = {
            "raw_query": raw_query,
            "workspace_id": workspace_id,
            "started_at": self.started_at,
            "requirement": None,
            "query_context": None,
            "planned_queries_round1": [],
            "planned_queries_round2": None,  # None = 未触发 ROUND2
        }
        self.process: Dict[str, Any] = {
            "rounds": {},          # key: round_num str -> round_detail dict
            "checkpoints": {
                "checkpoint1_blocked": None,
                "checkpoint2_trigger_round2": None,
            },
            # v1.1 新增：deep_verify enqueue 信息
            "deep_verify": {
                "enqueued": None,          # True/False/None（未到 enqueue 步）
                "session_id": None,
                "enqueued_paper_ids": None,
                "need_fulltext_count_in_topk": None,
                "verdict_count_total": None,
                "enqueue_ts": None,
                "enqueue_error": None,
            },
        }
        self.output: Dict[str, Any] = {
            "top_k_papers": [],
            "final_total_latency_ms": None,
            "round_count": None,
            "round2_triggered": None,
            "filename": None,
            "log_path": None,
            # v1.1 新增：deep_verify 最终结果（worker 跑完后回填）
            "deep_verify": {
                "status": "not_needed",   # not_needed / pending / done / enqueue_failed
                "total": 0,
                "succeeded": 0,
                "failed": 0,
                "latency_ms": None,
                "per_paper": [],          # 每篇的 steps + verdict
                "error": None,
            },
            # v1.1 新增：前端可由此找到本 session 的 deep_verify 关联日志
            "deep_verify_log_ref": None,
        }
        self._flushed = False

    # ---------- 输入侧 ----------

    def record_input(
        self,
        *,
        requirement: Any,
        query_context: Any,
        planned_queries_r1: list,
    ) -> None:
        """
        记录输入侧：需求解析、query context、ROUND1 planned queries。

        输入:
            requirement: ResearchRequirement 对象（会转 dict）。
            query_context: QueryContextRetriever 返回的对象（转 dict）。
            planned_queries_r1: List[PlannedQuery]。
        副作用: 更新 self.input。
        数据库: 无。
        """
        self.input["requirement"] = self._requirement_to_dict(requirement)
        self.input["query_context"] = self._query_context_to_dict(query_context)
        self.input["planned_queries_round1"] = [
            self._planned_query_to_dict(pq) for pq in planned_queries_r1
        ]

    def record_planned_queries_round2(self, planned_queries_r2: list) -> None:
        """记录 ROUND2 的 planned queries（触发 ROUND2 时调用）。"""
        self.input["planned_queries_round2"] = [
            self._planned_query_to_dict(pq) for pq in planned_queries_r2
        ]

    # ---------- 过程侧 ----------

    def record_round(
        self,
        *,
        round_num: int,
        per_query_platform_counts: Dict[str, Dict[str, int]],
        raw_candidate_count: int,
        canonical_count: int,
        passed_filter_count: int,
        verdict_counts: Dict[str, int],
    ) -> None:
        """
        记录每轮的过程指标。

        输入:
            round_num: 轮次号（1 或 2）。
            per_query_platform_counts: {query_text: {provider_name: int 返回数}}。
            raw_candidate_count: 本轮所有 Provider 返回候选总数。
            canonical_count: 去重合并后数量。
            passed_filter_count: 硬过滤通过数量。
            verdict_counts: {RELEVANT/NEEDS_FULLTEXT/IRRELEVANT: count}。
        副作用: 写入 self.process["rounds"][str(round_num)]。
        数据库: 无。
        """
        self.process["rounds"][str(round_num)] = {
            "round_num": round_num,
            "per_query_platform_counts": per_query_platform_counts,
            "raw_candidate_count": raw_candidate_count,
            "canonical_count": canonical_count,
            "passed_filter_count": passed_filter_count,
            "verdict_counts": dict(verdict_counts),
        }

    def record_checkpoint(
        self,
        *,
        checkpoint1_blocked: Optional[bool] = None,
        checkpoint2_trigger_round2: Optional[bool] = None,
    ) -> None:
        """
        记录检查点触发。

        输入:
            checkpoint1_blocked: 检查点1（硬过滤=0）是否返回空；
                                 True = 触发返回空，False = 顺利通过，None = 未达此步。
            checkpoint2_trigger_round2: 检查点2是否触发第二轮扩容；
                                        True = 触发ROUND2，False = 直接 Ranking，None = 未达此步。
        数据库: 无。
        """
        if checkpoint1_blocked is not None:
            self.process["checkpoints"]["checkpoint1_blocked"] = checkpoint1_blocked
        if checkpoint2_trigger_round2 is not None:
            self.process["checkpoints"]["checkpoint2_trigger_round2"] = checkpoint2_trigger_round2

    # ---------- 过程侧：deep_verify ----------

    def record_deep_verify_enqueue(
        self,
        *,
        paper_ids: list[int],
        need_fulltext_count: int,
        verdict_count_total: Optional[Dict[str, int]] = None,
        session_id: Optional[int] = None,
    ) -> None:
        """
        记录 deep_verify enqueue 事件（SearchWorkflow 排名结束 + DB commit 后调用）。

        输入:
            paper_ids: 实际送入队列的 NEEDS_FULLTEXT paper_id 列表（已去重）。
            need_fulltext_count: Top-K 中 NEEDS_FULLTEXT 论文数量（等于 len(paper_ids)，
                                 冗余字段让分析时不用再数）。
            verdict_count_total: 合并 R1+R2 后的全量 verdict_count（分析为什么需要做 deep_verify）。
            session_id: 本次 search_session.id，便于 worker 回填时索引。
        """
        dv = self.process["deep_verify"]
        dv["enqueued"] = True
        dv["session_id"] = session_id
        dv["enqueued_paper_ids"] = list(paper_ids)
        dv["need_fulltext_count_in_topk"] = need_fulltext_count
        dv["verdict_count_total"] = dict(verdict_count_total or {})
        dv["enqueue_ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dv["enqueue_error"] = None

        # output 侧同步挂 pending 状态 + per_paper 空结构（worker 跑完再回填）
        out_dv = self.output["deep_verify"]
        out_dv["status"] = "pending" if paper_ids else "not_needed"
        out_dv["total"] = len(paper_ids)
        out_dv["succeeded"] = 0
        out_dv["failed"] = 0
        out_dv["latency_ms"] = None
        out_dv["per_paper"] = []
        for pid in paper_ids:
            # 先从已记录的 top_k_papers 里找 title
            title = None
            link = None
            for p in self.output.get("top_k_papers", []):
                if p.get("paper_id") == pid:
                    title = p.get("title")
                    link = p.get("link")
                    break
            out_dv["per_paper"].append({
                "paper_id": pid,
                "title": title,
                "link": link,
                "status": "pending",
                "verdict": None,
                "confidence": None,
                "evidence_count": None,
                "rationale": None,
                "steps": {},
                "section_counts": None,
                "error": None,
            })
        out_dv["error"] = None
        # 引用：同一个 JSON 日志文件已经包含 deep_verify 详情，所以 ref 就是自身
        self.output["deep_verify_log_ref"] = {
            "type": "inline_same_file",
            "note": "deep_verify 的 enqueue 与 per-paper 结果直接记录在本日志 output.deep_verify 节点",
        }

    def record_deep_verify_enqueue_failed(
        self,
        *,
        paper_ids: list[int],
        session_id: Optional[int] = None,
        error: str,
    ) -> None:
        """
        记录 enqueue 失败事件（SearchWorkflow try/except 失败分支调用）。
        """
        dv = self.process["deep_verify"]
        dv["enqueued"] = False
        dv["session_id"] = session_id
        dv["enqueued_paper_ids"] = list(paper_ids)
        dv["need_fulltext_count_in_topk"] = len(paper_ids)
        dv["verdict_count_total"] = None
        dv["enqueue_ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dv["enqueue_error"] = str(error)[:500]

        out_dv = self.output["deep_verify"]
        out_dv["status"] = "enqueue_failed"
        out_dv["total"] = len(paper_ids)
        out_dv["succeeded"] = 0
        out_dv["failed"] = 0
        out_dv["latency_ms"] = None
        out_dv["per_paper"] = [
            {
                "paper_id": pid,
                "title": None,
                "link": None,
                "status": "enqueue_failed",
                "verdict": None,
                "confidence": None,
                "evidence_count": None,
                "rationale": None,
                "steps": {},
                "section_counts": None,
                "error": str(error)[:500],
            }
            for pid in paper_ids
        ]
        out_dv["error"] = str(error)[:500]
        self.output["deep_verify_log_ref"] = {
            "type": "inline_same_file",
            "note": "enqueue_failed 详情见 process.deep_verify.enqueue_error / output.deep_verify.error",
        }

    def record_deep_verify_result(self, batch_result: Dict[str, Any]) -> None:
        """
        worker 批量执行完成后回填 deep_verify 结果（DeepVerifyWorkflow 末尾调用）。

        输入 batch_result:
            { session_id, total, succeeded, failed, latency_ms,
              results: [{paper_id, status, verdict, confidence, evidence_count,
                         rationale, steps, section_counts, error}, ...] }
        """
        out_dv = self.output["deep_verify"]
        out_dv["status"] = "done"
        out_dv["total"] = batch_result.get("total", out_dv["total"])
        out_dv["succeeded"] = batch_result.get("succeeded", 0)
        out_dv["failed"] = batch_result.get("failed", 0)
        out_dv["latency_ms"] = batch_result.get("latency_ms")
        out_dv["error"] = None

        existing_per = {p["paper_id"]: p for p in out_dv.get("per_paper", [])}
        results = batch_result.get("results") or []
        new_per = []
        for r in results:
            pid = r.get("paper_id")
            base = existing_per.get(pid, {
                "paper_id": pid,
                "title": None,
                "link": None,
            })
            base.update({
                "status": r.get("status", "unknown"),
                "verdict": r.get("verdict"),
                "confidence": r.get("confidence"),
                "evidence_count": r.get("evidence_count"),
                "rationale": r.get("rationale"),
                "missing_conditions": r.get("missing_conditions"),
                "page_citations": r.get("page_citations"),
                "per_requirement_verdict": r.get("per_requirement_verdict"),
                "steps": r.get("steps") or {},
                "section_counts": r.get("section_counts"),
                "error": r.get("error"),
            })
            new_per.append(base)
        # 把没在 results 里（enqueue 时记录过但 worker 没反馈）的保留原样
        reported_ids = {r.get("paper_id") for r in results}
        for pid, p in existing_per.items():
            if pid not in reported_ids:
                new_per.append(p)
        out_dv["per_paper"] = new_per
        if self.output["deep_verify_log_ref"] is None:
            self.output["deep_verify_log_ref"] = {
                "type": "inline_same_file",
                "note": "deep_verify result in output.deep_verify",
            }

    # ---------- 输出侧 ----------

    def record_output(
        self,
        *,
        top_k_ranked: list,   # List[RankedPaper]
        final_total_latency_ms: int,
        round_count: int,
        round2_triggered: bool,
    ) -> None:
        """
        记录最终输出（Top-K 论文卡片 + 延迟/轮次统计）。

        输入:
            top_k_ranked: List[RankedPaper]，已排序的最终结果。
            final_total_latency_ms: 整次 run 总耗时（含 Ranking 和 DB commit）。
            round_count: 实际执行轮次（1 或 2）。
            round2_triggered: 是否触发了第二轮扩容。
        副作用: 写入 self.output。
        数据库: 无。
        """
        papers = []
        for rp in top_k_ranked:
            c = rp.canonical
            abstract = (c.canonical_abstract or "").strip()
            if len(abstract) > _ABSTRACT_TRUNCATE:
                abstract = abstract[:_ABSTRACT_TRUNCATE] + "…（截断）"
            link = c.canonical_pdf_url or c.canonical_source_url or None
            papers.append({
                "rank": rp.rank,
                "paper_id": getattr(c, "paper_id", None),
                "title": c.canonical_title,
                "abstract_300": abstract,
                "link": link,
                "doi": c.canonical_doi,
                "pdf_url": c.canonical_pdf_url or None,
                "verdict": rp.abstract_verdict,
                "final_score": round(rp.final_score, 4),
                "is_verifying": bool(rp.is_verifying),
            })
        self.output["top_k_papers"] = papers
        self.output["final_total_latency_ms"] = final_total_latency_ms
        self.output["round_count"] = round_count
        self.output["round2_triggered"] = round2_triggered
        self.time_end = time.perf_counter()

    # ---------- 静态方法：worker 回填已落盘日志 ----------

    @classmethod
    def update_deep_verify_in_log(
        cls,
        session_id: int,
        batch_result: Dict[str, Any],
        log_root: Optional[Path] = None,
    ) -> bool:
        """
        Worker 执行完 deep_verify 后，回填结果到已落盘的搜索日志 JSON。

        原理:
            SearchWorkflow.run() 结束时已 flush 日志到磁盘，
            但 process.deep_verify.session_id 字段记录了 session_id。
            本方法扫描最近的日志文件，找到 session_id 匹配的 JSON，
            更新 output.deep_verify 节点后原位重写。

        输入:
            session_id: 搜索会话 ID（用于匹配日志文件）。
            batch_result: DeepVerifyWorkflow.run() 的返回值。
            log_root: 日志目录，默认 _DEFAULT_LOG_ROOT。

        输出: True=找到并更新成功，False=未找到匹配日志。

        数据库: 无（磁盘 I/O）。
        """
        root = log_root or _DEFAULT_LOG_ROOT
        if not root.exists():
            return False

        # 扫描最近的 JSON 文件（按修改时间倒序，最多看 50 个）
        json_files = sorted(
            root.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:50]

        for jf in json_files:
            try:
                with open(jf, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue

            # 检查 process.deep_verify.session_id 是否匹配
            dv_proc = payload.get("process", {}).get("deep_verify", {})
            if dv_proc.get("session_id") != session_id:
                continue

            # 匹配到了，更新 output.deep_verify
            out_dv = payload.get("output", {}).get("deep_verify", {})
            out_dv["status"] = "done"
            out_dv["total"] = batch_result.get("total", out_dv.get("total", 0))
            out_dv["succeeded"] = batch_result.get("succeeded", 0)
            out_dv["failed"] = batch_result.get("failed", 0)
            out_dv["latency_ms"] = batch_result.get("latency_ms")
            out_dv["error"] = None

            # 合并 per_paper
            existing_per = {p.get("paper_id"): p for p in out_dv.get("per_paper", [])}
            results = batch_result.get("results") or []
            new_per = []
            for r in results:
                pid = r.get("paper_id")
                base = existing_per.get(pid, {
                    "paper_id": pid,
                    "title": None,
                    "link": None,
                })
                base.update({
                    "status": r.get("status", "unknown"),
                    "verdict": r.get("verdict"),
                    "confidence": r.get("confidence"),
                    "evidence_count": r.get("evidence_count"),
                    "rationale": r.get("rationale"),
                    "steps": r.get("steps") or {},
                    "section_counts": r.get("section_counts"),
                    "error": r.get("error"),
                })
                new_per.append(base)

            # 保留未在 results 里的（enqueue 时记录过但 worker 没反馈）
            reported_ids = {r.get("paper_id") for r in results}
            for pid, p in existing_per.items():
                if pid not in reported_ids:
                    new_per.append(p)
            out_dv["per_paper"] = new_per

            # 更新 logged_at
            payload["logged_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # 原位重写
            try:
                with open(jf, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
                logger.info(
                    "SearchLogger deep_verify 回填成功: session_id=%s, file=%s",
                    session_id, jf.name,
                )
                return True
            except OSError as exc:
                logger.error("SearchLogger deep_verify 回填写入失败: %s", exc)
                return False

        logger.warning(
            "SearchLogger deep_verify 回填: 未找到 session_id=%s 的日志文件",
            session_id,
        )
        return False

    # ---------- 落盘 ----------

    def flush(self) -> str:
        """
        生成 JSON 日志文件并写入磁盘。

        文件名: `{清洗query}_{YYYYMMDD_HHMMSS}.json`
            例: `RAG_survey_on_retrieval_augmented_20260827_153012.json`

        输出: 落盘文件的绝对路径。
        副作用: 文件写入 self.log_root；日志写入后 self._flushed = True。
        数据库: 无（本地磁盘 I/O）。
        """
        # 组装文件名
        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_query = _sanitize_filename(self.raw_query)
        filename = f"{safe_query}_{now_str}.json"
        file_path = self.log_root / filename

        # 构造完整 payload
        total_latency = self.output.get("final_total_latency_ms")
        if total_latency is None and self.time_end is not None:
            total_latency = int((self.time_end - self.time_start) * 1000)
            self.output["final_total_latency_ms"] = total_latency

        self.output["filename"] = filename
        self.output["log_path"] = str(file_path.resolve())

        payload = {
            "schema_version": "1.1",
            "logged_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "input": self.input,
            "process": self.process,
            "output": self.output,
        }

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
        except OSError as exc:
            # 日志写入失败不应让搜索主流程失败；记录错误后静默。
            logger.error("SearchLogger flush 写入失败: path=%s err=%s", file_path, exc)
            return ""

        self._flushed = True
        logger.info("SearchLogger flushed: %s", file_path)
        return str(file_path.resolve())

    # ---------- 工具：对象 → dict 序列化 ----------

    @staticmethod
    def _requirement_to_dict(rr: Any) -> Dict[str, Any]:
        """把 ResearchRequirement Pydantic/dataclass 对象转 dict。"""
        if rr is None:
            return {}
        # 如果有 model_dump（Pydantic v2）
        if hasattr(rr, "model_dump"):
            d = rr.model_dump()
        elif hasattr(rr, "dict"):
            d = rr.dict()
        else:
            d = {
                "topic": getattr(rr, "topic", []),
                "intent_type": getattr(rr, "intent_type", None),
                "confidence": getattr(rr, "confidence", None),
                "hard_constraints": getattr(rr, "hard_constraints", None),
                "semantic_requirements": getattr(rr, "semantic_requirements", []),
                "evidence_requirements": getattr(rr, "evidence_requirements", []),
            }
        return d

    @staticmethod
    def _query_context_to_dict(qc: Any) -> Dict[str, Any]:
        """把 QueryContext（可能是 NamedTuple / Pydantic / 简单对象）转 dict。"""
        if qc is None:
            return {}
        if hasattr(qc, "model_dump"):
            return qc.model_dump()
        if hasattr(qc, "_asdict"):
            return qc._asdict()
        if hasattr(qc, "dict"):
            return qc.dict()
        return {
            "concepts": getattr(qc, "concepts", [])[:5],
            "methods": getattr(qc, "methods", [])[:3],
            "topics": getattr(qc, "topics", [])[:3],
        }

    @staticmethod
    def _planned_query_to_dict(pq: Any) -> Dict[str, Any]:
        """把 PlannedQuery 转 dict。"""
        if pq is None:
            return {}
        if hasattr(pq, "model_dump"):
            return pq.model_dump()
        if hasattr(pq, "dict"):
            return pq.dict()
        return {
            "query_text": getattr(pq, "query_text", None),
            "query_type": getattr(pq, "query_type", None),
            "weight": getattr(pq, "weight", None),
            "rationale": getattr(pq, "rationale",
                        getattr(pq, "reason",
                        getattr(pq, "intent", None))),
        }

