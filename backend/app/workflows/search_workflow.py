"""
SearchWorkflow：搜索全流程编排（Step1–Step10，已合并 Reranker 职责）。

为什么存在:
    把搜索的 10 个 Step 串起来，每一步都把产物落表到 search_session 系列，
    保证流程可观测 / 可重放 / 可评测。

完整流程（按用户工程规格，已合并 Reranker）:
    Step1:   创建 search_session
    Step2:   ResearchRequirementParser → 写 search_intent（topic/hard_constraints/semantic/evidence）
    Step3:   Query Context Retrieval（embedding 检索 Top-K Concept/Method/Topic）
    Step4:   QueryPlanner（注入 QueryContext + Requirement）→ 写 search_query
    Step5:   SourceRouter 矩阵式并发检索（queries × providers）
    Step6:   LocalProvider 内部已含 Metadata Filter + BM25 + Vector + RRF
    Step7:   CanonicalResolver（DOI/title 去重）→ 写 search_candidate + paper_source_record
    Step8:   Metadata Filter 兜底 → 写 search_candidate.passed_filter（等价 metadata_screen_result）
    Step9:   AbstractJudge（合并原 Reranker）基于 query + semantic_requirements + 标题/摘要
             → 输出 verdict(RELEVANT/IRRELEVANT/NEEDS_FULLTEXT)+score+explanation+shortcomings
             → 写 abstract_judgement
    Step10:  Ranking（6 分项加权，semantic_score 用 AbstractJudge.score，IRRELEVANT 给极低负分，
             硬条件不满足打负分）→ 写 ranking_result（含 abstract_verdict/explanation/shortcomings/is_verifying）
    Step10.5: 自动 enqueue deep_verify 给 ranked Top-K 中 verdict=NEEDS_FULLTEXT 的论文，
              Worker 异步批量跑 EvidenceWorkflow，完成后通知用户（is_verifying=False + session.status=verification_done）
    返回 Top-K RankedPaper（含相关性分析+总分+不足+is_verifying 标记）。

调用流程:
    POST /api/search → SearchWorkflow.run() → SearchService.search（实际召回）
        → SearchWorkflow 落库 + 返回 SearchResponseItem

数据库读写:
    读: workspace（取上下文）、workspace_concept/method/topic（知识 + embedding）、user_ranking_weight（排序权重）
    写: search_session / search_intent / search_requirement / search_query /
        search_candidate / abstract_judgement / ranking_result / paper_source_record / paper（如新论文）
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.abstract_judge import (
    AbstractJudge,
    VERDICT_IRRELEVANT,
    VERDICT_NEEDS_FULLTEXT,
    VERDICT_RELEVANT,
)
from app.agents.query_planner import QueryPlanner
from app.agents.requirement_parser import HardConstraint, ResearchRequirementParser
from app.models.paper import Paper, PaperSourceRecord
from app.models.search import (
    AbstractJudgement,
    RankingResult,
    SearchCandidate,
    SearchIntent,
    SearchQuery,
    SearchRequirement,
    SearchSession,
)
from app.models.workspace import Workspace
from app.rag.query_context_retriever import QueryContextRetriever
from app.retrieval.canonical import CanonicalResolver
from app.retrieval.ranking import RankingService
from app.retrieval.search_logger import SearchLogger  # 新增：实验日志
from app.retrieval.schemas import (
    CanonicalResult,
    PlannedQuery,
    RankedPaper,
    SearchFilters,
    SearchRequest,
    SearchResponse,
)
from app.retrieval.source_router import ProviderRegistry, SourceRouter
from app.schemas.search import (
    PaperItem,
    SearchResponseItem,
    SearchStatsItem,
)

logger = logging.getLogger(__name__)


class SearchWorkflow:
    """搜索全流程编排器（已合并 Reranker 职责到 AbstractJudge）。"""

    def __init__(self, db: Session):
        self.db = db
        self.requirement_parser = ResearchRequirementParser()
        self.query_planner = QueryPlanner()
        self.query_context_retriever = QueryContextRetriever(db)
        # 复用已有检索基础设施
        self.registry = ProviderRegistry.build_default(db)
        self.router = SourceRouter(self.registry)
        self.canonical = CanonicalResolver()
        self.ranking = RankingService(db)
        # 已删除 Reranker：其职责合并到 AbstractJudge（Step9），
        # 减少 LLM/HTTP 调用次数，输出 verdict 直接驱动 Ranking 与异步验证触发。

    # ==================== 两阶段检索常量 ====================
    # ROUND1: 首轮检索（精度优先）
    _ROUND1_PROVIDERS = ["semantic_scholar", "arxiv", "local"]
    # 按平台设置 top_k：semantic_scholar 精度高放大、local 领域库放大、arxiv 适中
    _ROUND1_TOP_K_PER_SOURCE = {
        "semantic_scholar": 20,
        "arxiv": 10,
        "local": 15,
    }

    # ROUND2: 扩容检索（召回优先，扩展平台 + 增大每源 Top-K）
    _ROUND2_PROVIDERS = ["semantic_scholar", "arxiv", "local", "openalex", "pubmed"]
    # pubmed 对 AI 领域贡献低，减少配额；openalex 召回量大但精度低保持中等
    _ROUND2_TOP_K_PER_SOURCE = {
        "semantic_scholar": 30,
        "arxiv": 20,
        "local": 30,
        "openalex": 30,
        "pubmed": 10,
    }

    # 检查点 2 阈值：RELEVANT + NEEDS_FULLTEXT < 此值则触发 ROUND2
    _ROUND2_TRIGGER_THRESHOLD = 2

    # ==================== 主入口 ====================

    async def run(
        self,
        user_id: Optional[int],
        workspace_id: int,
        raw_query: str,
        *,
        top_k: int = 20,
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
        venues: Optional[list[str]] = None,
        author: Optional[str] = None,
        language: Optional[str] = None,
        min_influential_citations: Optional[int] = None,
        open_access_only: bool = False,
    ) -> SearchResponseItem:
        """
        执行两阶段搜索流程（ROUND1 + ROUND2 扩容）。

        完整流程（两阶段 + 检查点）:
            Step1: 创建 search_session
            Step2: ResearchRequirementParser
            Step3: Query Context Retrieval（embedding 召回领域 Concept/Method/Topic）
            Step3.5: Requirement 落表 + SearchFilters 构造

            ===== ROUND1（精度优先）=====
            Step4a: QueryPlanner.generate_round1 → 3 个互补 Query, temperature=0.2
            Step4b: SourceRouter 限定 providers=[S2, arXiv, Local], 每源 top_k=10
            Step5:  CanonicalResolver.merge（首次填充 seen_ids）
            Step6:  MetadataFilter 兜底

            检查点 1: 通过硬过滤数量 == 0?
                YES → 返回空结果（提示用户放宽硬约束，不自动扩容）

            Step7: AbstractJudge（对 ROUND1 passed 论文）

            检查点 2: RELEVANT + NEEDS_FULLTEXT < 2?
                NO  → 跳到 Ranking + 输出
                YES → ===== ROUND2 扩容 =====

            ===== ROUND2（召回优先）=====
            Step3.5-1: 从 ROUND1 judgements 提取 positive/negative snippets
            Step3.5-2: 收集 used_queries（ROUND1 所有 query）
            Step4c: QueryPlanner.generate_round2（gap analysis, temperature=0.7）
            Step4d: SourceRouter 扩展 providers=[S2, arXiv, Local, OpenAlex, PubMed], 每源 top_k=30
            Step5b: CanonicalResolver.merge → seen_ids 跨轮去重自动生效
            Step6b: MetadataFilter 兜底
            Step7b: AbstractJudge（只对 ROUND2 新论文）

            ===== 合并 + Ranking =====
            合并两轮 canonicals + judgements → Ranking（6 分项加权）
            Step10.5: 落表 ranking_result + 自动 enqueue deep_verify

        输入:
            user_id: 当前用户 ID。
            workspace_id: 当前工作空间 ID。
            raw_query: 用户原始需求。
            top_k: 最终返回 Top-K。
            year_min/year_max/venues/author/language/min_influential_citations/open_access_only: 可选硬过滤。

        输出:
            SearchResponseItem（含 session 统计 + Top-K PaperItem 列表，
            每条含相关性分析/总分/不足/is_verifying 标记；
            若检查点 1 触发则 results=[]）。

        数据库:
            读: workspace、workspace_concept/method/topic（含 embedding）、user_ranking_weight。
            写: search_session、search_intent、search_requirement、search_query、
                search_candidate、abstract_judgement、ranking_result、paper、paper_source_record。
        """
        t_start = time.perf_counter()

        # ===== Step1: 创建 search_session =====
        session = SearchSession(
            user_id=user_id,
            workspace_id=workspace_id,
            raw_query=raw_query,
            top_k=top_k,
            status="planning",
        )
        self.db.add(session)
        self.db.flush()  # 拿到 session.id
        session_id = session.id

        # ===== 日志系统：初始化 SearchLogger（三侧记录开始）=====
        # 最终在全部分支返回前调用 slog.flush() 落盘 JSON
        slog = SearchLogger(raw_query=raw_query, workspace_id=workspace_id)

        try:
            # ===== Step2: ResearchRequirementParser =====
            # 把 raw_query 解析为 topic / hard_constraints / semantic_requirements / evidence_requirements
            # 硬过滤优先级: API 输入 > raw_query 提取
            external_filters = HardConstraint(
                year_min=year_min,
                year_max=year_max,
                venues=venues or [],
                author=author,
                language=language,
            )
            requirement = self.requirement_parser.parse(raw_query, external_filters)

            # 落表 search_intent（保留 intent_type 兼容性）
            self.db.add(SearchIntent(
                session_id=session_id,
                intent_type=requirement.intent_type,
                description=json.dumps({
                    "topic": requirement.topic,
                    "semantic_reqs": [
                        {"description": sr.description, "keywords": sr.keywords}
                        for sr in requirement.semantic_requirements
                    ],
                    "evidence_reqs": [
                        {"requirement": er.requirement, "verify_sections": er.verify_sections}
                        for er in requirement.evidence_requirements
                    ],
                }),
                keywords=json.dumps(requirement.topic),
                confidence=requirement.confidence,
            ))
            self.db.flush()

            # ===== Step3: Query Context Retrieval =====
            # embedding 检索 Top-K 相关 Concept/Method/Topic 注入 QueryPlanner
            query_context = self.query_context_retriever.retrieve(
                workspace_id=workspace_id,
                query=raw_query,
            )

            # ===== Step3.5: Requirement Extraction（落表） =====
            hc = requirement.hard_constraints
            self.db.add(SearchRequirement(
                session_id=session_id,
                year_min=hc.year_min,
                year_max=hc.year_max,
                open_access_only=open_access_only,
            ))
            self.db.flush()

            # 构造 SearchFilters 基础模板（top_k 每轮动态覆盖）
            base_filters = SearchFilters(
                workspace_id=workspace_id,
                year_min=hc.year_min,
                year_max=hc.year_max,
                venues=hc.venues or None,
                author=hc.author,
                language=hc.language,
                min_influential_citations=min_influential_citations,
                open_access_only=open_access_only,
                top_k=10,  # 占位值，每轮 route 前覆盖
            )

            # ==================== ROUND1 ====================
            session.status = "fetching"
            self.db.flush()

            # Step4a: ROUND1 Query 生成（temperature=0.2）
            planned_queries_r1 = self.query_planner.generate_round1(
                raw_query=raw_query,
                requirement=requirement,
                query_context=query_context,
            )
            if not planned_queries_r1:
                logger.warning("ROUND1 QueryPlanner 返回空，使用兜底 query")
                planned_queries_r1 = [PlannedQuery(
                    query_text=raw_query.strip(),
                    query_type="semantic",
                    weight=1.0,
                )]

            # ===== 日志点2: 输入侧记录（requirement + query_context + ROUND1 queries）=====
            slog.record_input(
                requirement=requirement,
                query_context=query_context,
                planned_queries_r1=planned_queries_r1,
            )

            # 累计跨轮次数据结构
            used_queries: list[str] = []
            query_id_map: dict[str, int] = {}
            paper_id_to_candidate_id: dict[int, int] = {}
            total_stats = {"call_count": 0, "provider_count": 0, "raw_candidate_count": 0}
            round_count = 1
            round2_triggered = False

            # 落表 ROUND1 search_query
            for pq in planned_queries_r1:
                sq = SearchQuery(
                    session_id=session_id,
                    query_text=pq.query_text,
                    provider="all",
                    status="pending",
                )
                self.db.add(sq)
                self.db.flush()
                query_id_map[pq.query_text] = sq.id
                used_queries.append(pq.query_text)

            # Step4b: ROUND1 检索（限定 providers + 按平台 top_k）
            # filters_r1.top_k 作为兜底（取各平台最大值），实际由 per_provider_top_k 按平台覆盖
            _r1_max_top_k = max(self._ROUND1_TOP_K_PER_SOURCE.values())
            filters_r1 = base_filters.model_copy(update={"top_k": _r1_max_top_k})
            candidates_r1, stats_r1 = await self.router.route(
                queries=planned_queries_r1,
                filters=filters_r1,
                enabled_providers=self._ROUND1_PROVIDERS,
                session_id=session_id,
                per_provider_top_k=self._ROUND1_TOP_K_PER_SOURCE,
            )
            total_stats["call_count"] += stats_r1.get("call_count", 0)
            total_stats["provider_count"] = stats_r1.get("provider_count", 0)
            total_stats["raw_candidate_count"] += len(candidates_r1)

            # Step5: CanonicalResolver.merge — 首次填充 seen_ids
            canonicals_r1 = self.canonical.merge(candidates_r1)

            # Step6: MetadataFilter 兜底
            passed_r1: list[CanonicalResult] = [
                c for c in canonicals_r1 if self._passes_filters(c, filters_r1)
            ]
            total_canonical_count = len(canonicals_r1)
            all_passed_count = len(passed_r1)

            # ============ 检查点 1: 通过硬过滤数量 ============
            if len(passed_r1) == 0:
                # 不自动扩容，返回空结果提示用户放宽约束
                logger.info(
                    "检查点 1 触发: session_id=%s, 候选 %d 篇经硬过滤后全部被阻",
                    session_id, total_canonical_count,
                )
                # ===== 日志点3a: 记录 ROUND1 + checkpoint1_blocked =====
                # 没有 AbstractJudge，verdict 都记 0
                slog.record_round(
                    round_num=1,
                    per_query_platform_counts=self._aggregate_platform_counts(candidates_r1),
                    raw_candidate_count=len(candidates_r1),
                    canonical_count=len(canonicals_r1),
                    passed_filter_count=0,
                    verdict_counts=self._verdict_counts({}),
                )
                slog.record_checkpoint(checkpoint1_blocked=True, checkpoint2_trigger_round2=False)
                # 输出侧：记录空 Top-K（无 Ranking）
                slog.record_output(
                    top_k_ranked=[],
                    final_total_latency_ms=int((time.perf_counter() - t_start) * 1000),
                    round_count=round_count,
                    round2_triggered=round2_triggered,
                )
                slog.flush()
                return self._finish_empty(
                    session=session, session_id=session_id,
                    requirement=requirement, t_start=t_start,
                    total_stats=total_stats,
                    canonical_count=total_canonical_count,
                    blocked_count=total_canonical_count,
                    round_count=round_count,
                )

            # 入库 ROUND1 passed canonicals
            for c in passed_r1:
                paper_id = self._upsert_paper(c)
                cand = SearchCandidate(
                    session_id=session_id,
                    query_id=query_id_map.get(used_queries[0], 0) if used_queries else 0,
                    paper_id=paper_id,
                    provider=c.primary_source,
                    provider_paper_id=(c.canonical_doi or c.canonical_arxiv_id or c.canonical_title or "")[:128],
                    title_snapshot=c.canonical_title,
                    raw_payload=json.dumps({
                        "doi": c.canonical_doi,
                        "arxiv_id": c.canonical_arxiv_id,
                        "venue": c.canonical_venue_name,
                        "providers": [p[0] for p in c.source_tuples],
                    }),
                    passed_filter=True,
                    filter_reason=None,
                )
                self.db.add(cand)
                self.db.flush()
                paper_id_to_candidate_id[paper_id] = cand.id

            # Step7: AbstractJudge ROUND1
            self.db.flush()
            session.status = "judging"
            self.db.flush()

            abstract_judge = AbstractJudge()
            judgements_r1 = self._judge_and_persist(
                canonicals=passed_r1, raw_query=raw_query,
                requirement=requirement,
                paper_id_to_candidate_id=paper_id_to_candidate_id,
                abstract_judge=abstract_judge,
                session_id=session_id,
            )

            # 统计 ROUND1 verdict
            relevant_count = sum(
                1 for j in judgements_r1.values() if j["verdict"] == VERDICT_RELEVANT
            )
            needs_fulltext_count = sum(
                1 for j in judgements_r1.values() if j["verdict"] == VERDICT_NEEDS_FULLTEXT
            )

            # ===== 日志点3b: ROUND1 process + 检查点1通过 =====
            slog.record_round(
                round_num=1,
                per_query_platform_counts=self._aggregate_platform_counts(candidates_r1),
                raw_candidate_count=len(candidates_r1),
                canonical_count=len(canonicals_r1),
                passed_filter_count=len(passed_r1),
                verdict_counts=self._verdict_counts(judgements_r1),
            )
            slog.record_checkpoint(checkpoint1_blocked=False)

            # ============ 检查点 2: RELEVANT + NEEDS_FULLTEXT 数量 ============
            relevant_plus = relevant_count + needs_fulltext_count
            should_trigger_round2 = relevant_plus < self._ROUND2_TRIGGER_THRESHOLD

            # 累计 judgements（ROUND2 若触发会继续追加）
            all_judgements: dict[int, dict] = dict(judgements_r1)
            all_canonicals: list[CanonicalResult] = list(passed_r1)
            all_planned_queries: list[PlannedQuery] = list(planned_queries_r1)

            if should_trigger_round2:
                # ==================== ROUND2 扩容检索 ====================
                round_count = 2
                round2_triggered = True
                logger.info(
                    "触发第二轮扩容检索: session_id=%s, "
                    "ROUND1 RELEVANT=%d NEEDS_FULLTEXT=%d 合计=%d < 阈值=%d",
                    session_id, relevant_count, needs_fulltext_count,
                    relevant_plus, self._ROUND2_TRIGGER_THRESHOLD,
                )

                # ===== 日志点4a: 检查点2触发第二轮 =====
                slog.record_checkpoint(checkpoint2_trigger_round2=True)

                # Step3.5-1/2: 提取 positive/negative snippets + used_queries（已累计）
                positive_snippets, negative_snippets = self._build_round2_inputs(
                    passed_canonicals=passed_r1,
                    judgements=judgements_r1,
                    max_snippets=2,
                )

                # Step4c: ROUND2 Query 生成（gap analysis, temperature=0.7）
                planned_queries_r2 = self.query_planner.generate_round2(
                    raw_query=raw_query,
                    used_queries=used_queries,
                    positive_snippets=positive_snippets,
                    negative_snippets=negative_snippets,
                )
                if not planned_queries_r2:
                    # 兜底：简单扩展
                    planned_queries_r2 = [
                        PlannedQuery(query_text=f"{raw_query} survey", query_type="semantic", weight=0.9),
                    ]

                # ===== 日志点4b: ROUND2 queries 写入输入侧 =====
                slog.record_planned_queries_round2(planned_queries_r2)

                # 落表 ROUND2 search_query
                for pq in planned_queries_r2:
                    sq = SearchQuery(
                        session_id=session_id,
                        query_text=pq.query_text,
                        provider="all",
                        status="pending",
                    )
                    self.db.add(sq)
                    self.db.flush()
                    query_id_map[pq.query_text] = sq.id
                    used_queries.append(pq.query_text)

                # Step4d: ROUND2 检索（扩展 providers + 按平台 top_k）
                _r2_max_top_k = max(self._ROUND2_TOP_K_PER_SOURCE.values())
                filters_r2 = base_filters.model_copy(
                    update={"top_k": _r2_max_top_k}
                )
                candidates_r2, stats_r2 = await self.router.route(
                    queries=planned_queries_r2,
                    filters=filters_r2,
                    enabled_providers=self._ROUND2_PROVIDERS,
                    session_id=session_id,
                    per_provider_top_k=self._ROUND2_TOP_K_PER_SOURCE,
                )
                total_stats["call_count"] += stats_r2.get("call_count", 0)
                total_stats["provider_count"] = stats_r2.get("provider_count", 0)
                total_stats["raw_candidate_count"] += len(candidates_r2)

                # Step5b: CanonicalResolver.merge — seen_ids 跨轮去重自动生效
                canonicals_r2_new = self.canonical.merge(candidates_r2)

                # Step6b: MetadataFilter 兜底
                passed_r2: list[CanonicalResult] = [
                    c for c in canonicals_r2_new if self._passes_filters(c, filters_r2)
                ]
                total_canonical_count += len(canonicals_r2_new)
                all_passed_count += len(passed_r2)

                # 入库 ROUND2 passed canonicals
                for c in passed_r2:
                    paper_id = self._upsert_paper(c)
                    cand = SearchCandidate(
                        session_id=session_id,
                        query_id=query_id_map.get(used_queries[-1], 0) if used_queries else 0,
                        paper_id=paper_id,
                        provider=c.primary_source,
                        provider_paper_id=(
                            c.canonical_doi or c.canonical_arxiv_id or c.canonical_title or ""
                        )[:128],
                        title_snapshot=c.canonical_title,
                        raw_payload=json.dumps({
                            "doi": c.canonical_doi,
                            "arxiv_id": c.canonical_arxiv_id,
                            "venue": c.canonical_venue_name,
                            "providers": [p[0] for p in c.source_tuples],
                        }),
                        passed_filter=True,
                        filter_reason=None,
                    )
                    self.db.add(cand)
                    self.db.flush()
                    paper_id_to_candidate_id[paper_id] = cand.id

                self.db.flush()

                # Step7b: AbstractJudge ROUND2 新论文
                judgements_r2 = self._judge_and_persist(
                    canonicals=passed_r2, raw_query=raw_query,
                    requirement=requirement,
                    paper_id_to_candidate_id=paper_id_to_candidate_id,
                    abstract_judge=abstract_judge,
                    session_id=session_id,
                )

                # ===== 日志点4c: ROUND2 process 记录 =====
                slog.record_round(
                    round_num=2,
                    per_query_platform_counts=self._aggregate_platform_counts(candidates_r2),
                    raw_candidate_count=len(candidates_r2),
                    canonical_count=len(canonicals_r2_new),
                    passed_filter_count=len(passed_r2),
                    verdict_counts=self._verdict_counts(judgements_r2),
                )

                all_judgements.update(judgements_r2)
                all_canonicals = passed_r1 + passed_r2
                all_planned_queries = planned_queries_r1 + planned_queries_r2
            else:
                # 不触发 ROUND2，补齐 checkpoint2=False
                slog.record_checkpoint(checkpoint2_trigger_round2=False)

            # ==================== Ranking + 输出 ====================
            session.status = "ranking"
            self.db.flush()

            # 统计所有 verdict
            verdict_counts = {
                VERDICT_RELEVANT: 0, VERDICT_NEEDS_FULLTEXT: 0, VERDICT_IRRELEVANT: 0,
            }
            for j in all_judgements.values():
                verdict_counts[j["verdict"]] = verdict_counts.get(j["verdict"], 0) + 1

            # RankingService 内部对 IRRELEVANT 直接给极低负分 -1.0 强制排在末尾
            request = SearchRequest(
                raw_query=raw_query,
                planned_queries=all_planned_queries,
                filters=base_filters,
                top_k=top_k,
                user_id=user_id,
                workspace_id=workspace_id,
            )
            ranked = self.ranking.rank(
                all_canonicals, request=request, judgements=all_judgements
            )

            # 取 Top-K
            top_k_ranked = ranked[:top_k]

            # ===== deep_verify 异步调度（统一延迟到所有轮次结束后）=====
            # 设计决策：不提前在 ROUND1 结束时 enqueue（即使已有 NEEDS_FULLTEXT 论文且触发 ROUND2）。
            # 原因：
            #   1. 首屏响应仍需等 ROUND2 结束 + 合并 Ranking 才出，用户看不到任何提速；
            #   2. ROUND1 的 NEEDS_FULLTEXT 论文，在合并 Ranking 后**可能被挤出最终 Top-K**，
            #      提前 enqueue 会白白跑一遍 PDF 解析 + chunk 向量检索 + LLM EvidenceJudge
            #      （对大论文成本很高）；
            #   3. 两次 enqueue 同一 session，worker 侧要额外处理幂等、重复 session 竞争等。
            # 所以策略是：「所有轮次结束 → 合并 Ranking → 最终 Top-K 的 NEEDS_FULLTEXT
            #            → 一次批量 enqueue」，零浪费、流程简单。
            #
            # 执行顺序约束：先 commit DB（确保 ranking_result、is_verifying 已持久化），
            # 再 enqueue。否则 worker 消费时可能读到"未提交的 ranking_result"，
            # 导致 is_verifying 判断不一致、deep_verify 跑空。
            needs_fulltext_paper_ids_set: set[int] = set()
            for rp in top_k_ranked:
                if rp.abstract_verdict == VERDICT_NEEDS_FULLTEXT and rp.canonical.paper_id:
                    needs_fulltext_paper_ids_set.add(rp.canonical.paper_id)
            needs_fulltext_paper_ids: list[int] = list(needs_fulltext_paper_ids_set)

            # 落表 ranking_result
            for rp in top_k_ranked:
                paper_id = rp.canonical.paper_id or self._upsert_paper(rp.canonical)
                is_verifying = (
                    rp.abstract_verdict == VERDICT_NEEDS_FULLTEXT
                    and paper_id in needs_fulltext_paper_ids_set
                )
                rp.is_verifying = is_verifying
                self.db.add(RankingResult(
                    session_id=session_id,
                    paper_id=paper_id,
                    rank=rp.rank,
                    semantic_score=rp.semantic_score,
                    venue_score=rp.venue_score,
                    freshness_score=rp.freshness_score,
                    preference_score=rp.preference_score,
                    citation_score=rp.citation_score,
                    influential_score=rp.influential_score,
                    final_score=rp.final_score,
                    abstract_verdict=rp.abstract_verdict,
                    abstract_explanation=rp.abstract_explanation,
                    abstract_shortcomings=(
                        json.dumps(rp.abstract_shortcomings, ensure_ascii=False)
                        if rp.abstract_shortcomings else None
                    ),
                    is_verifying=is_verifying,
                ))

            # 先结束 session 并 COMMIT（enqueue 前必须持久化 ranking_result）
            t_end = time.perf_counter()
            session.status = "done"
            session.total_latency_ms = int((t_end - t_start) * 1000)
            session.finished_at = datetime.now(timezone.utc)
            session.error_message = None

            # ===== 日志点5-1: 先写 output.top_k_papers（需要先写 output，enqueue 时才能根据 paper_id 取 title）=====
            try:
                slog.record_output(
                    top_k_ranked=top_k_ranked,
                    final_total_latency_ms=int(session.total_latency_ms or 0),
                    round_count=round_count,
                    round2_triggered=round2_triggered,
                )
            except Exception as exc:
                logger.warning("SearchLogger record_output 失败: %s", exc)

            self.db.commit()

            # 统一 enqueue deep_verify（commit 之后！保证 worker 能读到最新 ranking_result）
            # Worker 异步批量跑 EvidenceWorkflow，完成后更新 is_verifying=False + session.status=verification_done
            # —— enqueue 本身只写 Redis/asyncio.Queue，不阻塞主流程。
            if needs_fulltext_paper_ids:
                try:
                    from app.tasks.worker import enqueue
                    enqueue(
                        "deep_verify",
                        session_id=session_id,
                        paper_ids=needs_fulltext_paper_ids,
                    )
                    logger.info(
                        "已 enqueue deep_verify: session_id=%s, paper_ids=%s",
                        session_id, needs_fulltext_paper_ids,
                    )
                    # ===== 日志点5-2: enqueue 成功 =====
                    try:
                        slog.record_deep_verify_enqueue(
                            paper_ids=needs_fulltext_paper_ids,
                            need_fulltext_count=len(needs_fulltext_paper_ids),
                            verdict_count_total=verdict_counts,
                            session_id=session_id,
                        )
                    except Exception as log_exc:
                        logger.warning("SearchLogger record_deep_verify_enqueue 失败: %s", log_exc)
                except Exception as exc:
                    # enqueue 失败不影响主流程，用户仍可手动调 POST /search/{id}/deep
                    logger.warning("enqueue deep_verify 失败（不影响主流程）: %s", exc)
                    # ===== 日志点5-2 失败分支: enqueue 失败也要记 =====
                    try:
                        slog.record_deep_verify_enqueue_failed(
                            paper_ids=needs_fulltext_paper_ids,
                            session_id=session_id,
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    except Exception as log_exc:
                        logger.warning("SearchLogger record_deep_verify_enqueue_failed 失败: %s", log_exc)
            else:
                # 无 NEEDS_FULLTEXT: 显式记 not_needed（让日志 output.deep_verify.status = not_needed）
                try:
                    slog.record_deep_verify_enqueue(
                        paper_ids=[],
                        need_fulltext_count=0,
                        verdict_count_total=verdict_counts,
                        session_id=session_id,
                    )
                except Exception as log_exc:
                    logger.warning("SearchLogger record_deep_verify_enqueue(空) 失败: %s", log_exc)

            # ===== 返回响应 =====
            paper_items = [self._to_paper_item(rp) for rp in top_k_ranked]
            stats_item = SearchStatsItem(
                session_id=session_id,
                status=session.status,
                intent_type=requirement.intent_type,
                query_count=len(used_queries),
                provider_count=total_stats["provider_count"],
                call_count=total_stats["call_count"],
                raw_candidate_count=total_stats["raw_candidate_count"],
                canonical_count=total_canonical_count,
                passed_filter_count=all_passed_count,
                judged_yes_count=verdict_counts.get(VERDICT_RELEVANT, 0),
                judged_unknown_count=verdict_counts.get(VERDICT_NEEDS_FULLTEXT, 0),
                final_result_count=len(top_k_ranked),
                total_latency_ms=session.total_latency_ms,
                round_count=round_count,
                round2_triggered=round2_triggered,
            )

            # ===== 日志点5-3: flush JSON 落盘（把 enqueue / 失败 / 空三种情况一起写入）=====
            try:
                slog.flush()
            except Exception as exc:
                # 日志写入失败不影响主流程
                logger.warning("SearchLogger flush 落盘失败: %s", exc)

            return SearchResponseItem(session=stats_item, results=paper_items)

        except Exception as exc:
            # 失败：标记 session 失败 + 回滚未提交变更
            self.db.rollback()

            # ===== 日志异常分支：把已有的信息落盘，便于事后排错 =====
            try:
                # 输出侧：用错误 + 空 Top-K 兜底
                slog.output["error"] = {
                    "type": type(exc).__name__,
                    "message": str(exc)[:500],
                }
                slog.record_output(
                    top_k_ranked=[],
                    final_total_latency_ms=int((time.perf_counter() - t_start) * 1000),
                    round_count=1,  # 失败时保守记 1
                    round2_triggered=round2_triggered if 'round2_triggered' in locals() else False,
                )
                slog.flush()
            except Exception as log_exc:
                logger.warning("SearchLogger 异常分支落盘失败: %s", log_exc)

            try:
                fail_sess = SearchSession(
                    user_id=user_id,
                    workspace_id=workspace_id,
                    raw_query=raw_query,
                    top_k=top_k,
                    status="failed",
                    error_message=str(exc)[:500],
                )
                self.db.add(fail_sess)
                self.db.commit()
            except Exception:
                pass
            raise

    # ==================== 内部工具 ====================

    @staticmethod
    def _aggregate_platform_counts(candidates: list) -> dict[str, dict[str, int]]:
        """
        从返回的 PaperCandidate 列表统计「每 query × 每 provider 的候选数量」。

        规则:
            - 每个 PaperCandidate.extra["query_weights"] 里已经由 SourceRouter 写入了
              形如 [{"query": text, "provider": pname}] 的记录，
              一 candidate 可能被多次（被多个 query × provider 命中时出现的重复源），
              每条 query_weights 都计 1 篇返回量。

        输入: List[PaperCandidate]。
        输出: {query_text: {provider_name: count}}。

        调用位置: ROUND1/ROUND2 route() 调用后，用于 SearchLogger.record_round 写入。
        数据库: 无。
        """
        counts: dict[str, dict[str, int]] = {}
        for cand in candidates:
            qws = (cand.extra or {}).get("query_weights") or []
            for qw in qws:
                q = qw.get("query") or ""
                p = qw.get("provider") or cand.source_provider or "unknown"
                if q not in counts:
                    counts[q] = {}
                counts[q][p] = counts[q].get(p, 0) + 1
        return counts

    @staticmethod
    def _verdict_counts(judgements: dict[int, dict]) -> dict[str, int]:
        """统计 judgements dict 的 verdict 类别计数，缺省补 0。"""
        d = {VERDICT_RELEVANT: 0, VERDICT_NEEDS_FULLTEXT: 0, VERDICT_IRRELEVANT: 0}
        for j in judgements.values():
            v = j.get("verdict", VERDICT_IRRELEVANT)
            d[v] = d.get(v, 0) + 1
        return d

    def _judge_and_persist(
        self,
        *,
        canonicals: list[CanonicalResult],
        raw_query: str,
        requirement,
        paper_id_to_candidate_id: dict[int, int],
        abstract_judge: AbstractJudge,
        session_id: int,
    ) -> dict[int, dict]:
        """
        批量执行 AbstractJudge 并落表 abstract_judgement。

        输入:
            canonicals: 本轮 passed 的 CanonicalResult 列表。
            raw_query: 用户原始查询。
            requirement: ResearchRequirement。
            paper_id_to_candidate_id: paper_id → search_candidate.id 映射。
            abstract_judge: 已创建的 AbstractJudge 实例（跨轮复用，减少初始化开销）。
            session_id: 当前 search_session.id（落表 abstract_judgement 需要）。

        输出:
            dict[paper_id, judgement_dict]，judgement_dict 含 verdict/score/explanation/shortcomings。

        数据库:
            读: paper（取标题/摘要补全 AbstractJudge 输入）。
            写: abstract_judgement（每篇判文一条）。
        """
        judgements: dict[int, dict] = {}
        for c in canonicals:
            paper_id = c.paper_id
            if paper_id is None:
                continue
            paper = self.db.execute(
                select(Paper).where(Paper.id == paper_id)
            ).scalar_one_or_none()

            judgement = abstract_judge.judge(
                query=raw_query,
                semantic_requirements=requirement.semantic_requirements,
                paper_title=paper.title if paper else c.canonical_title,
                paper_abstract=paper.abstract if paper else c.canonical_abstract,
            )
            judgements[paper_id] = judgement

            # 落表 abstract_judgement
            cand_id = paper_id_to_candidate_id.get(paper_id)
            if cand_id is not None:
                _aj = AbstractJudgement(
                    candidate_id=cand_id,
                    session_id=session_id,
                    verdict=judgement["verdict"],
                    score=judgement["score"],
                    explanation=judgement["explanation"],
                    shortcomings=(
                        json.dumps(judgement["shortcomings"], ensure_ascii=False)
                        if judgement["shortcomings"] is not None else None
                    ),
                )
                # 防御性断言：shortcomings 必须是 str/None，禁止 list/dict 直接入库
                assert _aj.shortcomings is None or isinstance(_aj.shortcomings, str), (
                    f"AbstractJudgement.shortcomings 未序列化: "
                    f"type={type(_aj.shortcomings)} val={_aj.shortcomings!r}"
                )
                self.db.add(_aj)
        self.db.flush()
        return judgements

    def _build_round2_inputs(
        self,
        *,
        passed_canonicals: list[CanonicalResult],
        judgements: dict[int, dict],
        max_snippets: int = 2,
    ) -> tuple[list[str], list[str]]:
        """
        从 ROUND1 结果中提取 positive/negative snippets 供 ROUND2 prompt 使用。

        逻辑:
            positive_snippets: RELEVANT + NEEDS_FULLTEXT 的论文摘要，取 score 最高的前 max_snippets 篇。
            negative_snippets: IRRELEVANT 的论文摘要，取 score 最低的前 max_snippets 篇。
            用摘要前 300 字防止 Token 溢出。

        输入:
            passed_canonicals: ROUND1 passed 的 CanonicalResult 列表。
            judgements: ROUND1 的 judgement 结果 dict。
            max_snippets: 每类最多取几篇。

        输出: (positive_snippets, negative_snippets)，各为 list[str]。

        数据库: 无。
        """
        # 按 paper_id 建 canonical 索引
        paper_id_to_canonical: dict[int, CanonicalResult] = {}
        for c in passed_canonicals:
            if c.paper_id is not None:
                paper_id_to_canonical[c.paper_id] = c

        positives: list[tuple[float, str]] = []  # (score, snippet)
        negatives: list[tuple[float, str]] = []

        for paper_id, j in judgements.items():
            canonical = paper_id_to_canonical.get(paper_id)
            if canonical is None:
                continue
            abstract = canonical.canonical_abstract or ""
            snippet = f"[{canonical.canonical_title}] {abstract[:300]}"
            score = j.get("score", 0.5)
            verdict = j.get("verdict", VERDICT_IRRELEVANT)

            if verdict in (VERDICT_RELEVANT, VERDICT_NEEDS_FULLTEXT):
                positives.append((score, snippet))
            else:
                negatives.append((score, snippet))

        # positive 按 score 降序，negative 按 score 升序
        positives.sort(key=lambda x: -x[0])
        negatives.sort(key=lambda x: x[0])

        return [s for _, s in positives[:max_snippets]], [s for _, s in negatives[:max_snippets]]

    def _finish_empty(
        self,
        *,
        session,
        session_id: int,
        requirement,
        t_start: float,
        total_stats: dict,
        canonical_count: int,
        blocked_count: int,
        round_count: int,
    ) -> SearchResponseItem:
        """
        检查点 1 触发：硬过滤后数量 == 0，返回空结果。

        含义:
            用户设置的硬约束（年份/期刊/作者）太强，所有候选都被过滤掉了。
            系统不自动扩容，把 blocked_count 写入 session.error_message 供前端展示，
            提示用户"有 X 篇论文因硬约束被过滤，是否放宽条件"。

        输入:
            session: SearchSession ORM 对象。
            session_id: 会话 ID。
            requirement: ResearchRequirement。
            t_start: run() 起始时间戳。
            total_stats: 累计统计。
            canonical_count: 检索到的候选总数。
            blocked_count: 被硬过滤掉的数量（= canonical_count）。
            round_count: 实际执行的检索轮数。

        输出: SearchResponseItem(results=[])。

        数据库: 更新 session.status + session.error_message。
        """
        t_end = time.perf_counter()
        session.status = "done"
        session.total_latency_ms = int((t_end - t_start) * 1000)
        session.finished_at = datetime.now(timezone.utc)
        session.error_message = (
            f"硬过滤阻断: 共检索到 {canonical_count} 篇候选，"
            f"{blocked_count} 篇因年份/期刊/作者约束被过滤，"
            f"0 篇通过。建议放宽硬约束后重试。"
        )
        self.db.commit()

        stats_item = SearchStatsItem(
            session_id=session_id,
            status=session.status,
            intent_type=requirement.intent_type,
            query_count=0,
            provider_count=total_stats["provider_count"],
            call_count=total_stats["call_count"],
            raw_candidate_count=total_stats["raw_candidate_count"],
            canonical_count=canonical_count,
            passed_filter_count=0,
            judged_yes_count=0,
            judged_unknown_count=0,
            final_result_count=0,
            total_latency_ms=session.total_latency_ms,
            round_count=round_count,
            round2_triggered=False,
        )
        return SearchResponseItem(session=stats_item, results=[])

    def _passes_filters(self, c: CanonicalResult, f: SearchFilters) -> bool:
        """Canonical 层面二次硬过滤兜底。"""
        if f.year_min is not None and c.canonical_year is not None and c.canonical_year < f.year_min:
            return False
        if f.year_max is not None and c.canonical_year is not None and c.canonical_year > f.year_max:
            return False
        if f.language and c.canonical_language and c.canonical_language != f.language:
            return False
        if f.min_citations is not None:
            if c.canonical_citations is None or c.canonical_citations < f.min_citations:
                return False
        if f.min_influential_citations is not None:
            if c.canonical_influential_citations is None or c.canonical_influential_citations < f.min_influential_citations:
                return False
        if f.open_access_only and not c.canonical_open_access:
            return False
        if f.venues:
            lset = {v.lower() for v in f.venues}
            if c.canonical_venue_name and c.canonical_venue_name.lower() not in lset:
                return False
        if f.publication_types:
            if c.canonical_venue_type and c.canonical_venue_type not in f.publication_types:
                return False
        return True

    def _upsert_paper(self, c: CanonicalResult) -> int:
        """把 CanonicalResult 入库为 Paper + PaperSourceRecord，返回 paper_id。

        数据库:
            读: paper（按 DOI/title 查重）。
            写: paper INSERT（如新）、paper_source_record INSERT。
        """
        # 查重
        existing = None
        if c.canonical_doi:
            existing = self.db.execute(
                select(Paper).where(Paper.doi == c.canonical_doi)
            ).scalar_one_or_none()

        if not existing and c.canonical_title:
            existing = self.db.execute(
                select(Paper).where(Paper.title == c.canonical_title)
            ).scalar_one_or_none()

        if existing is not None:
            # 更新引用数（取最大值）
            if c.canonical_citations and (existing.citations is None or c.canonical_citations > existing.citations):
                existing.citations = c.canonical_citations
            if c.canonical_influential_citations and (
                existing.influential_citations is None
                or c.canonical_influential_citations > existing.influential_citations
            ):
                existing.influential_citations = c.canonical_influential_citations
            paper_id = existing.id
        else:
            # 新增
            paper = Paper(
                title=c.canonical_title or "Unknown",
                abstract=c.canonical_abstract,
                year=c.canonical_year,
                doi=c.canonical_doi,
                arxiv_id=c.canonical_arxiv_id,
                citations=c.canonical_citations,
                influential_citations=c.canonical_influential_citations,
                language=c.canonical_language or "en",
            )
            self.db.add(paper)
            self.db.flush()
            paper_id = paper.id

        # 写 paper_source_record（多来源都记一份）
        # 本地 seen 集合：autoflush=False 时同事务内未 flush 的 add 对 SELECT 不可见，
        # 用内存去重兜底，防止 source_tuples 残留重复导致重复 INSERT。
        seen_local: set[tuple[str, str]] = set()
        for src_provider, src_paper_id in c.source_tuples:
            key = (src_provider, src_paper_id)
            if key in seen_local:
                continue
            seen_local.add(key)
            # 查重
            existing_src = self.db.execute(
                select(PaperSourceRecord).where(
                    PaperSourceRecord.provider == src_provider,
                    PaperSourceRecord.provider_paper_id == src_paper_id,
                )
            ).scalar_one_or_none()
            if existing_src is not None:
                continue
            self.db.add(PaperSourceRecord(
                paper_id=paper_id,
                provider=src_provider,
                provider_paper_id=src_paper_id,
                raw_payload=json.dumps({"title": c.canonical_title, "doi": c.canonical_doi}),
                source_url=c.canonical_source_url,
                fetched_at=datetime.now(timezone.utc),
            ))

        self.db.flush()
        # 回写 canonical.paper_id：Step10 与响应构造直接复用，避免重复 upsert。
        c.paper_id = paper_id
        return paper_id

    def _to_paper_item(self, rp: RankedPaper) -> PaperItem:
        """RankedPaper → PaperItem（HTTP 响应）。

        用户明确要求论文卡片必须含:
            - 相关性分析（relevance_analysis 来自 AbstractJudge.explanation）
            - ranking 总分（final_score）
            - 不足的地方（shortcomings 来自 AbstractJudge.shortcomings）
            - 是否正在精细验证（is_verifying）
            - verdict（符合/不符合/需原文判断）
        """
        c = rp.canonical
        return PaperItem(
            rank=rp.rank,
            paper_id=c.paper_id,
            title=c.canonical_title,
            abstract=c.canonical_abstract,
            year=c.canonical_year,
            doi=c.canonical_doi,
            venue_name=c.canonical_venue_name,
            citations=c.canonical_citations,
            influential_citations=c.canonical_influential_citations,
            open_access=c.canonical_open_access,
            pdf_url=c.canonical_pdf_url,
            source_url=c.canonical_source_url,
            semantic_score=rp.semantic_score,
            venue_score=rp.venue_score,
            freshness_score=rp.freshness_score,
            preference_score=rp.preference_score,
            citation_score=rp.citation_score,
            influential_score=rp.influential_score,
            final_score=rp.final_score,
            primary_source=c.primary_source,
            source_providers=[p[0] for p in c.source_tuples],
            # === AbstractJudge 产物 ===
            abstract_verdict=rp.abstract_verdict,
            relevance_analysis=rp.abstract_explanation,
            # RankedPaper.abstract_shortcomings 是 List[dict]，PaperItem.shortcomings 是 str
            shortcomings=(
                json.dumps(rp.abstract_shortcomings, ensure_ascii=False)
                if rp.abstract_shortcomings is not None and not isinstance(rp.abstract_shortcomings, str)
                else rp.abstract_shortcomings
            ),
            is_verifying=rp.is_verifying,
        )
