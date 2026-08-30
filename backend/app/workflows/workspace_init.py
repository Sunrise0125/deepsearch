"""
工作空间初始化工作流。

为什么存在:
    用户创建 Workspace 后触发本 Workflow，自动完成领域知识初始化：
        1. 根据 description 生成检索 query（当前用 mock，后续接 LLM）。
        2. 调用 SearchService 检索代表论文。
        3. 入库论文（Paper + PaperSourceRecord）。
        4. 抽取 Concept / Method / Topic（当前 mock，后续接 KnowledgeExtractor LLM）。
        5. 构建论文级检索索引（paper_search_profile，含 workspace_ids + 预计算向量）。
        6. 收藏代表论文到 workspace_library。
        7. 生成 knowledge_snapshot。
        8. 更新 workspace.status='active'。

为什么在抽取知识后构建索引:
    ProfileBuilder 需要读取 workspace_concept / workspace_topic 来填充
    paper_search_profile.domain_tags / research_topics，让 LocalProvider
    的三通道（Metadata / BM25 / Vector）能用论文级预计算向量 + workspace_ids
    做领域过滤快速候选召回，而不是实时 embed 或扫 chunk 表。

调用流程:
    WorkspaceService.create → tasks.jobs.workspace_init_job → WorkspaceInitWorkflow.run
    失败可重放：保持 status='initializing'，后续可手动重跑。

数据库:
    读: workspace（取 description）、workspace_concept / workspace_topic（ProfileBuilder 读领域标签）
    写: paper / paper_source_record / workspace_concept / workspace_method /
        workspace_topic / workspace_paper_relation / paper_search_profile /
        workspace_library / knowledge_snapshot / workspace UPDATE status
"""

import json
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.knowledge_extractor import KnowledgeExtractor
from app.models.knowledge import (
    KnowledgeSnapshot,
    WorkspaceConcept,
    WorkspaceMethod,
    WorkspacePaperRelation,
    WorkspaceTopic,
)
from app.models.paper import Paper, PaperSourceRecord
from app.models.workspace import Workspace, WorkspaceLibrary
from app.rag.profile_builder import ProfileBuilder
from app.retrieval.schemas import PlannedQuery, SearchFilters
from app.services.search_service import SearchService


class WorkspaceInitWorkflow:
    """工作空间初始化工作流。"""

    def __init__(self, db: Session):
        self.db = db

    async def run(self, workspace_id: int) -> bool:
        """
        执行工作空间初始化。

        输入: workspace_id
        输出: True 成功，False 失败。

        调用流程:
            Step1: 读取 workspace.description
            Step2: 生成初始化 query（mock LLM）
            Step3: 调用 SearchService 检索
            Step4: 入库论文
            Step5: 抽取知识（mock LLM）
            Step5.5: 构建论文级检索索引（paper_search_profile）
            Step6: 收藏代表论文
            Step7: 生成快照
            Step8: 更新 workspace.status='active'
        """
        # Step1: 读取 workspace
        ws = self.db.execute(
            select(Workspace).where(Workspace.id == workspace_id)
        ).scalar_one_or_none()

        if ws is None:
            print(f"[WorkspaceInit] workspace {workspace_id} 不存在")
            return False

        try:
            # Step2: 生成初始化 query（当前 mock：description 原样 + survey 关键词）
            planned = self._generate_initial_queries(ws.description)

            # Step3: 调用 SearchService 检索代表论文
            svc = SearchService(db=self.db)
            from app.retrieval.schemas import SearchRequest

            request = SearchService.build_request(
                raw_query=ws.description,
                planned_queries=planned,
                filters=SearchFilters(top_k=50),
                top_k=30,
            )
            response = await svc.search(request)

            # Step4: 入库论文
            paper_ids = self._upsert_papers(response.results)

            # Step5: 抽取知识（当前 mock：从论文标题提取关键词作为 Concept）
            concept_count = self._extract_knowledge_mock(workspace_id, response.results, paper_ids)

            # Step5.5: 构建论文级检索索引
            # 顺序很关键：必须在 Step5 之后，ProfileBuilder 才能读到 workspace_concept / workspace_topic
            indexed = self._build_search_profiles(workspace_id, paper_ids)
            print(f"[WorkspaceInit] workspace {workspace_id} 构建 {indexed} 条检索索引")

            # Step6: 收藏代表论文（Top 20）
            self._add_representative_papers(workspace_id, paper_ids[:20])

            # Step7: 生成快照
            self._create_snapshot(workspace_id, concept_count)

            # Step8: 更新 workspace 状态
            ws.status = "active"
            ws.knowledge_initialized = True
            ws.knowledge_initialized_at = datetime.now(timezone.utc)
            self.db.commit()

            print(f"[WorkspaceInit] workspace {workspace_id} 初始化完成，收录 {len(paper_ids)} 篇论文")
            return True

        except Exception as exc:
            print(f"[WorkspaceInit] workspace {workspace_id} 初始化失败: {exc}")
            # 保持 status='initializing'，记录错误供重放
            ws.status = "initializing"
            self.db.commit()
            return False

    # ==================== 内部方法 ====================

    def _generate_initial_queries(self, description: str) -> list[PlannedQuery]:
        """
        根据 description 生成初始化 query。

        当前: mock 实现，将 description 原样 + 添加 survey 关键词。
        后续: 替换为 LLM QueryPlanner。
        """
        desc = description.strip()
        return [
            PlannedQuery(query_text=desc, query_type="semantic", weight=1.0),
            PlannedQuery(query_text=f"{desc} survey", query_type="keyword", weight=0.7),
            PlannedQuery(query_text=f"{desc} method", query_type="keyword", weight=0.5),
        ]

    def _upsert_papers(self, ranked_results) -> list[int]:
        """
        将检索结果入库为 Paper + PaperSourceRecord。

        输入: SearchResponse.results (RankedPaper 列表)
        输出: 入库后的 paper_id 列表

        数据库:
            读: paper（DOI/title 查重）
            写: paper INSERT、paper_source_record INSERT
        """
        paper_ids = []
        for r in ranked_results:
            c = r.canonical

            # 查重：按 DOI 优先
            existing = None
            if c.canonical_doi:
                existing = self.db.execute(
                    select(Paper).where(Paper.doi == c.canonical_doi)
                ).scalar_one_or_none()

            if not existing and c.canonical_title:
                # 按 title 模糊查重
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
                paper_ids.append(existing.id)
            else:
                # 新增
                paper = Paper(
                    title=c.canonical_title or "Unknown",
                    abstract=c.canonical_abstract,
                    year=c.canonical_year,
                    doi=c.canonical_doi,
                    citations=c.canonical_citations,
                    influential_citations=c.canonical_influential_citations,
                    language=c.canonical_language or "en",
                )
                self.db.add(paper)
                self.db.flush()
                paper_ids.append(paper.id)

            # 写 source_record（跳过已存在的，避免唯一约束冲突）
            _pid = c.canonical_doi or c.canonical_title or str(paper_ids[-1])
            _prov = c.primary_source or "unknown"
            _existing_src = self.db.execute(
                select(PaperSourceRecord).where(
                    PaperSourceRecord.provider == _prov,
                    PaperSourceRecord.provider_paper_id == _pid,
                )
            ).scalar_one_or_none()
            if _existing_src is None:
                src = PaperSourceRecord(
                    paper_id=paper_ids[-1],
                    provider=_prov,
                    provider_paper_id=_pid,
                    raw_payload=json.dumps({"title": c.canonical_title}),
                    fetched_at=datetime.now(timezone.utc),
                )
                self.db.add(src)

        self.db.commit()
        return paper_ids

    def _extract_knowledge_mock(
        self, workspace_id: int, ranked_results, paper_ids: list[int]
    ) -> int:
        """
        从论文中抽取领域知识（调 KnowledgeExtractor Agent）。

        Agent 输出 concepts/methods/topics，本方法负责落表
        workspace_concept / workspace_method / workspace_topic +
        workspace_paper_relation。Agent 内部优先调 LLM，LLM 不可用时
        降级到 mock（标题分词 + len>4 过滤），故方法名保留 _mock 后缀。

        输入:
            workspace_id: 工作空间 ID。
            ranked_results: 检索召回的 RankedPaper 列表。
            paper_ids: 已入库的 paper_id 列表，与 ranked_results 同序。

        输出: int 新增 Concept 数量（用于 snapshot 统计）。

        调用流程:
            1. 把 ranked_results[:15] 转换为 Agent 输入 papers 列表。
            2. 调 KnowledgeExtractor.extract(papers) → dict。
            3. 遍历 dict 写 workspace_concept + workspace_paper_relation
               （幂等 UPSERT，沿用原逻辑）。
            4. 遍历 dict 写 workspace_method / workspace_topic
               （直接 INSERT，沿用原逻辑）。

        数据库:
            读: workspace_concept（按 workspace_id+name 查重）。
            写: workspace_concept / workspace_method / workspace_topic /
                workspace_paper_relation INSERT。
        """
        extractor = KnowledgeExtractor()

        # 构造 Agent 输入：papers 列表
        papers: list[dict] = []
        for i, r in enumerate(ranked_results[:15]):
            c = r.canonical
            papers.append({
                "paper_id": paper_ids[i] if i < len(paper_ids) else None,
                "title": c.canonical_title or "",
                "abstract": c.canonical_abstract or "",
                "keywords": [],
            })

        # 逐篇抽取知识卡片，合并 concepts
        all_concepts: list[dict] = []
        for paper in papers:
            card = extractor.extract_card(paper)
            pid = paper.get("paper_id")
            # extract_card 返回 concepts 为字符串列表，需转为 dict 格式
            for name in card.get("concepts", []):
                all_concepts.append({
                    "name": name,
                    "first_seen_paper_id": pid,
                    "importance": 0.5,
                })
        knowledge = {"concepts": all_concepts}

        # === 写 workspace_concept + workspace_paper_relation（幂等 UPSERT） ===
        # seen_in_batch 防止同一批次内重复概念名（多篇论文抽取同一概念时，
        # 第一次 add 未 flush，第二次 DB 查询仍返回 None，导致重复插入违反唯一约束）
        concepts_added = 0
        seen_in_batch: set[str] = set()
        for concept in knowledge.get("concepts", []):
            name = str(concept.get("name", "")).strip().lower()
            if not name:
                continue

            # 批内去重（优先于 DB 查询，避免未 flush 的 pending add 导致重复）
            if name in seen_in_batch:
                continue

            existing = self.db.execute(
                select(WorkspaceConcept).where(
                    WorkspaceConcept.workspace_id == workspace_id,
                    WorkspaceConcept.name == name,
                )
            ).scalar_one_or_none()
            if existing is not None:
                seen_in_batch.add(name)
                continue

            seen_in_batch.add(name)

            first_seen = concept.get("first_seen_paper_id")
            if first_seen is None:
                first_seen = paper_ids[0] if paper_ids else None

            importance = concept.get("importance", 0.5)
            try:
                importance = float(importance)
            except (TypeError, ValueError):
                importance = 0.5

            concept_row = WorkspaceConcept(
                workspace_id=workspace_id,
                name=name,
                description=str(concept.get("description", "")),
                importance=importance,
                first_seen_paper_id=first_seen,
            )
            self.db.add(concept_row)
            concepts_added += 1

            # 关联论文
            relation_paper_id = (
                first_seen if first_seen is not None
                else (paper_ids[-1] if paper_ids else 0)
            )
            self.db.add(WorkspacePaperRelation(
                workspace_id=workspace_id,
                paper_id=relation_paper_id,
                relation_type="concept",
                entity_id=0,  # flush 后回填
                strength=importance,
                source="domain_init",
            ))

        # === 写 workspace_method（直接 INSERT，沿用原逻辑） ===
        for method in knowledge.get("methods", []):
            name = str(method.get("name", "")).strip()
            if not name:
                continue
            method_row = WorkspaceMethod(
                workspace_id=workspace_id,
                name=name,
                description=str(method.get("description", "")),
            )
            self.db.add(method_row)

        # === 写 workspace_topic（直接 INSERT，沿用原逻辑） ===
        for topic in knowledge.get("topics", []):
            name = str(topic.get("name", "")).strip()
            if not name:
                continue
            topic_row = WorkspaceTopic(
                workspace_id=workspace_id,
                name=name,
                heat=len(ranked_results),
            )
            self.db.add(topic_row)

        self.db.commit()
        return concepts_added

    def _build_search_profiles(
        self, workspace_id: int, paper_ids: list[int]
    ) -> int:
        """
        为入库论文构建论文级检索索引（paper_search_profile）。

        为什么必须在此处构建:
            LocalProvider 的三通道（MetadataFilter / BM25 / VectorRetriever）
            优先走 paper_search_profile 的预计算向量和 search_text，并通过 workspace_ids
            做领域过滤。若不构建索引，本地检索会回退到 paper 表实时计算（慢且无领域过滤），
            失去 LocalProvider "查已算好的"优势。

        输入: workspace_id、入库后的 paper_id 列表。
        输出: 成功构建索引的论文数。

        调用流程:
            ProfileBuilder.build_batch(paper_ids, workspace_id)
            → 每条论文写/更新 paper_search_profile（含 title/abstract/keyword 向量、
              search_text、workspace_ids、domain_tags、research_topics）。

        数据库:
            读: workspace_concept / workspace_topic（ProfileBuilder 内部读，填充 domain_tags）。
            写: paper_search_profile INSERT/UPDATE。
        """
        if not paper_ids:
            return 0
        builder = ProfileBuilder(db=self.db)
        indexed = builder.build_batch(paper_ids, workspace_id)
        self.db.commit()
        return indexed

    def _add_representative_papers(self, workspace_id: int, paper_ids: list[int]):
        """
        收藏代表论文到 workspace_library。

        数据库:
            写: workspace_library INSERT（幂等）。
        """
        for pid in paper_ids:
            existing = self.db.execute(
                select(WorkspaceLibrary).where(
                    WorkspaceLibrary.workspace_id == workspace_id,
                    WorkspaceLibrary.paper_id == pid,
                )
            ).scalar_one_or_none()

            if existing is None:
                lib = WorkspaceLibrary(
                    workspace_id=workspace_id,
                    paper_id=pid,
                    source="domain_init",
                )
                self.db.add(lib)

        self.db.commit()

    def _create_snapshot(self, workspace_id: int, concept_count: int):
        """
        生成知识快照。

        数据库:
            写: knowledge_snapshot INSERT。
        """
        snapshot = KnowledgeSnapshot(
            workspace_id=workspace_id,
            snapshot_at=datetime.now(timezone.utc),
            payload=json.dumps({"status": "initial", "concepts": concept_count}),
            trigger="domain_init",
            concept_count=concept_count,
            method_count=1,
            topic_count=1,
        )
        self.db.add(snapshot)
        self.db.commit()
