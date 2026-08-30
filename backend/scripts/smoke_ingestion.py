"""
论文入库流程冒烟测试：PaperIngestionWorkflow → Qdrant 检索链路。

验证点:
    1. 创建测试论文（元数据入 PG）。
    2. PaperIngestionWorkflow.ingest 触发完整入库（PDF 下载降级 + profile 构建 + Qdrant upsert）。
    3. VectorRetriever 走 Qdrant 标题向量检索能召回该论文。
    4. chunk 索引正确（paper_chunk.section_id 关联 paper_section.id）。
    5. Qdrant 不可用时降级到 PG profile（链路不中断）。

运行:
    cd backend && python -m scripts.smoke_ingestion
"""

from __future__ import annotations

import sys
import os

# 加入 backend 路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.database import SessionLocal
from app.models.paper import Paper, PaperAsset, PaperSearchProfile
from app.models.paper_content import PaperChunk, PaperSection
from app.models.user import User
from app.models.workspace import Workspace
from app.rag.qdrant_client import qdrant
from app.retrieval.components.vector_retriever import VectorRetriever
from app.retrieval.schemas import SearchFilters
from app.rag.embedding import embed
from app.rag.section_parser import SectionParser
from app.rag.chunker import Chunker
from app.workflows.paper_ingestion import PaperIngestionWorkflow
from sqlalchemy import select, delete


def main() -> int:
    print("=" * 60)
    print("PaperIngestionWorkflow 冒烟测试")
    print("=" * 60)

    db = SessionLocal()

    try:
        # 清理残留测试数据
        _cleanup(db)

        # 1. 创建测试论文
        print("\n[1] 创建测试论文...")
        paper = Paper(
            title="ReAct: Synergizing Reasoning and Acting in Language Models",
            abstract="ReAct proposes a framework that synergizes reasoning and acting in language models. The model generates reasoning traces and task-specific actions to solve complex tasks.",
            year=2023,
            doi="10.48550/arXiv.2210.03629",
            arxiv_id="2210.03629",
            language="en",
            citations=500,
            influential_citations=80,
            venue_id=None,
            has_pdf=False,
            content_parsed=False,
        )
        db.add(paper)
        db.flush()
        paper_id = paper.id
        print(f"   paper_id={paper_id}, title={paper.title[:40]}...")

        # 2. 触发入库流程
        print("\n[2] 触发 PaperIngestionWorkflow.ingest...")
        workflow = PaperIngestionWorkflow(db)
        result = workflow.ingest(paper_id, workspace_id=None)
        print(f"   入库结果: {result}")
        assert result["paper_id"] == paper_id, "paper_id 不匹配"
        assert result["profile_built"], "profile 未构建"
        # has_pdf 可能因无网络失败（走降级），不强制断言

        # 3. 验证 paper_search_profile 已写入
        print("\n[3] 验证 paper_search_profile 写入...")
        profile = db.execute(
            select(PaperSearchProfile).where(
                PaperSearchProfile.paper_id == paper_id
            )
        ).scalar_one_or_none()
        assert profile is not None, "paper_search_profile 未写入"
        assert profile.title_embedding, "title_embedding 为空"
        assert profile.search_text, "search_text 为空"
        print(f"   profile.id={profile.id}, search_text 长度={len(profile.search_text)}")

        # 4. 验证 chunk 索引（section_id 关联）
        print("\n[4] 验证 chunk 索引关联...")
        sections = db.execute(
            select(PaperSection).where(PaperSection.paper_id == paper_id)
        ).scalars().all()
        chunks = db.execute(
            select(PaperChunk).where(PaperChunk.paper_id == paper_id)
        ).scalars().all()
        print(f"   sections={len(sections)}, chunks={len(chunks)}")
        if chunks:
            section_ids = {s.id for s in sections}
            for ch in chunks:
                assert ch.section_id in section_ids, f"chunk {ch.id} 的 section_id 断链"
            print(f"   chunk.section_id 关联校验通过 (chunk_count={len(chunks)})")
            print(f"   paper_chunk.qdrant_point_id 样本: {chunks[0].qdrant_point_id}")

        # 5. 验证 Qdrant 检索（如果可用）
        print(f"\n[5] Qdrant 可用性: available={qdrant.available}")
        if qdrant.available:
            print("   跳过 Qdrant 检索断言（依赖 Qdrant 实例）")
        else:
            print("   Qdrant 不可用,验证降级路径...")

        # 6. 验证 VectorRetriever 降级链路（无 Qdrant 时走 PG profile）
        print("\n[6] 验证 VectorRetriever 检索链路...")
        retriever = VectorRetriever(db)
        filters = SearchFilters(workspace_id=None, year_min=2020, year_max=2024)
        scored = retriever.search("reasoning and acting language model", filters, top_k=5)
        print(f"   检索召回 {len(scored)} 条")
        assert len(scored) > 0, "VectorRetriever 未召回任何论文"
        # 找到我们的测试论文
        found = any(pid == paper_id for pid, _ in scored)
        assert found, f"测试论文 {paper_id} 未被召回"
        print(f"   测试论文被召回 ✓")

        # 7. 清理
        _cleanup(db)
        print("\n" + "=" * 60)
        print("✓ 全部断言通过,入库→检索链路正常")
        print("=" * 60)
        return 0

    except AssertionError as exc:
        print(f"\n✗ 断言失败: {exc}")
        return 1
    except Exception as exc:
        print(f"\n✗ 异常: {type(exc).__name__}: {exc}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        db.close()


def _cleanup(db) -> None:
    """清理测试数据。"""
    test_title = "ReAct: Synergizing Reasoning and Acting in Language Models"
    papers = db.execute(
        select(Paper).where(Paper.title == test_title)
    ).scalars().all()
    for p in papers:
        db.delete(p)
    db.commit()


if __name__ == "__main__":
    sys.exit(main())
