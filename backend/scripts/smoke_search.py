"""端到端冒烟：SearchService (StubProviders + 种子本地数据 + LocalProvider 三通道)。"""
import asyncio
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import app.models as m
from app.models.paper import Paper, PaperAuthor, VenueMaster
from app.retrieval.schemas import PlannedQuery, SearchFilters
from app.services.search_service import SearchService


def seed_local(db: Session):
    # 插入一条 venue + 一篇本地论文 + 作者
    v = VenueMaster(canonical_name="NeurIPS", venue_type="conference", full_name="NIPS", impact_score=0.95)
    db.add(v); db.flush()
    p = Paper(
        title="Attention Is All You Need: Local LLM Retrieval",
        abstract="We present a local retrieval method using Transformer and BM25, focusing on LLM agent research.",
        year=2024,
        publish_date=date(2024, 6, 1),
        doi="10.5555/local-attention",
        venue_id=v.id,
        citations=120,
        influential_citations=30,
        has_pdf=True,
        content_parsed=True,
    )
    db.add(p); db.flush()
    db.add(PaperAuthor(paper_id=p.id, name="Local Alice", order=1))
    db.add(PaperAuthor(paper_id=p.id, name="Local Bob", order=2))
    db.commit()


async def main():
    # SQLite 内存库 + StaticPool：确保所有线程（to_thread）复用同一个底层 sqlite3 连接，
    # 这样建表/种籽/查询共享一个库（否则每个线程拿到独立内存库，会出现"no such table"）。
    # check_same_thread=False 允许跨线程使用同一连接。
    engine = create_engine(
        "sqlite:///:memory:",
        future=True,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    m.Base.metadata.create_all(engine)

    with Session(engine) as db:
        seed_local(db)

        # ---- Case A: 只启用 external stubs，矩阵并发 N_queries×M_providers ----
        svc = SearchService(db=db)
        filters = SearchFilters(
            year_min=2020,
            top_k=20,
            min_influential_citations=5,
        )
        planned = [
            PlannedQuery(query_text="LLM agent retrieval", query_type="semantic", weight=1.0),
            PlannedQuery(query_text="transformer attention method", query_type="keyword", weight=0.7),
        ]
        req = SearchService.build_request(
            "LLM agent retrieval transformer",
            planned_queries=planned,
            filters=filters,
            enabled_providers=["semantic_scholar", "arxiv"],
            top_k=10,
        )
        resp = await svc.search(req)
        print("== Case A: stub matrix (2 queries × 2 providers) =")
        print(f"provider_count={resp.provider_count} call_count={resp.call_count}")
        print(f"raw_candidates={resp.raw_candidate_count} canonical_count={resp.canonical_count}")
        print(f"results={len(resp.results)}")
        for r in resp.results[:3]:
            c = r.canonical
            print(f"  rank={r.rank} final={r.final_score:.3f} influential={r.influential_score:.3f} "
                  f"citations={c.canonical_citations} influ={c.canonical_influential_citations} "
                  f"year={c.canonical_year} venue={c.canonical_venue_name} sources={len(c.source_tuples)} title={c.canonical_title[:70]}")

        # ---- Case B: 仅 local provider，走三通道 ----
        req2 = SearchService.build_request(
            "LLM attention local transformer retrieval",
            filters=SearchFilters(year_min=2020, top_k=20),
            enabled_providers=["local"],
            top_k=10,
        )
        resp2 = await svc.search(req2)
        print("== Case B: local only (三通道 metadata+bm25+vector) =")
        print(f"raw_candidates={resp2.raw_candidate_count} results={len(resp2.results)}")
        for r in resp2.results:
            c = r.canonical
            print(f"  rank={r.rank} final={r.final_score:.3f} paper_id={c.paper_id} "
                  f"title={c.canonical_title[:80]} sources={c.source_tuples}")

        # ---- Case C: enabled_providers 全默认（local + s2 + arxiv 全启用），验证矩阵规模 ----
        req3 = SearchService.build_request(
            "Attention mechanism in deep neural networks",
            planned_queries=[
                PlannedQuery(query_text="Attention deep learning", query_type="semantic"),
                PlannedQuery(query_text="Transformer architecture survey", query_type="venue_expand", weight=0.8),
            ],
            filters=SearchFilters(top_k=15, year_min=2019),
            top_k=15,
        )
        resp3 = await svc.search(req3)
        print("== Case C: 全默认 provider 启用 =")
        print(f"provider_count={resp3.provider_count} call_count={resp3.call_count} (应为 2 queries × 3 providers = 6)")
        print(f"raw_candidates={resp3.raw_candidate_count} canonical_count={resp3.canonical_count} results={len(resp3.results)}")

    print("\n所有端到端冒烟通过。")


if __name__ == "__main__":
    asyncio.run(main())
