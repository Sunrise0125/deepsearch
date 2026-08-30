"""
PaperIngestionWorkflow：论文入库统一编排（幂等按状态推进）。

为什么存在:
    之前论文入库散落在 4 个触发点（Workspace 初始化 / 检索遇新 / 用户收藏 / 深度解析），
    每个只做一部分，导致 PDF 没下载、Qdrant 没写入、chunk 没建索引等断层。
    本 Workflow 把"单纯把论文加入数据库"抽成统一编排，不管谁触发都走完整流程，
    按 paper.has_pdf / content_parsed 两个状态位幂等推进。

完整流程（按状态推进，已完成的步骤跳过）:
    Step1: 加载 paper（必须已存在元数据）
    Step2: 下载 PDF（has_pdf=False 时）
           → PdfDownloader → 写 paper_asset → has_pdf=True
    Step3: 构建检索索引（paper_search_profile 不存在时）
           → ProfileBuilder 拼 search_text + 标题/摘要向量
           → Qdrant upsert_profile（标题向量 + 强过滤 payload）
    Step4: 解析正文 + 切 chunk（content_parsed=False 且 has_pdf=True 时）
           → PdfParser → SectionParser → 写 paper_section
           → Chunker → 写 paper_chunk → embed → Qdrant upsert_chunks
           → content_parsed=True

chunk 索引传递设计:
    - paper_id：workflow 上下文持有，INSERT paper_chunk 时带入
    - section_id：Step4 先 INSERT paper_section 拿 id，建 order→section_id 映射，
                  chunk 用 chunk.section_order 查映射回填 section_id
    - Qdrant payload 冗余存 chunk_id/paper_id/section_id，支持反查 + payload filter

调用入口:
    - Workspace 初始化收录论文后 → ingest(paper_id, workspace_id)
    - 检索流程 _upsert_paper 后 → ingest(paper_id)
    - 用户手动收藏 → ingest(paper_id, workspace_id)
    - 深度解析前 → ingest(paper_id)（确保 PDF + chunk 就绪）

数据库读写:
    读: paper / venue_master / paper_author / paper_asset / paper_search_profile /
        paper_section / paper_chunk / paper_source_record
    写: paper_asset / paper_search_profile / paper_section / paper_chunk /
        paper.has_pdf / paper.content_parsed
    外部: Qdrant（upsert_profile + upsert_chunks）
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.paper import (
    Paper,
    PaperAsset,
    PaperAuthor,
    PaperSearchProfile,
    PaperSourceRecord,
)
from app.models.paper_content import PaperChunk, PaperSection
from app.models.paper import VenueMaster
from app.rag.chunker import Chunker
from app.rag.embedding import embed, embed_batch
from app.rag.pdf_downloader import PdfDownloader
from app.rag.pdf_parser import PdfParser
from app.rag.profile_builder import ProfileBuilder
from app.rag.qdrant_client import qdrant
from app.rag.section_parser import SectionParser


class PaperIngestionWorkflow:
    """论文入库统一编排（幂等）。"""

    def __init__(self, db: Session):
        """
        输入:
            db: SQLAlchemy Session，所有读写都走此会话。
        """
        self.db = db
        self.downloader = PdfDownloader(db)
        self.pdf_parser = PdfParser(db)
        self.section_parser = SectionParser()
        self.chunker = Chunker()
        self.profile_builder = ProfileBuilder(db)

    # ==================== 主入口 ====================

    def ingest(
        self,
        paper_id: int,
        *,
        workspace_id: Optional[int] = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        论文入库主流程（幂等按状态推进）。

        输入:
            paper_id: 论文 ID（元数据必须已入 paper 表）。
            workspace_id: 可选，关联到 workspace（写 paper_search_profile.workspace_ids）。
            force: True 时强制重建索引和 chunk（用于数据修复）。

        输出:
            {paper_id, has_pdf, content_parsed, profile_built, chunk_count, qdrant_written}

        调用流程:
            1. 加载 paper，不存在抛 ValueError。
            2. has_pdf=False → 下载 PDF → 写 paper_asset → has_pdf=True。
            3. profile 不存在或 force → 构建检索索引 + Qdrant upsert_profile。
            4. content_parsed=False 且 has_pdf=True → 解析 + 切 chunk + Qdrant upsert_chunks。

        数据库:
            读: paper / venue_master / paper_author / paper_asset / paper_search_profile
            写: paper_asset / paper_search_profile / paper_section / paper_chunk /
                paper.has_pdf / paper.content_parsed
        """
        result = {
            "paper_id": paper_id,
            "has_pdf": False,
            "content_parsed": False,
            "profile_built": False,
            "chunk_count": 0,
            "qdrant_written": False,
        }

        # Step1: 加载 paper
        paper = self.db.get(Paper, paper_id)
        if paper is None:
            raise ValueError(f"paper {paper_id} not found")

        result["has_pdf"] = bool(paper.has_pdf)
        result["content_parsed"] = bool(paper.content_parsed)

        # Step2: 下载 PDF（幂等：has_pdf=True 跳过）
        if force or not paper.has_pdf:
            if self._step_download_pdf(paper):
                paper.has_pdf = True
                result["has_pdf"] = True
                self.db.flush()

        # Step3: 构建检索索引（幂等：profile 存在且非 force 跳过）
        profile = self._get_profile(paper_id)
        if force or profile is None:
            self._step_build_index(paper, workspace_id)
            result["profile_built"] = True
            result["qdrant_written"] = True

        # Step4: 解析正文 + 切 chunk（幂等：content_parsed=True 跳过）
        if force or (not paper.content_parsed and paper.has_pdf):
            # force=True 时先清理 Qdrant 旧 chunk 向量，避免 FK 违约
            if force:
                from app.rag.qdrant_client import qdrant
                qdrant.delete_paper_chunks(paper_id)
            chunk_count = self._step_parse_and_chunk(paper)
            paper.content_parsed = True
            result["content_parsed"] = True
            result["chunk_count"] = chunk_count
            self.db.flush()

        self.db.commit()
        return result

    # ==================== Step2: PDF 下载 ====================

    def _step_download_pdf(self, paper: Paper) -> bool:
        """下载 PDF 并登记 paper_asset。

        输入: paper Paper 对象。
        输出: 下载成功返回 True；失败返回 False（上层据此走 abstract 降级）。

        调用流程:
            1. PdfDownloader.download(paper) → 本地路径。
            2. 下载失败 → 返回 False。
            3. 写 paper_asset（asset_type=pdf, is_current=True）。
            4. 旧 is_current=True 的置 False（版本切换）。

        数据库:
            读: paper_source_record（下载 URL 兜底）。
            写: paper_asset。
        """
        local_path = self.downloader.download(paper)
        if not local_path:
            print(f"[Ingest] paper {paper.id} PDF 下载失败,走 abstract 降级")
            return False

        # 旧版本置为非当前
        self.db.query(PaperAsset).filter(
            PaperAsset.paper_id == paper.id,
            PaperAsset.asset_type == "pdf",
            PaperAsset.is_current == True,  # noqa: E712
        ).update({"is_current": False}, synchronize_session=False)

        # 计算文件大小和 hash
        size_bytes = os.path.getsize(local_path) if os.path.exists(local_path) else None
        content_hash = os.path.basename(local_path).split("_")[-1].replace(".pdf", "")

        asset = PaperAsset(
            paper_id=paper.id,
            asset_type="pdf",
            storage_path=local_path,
            size_bytes=size_bytes,
            content_hash=content_hash,
            is_current=True,
        )
        self.db.add(asset)
        self.db.flush()
        print(f"[Ingest] paper {paper.id} PDF 下载成功: {local_path}")
        return True

    # ==================== Step3: 构建检索索引 ====================

    def _step_build_index(self, paper: Paper, workspace_id: Optional[int]) -> None:
        """构建 paper_search_profile + Qdrant 标题向量。

        输入:
            paper: Paper 对象。
            workspace_id: 可选 workspace 关联。

        调用流程:
            1. ProfileBuilder.build_for_paper 拼 search_text + 计算 title/abstract 向量。
            2. 写 PG paper_search_profile（降级兼容,无 Qdrant 时也能跑）。
            3. 构建强过滤 payload（doi/year/venue_name/first_author/influential/language）。
            4. qdrant.upsert_profile(paper_id, title_vector, payload)。

        数据库:
            读: venue_master / paper_author（拼 venue_name + first_author）。
            写: paper_search_profile。
        """
        # 1. ProfileBuilder 构建（写 PG）
        workspace_ids = [workspace_id] if workspace_id else []
        self.profile_builder.build_for_paper(paper.id, workspace_id=workspace_id)

        # 2. 重新加载 profile 拿 title_embedding
        profile = self._get_profile(paper.id)
        if profile is None:
            return

        # 3. 构建强过滤 payload
        payload = self._build_qdrant_payload(paper, workspace_ids)

        # 4. 标题向量 upsert Qdrant（title_embedding 优先,否则 abstract_embedding）
        title_vec = self._decode_embedding(profile.title_embedding)
        if title_vec is None:
            title_vec = self._decode_embedding(profile.abstract_embedding)
        if title_vec is None:
            print(f"[Ingest] paper {paper.id} 无可用向量,跳过 Qdrant upsert")
            return

        qdrant.upsert_profile(
            paper_id=paper.id,
            vector=title_vec,
            payload=payload,
        )
        print(f"[Ingest] paper {paper.id} Qdrant profile upsert 完成")

    def _build_qdrant_payload(
        self, paper: Paper, workspace_ids: list[int]
    ) -> dict[str, Any]:
        """构建 Qdrant 强过滤 payload。

        输入:
            paper: Paper 对象。
            workspace_ids: workspace 列表。

        输出:
            payload dict,含展示字段 + 强过滤字段:
            {title, abstract, workspace_ids, domain_tags,
             doi, year, venue_name, first_author, influential_citations, language}

        数据库:
            读: venue_master（拿 venue_name）/ paper_author（拿 first_author）。
        """
        # venue_name
        venue_name = ""
        if paper.venue_id:
            vm = self.db.get(VenueMaster, paper.venue_id)
            if vm:
                venue_name = (vm.canonical_name or "").lower()

        # first_author（order=1 的作者）
        first_author = ""
        author_row = self.db.execute(
            select(PaperAuthor.name).where(
                PaperAuthor.paper_id == paper.id,
                PaperAuthor.order == 1,
            ).limit(1)
        ).scalar_one_or_none()
        if author_row:
            first_author = author_row.lower()

        # domain_tags 从 profile 取（ProfileBuilder 已填）
        profile = self._get_profile(paper.id)
        domain_tags = []
        if profile and profile.domain_tags:
            try:
                domain_tags = json.loads(profile.domain_tags)
            except (json.JSONDecodeError, TypeError):
                domain_tags = []

        return {
            "title": paper.title or "",
            "abstract": paper.abstract or "",
            "workspace_ids": workspace_ids,
            "domain_tags": domain_tags,
            "doi": paper.doi or "",
            "year": paper.year,
            "venue_name": venue_name,
            "first_author": first_author,
            "influential_citations": paper.influential_citations or 0,
            "language": paper.language or "en",
        }

    # ==================== Step4: 解析 + 切 chunk ====================

    def _step_parse_and_chunk(self, paper: Paper) -> int:
        """解析 PDF 正文 → 章节切片 → 写 paper_section/chunk → Qdrant upsert_chunks。

        输入: paper Paper 对象（has_pdf=True）。
        输出: 切出的 chunk 总数。

        调用流程:
            1. PdfParser.parse(paper) → ParsedDocument{full_text, pages}。
            2. SectionParser.parse(full_text) → list[Section]。
            3. 逐 Section INSERT paper_section → flush 拿 section_id。
               建 order→section_id 映射。
            4. 逐 Section Chunker.chunk_section(section) → list[Chunk]。
               用 chunk.section_order 查映射拿 section_id。
               INSERT paper_chunk(paper_id, section_id, ...) → flush 拿 chunk_id。
               攒 qdrant_chunk_payloads。
            5. embed_batch(chunk_texts) 批量向量化。
            6. qdrant.upsert_chunks(paper_id, payloads)。

        数据库:
            写: paper_section / paper_chunk。
        """
        # 1. 解析 PDF
        parsed = self.pdf_parser.parse(paper)
        if not parsed.full_text:
            print(f"[Ingest] paper {paper.id} 解析无文本,跳过 chunk")
            return 0

        # 2. 切章节
        sections = self.section_parser.parse(parsed.full_text)
        if not sections:
            return 0

        # 3. 清理旧 section/chunk（force 场景）
        self.db.query(PaperChunk).filter(PaperChunk.paper_id == paper.id).delete(
            synchronize_session=False
        )
        self.db.query(PaperSection).filter(PaperSection.paper_id == paper.id).delete(
            synchronize_session=False
        )
        self.db.flush()

        # 4. INSERT paper_section,建 order→section_id 映射
        section_id_by_order: dict[int, int] = {}
        for sec in sections:
            clean_text = (sec.text or "").replace("\x00", "")
            clean_title = (sec.title or "").replace("\x00", "")
            ps = PaperSection(
                paper_id=paper.id,
                section_type=sec.section_type or "introduction",
                title=clean_title,
                order=sec.order,
                level=1,
                text=clean_text,
            )
            self.db.add(ps)
            self.db.flush()
            section_id_by_order[sec.order] = ps.id

        # 5. 切 chunk + INSERT paper_chunk,攒 qdrant payloads
        chunk_texts: list[str] = []
        chunk_meta: list[dict[str, Any]] = []  # 对齐 chunk_texts 的元数据

        for sec in sections:
            section_id = section_id_by_order[sec.order]
            chunks = self.chunker.chunk_section(sec)
            for ch in chunks:
                clean_ch = (ch.text or "").replace("\x00", "")
                pc = PaperChunk(
                    paper_id=paper.id,
                    section_id=section_id,
                    chunk_index=ch.chunk_index,
                    text=clean_ch,
                    char_count=len(clean_ch),
                )
                self.db.add(pc)
                self.db.flush()

                chunk_texts.append(clean_ch)
                chunk_meta.append({
                    "chunk_id": pc.id,
                    "section_id": section_id,
                    "section_type": sec.section_type or "introduction",
                    "chunk_index": ch.chunk_index,
                    "chunk_text": clean_ch,
                })

        if not chunk_texts:
            return 0

        # 6. 批量向量化
        vectors = embed_batch(chunk_texts)

        # 7. 组装 Qdrant chunk payloads + upsert
        qdrant_chunks = []
        for meta, vec in zip(chunk_meta, vectors):
            if vec is None:
                continue
            qdrant_chunks.append({**meta, "vector": vec})
            # 回填 paper_chunk.qdrant_point_id
            self.db.query(PaperChunk).filter(PaperChunk.id == meta["chunk_id"]).update(
                {"qdrant_point_id": str(meta["chunk_id"]),
                 "embedding_model": settings.EMBEDDING_MODEL},
                synchronize_session=False,
            )

        if qdrant_chunks:
            qdrant.upsert_chunks(paper.id, qdrant_chunks)
            print(f"[Ingest] paper {paper.id} 写入 Qdrant {len(qdrant_chunks)} chunks")

        return len(chunk_texts)

    # ==================== 工具方法 ====================

    def _get_profile(self, paper_id: int) -> Optional[PaperSearchProfile]:
        """查 paper_search_profile。

        数据库: 读 paper_search_profile。
        """
        return self.db.execute(
            select(PaperSearchProfile).where(
                PaperSearchProfile.paper_id == paper_id
            )
        ).scalar_one_or_none()

    @staticmethod
    def _decode_embedding(raw: Optional[str]) -> Optional[list[float]]:
        """反序列化 PG 里 JSON 字符串存的向量。

        输入: raw JSON 字符串或 None。
        输出: list[float];解析失败返回 None。
        """
        if not raw:
            return None
        try:
            vec = json.loads(raw)
            if isinstance(vec, list) and vec:
                return vec
        except (json.JSONDecodeError, TypeError):
            return None
        return None
