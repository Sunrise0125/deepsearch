"""
PDF 解析器：从论文 PDF 提取正文文本。

责任:
    把 Paper 关联的 PDF（MinIO 或本地）解析为 ParsedDocument，
    供 SectionParser 切分章节、Chunker 切片。
    无 PDF 或解析失败时降级用 abstract/title 作为 full_text，
    保证全链路在骨架环境也能跑通，Evidence 落库 + Judgement 链路可验证。

实现策略:
    1. 优先用 PyMuPDF (fitz) 真实解析 PDF：逐页 page.get_text() 提取文本。
    2. PDF 来源：显式 pdf_path > paper_asset.storage_path（本地文件优先，
       否则从 MinIO 下载为字节流再解析）。
    3. 无 PDF / fitz 未装 / 解析异常 → 降级 abstract → title，
       metadata 标记 degraded=True。

调用流程:
    EvidenceWorkflow → PdfParser(db).parse(paper[, pdf_path]) → ParsedDocument

数据库:
    读: paper_asset（查 PDF 资产）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.paper import Paper, PaperAsset

# PyMuPDF 可选导入：未安装时降级，保证骨架环境不报错。
try:
    import fitz  # type: ignore[import-untyped]
    _HAS_FITZ = True
except ImportError:  # pragma: no cover - 环境相关，无法在 CI 覆盖
    fitz = None  # type: ignore[assignment]
    _HAS_FITZ = False


@dataclass
class ParsedDocument:
    """
    解析后的文档。

    字段:
        - full_text: 全文文本（多页拼接，以换行分隔）。
        - pages: 每页文本列表（PDF 解析时按页填充；降级场景为单元素或空）。
        - metadata: 元信息（标题、作者、页数、是否降级、来源标记等）。
    """
    full_text: str
    pages: list[str]
    metadata: dict


class PdfParser:
    """
    论文正文解析器。

    设计目的:
        优先用 PyMuPDF 真实解析 PDF，逐页提取文本，保留 pages 结构；
        无 PDF 或解析失败时降级用 abstract/title 作为 full_text，
        并在 metadata 标记 degraded=True，保证下游流水线（Section/Chunk/Judge）
        不中断。db 可选，便于在无数据库会话的场景下用 pdf_path 直接解析。
    """

    def __init__(self, db: Session = None):
        """
        输入:
            db: 可选的数据库会话，用于查 paper_asset 表定位 PDF。
                为 None 时只能走降级路径或显式传入 pdf_path。
        """
        self.db = db

    def parse(self, paper: Paper, pdf_path: str = None) -> ParsedDocument:
        """
        获取论文正文文本。

        输入:
            paper: Paper ORM 对象。
            pdf_path: 可选，直接指定本地 PDF 文件路径；优先级最高。

        输出:
            ParsedDocument（full_text + pages + metadata）。

        调用流程:
            1. 若传入 pdf_path → 直接用 fitz 解析该文件。
            2. 否则若 db 可用 → 查 paper_asset 找当前生效的 PDF 资产，
               从本地路径或 MinIO 下载后用 fitz 解析。
            3. 都没有或解析失败 → 降级用 abstract/title。

        数据库:
            读: paper_asset（asset_type=pdf AND is_current=True）。
        """
        # 路径1：显式传入 pdf_path
        if pdf_path:
            doc = self._parse_pdf_file(pdf_path)
            if doc is not None:
                return doc

        # 路径2：查 paper_asset
        if self.db is not None:
            asset = self._find_pdf_asset(paper)
            if asset is not None:
                doc = self._parse_pdf_asset(asset)
                if doc is not None:
                    return doc

        # 路径3：降级 abstract → title
        return self._fallback(paper)

    # ==================== 内部：资产查询 ====================

    def _find_pdf_asset(self, paper: Paper) -> Optional[PaperAsset]:
        """查 paper_asset 表中当前生效的 PDF 资产。

        数据库: 读 paper_asset。
        """
        return self.db.execute(
            select(PaperAsset).where(
                PaperAsset.paper_id == paper.id,
                PaperAsset.asset_type == "pdf",
                PaperAsset.is_current == True,  # noqa: E712
            )
        ).scalar_one_or_none()

    # ==================== 内部：PDF 解析 ====================

    def _parse_pdf_asset(self, asset: PaperAsset) -> Optional[ParsedDocument]:
        """解析 paper_asset 指向的 PDF。

        策略:
            1. storage_path 是本地存在的文件 → 直接 fitz.open。
            2. 否则视为 MinIO 对象 → 下载为字节流后 fitz.open(stream=...)。

        输入: asset PaperAsset 行。
        输出: ParsedDocument；失败返回 None（由上层走降级）。
        """
        storage_path = asset.storage_path or ""

        # 本地路径优先
        if storage_path and os.path.exists(storage_path):
            return self._parse_pdf_file(storage_path)

        # MinIO 下载
        data = self._download_from_minio(storage_path)
        if data is None:
            return None
        return self._parse_pdf_bytes(data)

    def _parse_pdf_file(self, path: str) -> Optional[ParsedDocument]:
        """用 fitz 解析本地 PDF 文件。

        输入: path 本地文件路径。
        输出: ParsedDocument；fitz 未装/文件不存在/解析异常返回 None。
        """
        if not _HAS_FITZ:
            return None
        if not path or not os.path.exists(path):
            return None
        try:
            doc = fitz.open(path)
        except Exception:
            return None
        try:
            return self._build_from_fitz(doc)
        finally:
            doc.close()

    def _parse_pdf_bytes(self, data: bytes) -> Optional[ParsedDocument]:
        """用 fitz 解析 PDF 字节流（MinIO 下载产物）。"""
        if not _HAS_FITZ or not data:
            return None
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception:
            return None
        try:
            return self._build_from_fitz(doc)
        finally:
            doc.close()

    @staticmethod
    def _build_from_fitz(doc) -> ParsedDocument:
        """从已打开的 fitz.Document 构造 ParsedDocument。

        输入: fitz.Document（已 open）。
        输出: ParsedDocument（full_text + pages + metadata）。

        调用流程:
            1. 遍历每页 page.get_text() 提取文本。
            2. 换行拼接为 full_text。
            3. 读取 doc.metadata 填充 metadata。
        """
        pages: list[str] = []
        for page in doc:
            try:
                pages.append(page.get_text())
            except Exception:
                pages.append("")
        full_text = "\n".join(pages).strip()

        meta = doc.metadata or {}
        metadata = {
            "title": meta.get("title") or "",
            "author": meta.get("author") or "",
            "subject": meta.get("subject") or "",
            "keywords": meta.get("keywords") or "",
            "page_count": len(pages),
            "degraded": False,
            "source": "pdf",
        }
        return ParsedDocument(full_text=full_text, pages=pages, metadata=metadata)

    # ==================== 内部：MinIO 下载 ====================

    def _download_from_minio(self, storage_path: str) -> Optional[bytes]:
        """从 MinIO 下载 PDF 为字节流。

        storage_path 解析:
            - 形如 "bucket/key" → 拆分为 bucket + key。
            - 无 "/" → 用 settings.MINIO_BUCKET_PDF 作为 bucket。

        输出: PDF 字节流；任一环节失败返回 None。
        """
        if not storage_path:
            return None
        try:
            from app.core.config import settings
            from minio import Minio
        except Exception:
            return None

        try:
            bucket, key = self._split_storage_path(storage_path, settings)
            endpoint = settings.MINIO_ENDPOINT
            # localhost / 127.0.0.1 走 HTTP，生产域名走 HTTPS。
            secure = not ("localhost" in endpoint or "127.0.0.1" in endpoint)
            client = Minio(
                endpoint,
                access_key=settings.MINIO_ACCESS_KEY,
                secret_key=settings.MINIO_SECRET_KEY,
                secure=secure,
            )
            response = client.get_object(bucket, key)
            try:
                return response.read()
            finally:
                response.close()
                response.release_conn()
        except Exception:
            return None

    @staticmethod
    def _split_storage_path(storage_path: str, settings) -> tuple[str, str]:
        """拆分 storage_path 为 (bucket, key)。

        规则: 含 "/" → 首段作 bucket、其余作 key；否则用 PDF 默认 bucket。
        """
        if "/" in storage_path:
            head, tail = storage_path.split("/", 1)
            return head, tail
        return settings.MINIO_BUCKET_PDF, storage_path

    # ==================== 内部：降级 ====================

    def _fallback(self, paper: Paper) -> ParsedDocument:
        """降级：用 abstract 或 title 作为 full_text。

        调用流程: abstract 有 → 用 abstract；否则 title 有 → 用 title；否则空串。
        metadata 标记 degraded=True，便于下游识别非真实 PDF 文本。
        """
        if paper.abstract:
            text = paper.abstract.strip()
            return ParsedDocument(
                full_text=text,
                pages=[text] if text else [],
                metadata={
                    "degraded": True,
                    "source": "abstract_fallback",
                    "page_count": 1 if text else 0,
                },
            )
        if paper.title:
            text = paper.title.strip()
            return ParsedDocument(
                full_text=text,
                pages=[text] if text else [],
                metadata={
                    "degraded": True,
                    "source": "title_fallback",
                    "page_count": 1 if text else 0,
                },
            )
        return ParsedDocument(
            full_text="",
            pages=[],
            metadata={"degraded": True, "source": "empty", "page_count": 0},
        )
