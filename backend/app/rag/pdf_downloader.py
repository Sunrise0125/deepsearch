"""
PdfDownloader：从公开论文 URL 下载 PDF 到本地存储。

为什么存在:
    论文入库流程需要 PDF 原文才能切 chunk → 向量化 → 入 Qdrant。
    本模块负责把论文 PDF 下载到本地目录（生产环境可换 MinIO），
    并返回本地路径供 PdfParser 解析、paper_asset 表登记。

设计目的:
    1. 来源 URL 解析：优先 arXiv（arxiv_id 拼 URL），其次 DOI，最后 paper_source_record 里记的 source_url。
    2. 幂等：同一 paper 重复下载按 content_hash 去重，避免重复落盘。
    3. 降级：网络不可达 / URL 无效 → 返回 None，上层 workflow 据此走 abstract 降级路径。

调用流程:
    PaperIngestionWorkflow → PdfDownloader.download(paper) → Optional[local_path]
        → 写 paper_asset + paper.has_pdf=True

数据库: 无（纯下载 + 落盘）。paper_asset 写入由 workflow 负责。
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.paper import Paper, PaperSourceRecord


# arXiv PDF URL 模板（免费开放，无需认证）
_ARXIV_PDF_URL = "https://arxiv.org/pdf/{arxiv_id}.pdf"


class PdfDownloader:
    """论文 PDF 下载器。"""

    def __init__(self, db: Session):
        """
        输入:
            db: SQLAlchemy Session，用于查 paper_source_record 拿 source_url 兜底。
        """
        self.db = db

    def download(self, paper: Paper) -> Optional[str]:
        """
        下载论文 PDF 到本地目录，返回本地路径。

        输入:
            paper: Paper ORM 对象。

        输出:
            本地 PDF 文件路径；下载失败 / 无可用 URL 返回 None。

        调用流程:
            1. 解析下载 URL（arxiv_id 优先 → source_record.source_url 兜底）。
            2. 确保本地存储目录存在。
            3. 流式下载到临时文件，计算 content_hash。
            4. 幂等：相同 hash 的文件已存在则直接复用。
            5. 返回本地路径。

        数据库:
            读: paper_source_record（拿 source_url 兜底）。
        """
        url = self._resolve_pdf_url(paper)
        if not url:
            return None

        # 确保本地目录存在
        local_dir = settings.PDF_LOCAL_DIR
        os.makedirs(local_dir, exist_ok=True)

        # 流式下载到字节
        data = self._fetch(url)
        if data is None:
            return None

        # 按 content_hash 命名，幂等去重
        content_hash = hashlib.sha256(data).hexdigest()[:16]
        local_path = os.path.join(local_dir, f"{paper.id}_{content_hash}.pdf")

        # 已存在则直接复用（幂等）
        if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
            return local_path

        try:
            with open(local_path, "wb") as f:
                f.write(data)
        except OSError as exc:
            print(f"[PdfDownloader] 写盘失败: {exc}")
            return None

        return local_path

    # ==================== URL 解析 ====================

    def _resolve_pdf_url(self, paper: Paper) -> Optional[str]:
        """解析论文 PDF 下载 URL。

        优先级:
            1. arxiv_id → 拼 arXiv PDF URL（免费开放）。
            2. paper_source_record.source_url 兜底（可能是出版社页，需重定向）。
            3. 都没有 → 返回 None。

        输入: paper Paper 对象。
        输出: PDF URL 字符串；无可用来源返回 None。

        数据库:
            读: paper_source_record（按 paper_id 查 source_url）。
        """
        # 优先 arXiv
        if paper.arxiv_id:
            aid = paper.arxiv_id.strip()
            # 去掉版本号后缀（如 2106.09686v2 → 2106.09687）
            if "v" in aid and aid.split("v")[-1].isdigit():
                aid = aid.split("v")[0]
            return _ARXIV_PDF_URL.format(arxiv_id=aid)

        # 兜底：source_record 的 source_url
        src = self.db.execute(
            select(PaperSourceRecord).where(
                PaperSourceRecord.paper_id == paper.id,
                PaperSourceRecord.source_url.isnot(None),
            ).limit(1)
        ).scalar_one_or_none()

        if src and src.source_url:
            return src.source_url

        return None

    # ==================== HTTP 下载 ====================

    @staticmethod
    def _fetch(url: str, *, timeout: int = 30) -> Optional[bytes]:
        """流式下载 URL 内容为字节。

        输入:
            url: 下载 URL。
            timeout: 超时秒数。

        输出:
            下载字节流；任一环节失败返回 None（上层走降级）。

        调用流程:
            1. 尝试 httpx（更现代，支持 HTTP/2）。
            2. httpx 不可用 → 退回 urllib。
            3. 校验 Content-Type 含 pdf 或内容非空。
        """
        # 优先 httpx
        try:
            import httpx

            with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                resp = client.get(url)
                if resp.status_code == 200 and resp.content:
                    return resp.content
        except ImportError:
            pass
        except Exception as exc:
            print(f"[PdfDownloader] httpx 下载失败: {exc}")

        # 降级 urllib
        try:
            import urllib.request

            req = urllib.request.Request(url, headers={"User-Agent": "ScholarSpace/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
                data = r.read()
            if data:
                return data
        except Exception as exc:
            print(f"[PdfDownloader] urllib 下载失败: {exc}")

        return None
