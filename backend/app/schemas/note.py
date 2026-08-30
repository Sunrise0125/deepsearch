"""
论文笔记与思维导图 Pydantic 模型。

为什么存在:
    定义 /papers/{paper_id}/notes 与 /papers/{paper_id}/mindmap 路由的
    请求/响应结构，解耦外部 API 与内部 ORM。
    笔记和思维导图是用户沉淀论文理解的入口，对外契约稳定便于前端联调。

谁写入:
    - API 层 note.py 接收请求时校验。
    - 路由处理函数组装响应时构造。

谁读取:
    - 前端通过 OpenAPI 文档消费。
"""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


# ==================== 笔记 ====================


class CreateNoteRequest(BaseModel):
    """创建笔记请求。

    输入:
        content: 笔记内容（markdown），非空。
        tags: 标签列表，可空（前端可传空数组）。
        is_pinned: 是否置顶，默认 False。
    """

    content: str = Field(..., min_length=1, description="笔记内容，markdown")
    tags: list[str] = Field(default_factory=list, description="标签列表")
    is_pinned: bool = Field(default=False, description="是否置顶")


class UpdateNoteRequest(BaseModel):
    """更新笔记请求（所有字段可选）。

    输入:
        content: 新笔记内容，可空表示不更新。
        tags: 新标签列表，可空表示不更新。
        is_pinned: 是否置顶，可空表示不更新。
    """

    content: Optional[str] = Field(None, min_length=1, description="笔记内容")
    tags: Optional[list[str]] = Field(None, description="标签列表")
    is_pinned: Optional[bool] = Field(None, description="是否置顶")


class NoteResponse(BaseModel):
    """笔记响应。"""

    id: int
    paper_id: int
    content: str
    tags: list[str] = Field(default_factory=list)
    is_pinned: bool = False
    created_at: datetime


# ==================== 思维导图 ====================


class CreateMindmapRequest(BaseModel):
    """创建思维导图请求。

    输入:
        title: 导图标题，1~256 字。
        nodes: 节点数组 [{id, label, type, content, x, y}]，至少 1 个节点。
        edges: 边数组 [{source, target, label}]，可空。
    """

    title: str = Field(..., min_length=1, max_length=256, description="导图标题")
    nodes: list[dict[str, Any]] = Field(..., min_length=1, description="节点JSON数组")
    edges: Optional[list[dict[str, Any]]] = Field(None, description="边JSON数组")


class UpdateMindmapRequest(BaseModel):
    """更新思维导图请求（所有字段可选）。

    输入:
        title: 新标题，可空。
        nodes: 新节点数组，可空。
        edges: 新边数组，可空。
    """

    title: Optional[str] = Field(None, min_length=1, max_length=256, description="导图标题")
    nodes: Optional[list[dict[str, Any]]] = Field(None, description="节点JSON数组")
    edges: Optional[list[dict[str, Any]]] = Field(None, description="边JSON数组")


class MindmapResponse(BaseModel):
    """思维导图响应。"""

    id: int
    paper_id: int
    title: str
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    version: int
    updated_at: datetime
