"""
工作空间 Pydantic 模型。

为什么存在:
    定义工作空间创建、列表、详情、收藏论文的请求/响应结构。

谁写入:
    - API 层 workspace.py 接收请求时校验。
    - WorkspaceService 组装响应时构造。

谁读取:
    - 前端通过 OpenAPI 文档消费。
"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class CreateWorkspaceRequest(BaseModel):
    """创建工作空间请求。

    输入:
        name: 工作空间名称，1~128 字。
        description: 研究方向描述，≥10 字，供初始化 Agent 生成 query。
    """
    name: str = Field(..., min_length=1, max_length=128, description="工作空间名称")
    description: str = Field(..., min_length=10, description="研究方向描述")


class WorkspaceResponse(BaseModel):
    """工作空间详情响应。"""
    id: int
    name: str
    description: str
    owner_id: int
    status: str
    knowledge_initialized: bool
    created_at: datetime


class WorkspaceListResponse(BaseModel):
    """工作空间列表项（简要信息）。"""
    id: int
    name: str
    status: str
    knowledge_initialized: bool
    role: str  # 当前用户在该空间的角色


class AddPaperRequest(BaseModel):
    """收藏论文到工作空间请求。

    输入:
        paper_id: 论文 ID。
        note: 可选备注。
    """
    paper_id: int = Field(..., description="论文ID")
    note: Optional[str] = Field(None, max_length=512, description="收藏备注")
