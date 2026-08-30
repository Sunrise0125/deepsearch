"""
论文笔记与思维导图路由模块。

为什么存在:
    暴露 HTTP 接口供前端管理用户对论文的笔记与思维导图。
    所有路由只做参数校验、鉴权和结果返回，业务逻辑直接操作 ORM
    （笔记/导图逻辑较轻，未抽出独立 Service 层，避免过度设计）。

路由列表:
    POST   /papers/{paper_id}/notes       创建笔记
    GET    /papers/{paper_id}/notes       列出当前用户对该论文的笔记
    PATCH  /notes/{note_id}               更新笔记（content/tags/is_pinned）
    DELETE /notes/{note_id}               删除笔记
    POST   /papers/{paper_id}/mindmap     创建或更新思维导图（按 user 唯一）
    GET    /papers/{paper_id}/mindmap     获取当前用户对该论文的思维导图

调用流程:
    HTTP Request → FastAPI 路由 → 鉴权(get_current_user)
        → ORM(paper_note / paper_mindmap) → Pydantic 响应

数据库:
    写: paper_note INSERT/UPDATE/DELETE、paper_mindmap INSERT/UPDATE。
    读: paper_note SELECT、paper_mindmap SELECT。
"""

import json

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.note import PaperMindmap, PaperNote
from app.models.paper import Paper
from app.models.user import User
from app.schemas.note import (
    CreateMindmapRequest,
    CreateNoteRequest,
    MindmapResponse,
    NoteResponse,
    UpdateMindmapRequest,
    UpdateNoteRequest,
)

# 路由器前缀在 main.py 注册时统一添加（/api）。
# 因本模块路由涉及两个根（/papers 与 /notes），不再设置 router-level prefix，
# 每条路由显式写完整路径。
router = APIRouter(tags=["notes"])


# ==================== 笔记 CRUD ====================


@router.post(
    "/papers/{paper_id}/notes",
    response_model=NoteResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_note(
    paper_id: int,
    payload: CreateNoteRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> NoteResponse:
    """
    创建论文笔记。

    输入:
        paper_id: 路径参数，论文 ID。
        content: 笔记内容（markdown）。
        tags: 标签列表。
        is_pinned: 是否置顶。

    输出:
        NoteResponse：含笔记 id 与 created_at。

    调用流程:
        1. 校验 paper_id 存在（不存在则 404）。
        2. 写入 paper_note（含 tags JSON 序列化）。

    数据库:
        读: paper（校验存在）。
        写: paper_note INSERT。
    """
    # 校验论文存在
    paper = db.execute(
        select(Paper).where(Paper.id == paper_id)
    ).scalar_one_or_none()
    if paper is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="paper_not_found",
        )

    note = PaperNote(
        paper_id=paper_id,
        user_id=user.id,
        workspace_id=None,
        content=payload.content,
        tags=json.dumps(payload.tags, ensure_ascii=False) if payload.tags else None,
        is_pinned=payload.is_pinned,
    )
    db.add(note)
    db.commit()
    db.refresh(note)

    return NoteResponse(
        id=note.id,
        paper_id=note.paper_id,
        content=note.content,
        tags=_parse_tags(note.tags),
        is_pinned=note.is_pinned,
        created_at=note.created_at,
    )


@router.get(
    "/papers/{paper_id}/notes",
    response_model=list[NoteResponse],
)
def list_notes(
    paper_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[NoteResponse]:
    """
    列出当前用户对该论文的笔记。

    输入:
        paper_id: 路径参数，论文 ID。
        通过 Authorization 头识别当前用户。

    输出:
        NoteResponse 列表，置顶的笔记排在前面，再按 created_at 倒序。

    调用流程:
        get_current_user → 查询 paper_note（按 paper_id + user_id 过滤）。

    数据库:
        读: paper_note。
    """
    notes = db.execute(
        select(PaperNote)
        .where(PaperNote.paper_id == paper_id, PaperNote.user_id == user.id)
        .order_by(PaperNote.is_pinned.desc(), PaperNote.created_at.desc())
    ).scalars().all()

    return [
        NoteResponse(
            id=n.id,
            paper_id=n.paper_id,
            content=n.content,
            tags=_parse_tags(n.tags),
            is_pinned=n.is_pinned,
            created_at=n.created_at,
        )
        for n in notes
    ]


@router.patch(
    "/notes/{note_id}",
    response_model=NoteResponse,
)
def update_note(
    note_id: int,
    payload: UpdateNoteRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> NoteResponse:
    """
    更新笔记。

    输入:
        note_id: 路径参数，笔记 ID。
        content / tags / is_pinned: 任意子集，仅传入字段被更新。

    输出:
        NoteResponse：更新后的笔记。

    调用流程:
        1. 查询笔记，校验归属当前用户（不存在或不归属则 404）。
        2. 按传入字段更新。
        3. 提交并返回最新内容。

    数据库:
        读: paper_note（查重 + 归属校验）。
        写: paper_note UPDATE。
    """
    note = db.execute(
        select(PaperNote).where(PaperNote.id == note_id)
    ).scalar_one_or_none()
    if note is None or note.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="note_not_found",
        )

    if payload.content is not None:
        note.content = payload.content
    if payload.tags is not None:
        note.tags = json.dumps(payload.tags, ensure_ascii=False) if payload.tags else None
    if payload.is_pinned is not None:
        note.is_pinned = payload.is_pinned

    db.commit()
    db.refresh(note)

    return NoteResponse(
        id=note.id,
        paper_id=note.paper_id,
        content=note.content,
        tags=_parse_tags(note.tags),
        is_pinned=note.is_pinned,
        created_at=note.created_at,
    )


@router.delete("/notes/{note_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_note(
    note_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """
    删除笔记。

    输入:
        note_id: 路径参数，笔记 ID。

    输出:
        204 No Content（删除成功）/ 404（不存在或不归属）。

    调用流程:
        1. 查询笔记，校验归属当前用户。
        2. 删除并提交。

    数据库:
        读: paper_note（归属校验）。
        写: paper_note DELETE。
    """
    note = db.execute(
        select(PaperNote).where(PaperNote.id == note_id)
    ).scalar_one_or_none()
    if note is None or note.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="note_not_found",
        )
    db.delete(note)
    db.commit()


# ==================== 思维导图 ====================


@router.post(
    "/papers/{paper_id}/mindmap",
    response_model=MindmapResponse,
)
def upsert_mindmap(
    paper_id: int,
    payload: CreateMindmapRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MindmapResponse:
    """
    创建或更新思维导图。

    业务约定:
        一个 (paper, user) 仅一份导图。若已存在则更新（version+1），
        否则创建新记录。

    输入:
        paper_id: 路径参数，论文 ID。
        title: 导图标题。
        nodes: 节点 JSON 数组（至少 1 个）。
        edges: 边 JSON 数组（可空）。

    输出:
        MindmapResponse：含 id、version、updated_at。

    调用流程:
        1. 校验 paper_id 存在（不存在则 404）。
        2. 查询当前用户对该论文的导图，存在则更新（version+1），不存在则新建。

    数据库:
        读: paper（校验存在）、paper_mindmap（查重）。
        写: paper_mindmap INSERT/UPDATE。
    """
    paper = db.execute(
        select(Paper).where(Paper.id == paper_id)
    ).scalar_one_or_none()
    if paper is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="paper_not_found",
        )

    existing = db.execute(
        select(PaperMindmap).where(
            PaperMindmap.paper_id == paper_id,
            PaperMindmap.user_id == user.id,
        )
    ).scalar_one_or_none()

    nodes_json = json.dumps(payload.nodes, ensure_ascii=False)
    edges_json = (
        json.dumps(payload.edges, ensure_ascii=False)
        if payload.edges is not None
        else None
    )

    if existing is not None:
        existing.title = payload.title
        existing.nodes = nodes_json
        existing.edges = edges_json
        existing.version = (existing.version or 0) + 1
        db.commit()
        db.refresh(existing)
        mm = existing
    else:
        mm = PaperMindmap(
            paper_id=paper_id,
            user_id=user.id,
            workspace_id=None,
            title=payload.title,
            nodes=nodes_json,
            edges=edges_json,
            version=1,
        )
        db.add(mm)
        db.commit()
        db.refresh(mm)

    return MindmapResponse(
        id=mm.id,
        paper_id=mm.paper_id,
        title=mm.title,
        nodes=_parse_json_array(mm.nodes),
        edges=_parse_json_array(mm.edges),
        version=mm.version,
        updated_at=mm.updated_at,
    )


@router.get(
    "/papers/{paper_id}/mindmap",
    response_model=MindmapResponse,
)
def get_mindmap(
    paper_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MindmapResponse:
    """
    获取当前用户对该论文的思维导图。

    输入:
        paper_id: 路径参数，论文 ID。
        通过 Authorization 头识别当前用户。

    输出:
        MindmapResponse：含完整 nodes / edges / version。
        若当前用户尚未为该论文创建导图，返回 404。

    调用流程:
        get_current_user → 查询 paper_mindmap（按 paper_id + user_id）。

    数据库:
        读: paper_mindmap。
    """
    mm = db.execute(
        select(PaperMindmap).where(
            PaperMindmap.paper_id == paper_id,
            PaperMindmap.user_id == user.id,
        )
    ).scalar_one_or_none()
    if mm is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="mindmap_not_found",
        )

    return MindmapResponse(
        id=mm.id,
        paper_id=mm.paper_id,
        title=mm.title,
        nodes=_parse_json_array(mm.nodes),
        edges=_parse_json_array(mm.edges),
        version=mm.version,
        updated_at=mm.updated_at,
    )


# ==================== 工具函数 ====================


def _parse_tags(raw: str | None) -> list[str]:
    """把 paper_note.tags 的 JSON 字符串解析回 list[str]，失败/空返回空列表。"""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        return []
    return []


def _parse_json_array(raw: str | None) -> list[dict]:
    """把 paper_mindmap.nodes / edges 的 JSON 字符串解析回 list[dict]。"""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        return []
    return []
