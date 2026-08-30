"""
工作空间服务：创建、列表、详情、收藏论文。

为什么存在:
    封装工作空间的全部业务逻辑。创建时触发异步初始化任务。

调用流程:
    API 层 workspace.py → WorkspaceService → ORM (workspace / workspace_member / workspace_library)
    异步: → tasks.jobs.workspace_init_job → WorkspaceInitWorkflow

数据库:
    读: workspace_member / workspace / workspace_library
    写: workspace INSERT / workspace_member INSERT / workspace_library INSERT
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.workspace import Workspace, WorkspaceLibrary, WorkspaceMember


class WorkspaceService:
    """工作空间领域服务。"""

    def __init__(self, db: Session):
        self.db = db

    # ==================== 创建 ====================

    def create(self, user_id: int, name: str, description: str) -> Workspace:
        """
        创建工作空间。

        输入:
            user_id: 创建者用户 ID。
            name: 工作空间名称。
            description: 研究方向描述。

        输出:
            创建的 Workspace 对象（status='initializing'）。

        调用流程:
            1. INSERT workspace（status=initializing）。
            2. INSERT workspace_member（role=owner）。
            3. 异步触发 workspace_init_job（Worker 初始化知识）。

        数据库:
            写: workspace INSERT、workspace_member INSERT。
        """
        ws = Workspace(
            owner_id=user_id,
            name=name,
            description=description,
            status="initializing",
            knowledge_initialized=False,
        )
        self.db.add(ws)
        self.db.flush()

        member = WorkspaceMember(
            workspace_id=ws.id,
            user_id=user_id,
            role="owner",
            joined_at=datetime.now(timezone.utc),
        )
        self.db.add(member)
        self.db.commit()
        self.db.refresh(ws)

        # 异步触发初始化（延迟导入避免循环依赖）
        try:
            from app.tasks.jobs import workspace_init_job
            workspace_init_job(ws.id)
        except Exception as exc:
            # Worker 未就绪时不阻塞创建，后续可手动重放
            print(f"[WorkspaceService] 异步初始化触发失败（不阻塞创建）: {exc}")

        return ws

    # ==================== 列表 ====================

    def list_for_user(self, user_id: int) -> list[dict]:
        """
        列出用户参与的工作空间。

        输入: user_id
        输出: list[{id, name, status, knowledge_initialized, role}]

        数据库:
            读: workspace_member JOIN workspace。
        """
        rows = self.db.execute(
            select(Workspace, WorkspaceMember.role)
            .join(WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id)
            .where(WorkspaceMember.user_id == user_id)
            .order_by(Workspace.updated_at.desc())
        ).all()

        return [
            {
                "id": ws.id,
                "name": ws.name,
                "status": ws.status,
                "knowledge_initialized": ws.knowledge_initialized,
                "role": role,
            }
            for ws, role in rows
        ]

    # ==================== 详情 ====================

    def get(self, workspace_id: int) -> Optional[Workspace]:
        """
        获取工作空间详情。

        输入: workspace_id
        输出: Workspace 对象或 None。

        数据库:
            读: workspace WHERE id=?。
        """
        return self.db.execute(
            select(Workspace).where(Workspace.id == workspace_id)
        ).scalar_one_or_none()

    def check_membership(self, workspace_id: int, user_id: int) -> Optional[str]:
        """
        检查用户是否是工作空间成员。

        输入: workspace_id, user_id
        输出: 成员角色（owner/editor/viewer）或 None。

        数据库:
            读: workspace_member WHERE workspace_id=? AND user_id=?。
        """
        member = self.db.execute(
            select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == workspace_id,
                WorkspaceMember.user_id == user_id,
            )
        ).scalar_one_or_none()
        return member.role if member else None

    # ==================== 收藏论文 ====================

    def add_paper(
        self, workspace_id: int, paper_id: int, note: Optional[str] = None
    ) -> bool:
        """
        收藏论文到工作空间。

        输入:
            workspace_id: 工作空间 ID。
            paper_id: 论文 ID。
            note: 可选备注。

        输出:
            True 表示新收藏成功，False 表示已存在（幂等）。

        调用流程:
            1. 查 workspace_library 查重。
            2. 不存在 → INSERT。
            3. 异步触发 knowledge_update_job（增量知识抽取）。

        数据库:
            读: workspace_library（查重）。
            写: workspace_library INSERT。
        """
        existing = self.db.execute(
            select(WorkspaceLibrary).where(
                WorkspaceLibrary.workspace_id == workspace_id,
                WorkspaceLibrary.paper_id == paper_id,
            )
        ).scalar_one_or_none()

        if existing is not None:
            return False  # 幂等：已存在

        lib = WorkspaceLibrary(
            workspace_id=workspace_id,
            paper_id=paper_id,
            source="search",
            note=note,
        )
        self.db.add(lib)
        self.db.commit()

        # 异步触发知识更新（延迟导入）
        try:
            from app.tasks.jobs import knowledge_update_job
            knowledge_update_job(workspace_id, [paper_id])
        except Exception as exc:
            print(f"[WorkspaceService] 知识更新触发失败（不阻塞收藏）: {exc}")

        return True
