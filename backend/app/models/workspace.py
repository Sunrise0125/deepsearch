"""
Workspace 模块 ORM 模型。

为什么存在:
    ScholarSpace 的核心抽象是"研究工作空间"。
    一个 Workspace 代表用户长期投入的一个科研方向（如"LLM Agent 研究"），
    其下沉淀该方向的 Concept / Method / Topic / Representative Paper，
    并作为后续搜索、Evidence 检索、个性化排序的"领域上下文"。

为什么拆成三张表:
    - workspace:          工作空间本身的元信息。
    - workspace_member:   成员关系，支持多人协作同一 Workspace。
    - workspace_library:  工作空间下"收藏的论文库"，区分于全库 paper 表，
                          一个论文可被多个 Workspace 收藏。

谁写入:
    - workspace:         WorkspaceService.create() 时创建，由 Domain Initializer Agent 初始化。
    - workspace_member:  创建者自动成为 owner，后续邀请协作成员时插入。
    - workspace_library: 搜索结果中"收藏到工作空间"或 Domain Initializer 自动收录代表论文时插入。

谁读取:
    - 搜索 Workflow: 加载 workspace 知识作为 Query Planner 输入。
    - 知识服务: 按 workspace 聚合 Concept/Method/Topic。
    - 个性化排序: 按 workspace 加载 user_preference。
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import BigInteger, DateTime, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, IdMixin, TimestampMixin


class Workspace(Base, IdMixin, TimestampMixin):
    """
    工作空间表。

    业务定位:
        承载一个长期研究方向的元信息，是知识沉淀、搜索、个性化的根节点。
    """

    __tablename__ = "workspace"

    # 工作空间名称，由用户输入。
    name: Mapped[str] = mapped_column(String(128), nullable=False, comment="工作空间名称")

    # 用户输入的研究方向描述，Domain Initializer 据此抽取初始 Concept/Method。
    description: Mapped[str] = mapped_column(Text, nullable=False, comment="研究方向描述")

    # 创建者用户ID。Index 便于按用户列出所有 Workspace。
    owner_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="创建者用户ID",
    )

    # 工作空间状态。
    # 取值: initializing(初始化中) / active(正常) / archived(归档)。
    # Domain Initializer 进行中时为 initializing，完成后切换为 active。
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="initializing", comment="工作空间状态"
    )

    # 知识初始化是否完成。Domain Initializer 完成后置 True。
    knowledge_initialized: Mapped[bool] = mapped_column(
        default=False, comment="领域知识是否已完成初始化"
    )

    # 知识初始化完成时间，用于排查 Domain Initializer 卡死问题。
    knowledge_initialized_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, comment="知识初始化完成时间"
    )


class WorkspaceMember(Base, IdMixin, TimestampMixin):
    """
    工作空间成员关系表。

    业务定位:
        一个 Workspace 可被多个用户协作，本表承载成员与角色。
        约束: (workspace_id, user_id) 唯一，避免重复加人。
    """

    __tablename__ = "workspace_member"
    __table_args__ = (
        # 唯一约束：同一用户在同一 Workspace 只能有一条成员记录。
        UniqueConstraint("workspace_id", "user_id", name="uq_workspace_member"),
    )

    # 所属工作空间ID。
    workspace_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("workspace.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="工作空间ID",
    )

    # 成员用户ID。
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="成员用户ID",
    )

    # 成员角色: owner / editor / viewer。
    # owner 可删除 Workspace；editor 可搜索收藏论文；viewer 只读。
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="viewer", comment="成员角色")

    # 加入时间。与 created_at 区别: created_at 是表记录创建时间，
    # joined_at 是业务上"成为成员"的时间，二者通常一致，保留 joined_at 便于业务语义。
    joined_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, comment="加入工作空间时间"
    )


class WorkspaceLibrary(Base, IdMixin, TimestampMixin):
    """
    工作空间论文收藏库表。

    业务定位:
        搜索结果中用户"收藏到工作空间"的论文，以及 Domain Initializer 自动收录的
        代表论文都记入此表。一个论文可被多个 Workspace 收藏。

    与 paper 表关系:
        paper 是全库论文元数据，本表是"workspace 视角的收藏关系"。
        拆分避免 paper 表膨胀大量收藏关系字段，且便于按 workspace 高效查询。
    """

    __tablename__ = "workspace_library"
    __table_args__ = (
        # 唯一约束：同一论文在同一 Workspace 只能收藏一次。
        UniqueConstraint("workspace_id", "paper_id", name="uq_workspace_library"),
    )

    # 所属工作空间ID。
    workspace_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("workspace.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="工作空间ID",
    )

    # 收藏的论文ID。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 收藏来源: search(搜索结果) / domain_init(领域初始化) / manual(手动录入)。
    # 用于区分代表论文和用户主动收藏的论文。
    source: Mapped[str] = mapped_column(
        String(32), nullable=False, default="search", comment="收藏来源"
    )

    # 用户备注，可空。
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True, comment="收藏备注")
