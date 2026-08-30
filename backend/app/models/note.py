"""
论文笔记与思维导图 ORM 模型。

为什么存在:
    ScholarSpace 在论文检索之外，还需要承载用户对论文的"沉淀与组织"能力。
    本模块提供两个核心实体：
        1. PaperNote：用户对论文的自由笔记（支持 markdown），可打标签、可置顶。
        2. PaperMindmap：用户基于论文构建的结构化思维导图（节点 + 边），
           帮助研究者梳理论文方法/贡献/关系。
    这两个实体共同支撑简历要求"支持论文思维导图与笔记"。

为什么拆成两张表:
    - paper_note：承载自由文本笔记，结构与论文正文独立，便于按 user/paper 检索。
    - paper_mindmap：承载结构化节点/边 JSON，更新带版本号，便于多版本回滚与冲突检测。
    二者都通过 (paper_id, user_id) 关联到论文与用户，且可挂载到 workspace 便于协作上下文。

谁写入:
    - paper_note: POST /papers/{paper_id}/notes、PATCH /notes/{note_id}。
    - paper_mindmap: POST /papers/{paper_id}/mindmap（创建或更新当前用户的导图）。

谁读取:
    - 前端论文详情页：展示当前用户对该论文的笔记与思维导图。
    - 工作空间协作者：通过 workspace_id 过滤查看成员沉淀的笔记/导图。
"""

from typing import Optional

from sqlalchemy import BigInteger, Boolean, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, IdMixin, TimestampMixin


class PaperNote(Base, IdMixin, TimestampMixin):
    """
    论文笔记表。

    业务定位:
        用户对某篇论文的自由笔记。一条笔记属于 (paper, user) 唯一上下文，
        可附加标签 JSON 数组、可置顶以便在笔记列表中优先展示。
        内容支持 markdown，前端按 markdown 渲染。

    设计说明:
        - tags 用 JSON 字符串存储而非关联表：标签为弱结构，不需要反向查询，
          用 Text + JSON 序列化即可，避免标签表带来的 JOIN 开销。
        - is_pinned 用于"置顶"语义，便于前端在笔记列表中优先展示。
        - workspace_id 可空：用户可把笔记挂到具体 workspace 便于协作场景，
          也可不挂（独立笔记）。
    """

    __tablename__ = "paper_note"

    # 所属论文ID。论文删除时级联删除笔记，避免孤儿数据。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 所属用户ID。用户删除时级联删除笔记。
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="用户ID",
    )

    # 所属工作空间ID，可空。挂到 workspace 便于协作上下文展示。
    workspace_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("workspace.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
        comment="工作空间ID，可空",
    )

    # 笔记内容（markdown）。Service 层不解析 markdown 语义，由前端渲染。
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="笔记内容，markdown")

    # 标签 JSON 数组字符串，如 '["method","contrast"]'。可空。
    tags: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="标签JSON数组"
    )

    # 是否置顶。置顶的笔记在前端列表中优先展示。
    is_pinned: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, comment="是否置顶"
    )


class PaperMindmap(Base, IdMixin, TimestampMixin):
    """
    论文思维导图表。

    业务定位:
        用户基于某篇论文构建的结构化思维导图，由节点（nodes）和边（edges）组成。
        一个 (paper, user) 可有一份导图（业务约定单用户单论文单导图，
        后续若需多份可再加 workspace_id 维度区分）。
        导图更新时 version 自增，便于乐观并发控制：前端编辑冲突时按 version 拒绝旧写。

    设计说明:
        - nodes / edges 用 JSON 字符串存储：导图结构是树/图，强结构化进关系表收益低，
          且前端通常整体加载/整体保存，用 Text + JSON 即可。
        - nodes 字段约定: [{id, label, type, content, x, y}]，包含坐标便于前端定位。
        - edges 字段约定: [{source, target, label}]，可空（孤立节点导图）。
        - version 每次 PATCH 自增，便于"乐观锁"防丢失更新。
    """

    __tablename__ = "paper_mindmap"

    # 所属论文ID。论文删除时级联删除导图。
    paper_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("paper.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="论文ID",
    )

    # 所属用户ID。用户删除时级联删除导图。
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        comment="用户ID",
    )

    # 所属工作空间ID，可空。挂到 workspace 便于协作上下文展示。
    workspace_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("workspace.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
        comment="工作空间ID，可空",
    )

    # 导图标题。
    title: Mapped[str] = mapped_column(String(256), nullable=False, comment="导图标题")

    # 节点 JSON 数组字符串。
    # 约定结构: [{"id": str, "label": str, "type": str, "content": str, "x": float, "y": float}]
    nodes: Mapped[str] = mapped_column(Text, nullable=False, comment="节点JSON数组")

    # 边 JSON 数组字符串，可空。
    # 约定结构: [{"source": str, "target": str, "label": str}]
    edges: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="边JSON数组"
    )

    # 版本号，创建时为 1，每次更新 +1，用于乐观并发控制。
    version: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, comment="版本号，每次更新+1"
    )
