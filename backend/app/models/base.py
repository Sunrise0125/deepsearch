"""
ORM 基类与公共 Mixin 定义模块。

为什么存在:
    ScholarSpace 数据表非常多（用户/Workspace/论文/搜索/Evidence/Knowledge/Learning），
    但每张表都有共同的字段：主键、创建时间、更新时间。
    把这些公共字段抽到 Mixin，可以：
        1. 避免每张表重复定义；
        2. 统一字段命名，方便 Service 层统一处理；
        3. 给每个字段写一次中文注释，所有表共享。

谁写入:
    - ORM 定义时由各 models/*.py 文件继承。
    - 数据写入时 created_at / updated_at 由数据库默认值或 ORM 事件自动填充。

谁读取:
    - Service 层查询时统一返回时间字段给前端。
    - 排查问题时按 created_at 定位数据生成时间。
"""

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Integer, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """
    所有 ORM 模型的统一基类。

    设计说明:
        使用 SQLAlchemy 2.0 的 DeclarativeBase，配合 Mapped / mapped_column
        提供类型注解友好的 ORM 写法，便于 IDE 提示和静态检查。
    """

    def to_dict(self) -> dict[str, Any]:
        """
        将 ORM 对象转为字典，便于日志输出和 API 响应。

        使用场景:
            Service 层日志调试、简化的序列化场景。
            正式 API 响应应使用 Pydantic Schema，不依赖此方法。
        """
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


class IdMixin:
    """
    主键 Mixin。

    为什么存在:
        所有业务表统一使用 BIGINT 自增主键，避免 UUID 索引性能问题，
        也避免后续分库分表时主键冲突。

    字段说明:
        id: 表主键，由数据库自增填充，业务层不主动写入。
    """

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
        comment="表主键，自增",
    )


class TimestampMixin:
    """
    时间戳 Mixin。

    为什么存在:
        所有业务表都需要记录数据创建和最近一次更新时间，
        用于排查数据问题、追溯流程节点。

    字段说明:
        created_at:
            数据创建时间。
            写入方: 数据库 DEFAULT，由 INSERT 时自动填充。
            读取方: 排查问题时按时间排序定位记录。

        updated_at:
            数据最近一次更新时间。
            写入方: 数据库 ON UPDATE 触发器或 ORM 事件自动更新。
            读取方: 判断记录是否最近被修改，用于增量同步。
    """

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        comment="创建时间，由数据库默认值填充",
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
        comment="更新时间，由数据库 ON UPDATE 自动更新",
    )
