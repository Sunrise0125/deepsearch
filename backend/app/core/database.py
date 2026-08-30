"""
数据库连接与会话管理模块。

为什么存在:
    ScholarSpace 所有业务表都存储在 PostgreSQL，
    Service / Agent / Workflow 层需要拿到 DB Session 才能读写数据。
    此模块统一管理：
        1. Engine：进程级连接池，由 SQLAlchemy 维护与 PostgreSQL 的物理连接；
        2. SessionFactory：线程安全的 Session 工厂；
        3. get_db 依赖：FastAPI 路由通过依赖注入获取 Session，请求结束自动关闭。

谁写入:
    - 应用启动时由本模块创建 Engine / SessionFactory。

谁读取:
    - FastAPI 路由通过 Depends(get_db) 拿到 Session。
    - 后台任务（如 RAG Worker）通过 contextmanager(get_db_session) 拿到 Session。
"""

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings

# SQLite 内存库不支持 pool_size / max_overflow / pool_recycle 参数，
# 需要根据 URL 选择不同的 create_engine 参数。
_is_sqlite = settings.DATABASE_URL.startswith("sqlite")

if _is_sqlite:
    # SQLite 路径：单连接 + StaticPool，便于同进程多线程共享（测试场景必需）
    from sqlalchemy.pool import StaticPool

    engine = create_engine(
        settings.DATABASE_URL,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        echo=settings.DEBUG and settings.ENV == "dev",
        future=True,
    )
else:
    # PostgreSQL / 其他生产数据库路径
    # 参数说明:
    #   pool_size:    连接池常驻连接数，应对日常请求。
    #   max_overflow: 高峰期允许临时新增的连接数，超过后等待。
    #   pool_recycle: 连接最大存活时间，避免被 PG 主动断开后报错。
    #   echo:         开发环境打印 SQL，便于调试；生产关闭。
    engine = create_engine(
        settings.DATABASE_URL,
        pool_size=settings.DB_POOL_SIZE,
        max_overflow=settings.DB_MAX_OVERFLOW,
        pool_recycle=settings.DB_POOL_RECYCLE,
        echo=settings.DEBUG and settings.ENV == "dev",
        future=True,
    )

# Session 工厂。
# expire_on_commit=False:
#   提交后对象仍可访问，避免 Service 层在 commit 后访问属性触发二次查询。
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
    class_=Session,
    future=True,
)


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI 依赖：每个请求获取一个独立 Session。

    使用方式:
        @app.get("/papers")
        def list_papers(db: Session = Depends(get_db)):
            ...

    生命周期:
        请求开始 -> 创建 Session
        请求结束 -> close() 释放连接回连接池

    异常处理:
        若路由抛错，Session 不会被 commit，但会 close，不会污染连接池。
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """
    非 Web 场景（如 Worker、初始化脚本）的 Session 上下文管理器。

    使用方式:
        with get_db_session() as db:
            db.add(paper)
            db.commit()

    与 get_db 区别:
        get_db 用于 FastAPI 依赖注入；
        本函数用于后台任务脚本等非请求上下文。
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
