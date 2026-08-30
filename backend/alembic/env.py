"""
Alembic 迁移环境配置。

为什么存在:
    Alembic 默认从 alembic.ini 读取连接串和 metadata，
    但 ScholarSpace 的连接串由 app.core.config.Settings 统一管理（支持 .env 覆盖），
    metadata 由 app.models 包统一收集。
    本文件重写 Alembic 默认行为，让迁移脚本复用项目配置和 ORM。

关键点:
    1. 导入 app.models 触发全部 ORM 注册到 Base.metadata。
    2. 从 settings 读取 DATABASE_URL 注入 Alembic。
    3. 设置 target_metadata = Base.metadata，使 autogenerate 能感知全部表。
"""

import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

# 把 backend/ 加入 sys.path，保证 `import app` 可用。
# alembic 通常在 backend/ 目录下运行，但显式 add 避免路径歧义。
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

# 导入配置与全部 ORM。
# 顺序很重要：先 config 拿连接串，再 import models 让 metadata 收集表。
from app.core.config import settings  # noqa: E402
import app.models  # noqa: E402, F401  导入即注册全部 ORM 到 Base.metadata
from app.models.base import Base  # noqa: E402

# Alembic 配置对象
config = context.config

# 把 settings.DATABASE_URL 注入 Alembic，覆盖 alembic.ini 的空值。
config.set_main_option("sqlalchemy.url", settings.DATABASE_URL)

# 日志配置（alembic.ini 中定义）
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# 迁移目标 metadata：autogenerate 据此对比数据库与 ORM 差异。
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """
    离线模式：生成 SQL 脚本不连接数据库。
    适用于 CI 环境产出迁移 SQL 供 DBA 审计。
    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,  # 对比列类型变化，避免漏检
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """
    在线模式：连接数据库执行迁移。
    生产环境常用模式。
    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,  # 迁移不需要连接池
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
