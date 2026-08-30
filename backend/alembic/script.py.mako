"""${message}

Revision ID: ${up_revision}
Revises: ${down_revision | comma,n}
Create Date: ${create_date}

说明:
    本文件由 Alembic 自动生成，请勿手动修改结构。
    手动调整请新增 revision。
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
${imports if imports else ""}

# 迁移版本号
revision: str = ${repr(up_revision)}
# 上一版本号
down_revision: Union[str, None] = ${repr(down_revision)}
# 分支标识
branch_labels: Union[str, Sequence[str], None] = ${repr(branch_labels)}
# 依赖标识
depends_on: Union[str, Sequence[str], None] = ${repr(depends_on)}


def upgrade() -> None:
    """升级迁移：${up_revision}。"""
    ${upgrades if upgrades else "pass"}


def downgrade() -> None:
    """回滚迁移：${up_revision}。"""
    ${downgrades if downgrades else "pass"}
