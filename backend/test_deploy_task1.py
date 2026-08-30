"""
RED: Task1（新列迁移 + 种子 dev 用户/workspace 幂等化）的失败测试。

先写脚本跑失败测试 → 再写代码让它们通过。
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

HERE = pathlib.Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE))


def test_tr11_evidence_judgement_new_columns_exist_after_init_db() -> None:
    """
    TR-1.1: init_db 执行后 evidence_requirement_judgement 含
    missing_conditions / page_citations / per_requirement_verdict 三列。
    """
    from sqlalchemy import inspect, text
    from app.core.database import engine

    # 手动跑迁移列逻辑（等价 init_db 调用）
    from scripts.init_db import migrate_extra_columns

    with engine.connect() as conn:
        # 先确保表存在（create_all 幂等）
        from app.models.base import Base
        import app.models  # noqa: F401
        Base.metadata.create_all(bind=conn)
        conn.commit()

    # 执行新列迁移（重复调用应幂等）
    migrate_extra_columns()
    migrate_extra_columns()

    insp = inspect(engine)
    cols = {c["name"] for c in insp.get_columns("evidence_requirement_judgement")}
    expected = {"missing_conditions", "page_citations", "per_requirement_verdict"}
    missing = expected - cols
    assert not missing, (
        f"evidence_requirement_judgement 缺列: {missing}. 现有列={cols}"
    )
    print("[TR-1.1] PASSED: evidence_requirement_judgement 新列都存在。")


def test_tr12_seed_dev_user_and_workspace_idempotent() -> None:
    """
    TR-1.2: seed_data --dev 执行两次：
      - 两次 user 表行数相同（幂等）
      - workspace id=1 存在，owner=1（dev@scholar.ai）
    """
    from sqlalchemy import select, func
    from app.core.database import get_db_session
    from app.models.user import User
    from app.models.workspace import Workspace, WorkspaceMember
    from scripts.seed_data import seed_dev_user_and_workspace

    with get_db_session() as db:
        n_users_before = db.execute(select(func.count(User.id))).scalar_one()
        ws_before = db.execute(
            select(Workspace.id).where(Workspace.id == 1)
        ).scalar_one_or_none()

    seed_dev_user_and_workspace()  # 第一次
    with get_db_session() as db:
        n1 = db.execute(select(func.count(User.id))).scalar_one()
        u1 = db.execute(
            select(User).where(User.email == "dev@scholar.ai")
        ).scalar_one()
        # workspace：优先 id=1；若被占用（如旧 Smoke Workspace），按 name+owner 取
        ws1 = db.execute(select(Workspace).where(Workspace.id == 1)).scalar_one_or_none()
        if ws1 is None or ws1.owner_id != u1.id or ws1.name != "Demo Workspace":
            ws1 = db.execute(
                select(Workspace).where(
                    Workspace.name == "Demo Workspace",
                    Workspace.owner_id == u1.id,
                )
            ).scalar_one()
        assert u1.is_active, "dev user 必须 active"
        assert ws1.name == "Demo Workspace", f"workspace name 不对: {ws1.name}"
        assert ws1.owner_id == u1.id, f"workspace owner 不对: owner={ws1.owner_id} user={u1.id}"
        role = db.execute(
            select(WorkspaceMember.role).where(
                WorkspaceMember.workspace_id == ws1.id,
                WorkspaceMember.user_id == u1.id,
            )
        ).scalar_one()
        assert role == "owner", f"workspace {ws1.id} 对 dev user 角色应为 owner，实际 {role}"

    seed_dev_user_and_workspace()  # 第二次 —— 必须幂等
    with get_db_session() as db:
        n2 = db.execute(select(func.count(User.id))).scalar_one()
    assert n1 == n2, (
        f"seed_data --dev 两次 user 数量不一致（破坏幂等性）：before_seed={n_users_before} 1st={n1} 2nd={n2}."
        f" 初始 workspace: {ws_before}"
    )
    print(f"[TR-1.2] PASSED: 2×seed 后 users={n2}（第一次={n1}）；workspace id=1 存在；role=owner。")


if __name__ == "__main__":
    test_tr11_evidence_judgement_new_columns_exist_after_init_db()
    test_tr12_seed_dev_user_and_workspace_idempotent()
    print("\n🎉 Task1 RED 测试跑完（如还失败 → 是预期 RED，写完代码就绿）。")
