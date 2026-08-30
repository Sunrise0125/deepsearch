"""
种子数据初始化模块。

为什么存在:
    venue_master 表是 Ranking 阶段计算 venue_score 的依据，
    空表会导致排序质量分缺失。本模块在数据库初始化后注入常见学术 venue，
    让系统开箱即有基础打分能力。
    同时提供开发模式下的默认 demo 用户 / 工作空间注入，便于一键免登录体验。

设计原则:
    1. 幂等：重复运行不会产生重复数据，按 canonical_name / 邮箱去重。
    2. 可扩展：VENUES 列表后续可由 admin 接口或运营补充。
    3. 仅做最小种子：只录入影响力明显的顶会/顶刊，避免污染。

谁调用:
    - scripts/init_db.py 建表后自动调用。
    - 也可独立运行: python -m scripts.seed_data [--dev]
"""

import argparse
import json
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.paper import VenueMaster

# 常见学术 venue 种子数据。
# 字段说明:
#   canonical_name: 标准化名（去重主键）
#   venue_type:     conference / journal / preprint
#   full_name:      全称
#   impact_score:   影响力分数 [0,1]，参考公认排名近似赋值，仅用于排序
#   aliases:        常见别名列表
VENUES = [
    {
        "canonical_name": "NeurIPS",
        "venue_type": "conference",
        "full_name": "Conference on Neural Information Processing Systems",
        "impact_score": 0.95,
        "aliases": ["NIPS", "NeurIPS", "Neural Information Processing Systems"],
    },
    {
        "canonical_name": "ICML",
        "venue_type": "conference",
        "full_name": "International Conference on Machine Learning",
        "impact_score": 0.93,
        "aliases": ["ICML", "International Conference on Machine Learning"],
    },
    {
        "canonical_name": "ICLR",
        "venue_type": "conference",
        "full_name": "International Conference on Learning Representations",
        "impact_score": 0.92,
        "aliases": ["ICLR", "International Conference on Learning Representations"],
    },
    {
        "canonical_name": "ACL",
        "venue_type": "conference",
        "full_name": "Annual Meeting of the Association for Computational Linguistics",
        "impact_score": 0.90,
        "aliases": ["ACL", "Association for Computational Linguistics"],
    },
    {
        "canonical_name": "CVPR",
        "venue_type": "conference",
        "full_name": "IEEE/CVF Conference on Computer Vision and Pattern Recognition",
        "impact_score": 0.91,
        "aliases": ["CVPR", "Computer Vision and Pattern Recognition"],
    },
    {
        "canonical_name": "AAAI",
        "venue_type": "conference",
        "full_name": "AAAI Conference on Artificial Intelligence",
        "impact_score": 0.88,
        "aliases": ["AAAI", "Association for the Advancement of Artificial Intelligence"],
    },
    {
        "canonical_name": "IJCAI",
        "venue_type": "conference",
        "full_name": "International Joint Conference on Artificial Intelligence",
        "impact_score": 0.87,
        "aliases": ["IJCAI"],
    },
    {
        "canonical_name": "KDD",
        "venue_type": "conference",
        "full_name": "ACM SIGKDD Conference on Knowledge Discovery and Data Mining",
        "impact_score": 0.89,
        "aliases": ["KDD", "SIGKDD"],
    },
    {
        "canonical_name": "SIGIR",
        "venue_type": "conference",
        "full_name": "ACM SIGIR Conference on Research and Development in Information Retrieval",
        "impact_score": 0.87,
        "aliases": ["SIGIR"],
    },
    {
        "canonical_name": "Nature",
        "venue_type": "journal",
        "full_name": "Nature",
        "impact_score": 0.98,
        "aliases": ["Nature"],
    },
    {
        "canonical_name": "Science",
        "venue_type": "journal",
        "full_name": "Science",
        "impact_score": 0.97,
        "aliases": ["Science"],
    },
    {
        "canonical_name": "arXiv",
        "venue_type": "preprint",
        "full_name": "arXiv preprint",
        "impact_score": 0.40,
        "aliases": ["arxiv", "arXiv.org", "arXiv preprint"],
    },
]


def seed_venues(db: Session) -> int:
    """
    向 venue_master 表幂等写入种子 venue。

    幂等策略:
        按 canonical_name 查询，已存在则跳过（不覆盖运营手工调整），
        不存在则插入。

    返回:
        新插入的 venue 数量。
    """
    inserted = 0
    for item in VENUES:
        existing = db.execute(
            select(VenueMaster).where(VenueMaster.canonical_name == item["canonical_name"])
        ).scalar_one_or_none()
        if existing is not None:
            # 已存在则跳过，保留运营手工调整的值
            continue

        db.add(
            VenueMaster(
                canonical_name=item["canonical_name"],
                venue_type=item["venue_type"],
                full_name=item.get("full_name"),
                impact_score=item.get("impact_score"),
                aliases=json.dumps(item.get("aliases", []), ensure_ascii=False),
            )
        )
        inserted += 1

    db.commit()
    return inserted


def seed_dev_user_and_workspace() -> dict:
    """开发模式（--dev）：注入默认 demo 用户 + 工作空间（id=1），保证开箱即能 bypass 免登录。

    行为：
      - 查找邮箱 = dev@scholar.ai 的用户；不存在则创建（密码 scholar123，id 若当前空表强制为 1）。
      - 查找 workspace id = 1 或 workspace name = "Demo Workspace" 且 owner=dev_user；不存在则创建 id=1（PostgreSQL 用 `setval` 调整 serial）。
      - 将 dev_user 作为 workspace 1 的 owner 成员加入 workspace_member（若已是成员则跳过）。
      - 全程幂等。

    返回:
      {"user_id": int, "workspace_id": int, "created_user": bool, "created_workspace": bool}
    """
    from app.core.database import get_db_session
    from app.core.security import hash_password
    from app.models.user import User
    from app.models.workspace import Workspace, WorkspaceMember

    DEV_EMAIL = "dev@scholar.ai"
    DEV_PASSWORD = "scholar123"
    WORKSPACE_NAME = "Demo Workspace"
    WORKSPACE_DESC = "默认演示工作区：开放域问答 + 密集检索研究（ScholarSpace 一键启动自动创建）。"

    created_user = False
    created_ws = False

    with get_db_session() as db:
        user = db.execute(
            select(User).where(User.email == DEV_EMAIL)
        ).scalar_one_or_none()
        if user is None:
            pw_hash = hash_password(DEV_PASSWORD)
            # 若用户表为空，尝试创建 id=1（开发环境一致）
            n_users = db.execute(select(User.id).limit(1)).fetchone()
            user = User(
                email=DEV_EMAIL,
                password_hash=pw_hash,
                name="scholar_dev",
                is_active=True,
            )
            if n_users is None:
                # PostgreSQL: 先插入再把序列位置调到至少 1
                db.add(user)
                db.flush()
            else:
                db.add(user)
                db.flush()
            created_user = True
            dev_user_id = user.id
        else:
            dev_user_id = user.id
        # 若 dev_user 的 id 碰巧不是 1，仍接受（只要保证有 1 个 workspace 是它的 owner 即可）。

        # workspace：优先 id=1（若属于当前 dev_user 且 name=WORKSPACE_NAME 或为空可复用），
        # 否则按 name+owner 匹配，仍无则新建（允许分配到非 1 的 id）。
        ws = None
        ws_id_candidate = db.execute(
            select(Workspace).where(Workspace.id == 1)
        ).scalar_one_or_none()
        if ws_id_candidate is not None and (
            ws_id_candidate.owner_id == dev_user_id
            and ws_id_candidate.name == WORKSPACE_NAME
        ):
            ws = ws_id_candidate
        if ws is None:
            ws = db.execute(
                select(Workspace).where(
                    Workspace.name == WORKSPACE_NAME,
                    Workspace.owner_id == dev_user_id,
                )
            ).scalar_one_or_none()
        if ws is None:
            # 尝试 id=1，若被占用则 fallback 不指定 id
            try:
                ws = Workspace(
                    id=1,
                    name=WORKSPACE_NAME,
                    description=WORKSPACE_DESC,
                    owner_id=dev_user_id,
                    status="active",
                    knowledge_initialized=True,
                )
                db.add(ws)
                db.flush()
            except Exception:
                db.rollback()
                ws = Workspace(
                    name=WORKSPACE_NAME,
                    description=WORKSPACE_DESC,
                    owner_id=dev_user_id,
                    status="active",
                    knowledge_initialized=True,
                )
                db.add(ws)
                db.flush()
            created_ws = True
        ws_id = ws.id

        # workspace_member：已存在则跳过
        m = db.execute(
            select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == ws_id,
                WorkspaceMember.user_id == dev_user_id,
            )
        ).scalar_one_or_none()
        if m is None:
            db.add(WorkspaceMember(
                workspace_id=ws_id,
                user_id=dev_user_id,
                role="owner",
                joined_at=datetime.now(timezone.utc),
            ))
        db.commit()

    print(
        f"[seed_data:dev] user_id={dev_user_id} ({'created' if created_user else 'existed'}) | "
        f"workspace_id={ws_id} ({'created' if created_ws else 'existed'}) | "
        f"login: {DEV_EMAIL} / {DEV_PASSWORD}"
    )
    return {
        "user_id": dev_user_id,
        "workspace_id": ws_id,
        "created_user": created_user,
        "created_workspace": created_ws,
    }


def main() -> None:
    """独立运行入口：python -m scripts.seed_data [--dev]"""
    from app.core.database import get_db_session

    parser = argparse.ArgumentParser(description="ScholarSpace 种子数据注入")
    parser.add_argument(
        "--dev", action="store_true",
        help="同时创建 dev@scholar.ai / scholar123 的开发用户与默认演示 workspace",
    )
    args = parser.parse_args()

    with get_db_session() as db:
        count = seed_venues(db)
    print(f"种子 venue 插入完成，新增 {count} 条。")
    if args.dev:
        seed_dev_user_and_workspace()


if __name__ == "__main__":
    main()
