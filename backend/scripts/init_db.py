"""
数据库一键初始化脚本。

为什么存在:
    提供一条命令完成"建表 + 种子数据"的初始化能力，
    让本地开发和 Docker 首次启动无需手动执行多步 SQL。

为什么不直接用 alembic upgrade:
    - alembic 首次使用需要先 autogenerate 出 initial migration，
      本脚本用 metadata.create_all 直接建表，与 ORM 100% 一致，零漂移风险。
    - 后续增量迁移再用 alembic revision --autogenerate / upgrade head。
    - 二者互补：本脚本负责"从 0 到 1"，alembic 负责"从 1 到 N"。

使用方式:
    cd backend
    python -m scripts.init_db          # 建表 + 种子
    python -m scripts.init_db --tables  # 仅建表不种子（调试用）

前置条件:
    PostgreSQL 已启动且 DATABASE_URL 可连通。
"""

import argparse
import sys
from pathlib import Path

# 把 backend/ 加入 sys.path，保证 import app 可用
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import inspect, text  # noqa: E402

from app.core.database import engine  # noqa: E402
from app.core.database import get_db_session  # noqa: E402

# 导入 models 包触发全部 ORM 注册到 Base.metadata
import app.models  # noqa: E402, F401
from app.models.base import Base  # noqa: E402

from scripts.seed_data import seed_venues  # noqa: E402


def create_all_tables() -> None:
    """
    根据 Base.metadata 创建全部业务表。

    特性:
        - create_all 是幂等的：已存在的表不会被重建。
        - 不会删除已存在的表，安全可重复执行。
    """
    print("[1/2] 开始创建业务表...")
    Base.metadata.create_all(bind=engine)

    # 打印建表结果便于确认
    inspector = inspect(engine)
    tables = sorted(inspector.get_table_names())
    print(f"已创建/确认表 {len(tables)} 张:")
    for name in tables:
        print(f"  - {name}")

    # 创建 pg_trgm GIN 索引（BM25 检索加速）
    # PostgreSQL 专用：search_text 上建 trigram GIN 索引，让 ILIKE '%keyword%' 走索引 O(log N)。
    # SQLite 无此扩展，静默跳过（BM25Retriever 退化为全表扫 + 内存 BM25）。
    _create_trgm_gin_index(engine)

    # 增量列迁移（保证老库也能无痛跟上新 ORM 列）
    migrate_extra_columns()


def migrate_extra_columns(eng=None) -> None:
    """通用增量列迁移：对比 Base.metadata 中所有 ORM 列与现有 DB 表结构，
    对缺失的列自动执行 ALTER TABLE ADD COLUMN（支持 PG / SQLite）。

    背景:
      - 老数据库（前几阶段创建）的表往往缺新 ORM 字段（如 workspace_concept.embedding、
        evidence_requirement_judgement.missing_conditions 等），
        直接跑业务查询会报 UndefinedColumn。
      - 这里不再枚举列名，改为以 ORM 为"真理源"自动对齐，保证向前兼容。

    特性：
      - 幂等：重复执行 0 次 DDL（缺什么补什么，已存在跳过）。
      - 安全：仅加列、不删列、不改列类型，不破坏既有数据。
      - 容错：单表/单列失败打印警告后继续（不阻塞启动）。
    """
    from sqlalchemy import inspect, text as _text  # inline 避免 __all__ 污染
    from sqlalchemy.schema import CreateColumn

    if eng is None:
        from app.core.database import engine as _eng
        eng = _eng
    dialect = eng.dialect.name
    insp = inspect(eng)

    total_added = 0
    total_skipped = 0
    total_tables = 0

    for table_name, sa_table in Base.metadata.tables.items():
        # 若表根本不存在，create_all 会负责创建，这里跳过
        if not insp.has_table(table_name):
            continue
        try:
            existing_cols = {c["name"] for c in insp.get_columns(table_name)}
        except Exception:  # noqa: BLE001
            continue
        missing_sa_cols = [c for c in sa_table.columns if c.name not in existing_cols]
        if not missing_sa_cols:
            total_skipped += len(existing_cols)
            continue
        total_tables += 1
        added = 0
        with eng.connect() as conn:
            # 关键：每表在独立连接上直接 AUTOCOMMIT 提交，避免嵌套事务回滚。
            try:
                for col in missing_sa_cols:
                    ddl_col = col.copy()
                    if not ddl_col.nullable and ddl_col.default is None:
                        # 老库缺列时 NOT NULL + 无 DEFAULT 会 ADD 失败 → 降级 nullable
                        ddl_col.nullable = True
                    cc = CreateColumn(ddl_col)
                    try:
                        compiled = cc.compile(dialect=eng.dialect)
                    except Exception as exc:  # noqa: BLE001
                        print(
                            f"[init_db] 跳过列 {table_name}.{col.name}："
                            f"无法编译列类型 DDL: {exc}"
                        )
                        continue
                    col_ddl = str(compiled).strip()
                    if dialect == "postgresql":
                        stmt = f'ALTER TABLE "{table_name}" ADD COLUMN IF NOT EXISTS {col_ddl}'
                    else:
                        stmt = f'ALTER TABLE "{table_name}" ADD COLUMN {col_ddl}'
                    try:
                        with conn.begin():
                            conn.execute(_text(stmt))
                        added += 1
                    except Exception as exc:  # noqa: BLE001
                        msg = str(exc).lower()
                        if "duplicate column" in msg or "already exists" in msg:
                            continue
                        print(
                            f"[init_db] 失败：ALTER {table_name} ADD {col.name} "
                            f"(DDL 已省略)：{exc}"
                        )
                        continue
                    # COMMENT（PG）
                    if dialect == "postgresql" and getattr(col, "comment", None):
                        comment_esc = str(col.comment).replace("'", "''")
                        try:
                            with conn.begin():
                                conn.execute(_text(
                                    f"COMMENT ON COLUMN \"{table_name}\".\"{col.name}\" IS '{comment_esc}'"
                                ))
                        except Exception:  # noqa: BLE001
                            pass
            except Exception as exc:  # noqa: BLE001
                print(f"[init_db] 处理表 {table_name} 增量迁移异常（忽略）：{exc}")
        total_added += added

    print(
        f"[init_db] 通用增量列迁移完成：扫描 {len(Base.metadata.tables)} 张表，"
        f"更新 {total_tables} 张表，新增 {total_added} 列（老列 {total_skipped} 跳过）。"
    )

    # 额外步骤：对"老 DB 有 NOT NULL 列但 ORM 已删除"做兼容处理
    # 典型：旧 abstract_judgement.result 为 NOT NULL VARCHAR，新 ORM 无此字段
    # → 改为 NULLABLE，避免新代码 INSERT 时报 NotNullViolation
    _relax_dangling_notnull_columns(eng)

    # 仍保留专项 EvidenceJudgement 三列提示（兼容旧测试期望输出；实际通用迁移已覆盖）
    _migrate_evidence_columns_legacy_log(eng)


def _relax_dangling_notnull_columns(eng) -> None:
    """将"DB 存在但 ORM 未声明"的 NOT NULL 列改为 NULLABLE，破坏数据写入。

    背景:
        多次迭代后 ORM 常删除旧字段（如 abstract_judgement.result、reason），
        但老 DB 仍保留该列且为 NOT NULL；新代码 INSERT 不会写这些列，
        PG 直接抛 NotNullViolation。
    """
    from sqlalchemy import inspect as _insp, text as _text2

    dialect = eng.dialect.name
    if dialect != "postgresql":
        return  # 只处理 PG（其他库如 SQLite NOT NULL 容忍度更高）
    try:
        insp = _insp(eng)
    except Exception:  # noqa: BLE001
        return
    changed = 0
    for table_name, sa_table in Base.metadata.tables.items():
        if not insp.has_table(table_name):
            continue
        try:
            db_cols = {
                c["name"]: c for c in insp.get_columns(table_name)
            }
        except Exception:  # noqa: BLE001
            continue
        orm_cols = {c.name for c in sa_table.columns}
        dangling_notnull = [
            (name, info) for name, info in db_cols.items()
            if name not in orm_cols and info.get("nullable") is False
        ]
        if not dangling_notnull:
            continue
        with eng.connect() as conn:
            for col_name, _info in dangling_notnull:
                try:
                    with conn.begin():
                        conn.execute(_text2(
                            f'ALTER TABLE "{table_name}" ALTER COLUMN "{col_name}" DROP NOT NULL'
                        ))
                    changed += 1
                except Exception:  # noqa: BLE001
                    pass
    if changed:
        print(f"[init_db] 兼容处理：{changed} 个冗余 NOT NULL 列 → NULLABLE（ORM 已删但 DB 残留）")
    else:
        print("[init_db] 冗余 NOT NULL 列检查通过：无需要放宽的列")


def _migrate_evidence_columns_legacy_log(eng) -> None:
    """仅打印 EvidenceJudgement 三列状态（旧版日志，便于排查历史遗留迁移）。"""
    from sqlalchemy import inspect as _insp
    from sqlalchemy import text as _text
    try:
        cols = {c["name"] for c in _insp(eng).get_columns("evidence_requirement_judgement")}
    except Exception:  # noqa: BLE001
        return
    want = {"missing_conditions", "page_citations", "per_requirement_verdict"}
    ok = len(want & cols)
    print(
        f"[init_db] evidence_requirement_judgement 专项列状态："
        f"{ok}/{len(want)} 列存在。"
    )


def _create_trgm_gin_index(eng) -> None:
    """创建 pg_trgm GIN 索引（PostgreSQL 专用，SQLite 静默跳过）。

    paper_search_profile.search_text 上建 trigram GIN 索引，
    让 BM25Retriever 的 ILIKE '%keyword%' 走索引 O(log N) 而非全表扫。

    调用流程:
        1. 检测 dialect 是否为 postgresql，非 PG 则跳过。
        2. CREATE EXTENSION IF NOT EXISTS pg_trgm（幂等）。
        3. CREATE INDEX IF NOT EXISTS ... USING gin (search_text gin_trgm_ops)（幂等）。
    """
    dialect = eng.dialect.name
    if dialect != "postgresql":
        print(f"[init_db] dialect={dialect} 非 postgresql，跳过 pg_trgm GIN 索引")
        return
    try:
        with eng.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm;"))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_paper_search_profile_search_text_trgm "
                "ON paper_search_profile USING gin (search_text gin_trgm_ops);"
            ))
            conn.commit()
        print("[init_db] pg_trgm GIN 索引已创建 (paper_search_profile.search_text)")
    except Exception as exc:
        print(f"[init_db] pg_trgm GIN 索引创建失败（不影响建表）: {exc}")


def run_seed() -> None:
    """执行种子数据注入。"""
    print("[2/2] 开始注入种子数据...")
    with get_db_session() as db:
        count = seed_venues(db)
    print(f"种子数据注入完成，新增 venue {count} 条。")


def main() -> None:
    """脚本主入口。"""
    parser = argparse.ArgumentParser(description="ScholarSpace 数据库初始化")
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="仅建表，不注入种子数据",
    )
    args = parser.parse_args()

    create_all_tables()
    if not args.tables_only:
        run_seed()

    print("\n数据库初始化完成。")
    print("提示: 后续增量迁移请使用 alembic revision --autogenerate / alembic upgrade head")


if __name__ == "__main__":
    main()
