"""一次性脚本：验证 GAP-1/GAP-2 修复已对齐。

验证点：
1. UserRankingWeight 默认值：6 项总和 = 1.0（w_semantic/w_venue/w_freshness/w_preference/w_citation/w_influential）。
2. RankingResult 新列 citation_score / influential_score 能 INSERT + SELECT。
3. RankingService._load_weights 从真实 ORM 行读取 6 项后与 DEFAULT_WEIGHTS 完全一致。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import app.models as m
from app.models.learning import UserRankingWeight
from app.models.search import RankingResult
from app.models.user import User
from app.retrieval.ranking import DEFAULT_WEIGHTS, RankingService, _RankWeights


def main():
    engine = create_engine(
        "sqlite:///:memory:",
        future=True,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    m.Base.metadata.create_all(engine)

    with Session(engine) as db:
        # -------- GAP-2 默认值校验 --------
        u = User(email="gap@test.com", name="gap", password_hash="x")
        db.add(u)
        db.flush()
        # 让 ORM 填入默认值
        w = UserRankingWeight(user_id=u.id)
        db.add(w)
        db.commit()
        row = db.execute(
            select(UserRankingWeight).where(UserRankingWeight.user_id == u.id)
        ).scalar_one()
        total = (
            row.w_semantic
            + row.w_venue
            + row.w_freshness
            + row.w_preference
            + row.w_citation
            + row.w_influential
        )
        print(
            f"[GAP-2] 6 项权重: sem={row.w_semantic} ven={row.w_venue} "
            f"fre={row.w_freshness} pref={row.w_preference} "
            f"cit={row.w_citation} inf={row.w_influential}  sum={total:.4f}"
        )
        assert abs(total - 1.0) < 1e-6, f"GAP-2 总和未归一: {total}"
        # 与 retrieval/ranking.py DEFAULT_WEIGHTS 对齐
        assert abs(row.w_semantic - DEFAULT_WEIGHTS["semantic"]) < 1e-6
        assert abs(row.w_venue - DEFAULT_WEIGHTS["venue"]) < 1e-6
        assert abs(row.w_freshness - DEFAULT_WEIGHTS["freshness"]) < 1e-6
        assert abs(row.w_preference - DEFAULT_WEIGHTS["preference"]) < 1e-6
        assert abs(row.w_citation - DEFAULT_WEIGHTS["citation"]) < 1e-6
        assert abs(row.w_influential - DEFAULT_WEIGHTS["influential"]) < 1e-6
        print("[GAP-2] 与 DEFAULT_WEIGHTS 完全一致 ✅")

        # RankingService._load_weights 能正确读取新列
        rw = RankingService(db=db)._load_weights(u.id)
        assert isinstance(rw, _RankWeights)
        assert abs(rw.w_citation - DEFAULT_WEIGHTS["citation"]) < 1e-6
        assert abs(rw.w_influential - DEFAULT_WEIGHTS["influential"]) < 1e-6
        print("[GAP-2] RankingService._load_weights 读 6 项成功 ✅")

        # -------- GAP-1 列存在 --------
        rr = RankingResult(
            session_id=99999,  # 不存在但 SQLite FK defer 不强制，我们只测列
            paper_id=0,
            rank=1,
            semantic_score=0.5,
            venue_score=0.5,
            freshness_score=0.5,
            preference_score=0.5,
            citation_score=0.8,      # GAP-1
            influential_score=0.9,   # GAP-1
            final_score=0.66,
        )
        # SQLite FK 为了绕过引用不存在 paper / session，临时用 PRAGMA
        db.execute(__import__("sqlalchemy").text("PRAGMA foreign_keys = OFF"))
        db.add(rr)
        db.commit()
        got = db.execute(
            select(RankingResult.citation_score, RankingResult.influential_score)
            .where(RankingResult.rank == 1)
        ).one()
        assert got.citation_score == 0.8 and got.influential_score == 0.9, got
        print(f"[GAP-1] citation_score={got.citation_score} influential_score={got.influential_score} INSERT+SELECT OK ✅")
        db.execute(__import__("sqlalchemy").text("PRAGMA foreign_keys = ON"))

    print("\n全部 GAP-1/GAP-2 验证通过。")


if __name__ == "__main__":
    main()
