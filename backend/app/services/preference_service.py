"""
用户偏好学习服务：Learning 闭环的异步偏好沉淀入口。

为什么存在:
    反馈处理的"权重更新"（user_ranking_weight）已在 feedback_service._bump_weight 同步完成，
    但"偏好沉淀"（user_preference）涉及四个维度的读取与 upsert，且需读取
    paper / venue_master / evidence_judgement / feedback_feature_event 多张表，
    放在 API 同步路径会拖慢 /feedback 响应。
    因此 submit_feedback 只 enqueue("preference_update") 投递异步任务，
    由 Worker 消费后调用本模块 PreferenceLearner.learn() 完成偏好写入。

设计原则:
    1. PreferenceLearner 只做"编排入口"——具体四维度 upsert 逻辑复用
       FeedbackService._update_user_preference()，避免偏好写入逻辑散落两处。
    2. learn() 在 Worker 进程的独立 DB Session 中执行，不影响 API 事务。
    3. 任一维度缺失数据（无 venue / 无 keywords / 无 evidence 判定）时静默跳过，
       不阻断其他维度更新，保证偏好沉淀的健壮性。

调用流程:
    POST /feedback → FeedbackService.submit_feedback()
        → enqueue("preference_update", user_id, feedback_id)  # 异步投递
    Worker → _handle_preference_update → PreferenceLearner.learn()
        → FeedbackService._update_user_preference()  # venue/year/topic/evidence upsert

数据库:
    读: paper_feedback、feedback_feature_event、paper、venue_master、evidence_judgement。
    写: user_preference（四维度 upsert）。
"""

from __future__ import annotations

from sqlalchemy.orm import Session


class PreferenceLearner:
    """
    用户偏好异步学习器。

    设计目的:
        作为 Worker 消费 preference_update 任务时的偏好沉淀入口。
        本类本身不承载维度计算细节，而是委托给 FeedbackService._update_user_preference()，
        保持"偏好写入逻辑只在 feedback 领域服务内定义一次"。

    维度映射（在 _update_user_preference 内落表）:
        venue    ← paper.venue_id → venue_master.canonical_name   value={venue_name: count}
        year     ← paper.year                                  value={min, max}
        topic    ← paper.keywords (JSON 数组)                   value={keyword: count}
        evidence ← evidence_judgement.verdict                   value={verdict: count}
        每个维度 sample_count += 1, last_feedback_id = feedback_id。
    """

    def __init__(self, db: Session):
        """
        初始化偏好学习器。

        输入:
            db: Worker 进程创建的独立 DB Session（由 get_db_session() 提供）。
                learn() 结束后由调用方（Worker handler 的 with 块）负责 close。
        """
        self.db = db

    def learn(self, user_id: int, feedback_id: int) -> None:
        """
        异步学习用户偏好。读 feedback_feature_event + paper → 写 user_preference。

        输入:
            user_id: 反馈所属用户 ID。
            feedback_id: 触发本次偏好更新的反馈 ID。

        输出: 无（副作用：upsert user_preference 多行）。

        调用流程:
            Worker._handle_preference_update(user_id, feedback_id)
            → PreferenceLearner.learn()
            → FeedbackService(self.db)._update_user_preference()  # 四维度 upsert + commit

        数据库:
            读: paper_feedback、feedback_feature_event、paper、venue_master、evidence_judgement。
            写: user_preference（venue/year/topic/evidence 四维度 upsert，由 _update_user_preference commit）。
        """
        # 延迟导入避免与 feedback_service / worker 形成模块级循环引用。
        from app.services.feedback_service import FeedbackService

        FeedbackService(self.db)._update_user_preference(user_id, feedback_id)
