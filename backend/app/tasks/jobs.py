"""
任务定义：异步 Job 函数（Redis Streams 投递）。

为什么存在:
    把每个异步任务封装为独立函数，通过 enqueue 投递到 Redis Stream。
    Worker 从 Stream 消费后执行 worker.py 中注册的 handler。

已注册 Jobs:
    - workspace_init_job: 工作空间初始化（检索 + 知识抽取 + 快照）
    - knowledge_update_job: 增量知识更新
    - deep_verify_job: 深度证据验证
    - preference_update_job: 排序权重学习

调用流程:
    Service 层 → jobs.workspace_init_job(ws_id)
               → enqueue("workspace_init", workspace_id=ws_id)
               → Redis XADD
               → Worker consume → handler → Workflow → Service/Agent
"""

from typing import Optional

from app.tasks.worker import enqueue


# ==================== 工作空间初始化 ====================

def workspace_init_job(workspace_id: int) -> Optional[str]:
    """
    工作空间初始化任务。

    输入: workspace_id
    调用流程: WorkspaceService.create → enqueue("workspace_init") → Worker → WorkspaceInitWorkflow.run
    数据库: 读 workspace.description → 写 workspace UPDATE + 知识表 + snapshot + paper_search_profile
    """
    return enqueue("workspace_init", workspace_id=workspace_id)


# ==================== 增量知识更新 ====================

def knowledge_update_job(workspace_id: int, paper_ids: list[int]) -> Optional[str]:
    """
    增量知识更新任务。

    输入: workspace_id, paper_ids
    调用流程: WorkspaceService.add_paper → enqueue("knowledge_update") → Worker → KnowledgeUpdateWorkflow
    数据库: 读 paper → 写 workspace_concept/method/topic/relation + knowledge_snapshot
    """
    return enqueue("knowledge_update", workspace_id=workspace_id, paper_ids=paper_ids)


# ==================== 深度证据验证 ====================

def deep_verify_job(search_id: int, paper_ids: Optional[list[int]] = None) -> Optional[str]:
    """
    深度证据验证任务。

    输入: search_id, paper_ids (可选，None 表示 ranking Top-K)
    调用流程: POST /api/search/{id}/deep → enqueue("deep_verify") → Worker → DeepVerifyWorkflow
    数据库: 写 paper_asset/section/chunk + evidence_requirement/evidence/judgement
    """
    return enqueue("deep_verify", search_id=search_id, paper_ids=paper_ids)


# ==================== 排序权重学习 ====================

def preference_update_job(user_id: int, feedback_id: int) -> Optional[str]:
    """
    排序权重学习任务。

    输入: user_id, feedback_id
    调用流程: POST /api/feedback → enqueue("preference_update") → Worker → PreferenceLearner
    数据库: 读 feedback_feature_event → 写 user_preference/user_ranking_weight/provider_statistics
    """
    return enqueue("preference_update", user_id=user_id, feedback_id=feedback_id)
