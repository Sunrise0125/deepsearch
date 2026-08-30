"""
异步任务 Worker（Redis Streams 为主，asyncio.Queue 降级）。

为什么存在:
    ScholarSpace 有多个耗时操作不能在 API 同步路径里执行：
        - 工作空间初始化（检索 + LLM 知识抽取）
        - 深度证据验证（PDF 下载 + 解析 + Embedding）
        - 知识增量更新
        - 排序权重学习
    原来用进程内 asyncio.Queue，无法持久化/跨进程。
    现在用 Redis Streams 作为主队列，asyncio.Queue 作为降级。

设计:
    - enqueue(job_name, **kwargs): 投递任务到 Redis Stream（或降级 asyncio.Queue）。
    - Worker 循环：consume → 执行 handler → ack。
    - 启动时先 ensure_group → claim_pending → 循环 consume。

Job Registry:
    每个 job_name 对应一个 async handler，在 _HANDLERS 中注册。
    handler 签名: async def handler(**kwargs) -> None

调用流程:
    Service 层 → enqueue("workspace_init", workspace_id=5) → Redis XADD
    Worker → consume → _run_workspace_init(workspace_id=5) → ack

数据库: Redis（消息队列）+ PostgreSQL（handler 内部读写）。
"""

import asyncio
import json
import time
from typing import Any, Callable, Coroutine, Optional

from app.core.config import settings
from app.core.database import get_db_session
from app.tasks.streams import ack as stream_ack
from app.tasks.streams import claim_pending
from app.tasks.streams import consume as stream_consume
from app.tasks.streams import enqueue as stream_enqueue
from app.tasks.streams import ensure_group

# ==================== 降级：进程内 asyncio.Queue ====================

_fallback_queue: asyncio.Queue = asyncio.Queue()
_worker_started = False

# ==================== Job Handler 注册表 ====================

# job_name → async handler
_HANDLERS: dict[str, Callable[..., Coroutine]] = {}


def register(job_name: str):
    """
    装饰器：注册 job handler。

    用法:
        @register("workspace_init")
        async def _handle_workspace_init(workspace_id: int):
            ...
    """

    def decorator(fn: Callable[..., Coroutine]):
        _HANDLERS[job_name] = fn
        return fn

    return decorator


# ==================== enqueue 入口 ====================


def enqueue(job_name: str, **kwargs: Any) -> Optional[str]:
    """
    投递异步任务。

    优先级:
        1. Redis 可用 → XADD 到 Redis Stream。
        2. Redis 不可用 → 放入进程内 asyncio.Queue。

    输入:
        job_name: 任务名称（必须在 _HANDLERS 中注册）。
        **kwargs: 任务参数。

    输出: Redis 模式返回消息 ID，降级模式返回 "fallback"。

    调用流程:
        jobs.py → enqueue("workspace_init", workspace_id=5)
    """
    # 尝试 Redis Streams
    msg_id = stream_enqueue(job_name, **kwargs)
    if msg_id is not None:
        return msg_id

    # 降级：asyncio.Queue
    _fallback_queue.put_nowait({"job_name": job_name, "kwargs": kwargs})
    _ensure_fallback_worker()
    return "fallback"


# ==================== Worker 主循环 ====================


async def run_worker(consumer_name: str = "worker-1"):
    """
    Worker 主循环：从 Redis Stream 消费任务并执行。

    调用流程:
        1. ensure_group 创建 consumer group。
        2. claim_pending 恢复卡住的任务。
        3. 循环 consume → 执行 handler → ack。
        4. Redis 不可用时，降级消费 asyncio.Queue。

    使用方式:
        python -m app.tasks.worker  # 启动独立 Worker 进程
    """
    print(f"[Worker] 启动 consumer={consumer_name}")

    # 确保 consumer group 存在
    ensure_group()

    # 恢复 pending 任务
    pending = claim_pending(consumer_name, count=10)
    if pending:
        print(f"[Worker] 恢复 {len(pending)} 条 pending 任务")
        for msg in pending:
            await _execute_and_ack(msg)

    # 主循环
    while True:
        # 尝试 Redis Streams
        messages = stream_consume(consumer_name, count=5, block_ms=2000)
        if messages:
            for msg in messages:
                await _execute_and_ack(msg)
        else:
            # Redis 不可用或无消息，检查降级队列
            try:
                fallback_msg = _fallback_queue.get_nowait()
                await _execute_fallback(fallback_msg)
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.5)


async def _execute_and_ack(msg: dict) -> None:
    """执行 Redis Stream 消息并 ACK。"""
    job_name = msg.get("job_name", "")
    kwargs = msg.get("kwargs", {})
    msg_id = msg.get("id", "")

    handler = _HANDLERS.get(job_name)
    if handler is None:
        print(f"[Worker] 未知 job: {job_name}")
        stream_ack(msg_id)
        return

    try:
        start = time.time()
        await handler(**kwargs)
        elapsed = (time.time() - start) * 1000
        print(f"[Worker] job={job_name} 完成 ({elapsed:.0f}ms)")
    except Exception as exc:
        print(f"[Worker] job={job_name} 执行失败: {exc}")
    finally:
        stream_ack(msg_id)


async def _execute_fallback(msg: dict) -> None:
    """执行降级队列消息。"""
    job_name = msg.get("job_name", "")
    kwargs = msg.get("kwargs", {})

    handler = _HANDLERS.get(job_name)
    if handler is None:
        print(f"[Worker] 未知 job: {job_name}")
        return

    try:
        await handler(**kwargs)
        print(f"[Worker] job={job_name} 完成 (fallback)")
    except Exception as exc:
        print(f"[Worker] job={job_name} 执行失败: {exc}")


def _ensure_fallback_worker():
    """启动降级 Worker 协程（仅一次）。"""
    global _worker_started
    if not _worker_started:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(_fallback_worker_loop())
                _worker_started = True
        except RuntimeError:
            pass


async def _fallback_worker_loop():
    """降级 Worker：从 asyncio.Queue 消费。"""
    while True:
        try:
            msg = await _fallback_queue.get()
            await _execute_fallback(msg)
        except Exception as exc:
            print(f"[Worker] fallback 执行失败: {exc}")
        finally:
            _fallback_queue.task_done()


# ==================== Job Handler 注册 ====================


@register("workspace_init")
async def _handle_workspace_init(workspace_id: int) -> None:
    """工作空间初始化。"""
    from app.workflows.workspace_init import WorkspaceInitWorkflow

    with get_db_session() as db:
        workflow = WorkspaceInitWorkflow(db)
        await workflow.run(workspace_id)


@register("knowledge_update")
async def _handle_knowledge_update(workspace_id: int, paper_ids: list[int]) -> None:
    """增量知识更新。"""
    from app.workflows.knowledge_update import KnowledgeUpdateWorkflow

    with get_db_session() as db:
        workflow = KnowledgeUpdateWorkflow(db)
        await workflow.run(workspace_id, paper_ids)


@register("deep_verify")
async def _handle_deep_verify(session_id: int, paper_ids: Optional[list[int]] = None) -> None:
    """深度证据验证（批量异步自动触发版）。

    为什么改路径:
        原 from app.workflows.evidence_flow import DeepVerifyWorkflow 是 bug
        （实际文件名是 evidence_workflow.py 且无 DeepVerifyWorkflow 类）。
        现已新建 deep_verify_workflow.py 提供 DeepVerifyWorkflow 批量包装类，
        SearchWorkflow 自动 enqueue 此任务，Worker 消费后批量跑 EvidenceWorkflow。

    参数:
        session_id: 搜索会话 ID（原误命名为 search_id，已修正）。
        paper_ids: 待验证论文 ID 列表；为空时 workflow 自动从
                   ranking_result 取 verdict=NEEDS_FULLTEXT 的论文。
    """
    from app.workflows.deep_verify_workflow import DeepVerifyWorkflow

    with get_db_session() as db:
        workflow = DeepVerifyWorkflow(db)
        await workflow.run(session_id, paper_ids)


@register("preference_update")
async def _handle_preference_update(user_id: int, feedback_id: int) -> None:
    """排序权重学习。"""
    from app.services.preference_service import PreferenceLearner

    with get_db_session() as db:
        learner = PreferenceLearner(db)
        learner.learn(user_id, feedback_id)


if __name__ == "__main__":
    asyncio.run(run_worker())
