"""
Redis Streams 任务队列封装。

为什么存在:
    ScholarSpace 有多个异步任务（工作空间初始化、知识抽取、深度验证、权重学习），
    原来用进程内 asyncio.Queue，无法跨进程/持久化。
    改用 Redis Streams：
        - 支持 Consumer Group 多 Worker 并行消费
        - 消息持久化（Worker 挂了重启后可恢复 pending）
        - 支持 ack / retry / 超时重投递
    比 Celery 轻量，适合单机多进程场景。

设计:
    - Stream: scholar:tasks
    - Group: scholar-workers
    - 消息格式: {job_name: str, kwargs: json_str}
    - 消费：XREADGROUP + XACK
    - 重投递：XAUTOCLAIM 处理 pending 超时消息

调用流程:
    jobs.py → streams.enqueue(job_name, **kwargs) → XADD
    worker.py → streams.consume() → XREADGROUP → 执行 → XACK

数据库: Redis（非 PostgreSQL）。
"""

from __future__ import annotations

import json
import time
from typing import Any, Optional

from app.core.config import settings

# Stream 和 Consumer Group 名称
STREAM_NAME = "scholar:tasks"
GROUP_NAME = "scholar-workers"

# pending 消息超时（ms），超时后可被其他 consumer 重投递
PENDING_TIMEOUT_MS = 60_000  # 60s


def _get_redis():
    """获取 Redis 客户端连接。"""
    try:
        import redis as redis_lib

        return redis_lib.from_url(settings.REDIS_URL, decode_responses=True)
    except Exception as exc:
        print(f"[Streams] Redis 连接失败: {exc}")
        return None


def enqueue(job_name: str, **kwargs: Any) -> Optional[str]:
    """
    投递任务到 Redis Stream。

    输入:
        job_name: 任务名称（如 "workspace_init"）。
        **kwargs: 任务参数（会被 JSON 序列化）。

    输出: 消息 ID（如 "1234-0"），失败返回 None。

    调用流程:
        jobs.py → enqueue("workspace_init", workspace_id=5) → XADD

    数据库: Redis XADD。
    """
    client = _get_redis()
    if client is None:
        return None

    try:
        msg_id = client.xadd(
            STREAM_NAME,
            {
                "job_name": job_name,
                "kwargs": json.dumps(kwargs, default=str),
                "ts": str(int(time.time())),
            },
        )
        return msg_id
    except Exception as exc:
        print(f"[Streams] enqueue 失败: {exc}")
        return None


def ensure_group() -> None:
    """创建 Consumer Group（幂等，已存在则忽略）。"""
    client = _get_redis()
    if client is None:
        return

    try:
        client.xgroup_create(STREAM_NAME, GROUP_NAME, id="0", mkstream=True)
    except Exception as exc:
        # Group 已存在
        if "BUSYGROUP" not in str(exc):
            print(f"[Streams] 创建 group 失败: {exc}")


def consume(consumer_name: str = "worker-1", count: int = 1, block_ms: int = 5000) -> list[dict]:
    """
    从 Redis Stream 消费消息。

    输入:
        consumer_name: 消费者名称。
        count: 一次消费的消息数。
        block_ms: 阻塞等待毫秒数。

    输出:
        [{id, job_name, kwargs, ...}]

    调用流程:
        worker.py → consume() → XREADGROUP → 执行 job → ack()

    数据库: Redis XREADGROUP。
    """
    client = _get_redis()
    if client is None:
        return []

    try:
        responses = client.xreadgroup(
            groupname=GROUP_NAME,
            consumername=consumer_name,
            streams={STREAM_NAME: ">"},
            count=count,
            block=block_ms,
        )
    except Exception as exc:
        print(f"[Streams] consume 失败: {exc}")
        return []

    messages = []
    for _stream, msg_list in responses:
        for msg_id, fields in msg_list:
            messages.append(
                {
                    "id": msg_id,
                    "job_name": fields.get("job_name", ""),
                    "kwargs": json.loads(fields.get("kwargs", "{}")),
                    "ts": fields.get("ts", ""),
                }
            )
    return messages


def ack(msg_id: str) -> bool:
    """确认消息已处理（XACK）。"""
    client = _get_redis()
    if client is None:
        return False

    try:
        client.xack(STREAM_NAME, GROUP_NAME, msg_id)
        return True
    except Exception as exc:
        print(f"[Streams] ack 失失: {exc}")
        return False


def claim_pending(consumer_name: str = "worker-1", count: int = 1) -> list[dict]:
    """
    认领超时的 pending 消息（XAUTOCLAIM）。

    用于 Worker 重启后恢复卡住的任务。

    输入:
        consumer_name: 认领到的消费者名称。
        count: 认领数量。

    输出: [{id, job_name, kwargs, ...}]
    """
    client = _get_redis()
    if client is None:
        return []

    try:
        result = client.xautoclaim(
            STREAM_NAME,
            GROUP_NAME,
            consumer_name,
            min_idle_time=PENDING_TIMEOUT_MS,
            count=count,
        )
        # result = (next_start_id, claimed_messages, deleted_ids)
        if len(result) >= 2:
            claimed = result[1]
            messages = []
            for msg_id, fields in claimed:
                messages.append(
                    {
                        "id": msg_id,
                        "job_name": fields.get("job_name", ""),
                        "kwargs": json.loads(fields.get("kwargs", "{}")),
                    }
                )
            return messages
    except Exception as exc:
        print(f"[Streams] claim_pending 失败: {exc}")

    return []
