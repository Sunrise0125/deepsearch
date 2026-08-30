"""
外部 Provider 弹性基础设施：熔断器 + 主动限流 + 响应缓存 + 连接池复用 + API Key 轮换 + 指数退避。

为什么存在:
    外部论文平台（S2/OpenAlex/arXiv）调用存在 5 类风险：
        1. 短暂网络抖动 → 固定重试可能 thundering herd → 需指数退避 + jitter
        2. 持续不可用 → 反复调用浪费资源 → 需熔断器暂停
        3. 平台限流（429）→ 被动等待不如主动控速 → 需 Rate Limiter
        4. 相同 query 重复调 API → 浪费配额 → 需响应缓存
        5. 每次请求 new AsyncClient → TCP 握手开销 → 需连接池复用
    本模块集中提供这 5 个组件，供三个 Provider 复用。

设计:
    - 所有组件在 Redis 不可用时静默降级（不阻塞主流程）
    - CircuitBreaker/RateLimiter 用 Redis 持久化状态，跨进程共享
    - ResponseCache 用 Redis TTL 自动过期
    - SharedHttpClient 模块级单例，进程内复用
    - ApiKeyRotator 内存轮换，无外部依赖

调用流程:
    Provider.search →
        CircuitBreaker.can_call() →
        RateLimiter.wait() →
        ResponseCache.get() → 命中则直接返回 →
        SharedHttpClient.get() →
        ApiKeyRotator.next_key() →
        成功: ResponseCache.set() + CircuitBreaker.on_success()
        失败: backoff(attempt) + CircuitBreaker.on_fail()

数据库: Redis（状态持久化）。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import time
from typing import Any, Optional

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


def _get_redis():
    """获取 Redis 客户端（不可用时返回 None，调用方静默降级）。"""
    try:
        import redis as redis_lib

        return redis_lib.from_url(settings.REDIS_URL, decode_responses=True)
    except Exception:
        return None


# ==================== ① 指数退避 + Jitter ====================


async def exponential_backoff_with_jitter(
    attempt: int,
    *,
    base: float = 1.0,
    cap: float = 30.0,
) -> None:
    """
    指数退避 + 随机抖动等待。

    为什么需要:
        固定等待会导致 thundering herd（多个 Worker 同时重试冲击 API）。
        指数退避让重试间隔逐渐增大（1s→2s→4s...），
        随机抖动让不同 Worker 的重试时间错开。

    输入:
        attempt: 当前重试次数（从 1 开始）。
        base: 基础退避秒数，默认 1.0。
        cap: 退避上限秒数，默认 30.0（避免指数爆炸）。

    输出: 无（async sleep）。

    调用流程:
        for attempt in range(1, MAX_RETRIES + 1):
            try: ...
            except: await exponential_backoff_with_jitter(attempt)

    数据库: 无。
    """
    delay = min(cap, base * (2 ** (attempt - 1)))  # 1s, 2s, 4s, 8s...
    jitter = random.uniform(0, delay / 2)  # [0, delay/2) 随机抖动
    total = delay + jitter
    logger.debug("指数退避 attempt=%d delay=%.1f+jitter=%.1f=%.1fs", attempt, delay, jitter, total)
    await asyncio.sleep(total)


# ==================== ② 熔断器（Circuit Breaker） ====================


class CircuitBreaker:
    """
    熔断器：连续失败 N 次后暂停调用，冷却时间后半开试探。

    状态机:
        CLOSED（正常）→ 连续失败 ≥ threshold → OPEN（熔断，拒绝调用）
        OPEN → 冷却时间过后 → HALF_OPEN（放一个请求试探）
        HALF_OPEN → 成功 → CLOSED；失败 → OPEN

    为什么需要:
        某个 Provider 持续不可用时，反复调用浪费资源和时间。
        熔断后直接跳过，冷却后试探恢复。

    数据库: Redis（持久化 failure_count 和 opened_at，跨进程共享）。
    """

    def __init__(
        self,
        provider_name: str,
        *,
        threshold: int = 5,
        cooldown_seconds: float = 60.0,
    ):
        """
        输入:
            provider_name: Provider 名称（用作 Redis key 前缀）。
            threshold: 连续失败多少次后熔断，默认 5。
            cooldown_seconds: 熔断后冷却时间，默认 60s。
        """
        self.provider_name = provider_name
        self.threshold = threshold
        self.cooldown = cooldown_seconds
        self._key_fail = f"cb:{provider_name}:failures"
        self._key_open = f"cb:{provider_name}:opened_at"

    def can_call(self) -> bool:
        """
        是否允许调用。

        输出: True 允许，False 熔断中（跳过此 Provider）。
        Redis 不可用时返回 True（降级为不熔断）。

        数据库: Redis GET。
        """
        client = _get_redis()
        if client is None:
            return True  # 降级：不熔断

        try:
            opened_at = client.get(self._key_open)
            if opened_at is None:
                return True  # 未熔断
            # 检查冷却时间
            elapsed = time.time() - float(opened_at)
            if elapsed >= self.cooldown:
                # 冷却到期，进入半开状态（允许试探）
                logger.info("CircuitBreaker %s 半开放行（冷却 %.0fs 已过）", self.provider_name, elapsed)
                return True
            return False  # 熔断中
        except Exception:
            return True  # 降级

    def on_success(self) -> None:
        """
        调用成功：重置失败计数，关闭熔断器。

        数据库: Redis DEL。
        """
        client = _get_redis()
        if client is None:
            return
        try:
            client.delete(self._key_fail, self._key_open)
        except Exception:
            pass

    def on_fail(self) -> None:
        """
        调用失败：递增失败计数，达到阈值则打开熔断器。

        数据库: Redis INCR + SET。
        """
        client = _get_redis()
        if client is None:
            return
        try:
            failures = client.incr(self._key_fail)
            if failures >= self.threshold:
                client.set(self._key_open, str(time.time()))
                logger.warning(
                    "CircuitBreaker %s 熔断 OPEN（连续失败 %d ≥ %d，冷却 %.0fs）",
                    self.provider_name, failures, self.threshold, self.cooldown,
                )
        except Exception:
            pass


# ==================== ③ 主动限流（Rate Limiter） ====================


class RateLimiter:
    """
    主动限流：按平台配额控制 QPS，不等 429。

    为什么需要:
        当前被动等 429 才退避。主动限流可在请求前主动 sleep，
        避免触发 429。

    各平台配额参考:
        S2:      1 req/s（无 key 100ms interval）
        arXiv:   3s interval（官方建议）
        OpenAlex: 10 req/s（polite pool）

    数据库: Redis GET/SET（记录上次调用时间戳）。
    """

    def __init__(self, provider_name: str, *, min_interval: float):
        """
        输入:
            provider_name: Provider 名称。
            min_interval: 最小调用间隔（秒）。S2=1.0, arXiv=3.0, OpenAlex=0.1。
        """
        self.provider_name = provider_name
        self.min_interval = min_interval
        self._key = f"rate_limit:{provider_name}"

    async def wait(self) -> None:
        """
        主动等待：如果距上次调用不足 min_interval，sleep 补齐。

        调用流程:
            await rate_limiter.wait()  # 请求前调用
            resp = await client.get(...)

        数据库: Redis GET/SET。
        """
        client = _get_redis()
        if client is None:
            return  # 降级：不限流

        try:
            last = client.get(self._key)
            now = time.time()
            if last:
                elapsed = now - float(last)
                if elapsed < self.min_interval:
                    wait_time = self.min_interval - elapsed
                    logger.debug(
                        "RateLimiter %s 主动等待 %.2fs（间隔 %.1fs）",
                        self.provider_name, wait_time, self.min_interval,
                    )
                    await asyncio.sleep(wait_time)
            client.set(self._key, str(time.time()))
        except Exception:
            pass  # 降级


# ==================== ④ 响应缓存（Response Cache） ====================


class ResponseCache:
    """
    响应缓存：相同 query 短时间内不重复调 API。

    为什么需要:
        多用户检索相同关键词或矩阵检索中多条 query 相近时，
        重复调 API 浪费配额。TTL 5min 缓存可大幅减少 API 调用。

    数据库: Redis GET/SETEX。
    """

    def __init__(self, provider_name: str, *, ttl: int = 300):
        """
        输入:
            provider_name: Provider 名称。
            ttl: 缓存有效期（秒），默认 300（5min）。
        """
        self.provider_name = provider_name
        self.ttl = ttl

    def _make_key(self, query: str, top_k: int) -> str:
        """构造缓存 key：provider + query hash + top_k。"""
        query_hash = hashlib.md5(query.encode("utf-8")).hexdigest()[:16]
        return f"cache:{self.provider_name}:{query_hash}:{top_k}"

    def get(self, query: str, top_k: int) -> Optional[list]:
        """
        查缓存。命中返回缓存的 JSON 列表，未命中返回 None。

        数据库: Redis GET。
        """
        client = _get_redis()
        if client is None:
            return None  # 降级：不缓存

        try:
            cached = client.get(self._make_key(query, top_k))
            if cached:
                logger.debug("ResponseCache %s 命中缓存", self.provider_name)
                return json.loads(cached)
        except Exception:
            pass
        return None

    def set(self, query: str, top_k: int, data: list) -> None:
        """
        写缓存。

        数据库: Redis SETEX。
        """
        client = _get_redis()
        if client is None:
            return

        try:
            client.setex(self._make_key(query, top_k), self.ttl, json.dumps(data, default=str))
        except Exception:
            pass


# ==================== ⑤ 连接池复用（Shared HTTP Client） ====================


class SharedHttpClient:
    """
    全局共享 HTTP 客户端：复用连接池，减少 TCP 握手开销。

    为什么需要:
        当前每次请求 `async with httpx.AsyncClient()` 新建连接，
        生产环境应复用连接池。

    设计:
        模块级单例，进程内复用。
        max_connections 限制总并发连接数，max_keepalive 复用 keepalive 连接。
    """

    _instance: Optional[httpx.AsyncClient] = None

    @classmethod
    def get_client(cls, timeout: float = 10.0) -> httpx.AsyncClient:
        """
        获取共享 AsyncClient 实例。

        输入:
            timeout: 单请求超时（秒），不同 Provider 可自定义。
        输出: httpx.AsyncClient 单例（忽略 timeout 差异，取首次调用的值）。

        数据库: 无。
        """
        if cls._instance is None or cls._instance.is_closed:
            cls._instance = httpx.AsyncClient(
                timeout=httpx.Timeout(timeout),
                limits=httpx.Limits(
                    max_connections=100,
                    max_keepalive_connections=20,
                    keepalive_expiry=30.0,
                ),
            )
        return cls._instance

    @classmethod
    async def close(cls) -> None:
        """应用关闭时调用，清理连接池。"""
        if cls._instance is not None and not cls._instance.is_closed:
            await cls._instance.aclose()
        cls._instance = None


# ==================== ⑥ API Key 轮换（Api Key Rotator） ====================


class ApiKeyRotator:
    """
    API Key 轮换：多 Key 循环使用，单 Key 耗尽时自动切换。

    为什么需要:
        S2 免费 API Key 有配额限制（如 100 req/5min）。
        多 Key 轮换可突破单 Key 配额上限。

    设计:
        内存轮换（无外部依赖），轮换 index 用进程内变量。
        Key 为空列表时返回 None（降级为无 Key 调用）。
    """

    def __init__(self, api_keys: list[str]):
        """
        输入:
            api_keys: API Key 列表。为空时 get() 返回 None（无 Key 模式）。
        """
        self._keys = [k for k in api_keys if k]  # 过滤空字符串
        self._index = 0

    def next_key(self) -> Optional[str]:
        """
        获取下一个 API Key（轮换）。

        输出: API Key 字符串，无 Key 时返回 None。

        调用流程:
            api_key = rotator.next_key()
            headers = {"x-api-key": api_key} if api_key else {}

        数据库: 无。
        """
        if not self._keys:
            return None
        key = self._keys[self._index % len(self._keys)]
        self._index += 1
        return key
