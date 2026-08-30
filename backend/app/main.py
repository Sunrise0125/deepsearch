# ScholarSpace FastAPI 应用入口。
#
# 职责:
#   1. 创建 FastAPI 应用实例并配置元信息。
#   2. 通过 lifespan 管理启动/关闭钩子（数据库连通性探测、Worker 协程启动）。
#   3. 注册全局中间件（CORS）。
#   4. 注册路由分组（健康检查 + auth + workspace + search）。
#   5. 提供统一异常处理，保证错误响应格式一致。
#   6. 开发模式内嵌 Worker 协程消费 deep_verify 等异步任务。
#
# 当前阶段: P5 完成（auth + workspace + search + feedback + evidence + evaluation 全部路由可用，全链路闭环已就绪）。

import asyncio
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.auth import router as auth_router
from app.api.evaluation import router as evaluation_router
from app.api.evidence import router as evidence_router
from app.api.feedback import router as feedback_router
from app.api.note import router as note_router
from app.api.search import router as search_router
from app.api.workspace import router as workspace_router
from app.core.config import settings
from app.core.database import engine


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """
    应用生命周期管理。

    启动阶段:
        - 探测数据库连通性，失败时打印告警但不阻塞启动。
        - 初始化（或复用）后台 worker 协程：从 Redis Stream / asyncio.Queue 消费
          workspace_init / deep_verify / knowledge_update / preference_update 等任务。
    关闭阶段:
        - 取消正在运行的 worker 协程。
        - 释放数据库连接池。

    为什么不在这里直接 create_all:
        建表职责交给 scripts/init_db.py 和 alembic，
        避免生产环境每次启动都触发 DDL 风暴。
    """
    worker_task: asyncio.Task | None = None

    # 启动：探测数据库
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print(f"[lifespan] 数据库连接正常: {settings.DATABASE_URL}")
    except Exception as exc:  # noqa: BLE001  启动期宽松处理，仅告警
        print(f"[lifespan] 数据库连接失败（后续 DB 相关接口将报错）: {exc}")

    # 启动：内嵌 Worker 协程（开发 + 容器内单进程部署均适用；若已由外部 Worker
    # 单独部署，多 worker 重复消费是 Redis Stream Consumer Group 语义允许的）。
    try:
        from app.tasks.worker import run_worker

        worker_task = asyncio.create_task(
            run_worker(consumer_name="api-server-1"),
            name="scholar-inline-worker",
        )
        print("[lifespan] 内嵌 Worker 协程已启动（consumer=api-server-1）。")
    except Exception as exc:  # noqa: BLE001
        print(f"[lifespan] 内嵌 Worker 启动失败（降级为仅 enqueue 无消费）: {exc}")
        worker_task = None

    yield

    # 关闭：停止 Worker
    if worker_task is not None and not worker_task.done():
        worker_task.cancel()
        try:
            await asyncio.wait_for(worker_task, timeout=2.0)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            pass
        print("[lifespan] 内嵌 Worker 协程已停止。")

    # 关闭：释放连接池
    engine.dispose()
    print("[lifespan] 已释放数据库连接池。")


def create_app() -> FastAPI:
    """
    应用工厂。

    为什么用工厂而非模块级全局:
        便于测试时构造独立 app 实例（可注入不同配置），
        也便于后续加载不同路由集合。
    """
    app = FastAPI(
        title=settings.APP_NAME,
        description="面向科研领域的自学习证据驱动论文检索 Agent",
        version="0.2.0",
        docs_url="/docs",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # CORS 中间件：开发期前端常用 5173/3000 端口，统一放行
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 生产环境应收敛为具体域名
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # === 路由注册 ===
    @app.get("/health", tags=["system"])
    def health_check() -> dict:
        """
        健康检查接口。

        用于:
            - Docker HEALTHCHECK
            - 负载均衡探活
            - 接入网关存活判定
        """
        return {"status": "ok", "app": settings.APP_NAME, "env": settings.ENV}

    @app.get("/health/db", tags=["system"])
    def health_check_db(request: Request) -> JSONResponse:
        """
        数据库连通性检查接口。

        用于:
            - 排查数据库是否可达，便于运维定位故障。
        """
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return JSONResponse({"status": "ok", "database": "reachable"})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(
                status_code=503,
                content={"status": "error", "database": "unreachable", "detail": str(exc)},
            )

    @app.get("/", tags=["system"], include_in_schema=False)
    def root() -> dict:
        """根路径重定向到健康检查信息。"""
        return {"status": "ok", "docs": "/docs"}

    # === 业务路由注册 ===
    # auth: /auth/register /auth/login /auth/logout
    app.include_router(auth_router)
    # workspace: /workspace /workspace/{id} /workspace/{id}/papers
    app.include_router(workspace_router)
    # search: /search /search/{session_id}
    app.include_router(search_router)
    # feedback: /feedback（反馈闭环 → 权重更新）
    app.include_router(feedback_router)
    # evidence: /search/{session_id}/deep（RAG 深度证据验证）
    app.include_router(evidence_router)
    # evaluation: /evaluation（全链路评测指标）
    app.include_router(evaluation_router)
    # notes: /api/papers/{paper_id}/notes 与 /api/papers/{paper_id}/mindmap
    app.include_router(note_router, prefix="/api", tags=["notes"])

    # 全局异常处理：保证未捕获异常也返回统一 JSON 结构
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        print(f"[unhandled error] {request.method} {request.url.path}: {exc}")
        return JSONResponse(
            status_code=500,
            content={"status": "error", "detail": "internal server error"},
        )

    return app


# 模块级 app 实例，供 uvicorn app.main:app 加载
app = create_app()
