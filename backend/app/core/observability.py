"""
可观测性模块：LLM 调用与 Workflow 链路追踪（Langfuse 集成，可选）。

为什么存在:
    ScholarSpace 有 5 个 Agent 都会调 LLM，且 Search/Evidence/Knowledge 三条 Workflow
    链路较长。简历要求"Langfuse 记录 prompt/token/latency/evaluation"。
    本模块提供统一追踪器 LLMTracer，在 LLMGateway.chat()/chat_json() 与各 Workflow
    关键节点埋点，把 prompt、响应、耗时、Agent 名、Workflow 步骤上报到 Langfuse。

设计原则（降级优先，绝不阻断主流程）:
    1. Langfuse SDK 可选安装：用 try/except import 保护，未安装时不报错。
    2. LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY 任一为空 → 不初始化客户端，降级到 print。
    3. 即便客户端已初始化，单次 trace 调用失败也 try/except 兜底，退化为 print。
    4. Agent / Workflow 层对追踪器无感知，trace 失败不影响业务结果。

调用流程:
    LLMGateway.chat()/chat_json() → LLMTracer.trace_llm_call()
    Workflow.run() → LLMTracer.trace_workflow()

数据库: 无（仅向 Langfuse 上报 / 控制台打印）。
"""

from __future__ import annotations

from typing import Any, Optional

from app.core.config import settings


class LLMTracer:
    """
    LLM 调用与 Workflow 追踪器（Langfuse 集成，可选）。

    设计目的:
        统一封装"可观测性"埋点，让 LLMGateway 和 Workflow 在关键节点
        调用 trace_llm_call() / trace_workflow() 即可完成上报，
        无需关心 Langfuse 是否安装/配置。

    降级策略:
        - langfuse 包未安装 → _enabled=False，所有 trace 方法退化为 print。
        - 公钥/私钥未配置 → _enabled=False，退化为 print。
        - 单次上报异常 → 捕获后 print 兜底，不抛出。
    """

    def __init__(self) -> None:
        """
        初始化追踪器，尝试构建 Langfuse 客户端。

        输入: 无（读 settings.LANGFUSE_* 配置）。
        输出: 无（设置 self._client / self._enabled）。

        降级:
            - langfuse 未安装 → ImportError 被捕获，_enabled=False。
            - 公钥/私钥为空 → 跳过初始化，_enabled=False。
            - 初始化抛错 → 捕获，_enabled=False。
        """
        self._client: Any = None
        self._enabled: bool = False

        public_key = settings.LANGFUSE_PUBLIC_KEY
        secret_key = settings.LANGFUSE_SECRET_KEY
        host = settings.LANGFUSE_HOST

        # 公钥/私钥未配置 → 直接降级，不必尝试 import
        if not public_key or not secret_key:
            return

        try:
            from langfuse import Langfuse  # type: ignore

            self._client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=host,
            )
            self._enabled = True
        except Exception as exc:
            # langfuse 未安装 / 版本不兼容 / 初始化失败 → 降级到 print
            print(f"[Observability] Langfuse 初始化失败，降级到 print: {exc}")
            self._client = None
            self._enabled = False

    @property
    def enabled(self) -> bool:
        """Langfuse 是否可用（已安装且已配置密钥）。"""
        return self._enabled

    # ==================== LLM 调用追踪 ====================

    def trace_llm_call(
        self,
        messages: list[dict[str, str]],
        response: str,
        model: str,
        latency_ms: float,
        agent_name: str,
    ) -> None:
        """
        记录一次 LLM 调用。

        输入:
            messages: OpenAI 格式消息列表（prompt 快照）。
            response: LLM 回复文本。
            model: 模型名（如 deepseek-chat）。
            latency_ms: 调用耗时（毫秒）。
            agent_name: 发起调用的 Agent 名（如 IntentPlanner / EvidenceJudge）。

        输出: 无（副作用：上报 Langfuse 或 print）。

        调用流程:
            LLMGateway.chat()/chat_json() 调用前后计时
            → LLMTracer.trace_llm_call(messages, response, model, latency_ms, agent_name)

        数据库: 无。
        """
        if self._enabled and self._client is not None:
            try:
                trace = self._client.trace(name=agent_name)
                trace.generation(
                    name=agent_name,
                    model=model,
                    input=messages,
                    output=response,
                    metadata={
                        "latency_ms": latency_ms,
                        "agent": agent_name,
                        "model": model,
                    },
                )
                return
            except Exception as exc:
                # 单次上报失败不阻断主流程，退化为 print
                print(f"[Observability] Langfuse trace_llm_call 失败，降级 print: {exc}")

        # 降级：打印到控制台
        preview = self._truncate(response, 120)
        print(
            f"[LLM] agent={agent_name} model={model} "
            f"latency={latency_ms}ms response={preview}"
        )

    # ==================== Workflow 链路追踪 ====================

    def trace_workflow(
        self,
        workflow_name: str,
        session_id: Optional[int],
        steps: list[str],
    ) -> None:
        """
        记录 Workflow 执行链路。

        输入:
            workflow_name: Workflow 名（如 search_workflow / evidence_workflow）。
            session_id: 关联搜索会话 ID（便于在 Langfuse 关联同一次搜索）。
            steps: 本次执行经过的步骤名列表（如 ["intent","query","rank","judge"]）。

        输出: 无（副作用：上报 Langfuse 或 print）。

        调用流程:
            Workflow.run() 关键节点收集 steps
            → LLMTracer.trace_workflow(workflow_name, session_id, steps)

        数据库: 无。
        """
        if self._enabled and self._client is not None:
            try:
                trace = self._client.trace(
                    name=workflow_name,
                    id=str(session_id) if session_id is not None else None,
                )
                trace.span(
                    name=workflow_name,
                    metadata={"session_id": session_id, "steps": steps},
                )
                return
            except Exception as exc:
                print(f"[Observability] Langfuse trace_workflow 失败，降级 print: {exc}")

        # 降级：打印到控制台
        print(
            f"[Workflow] name={workflow_name} session={session_id} "
            f"steps={' -> '.join(steps)}"
        )

    # ==================== 工具方法 ====================

    @staticmethod
    def _truncate(text: Any, limit: int = 120) -> str:
        """截断长文本用于 print 预览，避免刷屏。"""
        if text is None:
            return ""
        s = str(text).replace("\n", " ")
        return s if len(s) <= limit else s[:limit] + "..."


# 模块级单例，LLMGateway / Workflow 直接 from app.core.observability import tracer
tracer = LLMTracer()
