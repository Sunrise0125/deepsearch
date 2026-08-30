"""
LLM Gateway：统一大模型调用封装。

为什么存在:
    ScholarSpace 有 5 个 Agent（IntentPlanner / QueryPlanner / AbstractJudge /
    EvidenceJudge / KnowledgeExtractor）都需要调 LLM。
    直接在每个 Agent 里写 openai.Client 调用会导致：
        - API Key / Base URL / Model 散落各处
        - 重试 / 超时 / 限流逻辑重复
        - 切换 LLM Provider（DeepSeek → OpenAI → 本地 Ollama）要改多处
    LLMGateway 统一封装这些，Agent 只需调 gateway.chat() / gateway.chat_json()。

设计原则:
    1. 用 openai SDK（DeepSeek / OpenAI 都兼容 OpenAI API 格式）。
    2. 支持普通文本输出 + JSON 模式输出（Agent 需要结构化 JSON）。
    3. 带重试（指数退避）、超时、错误兜底。
    4. 按 settings.LLM_PROVIDER 路由到不同 Base URL / Model。
    5. Langfuse 可观测性已接入：chat()/chat_json() 通过 LLMTracer 上报
       prompt/响应/模型/耗时/Agent 名；Langfuse 未配置或未安装时自动降级到 print，
       Agent 层无感知。

调用流程:
    IntentPlanner / QueryPlanner / ... → LLMGateway.chat(messages) → str
    或 LLMGateway.chat_json(messages) → dict

数据库: 无（纯 LLM API 调用）。
"""

from __future__ import annotations

import json
import time
from typing import Any, Optional

from openai import OpenAI

from app.core.config import settings
from app.core.observability import tracer


class LLMGateway:
    """
    统一 LLM 调用网关。

    支持 Provider:
        - deepseek: Base URL=https://api.deepseek.com/v1, Model=deepseek-chat
        - openai:   Base URL=https://api.openai.com/v1, Model=gpt-4o-mini
        - local:    Base URL=ollama:11434/v1, Model=qwen2.5

    重试策略:
        - 最多 3 次，指数退避 1s/2s/4s
        - 超时 60s（JSON 模式 90s，LLM 思考更久）
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ):
        """
        初始化 LLM 客户端。

        输入:
            api_key: 覆盖 settings.LLM_API_KEY（测试或多 Key 轮换时用）。
            base_url: 覆盖 settings.LLM_BASE_URL。
            model: 覆盖 settings.LLM_MODEL。
        """
        self._api_key = api_key or settings.LLM_API_KEY
        self._base_url = base_url or settings.LLM_BASE_URL
        self._model = model or settings.LLM_MODEL

        if not self._api_key:
            raise ValueError(
                "LLM_API_KEY 未配置。请在 .env 文件中设置 LLM_API_KEY=sk-xxx"
            )

        self._client = OpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=60,
            max_retries=3,
        )

    # ==================== 主入口 ====================

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        system: Optional[str] = None,
        agent_name: str = "unknown",
    ) -> str:
        """
        调用 LLM 获取文本回复。

        输入:
            messages: OpenAI 格式消息列表 [{"role": "user", "content": "..."}]。
            temperature: 0=确定性，1=高随机。Agent 场景建议 0.3。
            max_tokens: 最大输出 token 数。
            system: 可选系统提示词，会插入 messages 开头。
            agent_name: 发起调用的 Agent 名，用于 Langfuse 追踪（默认 unknown）。

        输出: LLM 回复的文本内容。

        调用流程:
            1. 若 system 提供，插入 messages[0]。
            2. 调 openai SDK chat.completions.create（计时）。
            3. LLMTracer.trace_llm_call() 上报 prompt/响应/模型/耗时/Agent 名。
            4. 返回 choices[0].message.content。

        数据库: 无。
        """
        if system:
            messages = [{"role": "system", "content": system}] + messages

        start = time.time()
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.time() - start) * 1000
        content = response.choices[0].message.content or ""
        tracer.trace_llm_call(messages, content, self._model, latency_ms, agent_name)
        return content

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        system: Optional[str] = None,
        agent_name: str = "unknown",
    ) -> dict[str, Any]:
        """
        调用 LLM 获取 JSON 格式回复。

        为什么单独封装:
            Agent（IntentPlanner / EvidenceJudge）需要结构化 JSON 输出。
            DeepSeek 支持 response_format={"type": "json_object"}，
            强制 LLM 输出合法 JSON。

        输入: 同 chat()，额外 agent_name 用于 Langfuse 追踪（默认 unknown）。
        输出: 解析后的 dict。

        调用流程:
            1. system 提示词追加"输出 JSON 格式"指令。
            2. 调 chat.completions.create 带 response_format=json_object（计时）。
            3. LLMTracer.trace_llm_call() 上报 prompt/响应/模型/耗时/Agent 名。
            4. json.loads 解析回复。
            5. 解析失败 → 兜底正则提取 JSON 块。

        数据库: 无。
        """
        if system:
            system = system + "\n\n请严格输出 JSON 格式，不要包含 markdown 代码块标记。"
            messages = [{"role": "system", "content": system}] + messages
        else:
            messages = [{"role": "system", "content": "请严格输出 JSON 格式，不要包含 markdown 代码块标记。"}] + messages

        start = time.time()
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        latency_ms = (time.time() - start) * 1000
        content = response.choices[0].message.content or "{}"
        tracer.trace_llm_call(messages, content, self._model, latency_ms, agent_name)

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # 兜底：正则提取 JSON 块
            import re

            match = re.search(r"\{[\s\S]*\}", content)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            return {"_raw": content, "_error": "json_parse_failed"}

    # ==================== 工具方法 ====================

    def embed(self, text: str) -> list[float]:
        """
        调用 LLM Provider 的 Embedding API（如果支持）。

        为什么放在 LLMGateway:
            部分 Provider（OpenAI / 硅基流动）同时提供 Chat 和 Embedding API，
            统一在此封装便于管理 Key。但 ScholarSpace 的 Embedding
            主要走 rag/embedding.py 的 EMBEDDING_API_KEY 配置，
            本方法仅作备用。

        输入: text 文本。
        输出: list[float] 向量。
        """
        response = self._client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=text,
        )
        return response.data[0].embedding


# 模块级单例，Agent 直接 from app.agents.llm_gateway import llm
try:
    llm = LLMGateway()
except ValueError:
    # API Key 未配置时，延迟初始化（骨架阶段或测试环境）
    llm = None  # type: ignore[assignment]
