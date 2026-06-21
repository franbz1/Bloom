"""Middleware for the Bloom security agent.

Middleware shapes the agent loop around the model. Here we add a lightweight
observability layer that logs each model turn and any tool calls the model
requests, complementing LangSmith tracing with plain structured logs (handy in
local runs and in containers where LangSmith may be disabled).

See https://docs.langchain.com/oss/python/langchain/middleware for the hooks.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langgraph.runtime import Runtime

logger = logging.getLogger("bloom.agent")


class ObservabilityMiddleware(AgentMiddleware):
    """Log model turns, tool calls and the model's response latency.

    `after_model` runs right after each model response, so it's the natural
    place to see which tools the model wants to invoke before they execute.
    `wrap_model_call` brackets the model call itself, so it's where we time the
    response latency for the request (per the test's latency-observability goal).
    Both a sync and an async variant are provided: the LangGraph server invokes
    the agent asynchronously (`astream`/`ainvoke`), which calls `awrap_model_call`.
    """

    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        messages = state.get("messages") or []
        logger.info("agent_start messages=%d", len(messages))
        return None

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        start = time.perf_counter()
        response = handler(request)
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info("model_response latency_ms=%.1f", latency_ms)
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        start = time.perf_counter()
        response = await handler(request)
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info("model_response latency_ms=%.1f", latency_ms)
        return response

    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        messages = state.get("messages") or []
        if not messages:
            return None

        last = messages[-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        for tc in tool_calls:
            logger.info("tool_call name=%s args=%s", tc.get("name"), tc.get("args"))
        if not tool_calls:
            logger.info("model_final_answer")
        return None
