"""Fake chat models used to test the agentic mechanics without an API key."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage


class ToolCallingLLM:
    """Returns scripted tool calls once, then stops - enough to test the loop."""

    def __init__(self, tool_calls: list[dict], then_raise: bool = False):
        self.tool_calls = tool_calls
        self.used = False
        self.then_raise = then_raise
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages):
        if self.then_raise:
            raise RuntimeError("provider unavailable")
        if not self.used:
            self.used = True
            return AIMessage(content="", tool_calls=self.tool_calls)
        return AIMessage(content="No further tool calls needed.")


class DecisionLLM:
    """Returns prepared Pydantic decisions per schema name; no tool calls."""

    def __init__(self, decisions: dict[str, Any] | None = None, raise_on_invoke: bool = False):
        self.decisions = decisions or {}
        self.raise_on_invoke = raise_on_invoke

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if self.raise_on_invoke:
            raise RuntimeError("provider unavailable")
        return AIMessage(content="Enough information gathered.")

    def with_structured_output(self, schema):
        model = self

        class _Runnable:
            def invoke(self, messages):
                if model.raise_on_invoke:
                    raise RuntimeError("structured output failed")
                return model.decisions[schema.__name__]

        return _Runnable()


class InvalidDecisionLLM(DecisionLLM):
    """Always returns a value that cannot be validated."""

    def with_structured_output(self, schema):
        class _Runnable:
            def invoke(self, messages):
                return {"unexpected": "shape"}

        return _Runnable()
