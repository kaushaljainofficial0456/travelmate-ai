"""
Shared agent runtime: LLM construction, event logging, the tool-calling loop
and structured-output decisions.

Keeping this in one place means the four agents contain their own *logic* and
the same auditable mechanics. Everything an agent does emits an `AgentEvent`,
which is what the Streamlit UI renders - nothing is written for display only.

If no Gemini key is configured, `build_llm` returns None and every agent falls
back to its deterministic policy, logging that LLM reasoning was unavailable.
That keeps the project demonstrable offline without pretending the model ran.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from config import get_settings
from models.schemas import AgentEvent, EventKind

T = TypeVar("T", bound=BaseModel)

MAX_TOOL_ROUNDS = 3
MAX_RESULT_CHARS = 1500


# --------------------------------------------------------------------------- #
# LLM factory
# --------------------------------------------------------------------------- #


def build_llm(settings=None):
    """Create the Gemini chat model, or return None when no key is configured."""
    settings = settings or get_settings()
    if not settings.gemini_api_key:
        return None
    # Imported lazily so the app still starts without the provider installed.
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        api_key=settings.gemini_api_key,
        temperature=settings.llm_temperature,
    )


# --------------------------------------------------------------------------- #
# Event log
# --------------------------------------------------------------------------- #


@dataclass
class AgentLog:
    """Collects the real events produced while one node runs."""

    agent: str
    events: list[AgentEvent] = field(default_factory=list)

    def add(self, kind: EventKind, message: str, detail: dict | None = None) -> None:
        self.events.append(
            AgentEvent(agent=self.agent, kind=kind, message=message, detail=detail)
        )

    def tool(
        self,
        name: str,
        args: dict,
        result: Any = None,
        error: str | None = None,
    ) -> None:
        """Record one tool invocation and its outcome."""
        self.add("tool_call", f"Tool `{name}` called with {_compact(args)}", {"tool": name, "args": args})
        if error:
            self.add(
                "tool_result",
                f"Tool `{name}` failed: {error}",
                {"tool": name, "ok": False, "error": error},
            )
        else:
            self.add(
                "tool_result",
                f"Tool `{name}` returned {_summarise(result)}",
                {"tool": name, "ok": True, "result": _jsonable(result)},
            )


def _jsonable(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return str(value)[:MAX_RESULT_CHARS]


def _compact(value: Any, limit: int = 160) -> str:
    text = json.dumps(_jsonable(value), default=str)
    return text if len(text) <= limit else text[:limit] + "..."


def _summarise(result: Any) -> str:
    """Short, human-readable shape of a tool result for the activity log."""
    if isinstance(result, dict):
        if "error" in result:
            return f"an error: {result['error']}"
        keys = ", ".join(list(result)[:4])
        return f"{len(result)} field(s): {keys}"
    if isinstance(result, list):
        return f"{len(result)} item(s)"
    text = str(result)
    return text if len(text) <= 120 else text[:120] + "..."


# --------------------------------------------------------------------------- #
# Tool-calling loop
# --------------------------------------------------------------------------- #


@dataclass
class ToolRecord:
    tool: str
    args: dict
    ok: bool
    result: Any = None
    error: str | None = None
    duration_ms: int = 0


def run_tool_loop(
    llm,
    tools: list[BaseTool],
    system_prompt: str,
    user_prompt: str,
    log: AgentLog,
    max_rounds: int = MAX_TOOL_ROUNDS,
) -> list[ToolRecord]:
    """Let the LLM choose tools, execute them, and feed results back.

    This is a genuine bounded ReAct loop: the model decides which tool to call
    and with what arguments, the runtime executes it, and execution errors are
    shown to the model as tool errors so it can adapt. Returns the records so
    the agent can quote them in its final decision.
    """
    if llm is None:
        return []

    registry = {tool.name: tool for tool in tools}
    messages: list[Any] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    records: list[ToolRecord] = []

    try:
        bound = llm.bind_tools(tools)
    except Exception as exc:  # provider problem, not a logic problem
        log.add("warning", f"Could not bind tools to the LLM: {exc}")
        return records

    for _ in range(max_rounds):
        try:
            ai_message = bound.invoke(messages)
        except Exception as exc:
            log.add("warning", f"LLM tool-planning call failed: {exc}")
            break

        messages.append(ai_message)
        calls = getattr(ai_message, "tool_calls", None) or []
        if not calls:
            break

        for call in calls:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", "")
            args = call.get("args") if isinstance(call, dict) else getattr(call, "args", {})
            call_id = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
            tool = registry.get(name)

            if tool is None:
                error = f"unknown tool {name!r}"
                log.tool(name or "unknown", args or {}, None, error)
                records.append(ToolRecord(tool=name or "unknown", args=args or {}, ok=False, error=error))
                content = json.dumps({"error": error})
            else:
                started = time.perf_counter()
                try:
                    result = tool.invoke(args or {})
                    elapsed = int((time.perf_counter() - started) * 1000)
                    log.tool(name, args or {}, result)
                    records.append(
                        ToolRecord(tool=name, args=args or {}, ok=True, result=result, duration_ms=elapsed)
                    )
                    content = json.dumps(_jsonable(result))
                except Exception as exc:  # a failing tool must not kill the agent
                    elapsed = int((time.perf_counter() - started) * 1000)
                    log.tool(name, args or {}, None, str(exc))
                    records.append(
                        ToolRecord(tool=name, args=args or {}, ok=False, error=str(exc), duration_ms=elapsed)
                    )
                    content = json.dumps({"error": str(exc)})

            messages.append(
                ToolMessage(content=content[:6000], tool_call_id=call_id or name or "tool")
            )

    return records


# --------------------------------------------------------------------------- #
# Structured decision
# --------------------------------------------------------------------------- #


def decide(
    llm,
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
    log: AgentLog,
    retries: int = 1,
    temperature_free: bool = True,
) -> T | None:
    """Ask the LLM for a validated structured decision.

    Returns None when the model is unavailable or keeps returning invalid data,
    so the caller can apply its deterministic policy. This is the retry limit
    for a single decision: `retries + 1` attempts maximum.
    """
    if llm is None:
        return None

    del temperature_free  # kept for signature clarity; temperature comes from config
    try:
        runnable = llm.with_structured_output(schema)
    except Exception as exc:
        log.add("warning", f"Structured output is unavailable for {schema.__name__}: {exc}")
        return None

    last_error: str | None = None
    for attempt in range(retries + 1):
        try:
            result = runnable.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
            if isinstance(result, schema):
                return result
            if isinstance(result, dict):
                return schema.model_validate(result)
            last_error = f"unexpected type {type(result).__name__}"
        except Exception as exc:
            last_error = str(exc)
        log.add(
            "warning",
            f"Invalid structured output from the LLM for {schema.__name__} "
            f"(attempt {attempt + 1}/{retries + 1}): {last_error}",
        )

    return None
