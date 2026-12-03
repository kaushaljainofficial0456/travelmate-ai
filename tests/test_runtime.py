"""The agent runtime: tool-calling loop, structured decisions, LLM factory."""

from __future__ import annotations

from langchain_core.tools import tool

from agents.runtime import AgentLog, build_llm, decide, run_tool_loop
from conftest import make_settings
from fakes import DecisionLLM, InvalidDecisionLLM, ToolCallingLLM
from models.schemas import TransportDecision


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def explode(value: int) -> str:
    """Always fails, to test tool error handling."""
    raise ValueError("tool exploded")


def test_tool_is_executed_and_logged() -> None:
    log = AgentLog("transport")
    llm = ToolCallingLLM([{"name": "add", "args": {"a": 2, "b": 3}, "id": "call_1"}])
    records = run_tool_loop(llm, [add], "system", "user", log)

    assert len(records) == 1
    assert records[0].ok is True
    assert records[0].result == 5
    assert [event.kind for event in log.events] == ["tool_call", "tool_result"]
    assert "add" in log.events[0].message


def test_unknown_tool_is_reported_not_raised() -> None:
    log = AgentLog("transport")
    llm = ToolCallingLLM([{"name": "teleport", "args": {}, "id": "call_x"}])
    records = run_tool_loop(llm, [add], "system", "user", log)
    assert records[0].ok is False
    assert "unknown tool" in (records[0].error or "")
    assert log.events[-1].detail["ok"] is False


def test_failing_tool_does_not_crash_the_agent() -> None:
    log = AgentLog("transport")
    llm = ToolCallingLLM([{"name": "explode", "args": {"value": 1}, "id": "call_e"}])
    records = run_tool_loop(llm, [explode], "system", "user", log)
    assert records[0].ok is False
    assert "exploded" in (records[0].error or "")


def test_no_llm_means_no_tool_calls() -> None:
    log = AgentLog("transport")
    assert run_tool_loop(None, [add], "system", "user", log) == []
    assert log.events == []


def test_llm_provider_failure_is_logged() -> None:
    log = AgentLog("transport")
    llm = ToolCallingLLM([], then_raise=True)
    records = run_tool_loop(llm, [add], "system", "user", log)
    assert records == []
    assert any(event.kind == "warning" for event in log.events)


def test_structured_decision_is_returned() -> None:
    log = AgentLog("transport")
    expected = TransportDecision(recommended_option_id="train", reasoning="Cheapest.")
    llm = DecisionLLM({"TransportDecision": expected})
    result = decide(llm, TransportDecision, "system", "user", log)
    assert result == expected


def test_invalid_structured_output_retries_then_gives_up() -> None:
    log = AgentLog("transport")
    result = decide(InvalidDecisionLLM(), TransportDecision, "system", "user", log, retries=1)
    assert result is None
    assert len([e for e in log.events if e.kind == "warning"]) == 2  # one per attempt


def test_structured_output_exception_is_handled() -> None:
    log = AgentLog("transport")
    result = decide(DecisionLLM(raise_on_invoke=True), TransportDecision, "system", "user", log)
    assert result is None
    assert any(e.kind == "warning" for e in log.events)


def test_missing_api_key_builds_no_llm() -> None:
    assert build_llm(make_settings(gemini_api_key="")) is None


def test_configured_api_key_builds_a_model() -> None:
    llm = build_llm(make_settings(gemini_api_key="test-key-not-used"))
    assert llm is not None
    assert "gemini" in getattr(llm, "model", "").lower()
