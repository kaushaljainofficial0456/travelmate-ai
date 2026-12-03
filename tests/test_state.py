"""Shared state, reducers and event helpers."""

from __future__ import annotations

from orchestration.state import initial_state, merge_counts, new_events, replace_if_set
from models.schemas import AgentEvent, TravelRequest


def a_request() -> TravelRequest:
    return TravelRequest(
        origin="Bengaluru",
        destination="Goa",
        people=2,
        budget_inr=30000,
        month="December",
        days=4,
        rooms=1,
    )


def test_merge_counts_adds_instead_of_replacing() -> None:
    assert merge_counts({"transport": 1}, {"transport": 1, "budget": 2}) == {
        "transport": 2,
        "budget": 2,
    }


def test_merge_counts_handles_missing_sides() -> None:
    assert merge_counts(None, {"a": 1}) == {"a": 1}
    assert merge_counts({"a": 1}, None) == {"a": 1}


def test_replace_if_set_keeps_previous_value_on_none() -> None:
    assert replace_if_set("old", None) == "old"
    assert replace_if_set("old", "new") == "new"


def test_initial_state_defaults() -> None:
    state = initial_state(a_request())
    assert state["destination"] is None
    assert state["transport"] is None
    assert state["accommodation"] is None
    assert state["budget"] is None
    assert state["cycles"] == 0
    assert state["events"] == []
    assert state["finished"] is False
    assert state["next_agent"] == "destination"


def test_new_events_returns_only_appended_events() -> None:
    state = initial_state(a_request())
    state["events"] = [
        AgentEvent(agent="orchestrator", kind="handoff", message="first"),
        AgentEvent(agent="destination", kind="agent_started", message="second"),
    ]
    assert [e.message for e in new_events(state, 1)] == ["second"]
    assert new_events(state, 2) == []
