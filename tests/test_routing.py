"""Supervisor routing: task order, delegation priority, retry limits."""

from __future__ import annotations

from models.schemas import RevisionRequest, TravelRequest
from orchestration.graph import decide_next_agent, pending_revisions
from orchestration.state import initial_state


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


def state_with(**present) -> dict:
    """State where the named findings count as already produced."""
    state = initial_state(a_request())
    for key in present:
        state[key] = object()  # type: ignore[literal-required]
    return state


def test_first_task_is_destination_research() -> None:
    decision = decide_next_agent(state_with(), max_retries=2)
    assert decision["next_agent"] == "destination"
    assert decision["active_revision"] is None


def test_transport_waits_for_destination() -> None:
    assert decide_next_agent(state_with(destination=True), max_retries=2)["next_agent"] == "transport"


def test_full_dependency_order() -> None:
    state = state_with(destination=True, transport=True)
    assert decide_next_agent(state, max_retries=2)["next_agent"] == "accommodation"
    state["accommodation"] = object()
    assert decide_next_agent(state, max_retries=2)["next_agent"] == "budget"


def test_finalize_when_everything_is_present() -> None:
    state = state_with(destination=True, transport=True, accommodation=True, budget=True)
    assert decide_next_agent(state, max_retries=2)["next_agent"] == "finalize"


def revision(state: dict, target: str = "accommodation", request_id: str = "rev_1_accommodation") -> RevisionRequest:
    item = RevisionRequest(
        request_id=request_id,
        target=target,  # type: ignore[arg-type]
        category="accommodation",
        savings_needed_inr=1000,
        max_allowed_inr=5000,
        instructions="Find a cheaper stay.",
        cycle=1,
    )
    state["revision_requests"] = [item]
    return item


def test_revision_is_delegated_before_finalizing() -> None:
    state = state_with(destination=True, transport=True, accommodation=True, budget=True)
    item = revision(state)
    decision = decide_next_agent(state, max_retries=2)
    assert decision["next_agent"] == "accommodation"
    assert decision["active_revision"] == item


def test_applied_revision_goes_back_to_the_budget_agent() -> None:
    """After a revision the budget must re-total before the plan is finalized."""
    state = state_with(destination=True, transport=True, accommodation=True, budget=True)
    item = revision(state)
    state["applied_revision_ids"] = [item.request_id]
    assert pending_revisions(state) == []
    assert decide_next_agent(state, max_retries=2)["next_agent"] == "budget"


def test_recorded_cycle_completes_the_run() -> None:
    state = state_with(destination=True, transport=True, accommodation=True, budget=True)
    item = revision(state)
    state["applied_revision_ids"] = [item.request_id]
    state["optimization_history"] = [object()]
    assert decide_next_agent(state, max_retries=2)["next_agent"] == "finalize"


def test_pending_revision_is_shown_to_the_next_agent() -> None:
    state = state_with(destination=True, transport=True, accommodation=True, budget=True)
    revision(state, target="transport")
    decision = decide_next_agent(state, max_retries=2)
    assert decision["next_agent"] == "transport"


def test_retry_limit_stops_an_endlessly_failing_agent() -> None:
    state = state_with()
    state["attempts"] = {"destination": 3}
    decision = decide_next_agent(state, max_retries=2)
    assert decision["next_agent"] == "give_up"
    assert any(event.kind == "error" for event in decision["events"])


def test_retry_is_allowed_below_the_limit() -> None:
    state = state_with()
    state["attempts"] = {"destination": 2}
    assert decide_next_agent(state, max_retries=2)["next_agent"] == "destination"


def test_every_decision_logs_a_handoff_event() -> None:
    decision = decide_next_agent(state_with(), max_retries=2)
    assert any(event.kind == "handoff" for event in decision["events"])
