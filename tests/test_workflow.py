"""
End-to-end tests of the real multi-agent graph, offline.

Network access is replaced by the `offline_network` fixture (deterministic but
realistically shaped data), so the graph, agents, tools and maths all execute
for real. The three required scenarios are generated from their real inputs;
nothing is hardcoded per scenario.
"""

from __future__ import annotations

import pytest

from conftest import make_settings
from fakes import DecisionLLM
from models.schemas import (
    AccommodationDecision,
    BudgetDecision,
    DestinationDecision,
    RevisionInstruction,
    TransportDecision,
    TravelRequest,
    TripNarrative,
)
from orchestration.graph import run_planning
from reporting.pdf_report import build_pdf
from tools import research

SCENARIOS = [
    ("Goa", "Bengaluru", 2, 35000, "December", 5, 1, ["beach", "food"]),
    ("Manali", "Delhi", 4, 80000, "January", 6, 2, ["adventure", "nature"]),
    ("Kerala", "Chennai", 6, 100000, "October", 7, 3, ["nature", "culture", "relax"]),
]


def build_request(destination, origin, people, budget, month, days, rooms, preferences) -> TravelRequest:
    return TravelRequest(
        origin=origin,
        destination=destination,
        people=people,
        budget_inr=budget,
        month=month,
        days=days,
        rooms=rooms,
        preferences=preferences,
    )


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_scenario_runs_end_to_end(offline_network, scenario) -> None:
    request = build_request(*scenario)
    state = run_planning(request, use_llm=False, settings=make_settings())
    plan = state["final_plan"]

    assert state["status"] == "completed"
    assert plan is not None

    # Itinerary matches the request.
    assert len(plan.days) == request.days
    assert [day.day for day in plan.days] == list(range(1, request.days + 1))
    assert any(day.activities for day in plan.days if day.activities)

    # Budget arithmetic is internally consistent.
    assert plan.budget.total_inr == pytest.approx(
        sum(line.amount_inr for line in plan.budget.lines), abs=0.01
    )
    assert plan.budget.over_budget == (plan.budget.total_inr > request.budget_inr)
    assert plan.feasible == (not plan.budget.over_budget)
    assert plan.validation_issues == []

    # All four agents produced structured findings.
    assert plan.destination.attractions
    assert plan.transport.options and plan.transport.distance_km > 0
    assert plan.accommodation.options
    assert plan.budget.lines

    # Real execution events from every agent and the orchestrator.
    kinds = {event.kind for event in state["events"]}
    assert {
        "agent_started",
        "task_received",
        "tool_call",
        "tool_result",
        "decision",
        "handoff",
        "agent_completed",
    } <= kinds
    agents = {event.agent for event in state["events"]}
    assert {"orchestrator", "destination", "transport", "accommodation", "budget"} <= agents


def test_data_quality_labels_are_present(offline_network) -> None:
    request = build_request(*SCENARIOS[0])
    plan = run_planning(request, use_llm=False, settings=make_settings())["final_plan"]
    qualities = {line.quality.value for line in plan.budget.lines}
    assert "estimate" in qualities
    assert "assumption" in qualities
    assert any(a.data_quality.value == "researched" for a in plan.destination.attractions)


def test_overspend_triggers_revisions_and_records_cycles(offline_network) -> None:
    request = build_request("Goa", "Bengaluru", 2, 12000, "December", 5, 1, ["beach"])
    state = run_planning(request, use_llm=False, settings=make_settings())
    plan = state["final_plan"]

    assert state["cycles"] >= 1
    assert any(event.kind == "revision_requested" for event in state["events"])
    assert state["revision_requests"]
    assert plan.optimization_history
    for cycle in plan.optimization_history:
        assert cycle.requests
        assert cycle.after_total_inr <= cycle.before_total_inr + 0.01

    # Honesty: the reported feasibility always matches the arithmetic.
    assert plan.feasible == (not plan.budget.over_budget)
    if plan.budget.over_budget:
        assert plan.shortfall_inr == pytest.approx(plan.budget.overspend_inr)
        assert any("No plan met the budget" in w for w in plan.warnings)


def test_optimization_is_capped_at_three_cycles(offline_network) -> None:
    request = build_request("Goa", "Bengaluru", 2, 8000, "December", 5, 1, [])
    state = run_planning(request, use_llm=False, settings=make_settings())
    assert state["cycles"] <= make_settings().max_optimization_cycles
    assert state["final_plan"] is not None


def test_llm_decisions_are_used_in_the_final_plan(offline_network) -> None:
    llm = DecisionLLM(
        {
            "DestinationDecision": DestinationDecision(overview="LLM view of the destination."),
            "TransportDecision": TransportDecision(
                recommended_option_id="car", reasoning="The LLM preferred door-to-door travel."
            ),
            "AccommodationDecision": AccommodationDecision(
                recommended_option_id="stay_2", reasoning="The LLM picked the resort."
            ),
            "BudgetDecision": BudgetDecision(is_acceptable=True, rationale="Fits the budget."),
            "TripNarrative": TripNarrative(
                overview="LLM written overview.", decision_reasons=["LLM reason."]
            ),
        }
    )
    # A generous budget, so the budget agent has no reason to override the LLM.
    request = build_request("Goa", "Bengaluru", 2, 200000, "December", 5, 1, ["beach"])
    plan = run_planning(request, llm=llm, settings=make_settings())["final_plan"]

    assert plan.transport.recommended_id == "car"
    assert plan.accommodation.recommended_id == "stay_2"
    assert plan.overview == "LLM written overview."
    assert plan.decision_reasons == ["LLM reason."]


def test_llm_can_direct_a_specific_revision(offline_network) -> None:
    llm = DecisionLLM(
        {
            "BudgetDecision": BudgetDecision(
                is_acceptable=False,
                rationale="Too expensive.",
                revisions=[
                    RevisionInstruction(
                        target="accommodation",
                        category="accommodation",
                        savings_target_inr=2000,
                        instructions="Find a cheaper stay.",
                    )
                ],
            )
        }
    )
    request = build_request("Goa", "Bengaluru", 2, 12000, "December", 5, 1, [])
    state = run_planning(request, llm=llm, settings=make_settings())

    assert any(r.target == "accommodation" for r in state["revision_requests"])
    assert any("cheaper stay" in e.message.lower() or "cheaper" in e.message.lower() for e in state["events"])
    assert state["final_plan"].accommodation.revision_applied or state["cycles"] >= 1


def test_llm_failure_degrades_to_deterministic_policy(offline_network) -> None:
    request = build_request(*SCENARIOS[0])
    state = run_planning(request, llm=DecisionLLM(raise_on_invoke=True), settings=make_settings())
    assert state["status"] == "completed"
    assert state["final_plan"] is not None
    assert any(event.kind == "warning" for event in state["events"])


def test_research_failure_is_retried_then_reported(offline_network, monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise research.ResearchError("OpenStreetMap is down")

    monkeypatch.setattr(research, "find_attractions", broken)
    request = build_request(*SCENARIOS[0])
    state = run_planning(request, use_llm=False, settings=make_settings(max_agent_retries=2))

    assert state["status"] == "failed"
    assert state["final_plan"] is None
    assert state["attempts"]["destination"] == 3  # 1 try + 2 retries
    assert any("failed" in error.lower() for error in state["errors"])
    assert any(event.kind == "error" for event in state["events"])


def test_pdf_report_is_generated(offline_network) -> None:
    request = build_request(*SCENARIOS[0])
    plan = run_planning(request, use_llm=False, settings=make_settings())["final_plan"]
    pdf = build_pdf(plan)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 3000


def test_streaming_yields_progress_for_the_ui(offline_network) -> None:
    from orchestration.graph import stream_planning

    request = build_request(*SCENARIOS[0])
    states = list(stream_planning(request, use_llm=False, settings=make_settings()))
    assert len(states) > 5
    event_counts = [len(state.get("events") or []) for state in states]
    assert event_counts == sorted(event_counts)  # events only ever accumulate
    assert states[-1]["final_plan"] is not None
