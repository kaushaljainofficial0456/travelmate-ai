"""
Shared LangGraph state for TravelMate AI.

Everything the four agents need travels through one typed dictionary. Two
kinds of keys exist:

* **replace keys** (default): the node's return value overwrites the old value.
  Used for the *current* findings of each agent.
* **reducer keys**: annotated with a merge function so concurrent/sequential
  writes accumulate instead of overwriting. Used for logs, histories,
  retry counters and warnings - these are the project's audit trail.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from models.schemas import (
    AccommodationFindings,
    AgentEvent,
    BudgetBreakdown,
    DestinationFindings,
    FinalPlan,
    OptimizationCycle,
    RevisionRequest,
    TransportFindings,
    TravelRequest,
)

AGENT_KEYS = ("destination", "transport", "accommodation", "budget")


def merge_counts(left: dict[str, int] | None, right: dict[str, int] | None) -> dict[str, int]:
    """Add retry/attempt counters instead of replacing the whole dict."""
    merged = dict(left or {})
    for key, value in (right or {}).items():
        merged[key] = merged.get(key, 0) + value
    return merged


def replace_if_set(left, right):
    """Keep the previous value when a node returns None."""
    return left if right is None else right


class TravelState(TypedDict, total=False):
    # --- user input ---
    request: TravelRequest

    # --- current findings (replaced each time an agent runs) ---
    destination: DestinationFindings | None
    transport: TransportFindings | None
    accommodation: AccommodationFindings | None
    budget: BudgetBreakdown | None

    # --- accumulated history (reducers) ---
    destination_history: Annotated[list[DestinationFindings], operator.add]
    transport_history: Annotated[list[TransportFindings], operator.add]
    accommodation_history: Annotated[list[AccommodationFindings], operator.add]
    revision_requests: Annotated[list[RevisionRequest], operator.add]
    applied_revision_ids: Annotated[list[str], operator.add]
    optimization_history: Annotated[list[OptimizationCycle], operator.add]
    events: Annotated[list[AgentEvent], operator.add]
    errors: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    attempts: Annotated[dict[str, int], merge_counts]

    # --- orchestration control ---
    active_revision: Annotated[RevisionRequest | None, replace_if_set]
    next_agent: str
    cycles: int
    node_runs: int
    status: str
    finished: bool

    # --- result ---
    final_plan: FinalPlan | None


def initial_state(request: TravelRequest) -> TravelState:
    """Fresh state for one run."""
    return TravelState(
        request=request,
        destination=None,
        transport=None,
        accommodation=None,
        budget=None,
        destination_history=[],
        transport_history=[],
        accommodation_history=[],
        revision_requests=[],
        applied_revision_ids=[],
        optimization_history=[],
        events=[],
        errors=[],
        warnings=[],
        attempts={},
        active_revision=None,
        next_agent="destination",
        cycles=0,
        node_runs=0,
        status="running",
        finished=False,
        final_plan=None,
    )


def new_events(state: TravelState, since: int) -> list[AgentEvent]:
    """Events appended since a previous length - used by the Streamlit UI."""
    events = state.get("events") or []
    return events[since:]
