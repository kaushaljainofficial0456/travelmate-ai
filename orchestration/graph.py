"""
LangGraph orchestration for TravelMate AI.

Graph shape
-----------
    START -> supervisor --(conditional)--> destination / transport /
                                          accommodation / budget /
                                          finalize / give_up
    every agent -> supervisor      (so the orchestrator sees new facts)

The **supervisor** is the orchestrator, not a fifth specialist agent. It does
one thing: look at the shared state and decide which specialist runs next.

Routing rules (all evaluated on real state, nothing hardcoded):

1. Any unapplied `RevisionRequest` wins - that is the budget agent's
   delegation, so the graph loops back into the agent that must re-plan.
2. Otherwise run whichever required finding is still missing, in dependency
   order (transport and accommodation need destination research first).
3. When everything is present, finalize.
4. If an agent keeps failing, give up and report the error instead of looping.

The revision path is the feedback loop: budget -> request -> agent -> budget ->
... up to `MAX_OPTIMIZATION_CYCLES` rounds, then finalize or give up.
"""

from __future__ import annotations

from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from agents.accommodation_agent import run_accommodation_agent
from agents.budget_agent import run_budget_agent, run_finalize_node
from agents.destination_agent import run_destination_agent
from agents.runtime import AgentLog, build_llm
from agents.transport_agent import run_transport_agent
from config import get_settings
from models.schemas import RevisionRequest, TravelRequest
from orchestration.state import TravelState, initial_state

AGENT_ORDER = ("destination", "transport", "accommodation", "budget")

AGENT_FUNCTIONS: dict[str, Callable[..., dict]] = {
    "destination": run_destination_agent,
    "transport": run_transport_agent,
    "accommodation": run_accommodation_agent,
    "budget": run_budget_agent,
}

NODE_LABEL = {
    "destination": "Destination Research Agent",
    "transport": "Transport Planning Agent",
    "accommodation": "Accommodation Planning Agent",
    "budget": "Budget and Itinerary Optimization Agent",
}

RECURSION_LIMIT = 120


# --------------------------------------------------------------------------- #
# Supervisor (the orchestrator)
# --------------------------------------------------------------------------- #


def pending_revisions(state: TravelState) -> list[RevisionRequest]:
    """Revision requests the budget agent issued that have not been applied yet."""
    applied = set(state.get("applied_revision_ids") or [])
    return [r for r in (state.get("revision_requests") or []) if r.request_id not in applied]


def decide_next_agent(state: TravelState, max_retries: int) -> dict[str, Any]:
    """Pure routing decision - easy to unit test without running the graph."""
    attempts = state.get("attempts") or {}
    log = AgentLog("orchestrator")
    runs = int(state.get("node_runs") or 0)

    def give_up(message: str) -> dict[str, Any]:
        log.add("error", message)
        return {
            "next_agent": "give_up",
            "active_revision": None,
            "events": log.events,
            "node_runs": runs + 1,
        }

    if runs > RECURSION_LIMIT - 20:
        return give_up("Workflow ran too many steps without converging; stopping.")

    # 1. Outstanding delegation from the budget agent.
    pending = pending_revisions(state)
    if pending:
        revision = pending[0]
        if attempts.get(revision.target, 0) > max_retries:
            return give_up(
                f"{NODE_LABEL.get(revision.target, revision.target)} failed "
                f"{attempts.get(revision.target, 0)} time(s) while handling revision "
                f"{revision.request_id}; stopping instead of retrying forever."
            )
        log.add(
            "handoff",
            f"Orchestrator handed revision {revision.request_id} to the "
            f"{NODE_LABEL[revision.target]}: {revision.instructions}",
            {"target": revision.target, "request_id": revision.request_id},
        )
        return {
            "next_agent": revision.target,
            "active_revision": revision,
            "events": log.events,
            "node_runs": runs + 1,
        }

    # 2. A revision was applied but the budget has not been recalculated yet:
    #    every optimization round must end with the budget agent re-totalling.
    applied = len(state.get("applied_revision_ids") or [])
    recorded = len(state.get("optimization_history") or [])
    if applied > 0 and applied > recorded and state.get("budget") is not None:
        if attempts.get("budget", 0) > max_retries:
            return give_up("Budget agent failed while re-totalling after a revision.")
        log.add(
            "handoff",
            f"Revision(s) applied ({applied}) - the budget agent must recalculate and compare.",
            {"target": "budget"},
        )
        return {
            "next_agent": "budget",
            "active_revision": None,
            "events": log.events,
            "node_runs": runs + 1,
        }

    # 3. Missing findings, in dependency order.
    for name in AGENT_ORDER:
        if state.get(name) is None:  # type: ignore[arg-type]
            if attempts.get(name, 0) > max_retries:
                return give_up(
                    f"{NODE_LABEL[name]} failed {attempts.get(name, 0)} time(s) and no result "
                    "is available; the workflow cannot continue."
                )
            log.add(
                "handoff",
                f"Orchestrator assigned the next task to the {NODE_LABEL[name]}."
                + (
                    " (retry after an error)"
                    if attempts.get(name, 0) > 0
                    else ""
                ),
                {"target": name},
            )
            return {
                "next_agent": name,
                "active_revision": None,
                "events": log.events,
                "node_runs": runs + 1,
            }

    # 4. Everything collected: build and validate the final plan.
    log.add(
        "handoff",
        "All agent findings are present; the budget agent will build and validate the final plan.",
        {"target": "finalize"},
    )
    return {"next_agent": "finalize", "node_runs": runs + 1, "events": log.events}


def give_up_node(state: TravelState) -> dict[str, Any]:
    """Terminal node when the workflow cannot produce a trustworthy plan."""
    errors = list(state.get("errors") or [])
    log = AgentLog("orchestrator")
    message = (
        "Planning stopped: "
        + (errors[-1] if errors else "an agent failed repeatedly.")
        + " No plan is shown because one cannot be produced reliably right now."
    )
    log.add("error", message)
    return {
        "status": "failed",
        "finished": True,
        "errors": [message],
        "events": log.events,
        "active_revision": None,
    }


# --------------------------------------------------------------------------- #
# Graph construction
# --------------------------------------------------------------------------- #


def _guarded(name: str, fn: Callable[..., dict], llm: Any) -> Callable[[TravelState], dict]:
    """Run an agent node, converting any exception into retry state + an event."""

    def node(state: TravelState) -> dict:
        try:
            return fn(state, llm=llm)
        except Exception as exc:  # noqa: BLE001 - any agent failure must be recoverable
            log = AgentLog("orchestrator")
            attempts = int((state.get("attempts") or {}).get(name, 0)) + 1
            log.add(
                "error",
                f"{NODE_LABEL.get(name, name)} failed (attempt {attempts}): {exc}",
                {"agent": name, "attempt": attempts},
            )
            return {
                "events": log.events,
                "attempts": {name: 1},
                "errors": [f"{NODE_LABEL.get(name, name)}: {exc}"],
                "active_revision": None,
            }

    return node


def build_graph(
    llm: Any = None,
    settings=None,
    max_retries: int | None = None,
    use_llm: bool = True,
):
    """Compile the multi-agent graph.

    * `llm` may be injected (tests use a scripted fake).
    * `use_llm=False` forces the deterministic fallback policies, which is how
      the offline test suite runs the real graph end to end.
    * With `use_llm=True` and no key configured, `build_llm` returns None and the
      agents log that LLM reasoning is unavailable instead of crashing.
    """
    settings = settings or get_settings()
    effective_llm = llm
    if effective_llm is None and use_llm:
        effective_llm = build_llm(settings)
    effective_retries = settings.max_agent_retries if max_retries is None else max_retries

    builder = StateGraph(TravelState)
    builder.add_node("supervisor", lambda state: decide_next_agent(state, effective_retries))

    for name, fn in AGENT_FUNCTIONS.items():
        builder.add_node(name, _guarded(name, fn, effective_llm))
    builder.add_node("finalize", _guarded("finalize", run_finalize_node, effective_llm))
    builder.add_node("give_up", give_up_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        lambda state: state.get("next_agent", "destination"),
        {
            "destination": "destination",
            "transport": "transport",
            "accommodation": "accommodation",
            "budget": "budget",
            "finalize": "finalize",
            "give_up": "give_up",
        },
    )
    for name in AGENT_FUNCTIONS:
        builder.add_edge(name, "supervisor")
    builder.add_edge("finalize", END)
    builder.add_edge("give_up", END)

    return builder.compile()


# --------------------------------------------------------------------------- #
# Convenience entry points
# --------------------------------------------------------------------------- #


def run_planning(
    request: TravelRequest,
    llm: Any = None,
    settings=None,
    max_retries: int | None = None,
    use_llm: bool = True,
) -> TravelState:
    """Run the whole workflow once and return the final state."""
    graph = build_graph(llm=llm, settings=settings, max_retries=max_retries, use_llm=use_llm)
    return graph.invoke(
        initial_state(request),
        config={"recursion_limit": RECURSION_LIMIT},
    )


def stream_planning(
    request: TravelRequest,
    llm: Any = None,
    settings=None,
    max_retries: int | None = None,
    use_llm: bool = True,
):
    """Yield the state after every graph step - this drives the live UI log."""
    graph = build_graph(llm=llm, settings=settings, max_retries=max_retries, use_llm=use_llm)
    yield from graph.stream(
        initial_state(request),
        stream_mode="values",
        config={"recursion_limit": RECURSION_LIMIT},
    )
