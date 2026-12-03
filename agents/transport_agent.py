"""
Agent 2 - Transport Planning Agent.

Workflow inside the node:
  1. announce the task (including any revision constraint),
  2. get the real road distance from OSRM (geometry fallback if unavailable),
  3. cost every practical mode with the documented fare model,
  4. let the LLM compare options and recommend one (structured decision),
  5. validate that recommendation against the options that actually exist,
  6. return `TransportFindings` with the chosen option's cost.

On a budget revision the constraint is enforced by *filtering* options: an
option above the allowed total is never recommended.
"""

from __future__ import annotations

from typing import Any

from agents.runtime import AgentLog, decide, run_tool_loop
from models.schemas import (
    DataQuality,
    TransportDecision,
    TransportFindings,
    TransportOption,
    TravelRequest,
)
from tools.transport_tools import (
    TRANSPORT_TOOLS,
    TransportToolError,
    build_transport_findings,
    estimate_distance,
    recommend_by_rule,
)

SYSTEM_PROMPT = """You are the Transport Planning Agent in a travel planning system.

You receive a distance, a group size and a table of estimated round-trip options.
Choose the one option the traveller should book, balancing total cost, comfort
and travel time. Never invent a mode or a price that is not in the table.
Return the option id exactly as given (e.g. "train").
"""


def _distance_prompt(
    request: TravelRequest,
    distance: dict[str, Any],
    options: list[TransportOption],
    revision_note: str,
) -> str:
    lines = [
        f"Trip: {request.origin} -> {request.destination}",
        f"Road distance: {distance['distance_km']} km ({distance['quality'].value} data from {distance['source']})",
        f"Travellers: {request.people}; trip length {request.days} days; total trip budget {request.budget_inr:,.0f} INR.",
    ]
    if revision_note:
        lines.append(revision_note)
    lines.append("\nOptions (already filtered to what is practical and affordable):")
    for option in options:
        lines.append(
            f"- id={option.option_id} | {option.description} | return total {option.round_trip_cost_inr:,.0f} INR "
            f"| {option.duration_hours_one_way:.1f}h each way | comfort {option.comfort_score}/10 | "
            f"pros: {'; '.join(option.pros)} | cons: {'; '.join(option.cons)}"
        )
    lines.append(
        "\nRecommend exactly one option id and explain the trade-off in one or two sentences."
    )
    return "\n".join(lines)


def _decode_mode(option_id: str) -> str:
    return option_id if option_id else "unknown"


def run_transport_agent(state: dict, llm=None) -> dict:
    """LangGraph node for the Transport Planning Agent."""
    request: TravelRequest = state["request"]
    revision = state.get("active_revision")
    previous = state.get("transport")
    log = AgentLog("transport")

    log.add("agent_started", "Transport Planning Agent started.")

    revision_note = ""
    max_cost: float | None = None
    if revision and revision.target == "transport":
        max_cost = revision.max_allowed_inr
        revision_note = (
            f"REVISION: the plan is over budget. The transport total must not exceed "
            f"{revision.max_allowed_inr:,.0f} INR (currently "
            f"{previous.total_cost_inr:,.0f} INR), saving at least "
            f"{revision.savings_needed_inr:,.0f} INR."
            if previous
            else f"REVISION: transport total must not exceed {revision.max_allowed_inr:,.0f} INR."
        )
    log.add(
        "task_received",
        f"Plan travel {request.origin} -> {request.destination} for {request.people} traveller(s)."
        + (" Revision constraint attached." if max_cost else ""),
        {"origin": request.origin, "destination": request.destination, "max_cost": max_cost},
    )

    # 2. Real distance.
    distance = estimate_distance(request.origin, request.destination, on_tool=log.tool)
    log.add(
        "decision",
        f"Distance accepted: {distance['distance_km']} km ({distance['quality'].value}).",
        {"distance_km": distance["distance_km"]},
    )

    # 2b. Optional extra tool calls (e.g. re-checking a cost) by the LLM.
    run_tool_loop(
        llm,
        TRANSPORT_TOOLS,
        SYSTEM_PROMPT,
        f"Distance {distance['distance_km']} km, {request.people} travellers. "
        f"Check the options and their costs.",
        log,
    )

    # 3. Cost every practical mode, applying the revision ceiling if present.
    options, warnings = build_transport_findings(
        request.origin,
        request.destination,
        distance,
        request.people,
        max_cost_inr=max_cost,
    )
    if not options:
        raise TransportToolError("no transport mode is practical for this distance")

    # 4. LLM recommendation.
    decision = decide(
        llm,
        TransportDecision,
        SYSTEM_PROMPT,
        _distance_prompt(request, distance, options, revision_note),
        log,
    )

    option_ids = {o.option_id for o in options}
    if decision and decision.recommended_option_id in option_ids:
        recommended_id = decision.recommended_option_id
        reasoning = decision.reasoning
        log.add(
            "decision",
            f"LLM selected {_decode_mode(recommended_id)}: {reasoning}",
            {"recommended": recommended_id},
        )
    else:
        fallback_hint = 0.45 * request.budget_inr
        recommended_id = recommend_by_rule(
            options, budget_hint_inr=max_cost if max_cost is not None else fallback_hint
        )
        if decision and decision.recommended_option_id not in option_ids:
            warnings.append(
                f"LLM recommended an option ({decision.recommended_option_id!r}) that is not "
                f"available; the rule-based choice was used instead."
            )
        reasoning = (
            "Chosen by the rule-based fallback (best comfort per rupee among affordable "
            "options) because no valid LLM decision was available."
        )
        log.add("decision", f"Fallback recommendation: {recommended_id}. {reasoning}")

    chosen = next(o for o in options if o.option_id == recommended_id)

    if previous is not None and revision and revision.target == "transport":
        delta = previous.total_cost_inr - chosen.round_trip_cost_inr
        log.add(
            "decision",
            f"Compared with the previous transport choice: {delta:+,.0f} INR "
            f"({previous.recommended_id or 'none'} -> {chosen.option_id}).",
            {"savings": delta},
        )

    findings = TransportFindings(
        origin=request.origin,
        destination=request.destination,
        distance_km=distance["distance_km"],
        distance_quality=distance["quality"],
        options=options,
        recommended_id=recommended_id,
        total_cost_inr=chosen.round_trip_cost_inr,
        reasoning=reasoning,
        warnings=warnings,
        data_quality=DataQuality.ESTIMATE,
        revision_applied=revision.request_id if revision and revision.target == "transport" else "",
    )

    log.add(
        "agent_completed",
        f"Transport agent finished: {chosen.description} at {chosen.round_trip_cost_inr:,.0f} INR return "
        f"for {chosen.passengers} traveller(s).",
        {"total_cost_inr": chosen.round_trip_cost_inr},
    )

    return {
        "transport": findings,
        "transport_history": [findings],
        "active_revision": None,
        "applied_revision_ids": [revision.request_id] if revision else [],
        "events": log.events,
        "warnings": warnings,
    }
