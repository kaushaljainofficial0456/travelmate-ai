"""
Agent 3 - Accommodation Planning Agent.

Workflow inside the node:
  1. announce the task (with any revision ceiling),
  2. check the room requirement against the group size,
  3. research real stays from OpenStreetMap near the destination centre,
  4. price them with the documented rate model and score value (price vs distance),
  5. let the LLM pick one, validating the id against the real option list,
  6. return `AccommodationFindings`.

Prices are always flagged as estimates; locations are researched facts.
"""

from __future__ import annotations

from typing import Any

from agents.runtime import AgentLog, decide, run_tool_loop
from models.schemas import (
    AccommodationDecision,
    AccommodationFindings,
    AccommodationOption,
    TravelRequest,
)
from tools.accommodation_tools import (
    ACCOMMODATION_TOOLS,
    compare_accommodation_options,
    gather_accommodation_data,
    recommend_by_rule,
)
from tools.destination_tools import cached_geocode
from tools.geo import centroid

SYSTEM_PROMPT = """You are the Accommodation Planning Agent in a travel planning system.

You receive a table of researched properties with estimated nightly rates,
their distance from the destination centre, and nearby attractions.

Choose the stay that best balances total cost, location and the group's needs.
Never recommend a property that is not in the table, and never quote a price
that is not shown. Return the option id exactly as given (e.g. "stay_3").
"""


def _decision_prompt(
    request: TravelRequest,
    requirement: dict[str, Any],
    options: list[AccommodationOption],
    revision_note: str,
) -> str:
    lines = [
        f"Stay in {request.destination}: {request.people} traveller(s), {request.rooms} room(s), "
        f"{request.nights} night(s).",
        f"Room check: {requirement['note']}",
        f"Trip budget {request.budget_inr:,.0f} INR for {request.days} days.",
    ]
    if revision_note:
        lines.append(revision_note)
    lines.append("\nResearched stays (prices are model estimates):")
    for option in options:
        lines.append(
            f"- id={option.option_id} | {option.name} ({option.category}) | "
            f"{option.price_per_room_night_inr:,.0f} INR per room per night | "
            f"total {option.total_cost_inr:,.0f} INR | {option.distance_to_centre_km} km from centre | "
            f"value score {option.value_score}/10 | near: {', '.join(option.nearest_attractions[:2])}"
        )
    lines.append("\nReturn one option id and the trade-off you chose.")
    return "\n".join(lines)


def run_accommodation_agent(state: dict, llm=None) -> dict:
    """LangGraph node for the Accommodation Planning Agent."""
    request: TravelRequest = state["request"]
    destination = state.get("destination")
    revision = state.get("active_revision")
    previous = state.get("accommodation")
    log = AgentLog("accommodation")

    log.add("agent_started", "Accommodation Planning Agent started.")

    if destination is None:
        raise RuntimeError("accommodation agent needs destination findings first")

    revision_note = ""
    max_total: float | None = None
    category_cap: str | None = None
    if revision and revision.target == "accommodation":
        max_total = revision.max_allowed_inr
        category_cap = "budget"
        revision_note = (
            f"REVISION: the stay must cost at most {revision.max_allowed_inr:,.0f} INR total"
            + (
                f" (currently {previous.total_cost_inr:,.0f} INR), saving about "
                f"{revision.savings_needed_inr:,.0f} INR."
                if previous
                else "."
            )
        )
    log.add(
        "task_received",
        f"Find a stay in {request.destination} for {request.people} traveller(s) in "
        f"{request.rooms} room(s) for {request.nights} night(s)."
        + (" Revision constraint attached." if max_total else ""),
        {"rooms": request.rooms, "nights": request.nights, "max_total": max_total},
    )

    # 2. Reference point: the middle of the researched attractions, so "near the
    #    centre" means "near what the traveller will actually visit".
    if destination.attractions:
        lat, lon = centroid([(a.lat, a.lon) for a in destination.attractions])
        centre = {
            "lat": lat,
            "lon": lon,
            "display_name": f"the researched attractions around {request.destination}",
        }
    else:  # defensive: fall back to the geocoded destination
        lat, lon, display = cached_geocode(request.destination)
        centre = {"lat": lat, "lon": lon, "display_name": display}

    # 2b. Optional LLM tool calls (e.g. wider hotel search).
    run_tool_loop(
        llm,
        ACCOMMODATION_TOOLS,
        SYSTEM_PROMPT,
        f"Check available stays near {request.destination} for {request.people} travellers.",
        log,
    )

    # 3. Research + pricing.
    data = gather_accommodation_data(
        destination=request.destination,
        centre=centre,
        attractions=destination.attractions,
        rooms=request.rooms,
        nights=request.nights,
        people=request.people,
        on_tool=log.tool,
    )
    options = compare_accommodation_options(data["options"], max_total_inr=max_total)
    if not options:
        options = data["options"]
        log.add(
            "warning",
            "No researched stay fits the cost ceiling; showing all options so the budget "
            "agent can decide what to trade off.",
        )

    # 4. LLM selection.
    decision = decide(
        llm,
        AccommodationDecision,
        SYSTEM_PROMPT,
        _decision_prompt(request, data["requirement"], options, revision_note),
        log,
    )

    option_ids = {o.option_id for o in options}
    if decision and decision.recommended_option_id in option_ids:
        recommended_id = decision.recommended_option_id
        reasoning = decision.reasoning
        log.add(
            "decision",
            f"LLM selected {recommended_id}: {reasoning}",
            {"recommended": recommended_id},
        )
    else:
        recommended_id = recommend_by_rule(options)
        reasoning = (
            "Selected by the rule-based fallback (highest price/proximity value score) "
            "because no valid LLM decision was available."
        )
        if decision is not None:
            log.add(
                "warning",
                f"LLM recommended an unknown option ({decision.recommended_option_id!r}); "
                "fallback used.",
            )
        log.add("decision", f"Fallback recommendation: {recommended_id}. {reasoning}")

    chosen = next(o for o in options if o.option_id == recommended_id)

    if previous is not None and revision and revision.target == "accommodation":
        log.add(
            "decision",
            f"Compared with the previous stay: "
            f"{previous.total_cost_inr:,.0f} -> {chosen.total_cost_inr:,.0f} INR "
            f"({previous.total_cost_inr - chosen.total_cost_inr:+,.0f}).",
            {"savings": previous.total_cost_inr - chosen.total_cost_inr},
        )

    findings = AccommodationFindings(
        destination=request.destination,
        rooms=request.rooms,
        people=request.people,
        nights=request.nights,
        options=options,
        recommended_id=recommended_id,
        total_cost_inr=chosen.total_cost_inr,
        reasoning=reasoning,
        assumptions=data["assumptions"],
        revision_applied=revision.request_id if revision and revision.target == "accommodation" else "",
    )

    log.add(
        "agent_completed",
        f"Accommodation agent finished: {chosen.name} at {chosen.total_cost_inr:,.0f} INR "
        f"for {chosen.rooms} room(s) x {chosen.nights} night(s).",
        {"total_cost_inr": chosen.total_cost_inr},
    )

    return {
        "accommodation": findings,
        "accommodation_history": [findings],
        "active_revision": None,
        "applied_revision_ids": [revision.request_id] if revision else [],
        "events": log.events,
        "warnings": data["warnings"],
    }
