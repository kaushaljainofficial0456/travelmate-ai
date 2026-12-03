"""
Agent 1 - Destination Research Agent.

Workflow inside the node:
  1. announce the task it received (from the orchestrator),
  2. optionally call research tools through the LLM (tool calling),
  3. run the required research pipeline: geocode -> OSM attractions ->
     Open-Meteo climate -> relevance scoring -> distance clustering,
  4. ask the LLM for a structured selection decision (keep/drop/overview),
  5. if the Budget Agent requested an activity cut, enforce the cap
     deterministically,
  6. return validated `DestinationFindings` plus its event log.

The LLM never invents an attraction: every attraction comes from OpenStreetMap
and keeps its coordinates. The LLM only decides which researched places suit
this traveller.
"""

from __future__ import annotations

from typing import Any

from agents.runtime import AgentLog, decide, run_tool_loop
from models.schemas import (
    DestinationDecision,
    DestinationFindings,
    RejectedAttraction,
    TravelRequest,
)
from tools.destination_tools import (
    DESTINATION_TOOLS,
    gather_destination_data,
    group_attractions_by_distance,
)

SYSTEM_PROMPT = """You are the Destination Research Agent in a travel planning system.

You receive a traveller's destination, month, trip length and interests.
Your job is to investigate the area and recommend which *researched* attractions
to keep, so the rest of the system can build a realistic sightseeing plan.

Rules:
- Only use attractions returned by the tools. Never invent a place or a price.
- Respect the traveller's stated interests; drop places that do not fit.
- Prefer places that can be visited on the same day (they will be grouped by distance).
- If the month is poor for outdoor places, drop the most exposed ones.
- Keep enough attractions for the trip length, and keep at least three.
"""


def _task_message(request: TravelRequest) -> str:
    interests = ", ".join(request.preferences) if request.preferences else "no stated preference"
    return (
        f"Destination: {request.destination}\n"
        f"Month of visit: {request.month}\n"
        f"Trip length: {request.days} days\n"
        f"Travellers: {request.people}, rooms: {request.rooms}\n"
        f"Interests: {interests}\n"
        f"Extra requirements: {request.additional_requirements or 'none'}\n\n"
        "Use the tools to check the attractions and the climate, then return your selection."
    )


def _decision_prompt(request: TravelRequest, data: dict[str, Any]) -> str:
    season = data["season"]
    lines = [
        f"Traveller wants: {request.destination} in {request.month}, {request.days} days.",
        f"Interests: {', '.join(request.preferences) or 'none stated'}",
        f"Measured season: {season.verdict} (score {season.score}/100). {season.reason}",
        f"Researched attractions ({len(data['attractions'])}), best matches first:",
    ]
    for attraction in sorted(data["attractions"], key=lambda a: a.relevance, reverse=True):
        lines.append(
            f"- {attraction.name} | {attraction.category} | relevance {attraction.relevance:.2f} | "
            f"{attraction.duration_hours}h | entry ~{attraction.entry_fee_inr:.0f} INR | "
            f"{attraction.lat:.4f},{attraction.lon:.4f}"
        )
    lines.append(
        "\nReturn `keep` as the exact names to visit (at most "
        f"{min(len(data['attractions']), 8)}), any `drop` entries with reasons, "
        "and a short factual `overview` of the destination's appeal in this month."
    )
    return "\n".join(lines)


def _fallback_overview(request: TravelRequest, data: dict[str, Any]) -> str:
    season = data["season"]
    return (
        f"{request.destination} has {len(data['attractions'])} researched points of interest "
        f"grouped into {len(data['clusters'])} areas. The {request.month} climate is "
        f"{season.verdict} ({season.score}/100) with an average high of "
        f"{season.avg_temp_max_c if season.avg_temp_max_c is not None else 'unknown'} C."
    )


def assemble_findings(
    request: TravelRequest,
    data: dict[str, Any],
    decision: DestinationDecision | None,
    log: AgentLog,
) -> DestinationFindings:
    """Merge the LLM's selection with the researched facts."""
    attractions = list(data["attractions"])
    rejected = list(data["rejected"])
    notes = list(data["notes"])

    if decision and decision.keep:
        wanted = {name.strip().lower() for name in decision.keep}
        kept = [a for a in attractions if a.name.lower() in wanted]
        if len(kept) >= 2:
            for attraction in attractions:
                if attraction.name.lower() not in wanted:
                    rejected.append(
                        RejectedAttraction(
                            name=attraction.name,
                            reason="The destination agent judged it a poor fit for these interests.",
                        )
                    )
            dropped_count = len(attractions) - len(kept)
            attractions = kept
            log.add(
                "decision",
                f"LLM selection kept {len(kept)} attraction(s) and dropped {dropped_count}.",
                {"kept": [a.name for a in kept]},
            )
        else:
            notes.append(
                "LLM selection matched fewer than two researched attractions, so the "
                "ranked default selection was kept."
            )

    if decision:
        for drop in decision.drop:
            for attraction in list(attractions):
                if attraction.name.lower() == drop.name.strip().lower():
                    attractions.remove(attraction)
                    rejected.append(RejectedAttraction(name=attraction.name, reason=drop.reason))
        notes.extend(decision.notes)

    if not attractions:
        attractions = list(data["attractions"][:3])
        notes.append("Selection was empty; the three highest-relevance places were kept.")

    clusters = group_attractions_by_distance(attractions, max_cluster_km=8.0)
    hours_needed = sum(a.duration_hours for a in attractions)
    sightseeing_days = min(request.days, max(1, round(hours_needed / 7.0)))

    return DestinationFindings(
        destination=request.destination,
        overview=(decision.overview if decision and decision.overview else _fallback_overview(request, data)),
        season=data["season"],
        attractions=attractions,
        clusters=clusters,
        rejected=rejected,
        sightseeing_days=sightseeing_days,
        sources=data["sources"],
        notes=notes,
    )


def apply_activity_cap(
    findings: DestinationFindings,
    revision,
    request: TravelRequest,
    log: AgentLog,
) -> DestinationFindings:
    """Enforce a Budget Agent activity-cost ceiling by dropping priciest entries.

    This is a real optimisation: the agent lowers the sum of entry fees until it
    fits the ceiling, and reports honestly when even the cheapest plan cannot.
    """
    cap_per_person = revision.max_allowed_inr / max(request.people, 1)
    current = sum(a.entry_fee_inr for a in findings.attractions)
    if current <= cap_per_person:
        return findings

    ordered = sorted(findings.attractions, key=lambda a: a.entry_fee_inr, reverse=True)
    kept = list(findings.attractions)
    dropped: list[RejectedAttraction] = []
    for attraction in ordered:
        if sum(a.entry_fee_inr for a in kept) <= cap_per_person or len(kept) <= 3:
            break
        kept.remove(attraction)
        dropped.append(
            RejectedAttraction(
                name=attraction.name,
                reason=(
                    f"Dropped to meet the activity budget: entry fee "
                    f"{attraction.entry_fee_inr:.0f} INR per person."
                ),
            )
        )

    kept_names = {a.name for a in kept}
    kept_ordered = [a for a in findings.attractions if a.name in kept_names]
    new_total = sum(a.entry_fee_inr for a in kept_ordered)

    updated = findings.model_copy(deep=True)
    updated.attractions = kept_ordered
    updated.clusters = group_attractions_by_distance(kept_ordered, max_cluster_km=8.0)
    updated.rejected = findings.rejected + dropped
    updated.sightseeing_days = min(
        request.days, max(1, round(sum(a.duration_hours for a in kept_ordered) / 7.0))
    )

    if new_total > cap_per_person:
        updated.notes.append(
            f"Even the cheapest selection costs {new_total:.0f} INR per person in entry fees, "
            f"above the requested {cap_per_person:.0f} INR ceiling."
        )
    log.add(
        "decision",
        f"Applied activity budget: entry fees {current:.0f} -> {new_total:.0f} INR per person "
        f"(ceiling {cap_per_person:.0f}).",
        {"dropped": [d.name for d in dropped]},
    )
    return updated


def run_destination_agent(state: dict, llm=None) -> dict:
    """LangGraph node for the Destination Research Agent."""
    request: TravelRequest = state["request"]
    revision = state.get("active_revision")
    log = AgentLog("destination")

    log.add("agent_started", f"Destination Research Agent started for {request.destination}.")

    if revision and revision.target == "destination":
        task = (
            f"REVISION REQUEST ({revision.request_id}): cut activity costs to at most "
            f"{revision.max_allowed_inr:,.0f} INR total, saving about "
            f"{revision.savings_needed_inr:,.0f} INR. {revision.instructions}"
        )
    else:
        task = (
            f"Research {request.destination} for a {request.days}-day trip in {request.month} "
            f"for {request.people} traveller(s) interested in "
            f"{', '.join(request.preferences) or 'general sightseeing'}."
        )
    log.add("task_received", task, {"destination": request.destination, "month": request.month})

    # 2. LLM may gather extra research through its own tool calls.
    run_tool_loop(
        llm,
        DESTINATION_TOOLS,
        SYSTEM_PROMPT,
        _task_message(request),
        log,
    )

    # 3. Required research pipeline (real data, real computation).
    data = gather_destination_data(request, on_tool=log.tool)  # raises ToolError on hard failure
    log.add(
        "decision",
        f"Researched {len(data['attractions'])} attractions in {len(data['clusters'])} areas; "
        f"season scored {data['season'].score}/100 ({data['season'].verdict}).",
        {"clusters": [c.name for c in data["clusters"]]},
    )

    # 4. LLM selection decision.
    decision = decide(
        llm,
        DestinationDecision,
        SYSTEM_PROMPT,
        _decision_prompt(request, data),
        log,
    )
    if decision is None:
        log.add(
            "decision",
            "No LLM decision available; using the deterministic relevance ranking.",
        )

    findings = assemble_findings(request, data, decision, log)

    # 5. Enforce a budget revision if one is pending.
    if revision and revision.target == "destination":
        findings = apply_activity_cap(findings, revision, request, log)

    log.add(
        "agent_completed",
        f"Destination agent finished: {len(findings.attractions)} attractions, "
        f"{len(findings.clusters)} clusters, ~{findings.sightseeing_days} sightseeing day(s).",
        {"attractions": len(findings.attractions)},
    )

    return {
        "destination": findings,
        "destination_history": [findings],
        "active_revision": None,
        "applied_revision_ids": [revision.request_id] if revision else [],
        "events": log.events,
        "warnings": data["warnings"],
    }
