"""
Agent 4 - Budget and Itinerary Optimization Agent (the decision maker).

Workflow inside the node:
  1. rebuild the complete budget from the other agents' structured findings,
  2. detect violations arithmetically (never trust the LLM to do maths),
  3. if the plan is over budget and cycles remain, decide who should investigate
     alternatives and by how much, then emit structured `RevisionRequest`s,
  4. if a revision round just finished, compare before/after and record an
     `OptimizationCycle`,
  5. stop honestly when the limit is reached instead of fabricating success.

The LLM chooses the *strategy* (which category to cut, how much, why). The code
clamps those choices to the achievable amounts and owns every rupee amount.
"""

from __future__ import annotations

from agents.runtime import AgentLog, decide
from config import get_settings
from models.schemas import (
    BudgetBreakdown,
    BudgetDecision,
    DataQuality,
    FinalPlan,
    OptimizationCycle,
    RevisionRequest,
    TravelRequest,
    TripNarrative,
)
from tools.budget_tools import (
    CUT_CAP,
    CATEGORY_OWNER,
    calculate_total_budget,
    compare_alternatives,
    estimate_activities_cost,
    find_budget_violations,
    optimize_itinerary,
    plan_revisions,
    spending_tier,
    validate_final_plan,
)

SYSTEM_PROMPT = """You are the Budget and Itinerary Optimization Agent - the decision maker.

You receive a complete cost breakdown for a trip and the traveller's budget.
Decide whether the plan is acceptable. If it is not, decide which categories to
optimise and by how much, and justify it briefly.

Rules:
- Never claim the budget is met when the total is above it.
- Prefer cutting transport or accommodation before cutting the number of
  attractions; the traveller came for the destination.
- Ask for realistic savings only: you cannot remove more than the category costs.
- If the overspend is small, one focused request is better than three vague ones.
"""


def _decision_prompt(breakdown: BudgetBreakdown, violations: list[str], cycles_left: int, request: TravelRequest) -> str:
    lines = [
        f"Budget: {breakdown.budget_inr:,.0f} INR for {request.people} traveller(s), "
        f"{request.days} days, {request.rooms} room(s).",
        f"Estimated total: {breakdown.total_inr:,.0f} INR "
        f"({breakdown.per_person_inr:,.0f} INR per person), "
        f"remaining: {breakdown.remaining_inr:,.0f} INR.",
        f"Over budget: {breakdown.over_budget} (overspend {breakdown.overspend_inr:,.0f} INR).",
        f"Optimization rounds left after this one: {cycles_left}.",
        "\nCost lines:",
    ]
    for line in breakdown.lines:
        lines.append(
            f"- {line.category}: {line.amount_inr:,.0f} INR ({line.quality.value}) - {line.explanation}"
        )
    if violations:
        lines.append("\nArithmetic violations:")
        lines.extend(f"- {v}" for v in violations)
    lines.append(
        "\nReturn is_acceptable, a rationale, short decision notes, and if needed revisions: "
        "one instruction per category you want re-planned. Targets must be one of "
        "transport, accommodation, destination (activities)."
    )
    return "\n".join(lines)


def _requests_from_decision(
    decision: BudgetDecision,
    breakdown: BudgetBreakdown,
    cycle: int,
    log: AgentLog,
) -> list[RevisionRequest]:
    """Clamp the LLM's revision instructions to amounts that actually exist."""
    requests: list[RevisionRequest] = []
    outstanding = breakdown.overspend_inr

    for instruction in decision.revisions:
        amount = breakdown.amount(instruction.category)
        if amount <= 0:
            log.add(
                "warning",
                f"Ignoring revision for {instruction.category}: there is nothing to save there.",
            )
            continue
        cap = amount * CUT_CAP.get(instruction.category, 0.25)
        savings = min(max(instruction.savings_target_inr, 0.0), outstanding, cap)
        if savings < 1:
            continue
        requests.append(
            RevisionRequest(
                request_id=f"rev_{cycle}_{instruction.category}",
                target=instruction.target,
                category=instruction.category,  # type: ignore[arg-type]
                savings_needed_inr=round(savings, 2),
                max_allowed_inr=round(amount - savings, 2),
                instructions=instruction.instructions,
                cycle=cycle,
            )
        )
        outstanding -= savings

    return requests


def run_budget_agent(state: dict, llm=None) -> dict:
    """LangGraph node for the Budget and Itinerary Optimization Agent."""
    request: TravelRequest = state["request"]
    destination = state["destination"]
    transport = state["transport"]
    accommodation = state["accommodation"]
    previous_budget: BudgetBreakdown | None = state.get("budget")
    cycles_used: int = state.get("cycles", 0)
    settings = get_settings()

    log = AgentLog("budget")
    log.add("agent_started", "Budget and Itinerary Optimization Agent started.")

    activity_line = estimate_activities_cost(destination, request.people)
    breakdown = calculate_total_budget(
        request,
        transport_total_inr=transport.total_cost_inr,
        accommodation_total_inr=accommodation.total_cost_inr,
        activity_total_inr=activity_line.amount_inr,
        transport_quality=DataQuality.ESTIMATE,
        accommodation_quality=DataQuality.ESTIMATE,
    )
    violations = find_budget_violations(breakdown)

    log.add(
        "decision",
        f"Rebuilt the budget: {breakdown.total_inr:,.0f} INR against a "
        f"{breakdown.budget_inr:,.0f} INR limit ({spending_tier(request)} tier). "
        + (
            f"Over by {breakdown.overspend_inr:,.0f} INR."
            if breakdown.over_budget
            else f"Within budget with {breakdown.remaining_inr:,.0f} INR to spare."
        ),
        {"total_inr": breakdown.total_inr, "over_budget": breakdown.over_budget},
    )
    for violation in violations:
        log.add("warning", violation)

    updates: dict = {"budget": breakdown, "events": [], "warnings": []}

    # --- Record the optimization cycle that just finished, if any -------------
    applied_requests = [
        r for r in (state.get("revision_requests") or []) if r.cycle == cycles_used
    ]
    if previous_budget is not None and cycles_used > 0 and applied_requests:
        comparison = compare_alternatives(previous_budget.total_inr, breakdown.total_inr)
        if not breakdown.over_budget:
            outcome = "Budget now satisfied."
        elif breakdown.over_budget and cycles_used >= settings.max_optimization_cycles:
            outcome = (
                f"Still {breakdown.overspend_inr:,.0f} INR over budget; optimization limit reached."
            )
        else:
            outcome = f"Still {breakdown.overspend_inr:,.0f} INR over budget; another round needed."
        cycle = OptimizationCycle(
            cycle=cycles_used,
            reason=f"Retotal after revisions: {', '.join(r.category for r in applied_requests)}",
            requests=applied_requests,
            before_total_inr=comparison["before_total_inr"],
            after_total_inr=comparison["after_total_inr"],
            savings_inr=comparison["savings_inr"],
            outcome=outcome,
            decisions=[f"Savings {comparison['savings_pct']}% from the previous plan."],
        )
        updates["optimization_history"] = [cycle]
        log.add(
            "cycle",
            f"Optimization cycle {cycle.cycle}: {comparison['before_total_inr']:,.0f} -> "
            f"{comparison['after_total_inr']:,.0f} INR ({comparison['savings_inr']:+,.0f}). {outcome}",
            {"cycle": cycle.cycle, "savings_inr": comparison["savings_inr"]},
        )

    # --- Feasible: nothing more to do ----------------------------------------
    if not breakdown.over_budget:
        log.add(
            "decision",
            "Budget satisfied. Handing the plan to the itinerary builder.",
            {"remaining_inr": breakdown.remaining_inr},
        )
        updates["events"] = log.events
        updates["status"] = "budget_ok"
        return updates

    # --- Optimization limit reached: report honestly -------------------------
    if cycles_used >= settings.max_optimization_cycles:
        log.add(
            "error",
            f"Optimization limit of {settings.max_optimization_cycles} cycles reached and the plan "
            f"is still {breakdown.overspend_inr:,.0f} INR over budget. No feasible plan is "
            "reported; the closest achievable plan will be shown with this shortfall.",
            {"overspend_inr": breakdown.overspend_inr},
        )
        updates["events"] = log.events
        updates["status"] = "infeasible"
        updates["warnings"] = [
            f"No plan within {breakdown.budget_inr:,.0f} INR was found after "
            f"{settings.max_optimization_cycles} optimization rounds. The closest plan costs "
            f"{breakdown.total_inr:,.0f} INR ({breakdown.overspend_inr:,.0f} INR over)."
        ]
        return updates

    # --- Ask the LLM which categories to optimise ----------------------------
    cycle_number = cycles_used + 1
    cycles_left = settings.max_optimization_cycles - cycle_number
    decision = decide(
        llm,
        BudgetDecision,
        SYSTEM_PROMPT,
        _decision_prompt(breakdown, violations, cycles_left, request),
        log,
    )

    requests: list[RevisionRequest] = []
    if decision is not None:
        log.add(
            "decision",
            f"LLM budget decision: acceptable={decision.is_acceptable}. {decision.rationale}",
            {"decisions": decision.decisions},
        )
        if decision.is_acceptable:
            log.add(
                "warning",
                "The LLM called the plan acceptable but the arithmetic shows an overspend; "
                "the arithmetic takes precedence.",
            )
        requests = _requests_from_decision(decision, breakdown, cycle_number, log)

    if not requests:
        log.add(
            "decision",
            "No usable LLM revision plan; applying the deterministic cut policy "
            "(largest optimisable categories first).",
        )
        requests = plan_revisions(breakdown, request, cycle=cycle_number)

    if not requests:
        log.add(
            "error",
            "The budget cannot be reduced further: transport, accommodation and activities are "
            "already at their floor for this trip.",
        )
        updates["events"] = log.events
        updates["status"] = "infeasible"
        updates["cycles"] = settings.max_optimization_cycles
        updates["warnings"] = [
            f"Nothing left to optimise: even the cheapest transport, stay and attraction "
            f"selection costs {breakdown.total_inr:,.0f} INR against a budget of "
            f"{breakdown.budget_inr:,.0f} INR."
        ]
        return updates

    log.add(
        "revision_requested",
        f"Round {cycle_number}: requesting {len(requests)} revision(s) - "
        + ", ".join(f"{r.target} (save ~{r.savings_needed_inr:,.0f} INR)" for r in requests),
        {"requests": [r.model_dump() for r in requests]},
    )
    for request_item in requests:
        log.add(
            "handoff",
            f"Task delegated to the {request_item.target} agent: {request_item.instructions}",
            {"target": request_item.target, "request_id": request_item.request_id},
        )

    updates["revision_requests"] = requests
    updates["active_revision"] = requests[0]
    updates["cycles"] = cycle_number
    updates["status"] = "optimizing"
    updates["events"] = log.events
    return updates


# --------------------------------------------------------------------------- #
# Final node: assemble the validated plan (still agent 4's responsibility)
# --------------------------------------------------------------------------- #

FINAL_SYSTEM_PROMPT = """You are the Budget and Itinerary Optimization Agent writing the final brief.

You receive the finished plan: destination research, transport choice, stay and
budget. Write a short factual overview of the trip and list the concrete reasons
behind the main decisions. Do not claim anything that is not in the data.
"""


def _final_prompt(state: dict) -> str:
    request: TravelRequest = state["request"]
    destination = state["destination"]
    transport = state["transport"]
    accommodation = state["accommodation"]
    budget = state["budget"]
    transport_choice = next(
        (o for o in transport.options if o.option_id == transport.recommended_id), None
    )
    stay = next(
        (o for o in accommodation.options if o.option_id == accommodation.recommended_id), None
    )
    return (
        f"Trip: {request.origin} -> {request.destination}, {request.days} days in {request.month}, "
        f"{request.people} traveller(s), {request.rooms} room(s).\n"
        f"Attractions kept: {', '.join(a.name for a in destination.attractions[:8])}\n"
        f"Season: {destination.season.verdict} ({destination.season.score}/100). {destination.season.reason}\n"
        f"Transport: {transport_choice.description if transport_choice else 'n/a'} at "
        f"{transport.total_cost_inr:,.0f} INR. Reason: {transport.reasoning}\n"
        f"Stay: {stay.name if stay else 'n/a'} at {accommodation.total_cost_inr:,.0f} INR. "
        f"Reason: {accommodation.reasoning}\n"
        f"Budget: total {budget.total_inr:,.0f} INR of {budget.budget_inr:,.0f} INR "
        f"(remaining {budget.remaining_inr:,.0f}).\n"
        f"Optimization rounds: {len(state.get('optimization_history') or [])}\n"
        "Return a 3-5 sentence overview and 3-6 decision reasons."
    )


def _default_reasons(state: dict) -> list[str]:
    transport = state["transport"]
    accommodation = state["accommodation"]
    destination = state["destination"]
    budget = state["budget"]
    reasons = [
        f"Transport: {transport.reasoning}",
        f"Accommodation: {accommodation.reasoning}",
        f"Season: {destination.season.reason}",
        (
            f"Budget: {budget.total_inr:,.0f} INR against a limit of "
            f"{budget.budget_inr:,.0f} INR (remaining {budget.remaining_inr:,.0f} INR)."
        ),
    ]
    history = state.get("optimization_history") or []
    if history:
        saved = sum(c.savings_inr for c in history)
        reasons.append(
            f"Optimization: {len(history)} round(s) reduced the plan by {saved:,.0f} INR in total."
        )
    return reasons


def _default_overview(state: dict) -> str:
    request: TravelRequest = state["request"]
    destination = state["destination"]
    budget = state["budget"]
    verdict = "within" if not budget.over_budget else "over"
    return (
        f"A {request.days}-day trip from {request.origin} to {request.destination} in "
        f"{request.month} for {request.people} traveller(s), covering "
        f"{len(destination.attractions)} researched attractions in "
        f"{len(destination.clusters)} areas. The estimated cost is "
        f"{budget.total_inr:,.0f} INR, {verdict} the {budget.budget_inr:,.0f} INR budget."
    )


def run_finalize_node(state: dict, llm=None) -> dict:
    """Build the day-wise itinerary, validate it, and emit the final plan."""
    request: TravelRequest = state["request"]
    destination = state["destination"]
    transport = state["transport"]
    accommodation = state["accommodation"]
    budget = state["budget"]
    log = AgentLog("budget")

    log.add(
        "task_received",
        "Assemble the final day-wise itinerary from all agent findings.",
        {"days": request.days},
    )

    days, itinerary_warnings = optimize_itinerary(
        request, destination, transport, accommodation, budget
    )
    log.add(
        "decision",
        f"Placed {len(days)} day(s) with {sum(len(d.activities) for d in days)} activities; "
        f"total itinerary costs match the budget lines.",
        {"days": len(days)},
    )

    narrative = decide(llm, TripNarrative, FINAL_SYSTEM_PROMPT, _final_prompt(state), log)
    overview = narrative.overview if narrative and narrative.overview else _default_overview(state)
    reasons = (
        narrative.decision_reasons
        if narrative and narrative.decision_reasons
        else _default_reasons(state)
    )

    feasible = not budget.over_budget
    warnings = list(dict.fromkeys(list(state.get("warnings") or []) + itinerary_warnings))
    if not feasible:
        warnings.append(
            f"No plan met the budget: the closest achievable estimate is "
            f"{budget.overspend_inr:,.0f} INR over the limit."
        )

    plan = FinalPlan(
        request=request,
        feasible=feasible,
        overview=overview,
        days=days,
        destination=destination,
        transport=transport,
        accommodation=accommodation,
        budget=budget,
        optimization_history=list(state.get("optimization_history") or []),
        decision_reasons=reasons,
        warnings=warnings,
        shortfall_inr=budget.overspend_inr,
    )

    issues = validate_final_plan(plan)
    plan.validation_issues = issues
    for issue in issues:
        log.add("warning", f"Plan validation: {issue}")
    log.add(
        "agent_completed",
        "Final plan validated with "
        f"{len(issues)} issue(s); feasible={feasible}.",
        {"feasible": feasible, "issues": len(issues)},
    )

    return {
        "final_plan": plan,
        "events": log.events,
        "status": "completed",
        "finished": True,
        "warnings": itinerary_warnings,
    }
