"""
Budget and itinerary tools: the arithmetic engine of the project.

Everything here is deterministic and testable. The Budget Agent's LLM decides
*what to do* (keep the plan, or ask which agent for how much), but every rupee
in the final report is produced by these functions.

Cost model summary (documented in README):
  * transport and accommodation come from the other agents' findings,
  * food and local transport use per-person-per-day planning rates chosen from
    the trip's per-person-per-day budget,
  * activities are the sum of researched attraction entry fees,
  * a 5% contingency buffer is added on the subtotal.
"""

from __future__ import annotations

import math
from typing import Any

from models.schemas import (
    AccommodationFindings,
    BudgetBreakdown,
    BudgetLine,
    DataQuality,
    DestinationFindings,
    FinalPlan,
    ItineraryActivity,
    ItineraryDay,
    RevisionRequest,
    TransportFindings,
    TravelRequest,
)

FOOD_RATE_PER_PERSON_DAY: dict[str, float] = {
    "budget": 700.0,
    "standard": 1000.0,
    "premium": 1600.0,
}

LOCAL_TRANSPORT_RATE_PER_PERSON_DAY: dict[str, float] = {
    "budget": 200.0,
    "standard": 320.0,
    "premium": 550.0,
}

BUFFER_PCT = 0.05

# How much of a category the budget agent may realistically ask to cut.
CUT_CAP: dict[str, float] = {
    "transport": 0.35,
    "accommodation": 0.40,
    "activities": 0.50,
}

# Which agent is responsible for each optimisable category.
CATEGORY_OWNER: dict[str, str] = {
    "transport": "transport",
    "accommodation": "accommodation",
    "activities": "destination",
}

class BudgetToolError(RuntimeError):
    """Budget or itinerary maths could not be completed."""


# --------------------------------------------------------------------------- #
# Spending tier
# --------------------------------------------------------------------------- #


def spending_tier(request: TravelRequest) -> str:
    """Classify the trip's spending level from its per-person-per-day budget."""
    per_person_day = request.budget_inr / max(request.people * request.days, 1)
    if per_person_day < 2500:
        return "budget"
    if per_person_day < 6000:
        return "standard"
    return "premium"


# --------------------------------------------------------------------------- #
# Individual cost lines
# --------------------------------------------------------------------------- #


def estimate_food_cost(people: int, days: int, tier: str) -> BudgetLine:
    rate = FOOD_RATE_PER_PERSON_DAY.get(tier, FOOD_RATE_PER_PERSON_DAY["standard"])
    return BudgetLine(
        category="food",
        amount_inr=round(rate * people * days, 2),
        quality=DataQuality.ASSUMPTION,
        explanation=f"{rate:.0f} INR per person per day x {people} x {days} days ({tier} tier)",
    )


def estimate_local_transport(people: int, days: int, tier: str) -> BudgetLine:
    rate = LOCAL_TRANSPORT_RATE_PER_PERSON_DAY.get(
        tier, LOCAL_TRANSPORT_RATE_PER_PERSON_DAY["standard"]
    )
    return BudgetLine(
        category="local_transport",
        amount_inr=round(rate * people * days, 2),
        quality=DataQuality.ASSUMPTION,
        explanation=f"{rate:.0f} INR per person per day for cabs/autos x {people} x {days} days",
    )


def estimate_activities_cost(destination: DestinationFindings, people: int) -> BudgetLine:
    fees = sum(a.entry_fee_inr for a in destination.attractions)
    return BudgetLine(
        category="activities",
        amount_inr=round(fees * people, 2),
        quality=DataQuality.ESTIMATE,
        explanation=(
            f"Entry fees for {len(destination.attractions)} researched attractions "
            f"sum to {fees:.0f} INR per person x {people}"
        ),
    )


# --------------------------------------------------------------------------- #
# Total budget
# --------------------------------------------------------------------------- #


def calculate_total_budget(
    request: TravelRequest,
    transport_total_inr: float,
    accommodation_total_inr: float,
    activity_total_inr: float,
    transport_quality: DataQuality = DataQuality.ESTIMATE,
    accommodation_quality: DataQuality = DataQuality.ESTIMATE,
    buffer_pct: float = BUFFER_PCT,
) -> BudgetBreakdown:
    """Assemble the complete budget and compare it with the user's limit."""
    tier = spending_tier(request)

    lines: list[BudgetLine] = [
        BudgetLine(
            category="transport",
            amount_inr=round(transport_total_inr, 2),
            quality=transport_quality,
            explanation="Return travel for all passengers (fare model estimate)",
        ),
        BudgetLine(
            category="accommodation",
            amount_inr=round(accommodation_total_inr, 2),
            quality=accommodation_quality,
            explanation=f"{request.rooms} room(s) x {request.nights} night(s) at the recommended stay",
        ),
        estimate_food_cost(request.people, request.days, tier),
        estimate_local_transport(request.people, request.days, tier),
        BudgetLine(
            category="activities",
            amount_inr=round(activity_total_inr, 2),
            quality=DataQuality.ESTIMATE,
            explanation="Researched attraction entry fees for the whole group",
        ),
    ]

    subtotal = sum(line.amount_inr for line in lines)
    lines.append(
        BudgetLine(
            category="buffer",
            amount_inr=round(subtotal * buffer_pct, 2),
            quality=DataQuality.ASSUMPTION,
            explanation=f"{int(buffer_pct * 100)}% contingency for price changes and surprises",
        )
    )

    total = round(sum(line.amount_inr for line in lines), 2)
    remaining = round(request.budget_inr - total, 2)
    return BudgetBreakdown(
        budget_inr=request.budget_inr,
        lines=lines,
        total_inr=total,
        remaining_inr=remaining,
        per_person_inr=round(total / request.people, 2),
        over_budget=total > request.budget_inr,
        overspend_inr=round(max(0.0, total - request.budget_inr), 2),
    )


def find_budget_violations(breakdown: BudgetBreakdown) -> list[str]:
    """Human-readable, arithmetic-backed description of what is wrong."""
    if not breakdown.over_budget:
        return []

    violations = [
        f"Estimated total {breakdown.total_inr:,.0f} INR exceeds the budget of "
        f"{breakdown.budget_inr:,.0f} INR by {breakdown.overspend_inr:,.0f} INR "
        f"({breakdown.overspend_inr / breakdown.budget_inr * 100:.1f}%)."
    ]
    ranked = sorted(breakdown.lines, key=lambda line: line.amount_inr, reverse=True)
    for line in ranked[:3]:
        share = line.amount_inr / breakdown.total_inr * 100 if breakdown.total_inr else 0
        violations.append(
            f"{line.category}: {line.amount_inr:,.0f} INR ({share:.1f}% of the estimate)."
        )
    if breakdown.per_person_inr > breakdown.budget_inr / 1:
        violations.append(
            f"Per-person cost is {breakdown.per_person_inr:,.0f} INR."
        )
    return violations


# --------------------------------------------------------------------------- #
# Revision planning (deterministic policy used when the LLM gives nothing)
# --------------------------------------------------------------------------- #


def plan_revisions(
    breakdown: BudgetBreakdown,
    request: TravelRequest,
    cycle: int,
    overspend_inr: float | None = None,
) -> list[RevisionRequest]:
    """Decide which agents to ask for cheaper alternatives and by how much.

    Policy: take the largest optimisable categories first, cap each request at
    the documented CUT_CAP so the target stays plausible, and never ask for more
    than the actual overspend.
    """
    overspend = breakdown.overspend_inr if overspend_inr is None else overspend_inr
    if overspend <= 0:
        return []

    candidates = []
    for category, cap in CUT_CAP.items():
        amount = breakdown.amount(category)
        if amount <= 0:
            continue
        achievable = amount * cap
        candidates.append((category, amount, achievable))

    candidates.sort(key=lambda item: item[1], reverse=True)

    requests: list[RevisionRequest] = []
    outstanding = overspend
    for category, amount, achievable in candidates[:2]:
        if outstanding <= 0:
            break
        savings = min(outstanding, round(achievable, 2))
        if savings < 1:
            continue
        requests.append(
            RevisionRequest(
                request_id=f"rev_{cycle}_{category}",
                target=CATEGORY_OWNER[category],  # type: ignore[arg-type]
                category=category,  # type: ignore[arg-type]
                savings_needed_inr=round(savings, 2),
                max_allowed_inr=round(amount - savings, 2),
                instructions=(
                    f"Find an alternative with a total of at most "
                    f"{amount - savings:,.0f} INR (currently {amount:,.0f} INR), "
                    f"to save about {savings:,.0f} INR."
                ),
                cycle=cycle,
            )
        )
        outstanding -= savings

    if not requests:
        # Nothing left to cut: tell the traveller honestly.
        return []
    return requests


def compare_alternatives(before_total_inr: float, after_total_inr: float) -> dict[str, Any]:
    """Savings produced by one optimization cycle."""
    savings = round(before_total_inr - after_total_inr, 2)
    pct = round(savings / before_total_inr * 100, 1) if before_total_inr else 0.0
    return {
        "before_total_inr": before_total_inr,
        "after_total_inr": after_total_inr,
        "savings_inr": savings,
        "savings_pct": pct,
    }


# --------------------------------------------------------------------------- #
# Itinerary optimization
# --------------------------------------------------------------------------- #


def _blocks_for(count: int) -> list[str]:
    sequence = ["Morning", "Afternoon", "Evening"]
    return [sequence[min(index, 2)] for index in range(count)]


def distribute_visits(
    destination: DestinationFindings, slots: int
) -> tuple[list[list[tuple[str, Any]]], list[str]]:
    """Spread the researched attractions evenly over the sightseeing days.

    Attractions are already grouped by proximity, so the flat ordered list keeps
    nearby places next to each other. It is then chunked evenly across the
    available days (maximum four visits a day). Anything that cannot fit is
    returned so the caller can warn honestly instead of over-scheduling.
    """
    visits: list[tuple[str, Any]] = [
        (cluster.name, attraction)
        for cluster in destination.clusters
        for attraction in cluster.attractions
    ]
    if not visits or slots <= 0:
        return [], []

    day_count = min(slots, len(visits))
    per_day = min(4, math.ceil(len(visits) / day_count))
    buckets = [visits[i : i + per_day] for i in range(0, len(visits), per_day)]

    skipped: list[str] = []
    if len(buckets) > slots:
        skipped = [name for bucket in buckets[slots:] for name, _ in bucket]
        buckets = buckets[:slots]
    return buckets, skipped


def optimize_itinerary(
    request: TravelRequest,
    destination: DestinationFindings,
    transport: TransportFindings,
    accommodation: AccommodationFindings,
    budget: BudgetBreakdown,
) -> tuple[list[ItineraryDay], list[str]]:
    """Build the day-wise itinerary from researched clusters and real costs.

    Structure: arrival day, sightseeing days (geographically grouped), departure
    day. Daily cost = attraction entry fees + the food and local-travel allowance
    already counted in the budget.
    """
    tier = spending_tier(request)
    food_rate = FOOD_RATE_PER_PERSON_DAY.get(tier, FOOD_RATE_PER_PERSON_DAY["standard"])
    local_rate = LOCAL_TRANSPORT_RATE_PER_PERSON_DAY.get(
        tier, LOCAL_TRANSPORT_RATE_PER_PERSON_DAY["standard"]
    )
    daily_food_local = round((food_rate + local_rate) * request.people, 2)

    transport_option = next(
        (o for o in transport.options if o.option_id == transport.recommended_id),
        transport.options[0] if transport.options else None,
    )
    travel_hours = transport_option.duration_hours_one_way if transport_option else 0.0
    stay = next(
        (o for o in accommodation.options if o.option_id == accommodation.recommended_id),
        accommodation.options[0] if accommodation.options else None,
    )
    stay_name = stay.name if stay else "your stay"

    warned: list[str] = []
    days: list[ItineraryDay] = []

    if request.days == 1:
        # A single-day trip: one cluster, no separate arrival/departure days.
        clusters = destination.clusters[:1]
        activities: list[ItineraryActivity] = []
        blocks = _blocks_for(len(clusters[0].attractions) if clusters else 0)
        for block, attraction in zip(blocks, clusters[0].attractions if clusters else []):
            activities.append(
                ItineraryActivity(
                    block=block,  # type: ignore[arg-type]
                    title=f"Visit {attraction.name}",
                    location=destination.destination,
                    duration_hours=attraction.duration_hours,
                    cost_inr=round(attraction.entry_fee_inr * request.people, 2),
                    note=attraction.seasonal_note,
                )
            )
        if not activities:
            activities.append(
                ItineraryActivity(
                    block="Morning",
                    title=f"Explore {destination.destination} on foot",
                    duration_hours=4,
                    cost_inr=0,
                )
            )
        activities.append(
            ItineraryActivity(
                block="Evening",
                title="Meals and local travel allowance",
                duration_hours=0,
                cost_inr=daily_food_local,
                note=f"{tier} tier rates for {request.people} traveller(s)",
            )
        )
        days.append(
            ItineraryDay(
                day=1,
                title=f"Day trip around {destination.destination}",
                activities=activities,
                day_cost_inr=round(sum(a.cost_inr for a in activities), 2),
                notes="One-day plan: no hotel night required.",
            )
        )
        return days, warned

    # Day 1 - travel and check-in.
    arrival_activities = [
        ItineraryActivity(
            block="Morning" if travel_hours > 5 else "Afternoon",
            title=f"Travel {request.origin} to {request.destination}",
            location=f"{request.origin} -> {request.destination}",
            duration_hours=round(travel_hours, 1),
            cost_inr=0,
            note=(
                f"{transport_option.description} - costed in the budget"
                if transport_option
                else "Transport costed in the budget"
            ),
        ),
        ItineraryActivity(
            block="Evening" if travel_hours > 5 else "Afternoon",
            title=f"Check in at {stay_name}",
            location=destination.destination,
            duration_hours=1,
            cost_inr=0,
            note=(
                f"{accommodation.rooms} room(s), {accommodation.nights} night(s)"
                if accommodation.nights
                else ""
            ),
        ),
        ItineraryActivity(
            block="Evening",
            title="Meals and local travel allowance",
            duration_hours=0,
            cost_inr=daily_food_local,
            note=f"{tier} tier rates",
        ),
    ]
    days.append(
        ItineraryDay(
            day=1,
            title=f"Arrival in {destination.destination}",
            activities=arrival_activities,
            day_cost_inr=round(sum(a.cost_inr for a in arrival_activities), 2),
            notes=(
                f"{destination.season.verdict.title()} season - {destination.season.reason}"
            ),
        )
    )

    # Middle days - geographically grouped sightseeing.
    slots = max(1, request.days - 2)
    packed, skipped = distribute_visits(destination, slots)
    if skipped:
        warned.append(
            "Not enough days to cover every attraction without rushing: "
            + ", ".join(skipped)
            + " left out of the itinerary."
        )

    day_number = 2
    for day_visits in packed:
        if day_number >= request.days:
            break
        activities = []
        for cluster_name, attraction in day_visits:
            block = ["Morning", "Afternoon", "Evening"][min(len(activities), 2)]
            activities.append(
                ItineraryActivity(
                    block=block,  # type: ignore[arg-type]
                    title=f"Visit {attraction.name}",
                    location=cluster_name,
                    duration_hours=attraction.duration_hours,
                    cost_inr=round(attraction.entry_fee_inr * request.people, 2),
                    note=attraction.seasonal_note,
                )
            )
        activities.append(
            ItineraryActivity(
                block="Evening",
                title="Meals and local travel allowance",
                duration_hours=0,
                cost_inr=daily_food_local,
                note=f"{tier} tier rates",
            )
        )
        areas = list(dict.fromkeys(name for name, _ in day_visits))
        if len(areas) == 1:
            # One area with several stops reads better as "area - first stops".
            title = f"{areas[0]} - {', '.join(a.name for _, a in day_visits[:2])}"
        else:
            title = ", ".join(areas)

        days.append(
            ItineraryDay(
                day=day_number,
                title=title,
                activities=activities,
                day_cost_inr=round(sum(a.cost_inr for a in activities), 2),
                notes="Attractions grouped by proximity to cut local travel.",
            )
        )
        day_number += 1

    # If the trip has spare days, add a rest day rather than pretending to fill it.
    while day_number < request.days:
        days.append(
            ItineraryDay(
                day=day_number,
                title="Flexible day: rest, shopping or an optional day trip",
                activities=[
                    ItineraryActivity(
                        block="Morning",
                        title="Free time / optional local experience",
                        duration_hours=4,
                        cost_inr=0,
                        note="Kept free because the researched attractions fit the earlier days.",
                    ),
                    ItineraryActivity(
                        block="Evening",
                        title="Meals and local travel allowance",
                        duration_hours=0,
                        cost_inr=daily_food_local,
                        note=f"{tier} tier rates",
                    ),
                ],
                day_cost_inr=daily_food_local,
                notes="No paid attraction booked on this day.",
            )
        )
        day_number += 1

    # Final day - check out and return.
    departure_activities = [
        ItineraryActivity(
            block="Morning",
            title="Check out and last-minute shopping",
            location=destination.destination,
            duration_hours=2,
            cost_inr=0,
        ),
        ItineraryActivity(
            block="Afternoon",
            title=f"Return travel to {request.origin}",
            location=f"{request.destination} -> {request.origin}",
            duration_hours=round(travel_hours, 1),
            cost_inr=0,
            note="Return leg costed in the transport budget",
        ),
    ]
    days.append(
        ItineraryDay(
            day=request.days,
            title=f"Departure from {destination.destination}",
            activities=departure_activities,
            day_cost_inr=round(sum(a.cost_inr for a in departure_activities), 2),
            notes="",
        )
    )

    days.sort(key=lambda d: d.day)
    return days, warned


# --------------------------------------------------------------------------- #
# Final validation
# --------------------------------------------------------------------------- #


def validate_final_plan(plan: FinalPlan) -> list[str]:
    """Check the finished plan for internal contradictions before it is shown."""
    issues: list[str] = []
    request = plan.request

    if len(plan.days) != request.days:
        issues.append(
            f"Itinerary has {len(plan.days)} day(s) but the request asked for {request.days}."
        )
    if sorted(d.day for d in plan.days) != list(range(1, request.days + 1)):
        issues.append("Itinerary days are not numbered 1..N consecutively.")

    line_sum = round(sum(line.amount_inr for line in plan.budget.lines), 2)
    if abs(line_sum - plan.budget.total_inr) > 1.0:
        issues.append(
            f"Budget total {plan.budget.total_inr:.0f} does not equal the sum of its lines "
            f"{line_sum:.0f}."
        )
    if abs((plan.budget.budget_inr - plan.budget.total_inr) - plan.budget.remaining_inr) > 1.0:
        issues.append("Remaining budget does not equal budget minus total expenditure.")
    if plan.budget.over_budget != (plan.budget.total_inr > plan.budget.budget_inr):
        issues.append("Over-budget flag contradicts the arithmetic.")

    transport_option = next(
        (o for o in plan.transport.options if o.option_id == plan.transport.recommended_id),
        None,
    )
    if transport_option is None:
        issues.append("Recommended transport option is missing from the option list.")
    elif abs(transport_option.round_trip_cost_inr - plan.transport.total_cost_inr) > 1.0:
        issues.append("Transport total does not match the recommended option's cost.")
    elif abs(plan.budget.amount("transport") - plan.transport.total_cost_inr) > 1.0:
        issues.append("Transport budget line does not match the transport findings.")

    stay = next(
        (o for o in plan.accommodation.options if o.option_id == plan.accommodation.recommended_id),
        None,
    )
    if stay is None:
        issues.append("Recommended accommodation option is missing from the option list.")
    elif abs(stay.total_cost_inr - plan.accommodation.total_cost_inr) > 1.0:
        issues.append("Accommodation total does not match the recommended option's cost.")
    elif abs(plan.budget.amount("accommodation") - plan.accommodation.total_cost_inr) > 1.0:
        issues.append("Accommodation budget line does not match the accommodation findings.")

    if plan.feasible and plan.budget.over_budget:
        issues.append("Plan is marked feasible although it exceeds the budget.")

    for day in plan.days:
        if not day.activities:
            issues.append(f"Day {day.day} has no activities.")

    return issues
