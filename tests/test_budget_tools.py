"""Budget arithmetic, revision planning, itinerary building and validation."""

from __future__ import annotations

from models.schemas import (
    AccommodationFindings,
    AccommodationOption,
    Attraction,
    AttractionCluster,
    BudgetBreakdown,
    DestinationFindings,
    FinalPlan,
    SeasonAssessment,
    TransportFindings,
    TransportOption,
    TravelRequest,
)
from tools.budget_tools import (
    calculate_total_budget,
    compare_alternatives,
    distribute_visits,
    estimate_activities_cost,
    find_budget_violations,
    optimize_itinerary,
    plan_revisions,
    spending_tier,
    validate_final_plan,
)


def request(budget_inr: float = 40000, days: int = 5) -> TravelRequest:
    return TravelRequest(
        origin="Bengaluru",
        destination="Goa",
        people=2,
        budget_inr=budget_inr,
        month="December",
        days=days,
        rooms=1,
        preferences=["beach"],
    )


def test_spending_tier_from_per_person_per_day() -> None:
    assert spending_tier(request(20000)) == "budget"
    assert spending_tier(request(40000)) == "standard"
    assert spending_tier(request(150000)) == "premium"


def test_total_budget_is_the_sum_of_its_lines() -> None:
    breakdown = calculate_total_budget(
        request(),
        transport_total_inr=10000,
        accommodation_total_inr=12000,
        activity_total_inr=2000,
    )
    # food 1000*2*5 + local 320*2*5 + transport 10000 + stay 12000 + activities 2000
    subtotal = 10000 + 12000 + 10000 + 3200 + 2000
    assert breakdown.total_inr == round(subtotal * 1.05, 2)
    assert breakdown.remaining_inr == round(40000 - breakdown.total_inr, 2)
    assert breakdown.over_budget is False
    assert breakdown.overspend_inr == 0
    assert round(sum(line.amount_inr for line in breakdown.lines), 2) == breakdown.total_inr


def test_budget_detects_an_overspend() -> None:
    breakdown = calculate_total_budget(
        request(budget_inr=20000),
        transport_total_inr=10000,
        accommodation_total_inr=12000,
        activity_total_inr=2000,
    )
    assert breakdown.over_budget is True
    assert breakdown.overspend_inr == round(breakdown.total_inr - 20000, 2)
    assert any("exceeds the budget" in v for v in find_budget_violations(breakdown))


def test_no_violations_when_within_budget() -> None:
    breakdown = calculate_total_budget(request(), 5000, 6000, 1000)
    assert find_budget_violations(breakdown) == []


def test_activity_cost_uses_per_person_fees() -> None:
    destination = destination_findings()
    line = estimate_activities_cost(destination, people=2)
    assert line.amount_inr == round(sum(a.entry_fee_inr for a in destination.attractions) * 2)


def test_revision_plan_is_capped_and_never_exceeds_the_overspend() -> None:
    breakdown = calculate_total_budget(request(budget_inr=20000), 10000, 12000, 2000)
    requests_made = plan_revisions(breakdown, request(budget_inr=20000), cycle=1)
    assert 1 <= len(requests_made) <= 2
    assert all(r.savings_needed_inr > 0 for r in requests_made)
    assert sum(r.savings_needed_inr for r in requests_made) <= breakdown.overspend_inr + 0.01
    for revision in requests_made:
        amount = breakdown.amount(revision.category)
        assert revision.max_allowed_inr == round(amount - revision.savings_needed_inr, 2)
        assert revision.target in ("transport", "accommodation", "destination")


def test_no_revision_when_within_budget() -> None:
    breakdown = calculate_total_budget(request(), 5000, 6000, 1000)
    assert plan_revisions(breakdown, request(), cycle=1) == []


def test_compare_alternatives_reports_savings() -> None:
    result = compare_alternatives(40000, 36000)
    assert result["savings_inr"] == 4000
    assert result["savings_pct"] == 10.0


def test_visits_are_spread_across_sightseeing_days() -> None:
    destination = destination_findings(clusters=5)
    packed, skipped = distribute_visits(destination, slots=3)
    assert len(packed) == 3
    assert skipped == []
    assert sum(len(bucket) for bucket in packed) == 5


def test_visits_cap_at_four_per_day_and_report_leftovers() -> None:
    destination = destination_findings(clusters=10)
    packed, skipped = distribute_visits(destination, slots=2)
    assert all(len(bucket) <= 4 for bucket in packed)
    assert skipped  # the traveller is told what did not fit


def test_itinerary_has_exactly_the_requested_days() -> None:
    for days in (1, 2, 5):
        req = request(days=days)
        destination = destination_findings()
        transport = transport_findings()
        accommodation = accommodation_findings()
        breakdown = calculate_total_budget(req, transport.total_cost_inr, accommodation.total_cost_inr, 2000)
        plan_days, _ = optimize_itinerary(req, destination, transport, accommodation, breakdown)
        assert [day.day for day in plan_days] == list(range(1, days + 1))
        assert all(day.activities for day in plan_days)


def test_itinerary_includes_the_real_activity_costs() -> None:
    req = request(days=4)
    destination = destination_findings()
    transport = transport_findings()
    accommodation = accommodation_findings()
    breakdown = calculate_total_budget(req, transport.total_cost_inr, accommodation.total_cost_inr, 2000)
    days, _ = optimize_itinerary(req, destination, transport, accommodation, breakdown)
    attraction_costs = sum(
        activity.cost_inr
        for day in days
        for activity in day.activities
        if activity.title.startswith("Visit ")
    )
    assert attraction_costs == round(sum(a.entry_fee_inr for a in destination.attractions) * req.people)


def test_validation_accepts_a_consistent_plan() -> None:
    plan = build_valid_plan()
    assert validate_final_plan(plan) == []


def test_validation_catches_broken_budget_maths() -> None:
    plan = build_valid_plan()
    plan.budget.total_inr += 500
    issues = validate_final_plan(plan)
    assert any("does not equal the sum" in issue for issue in issues) or any(
        "Remaining budget" in issue for issue in issues
    )


def test_validation_catches_day_count_mismatch() -> None:
    plan = build_valid_plan()
    plan.days = plan.days[:-1]
    assert any("day(s) but the request asked" in issue for issue in validate_final_plan(plan))


def test_validation_catches_missing_transport_option() -> None:
    plan = build_valid_plan()
    plan.transport.recommended_id = "rocket"
    assert any("Recommended transport option" in issue for issue in validate_final_plan(plan))


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #


def destination_findings(clusters: int = 3) -> DestinationFindings:
    attractions = [
        Attraction(
            name=f"Place {i}",
            category="attraction",
            lat=15.30 + i * 0.01,
            lon=74.10 + i * 0.01,
            duration_hours=2,
            entry_fee_inr=100,
            relevance=0.5,
        )
        for i in range(clusters)
    ]
    grouped = [
        AttractionCluster(
            name=f"Place {i} area",
            attractions=[attraction],
            centre_lat=attraction.lat,
            centre_lon=attraction.lon,
            total_hours=2.0,
            max_span_km=0.0,
        )
        for i, attraction in enumerate(attractions)
    ]
    return DestinationFindings(
        destination="Goa",
        overview="A test destination.",
        season=SeasonAssessment(
            month="December", score=85, verdict="excellent", reason="Pleasant weather."
        ),
        attractions=attractions,
        clusters=grouped,
        sightseeing_days=clusters,
    )


def transport_findings() -> TransportFindings:
    option = TransportOption(
        option_id="train",
        mode="train",
        description="Train (sleeper / 3AC, return)",
        one_way_cost_inr=2000,
        round_trip_cost_inr=4000,
        duration_hours_one_way=9.0,
        passengers=2,
        comfort_score=7.0,
    )
    return TransportFindings(
        origin="Bengaluru",
        destination="Goa",
        distance_km=600,
        options=[option],
        recommended_id="train",
        total_cost_inr=4000,
        reasoning="Cheapest comfortable option.",
    )


def accommodation_findings() -> AccommodationFindings:
    option = AccommodationOption(
        option_id="stay_0",
        name="Comfort Hotel",
        category="hotel",
        rooms=1,
        nights=4,
        price_per_room_night_inr=1500,
        total_cost_inr=6000,
        distance_to_centre_km=1.5,
        value_score=8.0,
    )
    return AccommodationFindings(
        destination="Goa",
        rooms=1,
        people=2,
        nights=4,
        options=[option],
        recommended_id="stay_0",
        total_cost_inr=6000,
        reasoning="Central and affordable.",
    )


def build_valid_plan() -> FinalPlan:
    req = request()
    destination = destination_findings()
    transport = transport_findings()
    accommodation = accommodation_findings()
    breakdown = calculate_total_budget(
        req, transport.total_cost_inr, accommodation.total_cost_inr, 2000
    )
    days, _ = optimize_itinerary(req, destination, transport, accommodation, breakdown)
    return FinalPlan(
        request=req,
        feasible=not breakdown.over_budget,
        overview="Validated test plan.",
        days=days,
        destination=destination,
        transport=transport,
        accommodation=accommodation,
        budget=breakdown,
    )
