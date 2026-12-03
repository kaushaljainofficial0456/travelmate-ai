"""Transport cost model and option comparison."""

from __future__ import annotations

import pytest

from models.schemas import DataQuality
from tools.transport_tools import (
    calculate_transport_cost,
    calculate_travel_duration,
    compare_transport_options,
    flight_base_fare,
    mode_is_practical,
    recommend_by_rule,
)


def test_flight_base_fare_bands() -> None:
    assert flight_base_fare(400) == 3800
    assert flight_base_fare(1000) == 5200
    assert flight_base_fare(1800) == 6800
    assert flight_base_fare(3000) == 8500


def test_flight_cost_arithmetic_for_two_passengers() -> None:
    result = calculate_transport_cost(1000, "flight", passengers=2)
    # (5200 fare + 600 transfer) * 2 passengers = 11,600 one way
    assert result["one_way_cost_inr"] == 11600
    assert result["round_trip_cost_inr"] == 23200


def test_train_cost_arithmetic() -> None:
    result = calculate_transport_cost(1000, "train", passengers=2)
    # (150 + 0.55 * 1000) * 2 = 1,400 one way, 2,800 return
    assert result["one_way_cost_inr"] == 1400
    assert result["round_trip_cost_inr"] == 2800


def test_bus_is_per_passenger_and_capped_by_distance() -> None:
    result = calculate_transport_cost(500, "bus", passengers=3)
    assert result["one_way_cost_inr"] == round((200 + 0.95 * 500) * 3)
    assert not mode_is_practical("bus", 1200)


def test_car_is_priced_per_vehicle_not_per_passenger() -> None:
    two = calculate_transport_cost(1000, "car", passengers=2)
    four = calculate_transport_cost(1000, "car", passengers=4)
    assert two["round_trip_cost_inr"] == four["round_trip_cost_inr"]
    assert two["round_trip_cost_inr"] == round((14 + 0.8) * 1000 * 2)


@pytest.mark.parametrize(
    ("mode", "distance", "expected"),
    [
        ("flight", 700, round(2.5 + 1.0, 2)),
        ("train", 600, round(0.5 + 10.0, 2)),
        ("bus", 450, round(0.3 + 10.0, 2)),
        ("car", 550, round(10.0, 2)),
    ],
)
def test_travel_duration_formula(mode: str, distance: float, expected: float) -> None:
    assert calculate_travel_duration(mode, distance) == expected


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        calculate_transport_cost(100, "teleport", passengers=1)  # type: ignore[arg-type]


def test_zero_distance_is_rejected() -> None:
    with pytest.raises(ValueError):
        calculate_transport_cost(0, "train", passengers=1)


def test_short_trip_excludes_flight() -> None:
    modes = {option.mode for option in compare_transport_options(200, 2)}
    assert "flight" not in modes
    assert "train" in modes


def test_long_trip_excludes_bus_and_car() -> None:
    modes = {option.mode for option in compare_transport_options(1900, 2)}
    assert modes == {"flight", "train"}


def test_options_are_sorted_cheapest_first() -> None:
    options = compare_transport_options(600, 2)
    costs = [option.round_trip_cost_inr for option in options]
    assert costs == sorted(costs)


def test_cost_ceiling_removes_options() -> None:
    options = compare_transport_options(1000, 2, max_cost_inr=5000)
    assert all(option.round_trip_cost_inr <= 5000 for option in options)
    assert options  # train still fits


def test_cost_ceiling_filters_everything_when_unrealistic() -> None:
    assert compare_transport_options(1000, 2, max_cost_inr=10) == []


def test_distance_quality_is_downgraded_for_estimates() -> None:
    options = compare_transport_options(500, 2, distance_quality=DataQuality.ESTIMATE)
    assert all(option.data_quality == DataQuality.ESTIMATE for option in options)


def test_rule_based_recommendation_prefers_comfort_per_rupee() -> None:
    options = compare_transport_options(600, 2)
    chosen = recommend_by_rule(options)
    assert chosen in {option.option_id for option in options}


def test_rule_based_recommendation_respects_a_budget_hint() -> None:
    options = compare_transport_options(600, 2)
    cheapest = min(options, key=lambda o: o.round_trip_cost_inr)
    assert recommend_by_rule(options, budget_hint_inr=cheapest.round_trip_cost_inr) == cheapest.option_id
