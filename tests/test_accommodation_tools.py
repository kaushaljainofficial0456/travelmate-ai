"""Accommodation pricing model, room maths and option comparison."""

from __future__ import annotations

from models.schemas import AccommodationOption, Attraction
from tools.accommodation_tools import (
    build_accommodation_options,
    calculate_room_cost,
    calculate_room_requirement,
    compare_accommodation_options,
    estimate_price_per_room_night,
    proximity_factor,
    synthetic_rate_band_options,
)

CENTRE = {"lat": 15.30, "lon": 74.10}


def stays() -> list[dict]:
    return [
        {"name": "Cheap Guest House", "lat": 15.301, "lon": 74.101, "kind": "guest_house", "stars": None},
        {"name": "City Hotel", "lat": 15.305, "lon": 74.105, "kind": "hotel", "stars": 3},
        {"name": "Luxury Resort", "lat": 15.320, "lon": 74.120, "kind": "resort", "stars": 5},
    ]


def attractions() -> list[Attraction]:
    return [
        Attraction(name="Beach", category="beach", lat=15.301, lon=74.101, duration_hours=2, entry_fee_inr=0, relevance=0.8),
        Attraction(name="Fort", category="fort", lat=15.310, lon=74.110, duration_hours=2, entry_fee_inr=100, relevance=0.4),
    ]


def test_room_cost_arithmetic() -> None:
    assert calculate_room_cost(2000, rooms=2, nights=3) == 12000


def test_room_cost_rejects_bad_numbers() -> None:
    import pytest

    with pytest.raises(ValueError):
        calculate_room_cost(2000, rooms=0, nights=3)
    with pytest.raises(ValueError):
        calculate_room_cost(-1, rooms=1, nights=1)


def test_room_requirement_flags_overcrowding() -> None:
    tight = calculate_room_requirement(6, 1)
    comfortable = calculate_room_requirement(4, 2)
    assert tight["adequate"] is False
    assert comfortable["adequate"] is True
    assert comfortable["occupancy"] == 2.0


def test_proximity_factor_rewards_central_properties() -> None:
    assert proximity_factor(1.0) > proximity_factor(6.0) > proximity_factor(20.0)


def test_price_model_uses_kind_stars_and_distance() -> None:
    price, derivation = estimate_price_per_room_night("hotel", 3, 1.0)
    assert price == 3680  # 3200 * 1.0 star * 1.15 proximity, rounded to 10
    assert "base" in derivation

    cheap, _ = estimate_price_per_room_night("guest_house", None, 8.0)
    dear, _ = estimate_price_per_room_night("resort", 5, 1.0)
    assert dear > cheap


def test_options_are_priced_and_scored() -> None:
    options = build_accommodation_options(stays(), CENTRE, attractions(), rooms=2, nights=3, people=4)
    assert len(options) == 3
    assert all(option.total_cost_inr == round(option.price_per_room_night_inr * 2 * 3) for option in options)
    assert all(0 <= option.value_score <= 10 for option in options)
    assert options == sorted(options, key=lambda o: o.value_score, reverse=True)
    assert options[0].nearest_attractions


def test_cost_ceiling_filters_stays() -> None:
    options = build_accommodation_options(
        stays(), CENTRE, attractions(), rooms=2, nights=3, people=4, max_total_inr=6000
    )
    assert all(option.total_cost_inr <= 6000 for option in options)


def test_comparison_applies_ceiling_and_keeps_the_best_when_none_fit() -> None:
    options = build_accommodation_options(stays(), CENTRE, attractions(), rooms=1, nights=1, people=2)
    filtered = compare_accommodation_options(options, max_total_inr=10)
    assert filtered == options  # nothing fits, so nothing is silently dropped


def test_rate_bands_are_labelled_assumptions() -> None:
    bands = synthetic_rate_band_options(rooms=2, nights=4)
    assert len(bands) == 3
    assert all(band.price_quality.value == "estimate" for band in bands)
    assert all(band.location_quality.value == "assumption" for band in bands)


def test_rate_bands_respect_a_ceiling() -> None:
    bands = synthetic_rate_band_options(rooms=2, nights=4, max_total_inr=16000)
    assert all(band.total_cost_inr <= 16000 for band in bands)


def test_value_score_ranks_cheap_central_options_higher() -> None:
    options: list[AccommodationOption] = [
        AccommodationOption(
            option_id="a", name="A", rooms=1, nights=1, price_per_room_night_inr=5000,
            total_cost_inr=5000, distance_to_centre_km=12, value_score=0,
        ),
        AccommodationOption(
            option_id="b", name="B", rooms=1, nights=1, price_per_room_night_inr=2500,
            total_cost_inr=2500, distance_to_centre_km=2, value_score=7,
        ),
    ]
    options[0].value_score = 3
    ranked = compare_accommodation_options(options)
    assert ranked[0].option_id == "b"
