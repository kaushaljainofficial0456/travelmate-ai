"""User input validation and schema behaviour."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from models.schemas import TravelRequest


def make_request(**overrides) -> TravelRequest:
    values = dict(
        origin="Bengaluru",
        destination="Goa",
        people=4,
        budget_inr=40000,
        month="December",
        days=5,
        rooms=2,
        preferences=["beaches", "food"],
    )
    values.update(overrides)
    return TravelRequest(**values)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("december", "December"),
        ("DEC", "December"),
        ("12", "December"),
        ("jan", "January"),
        ("June", "June"),
    ],
)
def test_month_normalisation(raw: str, expected: str) -> None:
    assert make_request(month=raw).month == expected


def test_invalid_month_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make_request(month="Monsoon")


def test_preferences_accept_a_comma_separated_string() -> None:
    request = make_request(preferences="beaches, Food ;temples")
    assert request.preferences == ["beaches", "food", "temples"]


def test_preferences_are_deduplicated_and_lowercased() -> None:
    request = make_request(preferences=["Beach", "beach", "Food"])
    assert request.preferences == ["beach", "food"]


def test_nights_is_one_less_than_days() -> None:
    assert make_request(days=5).nights == 4
    assert make_request(days=1).nights == 1


def test_month_number_matches_the_name() -> None:
    assert make_request(month="December").month_number == 12


def test_same_origin_and_destination_is_rejected() -> None:
    with pytest.raises(ValidationError, match="must be different"):
        make_request(destination="bengaluru")


def test_more_rooms_than_people_is_rejected() -> None:
    with pytest.raises(ValidationError, match="rooms cannot exceed"):
        make_request(people=2, rooms=3)


@pytest.mark.parametrize(
    "overrides",
    [
        {"people": 0},
        {"budget_inr": 0},
        {"budget_inr": -100},
        {"days": 0},
        {"rooms": 0},
        {"origin": "x"},
        {"people": 25},
    ],
)
def test_invalid_numbers_are_rejected(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        make_request(**overrides)


def test_additional_requirements_are_optional() -> None:
    assert make_request().additional_requirements is None
    assert make_request(additional_requirements="veg food").additional_requirements == "veg food"
