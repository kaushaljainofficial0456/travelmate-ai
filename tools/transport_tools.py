"""
Transport tools: distance research + deterministic cost comparison.

The distance comes from a real routing service (OSRM) when available and from
great-circle geometry with a documented detour factor otherwise. Fares are then
computed from an explicit, auditable rate model - clearly an *estimate*, never
a live booking price. The model is the same one the README documents, so a
faculty evaluator can check the arithmetic by hand.
"""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.tools import tool

from models.schemas import DataQuality, TransportMode, TransportOption
from tools import research
from tools.destination_tools import cached_geocode
from tools.geo import estimated_road_km, haversine_km

# --------------------------------------------------------------------------- #
# Rate model (documented estimates in INR, 2024-25 planning rates)
# --------------------------------------------------------------------------- #

# Per-passenger base fare by distance band: (max_km, base_fare_inr).
FLIGHT_FARE_BANDS: tuple[tuple[float, float], ...] = (
    (600, 3800),
    (1200, 5200),
    (2000, 6800),
    (float("inf"), 8500),
)
AIRPORT_TRANSFER_PER_PERSON_INR = 600.0

TRAIN_RATE_PER_KM = 0.55
TRAIN_BASE_INR = 150.0

BUS_RATE_PER_KM = 0.95
BUS_BASE_INR = 200.0

# A hired car is priced for the whole vehicle, not per passenger.
CAR_RATE_PER_KM = 14.0
CAR_TOLL_PER_KM = 0.8

COMFORT_SCORE: dict[str, float] = {
    "flight": 9.0,
    "train": 7.0,
    "car": 7.5,
    "bus": 5.0,
}

# Practical limits used to decide which modes even make sense.
MIN_FLIGHT_KM = 350.0
MAX_TRAIN_KM = 2200.0
MAX_BUS_KM = 800.0
MAX_CAR_KM = 1500.0

MODE_LABEL: dict[str, str] = {
    "flight": "Flight (economy, return)",
    "train": "Train (sleeper / 3AC, return)",
    "bus": "Bus (AC sleeper, return)",
    "car": "Self-drive / hired car (return)",
}


class TransportToolError(RuntimeError):
    """Transport data could not be produced."""


# --------------------------------------------------------------------------- #
# Distance research
# --------------------------------------------------------------------------- #


def estimate_distance(
    origin: str,
    destination: str,
    on_tool: Callable[[str, dict, Any, str | None], None] | None = None,
) -> dict[str, Any]:
    """Real road distance between two places, with a geometry fallback.

    Tries OSRM first (verified routing data). If OSRM is unreachable, uses the
    great-circle distance scaled by a documented 1.25 road-detour factor and
    downgrades the data quality to 'estimate'.
    """
    def emit(name: str, args: dict, result: Any, error: str | None = None) -> None:
        if on_tool is not None:
            on_tool(name, args, result, error)

    try:
        a_lat, a_lon, a_display = cached_geocode(origin)
        b_lat, b_lon, b_display = cached_geocode(destination)
        emit(
            "geocode",
            {"places": [origin, destination]},
            {"origin": a_display, "destination": b_display, "lat": b_lat, "lon": b_lon},
        )
    except (research.ResearchError, KeyError) as exc:
        emit("geocode", {"places": [origin, destination]}, None, str(exc))
        raise TransportToolError(f"Could not geocode the trip endpoints: {exc}") from exc

    try:
        route = research.driving_route(a_lat, a_lon, b_lat, b_lon)
        emit(
            "driving_route",
            {"origin": origin, "destination": destination},
            route,
        )
        return {
            "origin": a_display,
            "destination": b_display,
            "destination_lat": b_lat,
            "destination_lon": b_lon,
            "distance_km": route["distance_km"],
            "driving_hours": route["duration_hours"],
            "quality": DataQuality.VERIFIED,
            "source": "OSRM routing service",
        }
    except research.ResearchError as exc:
        straight = haversine_km(a_lat, a_lon, b_lat, b_lon)
        distance = estimated_road_km(straight)
        emit("driving_route", {"origin": origin, "destination": destination}, None, str(exc))
        return {
            "origin": a_display,
            "destination": b_display,
            "destination_lat": b_lat,
            "destination_lon": b_lon,
            "distance_km": distance,
            "driving_hours": round(distance / 55.0, 2),
            "quality": DataQuality.ESTIMATE,
            "source": "Great-circle distance x 1.25 road factor (OSRM unavailable)",
        }


# --------------------------------------------------------------------------- #
# Cost and duration calculation
# --------------------------------------------------------------------------- #


def flight_base_fare(distance_km: float) -> float:
    """Economy base fare for one passenger, from the distance band table."""
    for max_km, fare in FLIGHT_FARE_BANDS:
        if distance_km <= max_km:
            return fare
    return FLIGHT_FARE_BANDS[-1][1]


def calculate_travel_duration(mode: TransportMode, distance_km: float) -> float:
    """Door-to-door hours one way, including the unavoidable overheads."""
    if mode == "flight":
        return round(2.5 + distance_km / 700.0, 2)   # check-in, security, transfer
    if mode == "train":
        return round(0.5 + distance_km / 60.0, 2)
    if mode == "bus":
        return round(0.3 + distance_km / 45.0, 2)
    if mode == "car":
        return round(distance_km / 55.0, 2)          # includes short breaks
    raise ValueError(f"unknown transport mode {mode!r}")


def calculate_transport_cost(
    distance_km: float,
    mode: TransportMode,
    passengers: int,
    round_trip: bool = True,
) -> dict[str, Any]:
    """Cost of one transport option for the whole group.

    Returns a full breakdown so the number can be audited in the UI.
    """
    if distance_km <= 0:
        raise ValueError("distance_km must be positive")
    if passengers < 1:
        raise ValueError("passengers must be at least 1")

    multiplier = 2 if round_trip else 1

    if mode == "flight":
        fare = flight_base_fare(distance_km)
        one_way = (fare + AIRPORT_TRANSFER_PER_PERSON_INR) * passengers
        breakdown = [
            f"base fare {fare:.0f} INR x {passengers} passenger(s)",
            f"airport transfer {AIRPORT_TRANSFER_PER_PERSON_INR:.0f} INR x {passengers}",
        ]
    elif mode == "train":
        one_way = (TRAIN_BASE_INR + TRAIN_RATE_PER_KM * distance_km) * passengers
        breakdown = [
            f"{TRAIN_BASE_INR:.0f} INR base + {TRAIN_RATE_PER_KM} INR/km x {distance_km:.0f} km",
            f"x {passengers} passenger(s)",
        ]
    elif mode == "bus":
        one_way = (BUS_BASE_INR + BUS_RATE_PER_KM * distance_km) * passengers
        breakdown = [
            f"{BUS_BASE_INR:.0f} INR base + {BUS_RATE_PER_KM} INR/km x {distance_km:.0f} km",
            f"x {passengers} passenger(s)",
        ]
    elif mode == "car":
        # One vehicle for the group, both directions.
        one_way = (CAR_RATE_PER_KM + CAR_TOLL_PER_KM) * distance_km
        breakdown = [
            f"{CAR_RATE_PER_KM} INR/km hire + {CAR_TOLL_PER_KM} INR/km tolls",
            f"x {distance_km:.0f} km for one vehicle",
        ]
    else:
        raise ValueError(f"unknown transport mode {mode!r}")

    round_total = one_way * multiplier if mode != "car" else one_way * 2
    return {
        "mode": mode,
        "one_way_cost_inr": round(one_way),
        "round_trip_cost_inr": round(round_total),
        "duration_hours_one_way": calculate_travel_duration(mode, distance_km),
        "breakdown": breakdown,
    }


def mode_is_practical(mode: TransportMode, distance_km: float) -> bool:
    """Rule-based feasibility check so we never suggest a 2,000 km bus ride."""
    if mode == "flight":
        return distance_km >= MIN_FLIGHT_KM
    if mode == "train":
        return distance_km <= MAX_TRAIN_KM
    if mode == "bus":
        return distance_km <= MAX_BUS_KM
    if mode == "car":
        return distance_km <= MAX_CAR_KM
    return False


def _pros_cons(mode: str, distance_km: float, duration_hours: float) -> tuple[list[str], list[str]]:
    if mode == "flight":
        return (
            ["Fastest option", "Good for long distances"],
            ["Airport transfers on both ends", "Fare varies a lot with booking time"],
        )
    if mode == "train":
        return (
            ["Comfortable for overnight travel", "Railway stations are usually central"],
            [f"About {duration_hours:.0f} h each way", "Tatkal/availability can be tight"],
        )
    if mode == "bus":
        return (
            ["Usually the cheapest option", "Frequent departures on popular routes"],
            [f"About {duration_hours:.0f} h each way", "Least comfortable for long trips"],
        )
    return (
        ["Door-to-door flexibility", "Useful for local sightseeing too"],
        ["Driving fatigue", "Parking and tolls add up"],
    )


def compare_transport_options(
    distance_km: float,
    passengers: int,
    distance_quality: DataQuality = DataQuality.ESTIMATE,
    max_cost_inr: float | None = None,
    allowed_modes: list[TransportMode] | None = None,
) -> list[TransportOption]:
    """Build every practical option, cost it, and sort cheapest first.

    `max_cost_inr` is how the budget agent's revision request is enforced: over
    budget options are dropped rather than recommended.
    """
    modes: list[TransportMode] = allowed_modes or ["flight", "train", "bus", "car"]
    options: list[TransportOption] = []

    for mode in modes:
        if not mode_is_practical(mode, distance_km):
            continue
        cost = calculate_transport_cost(distance_km, mode, passengers, round_trip=True)
        if max_cost_inr is not None and cost["round_trip_cost_inr"] > max_cost_inr:
            continue
        pros, cons = _pros_cons(mode, distance_km, cost["duration_hours_one_way"])
        options.append(
            TransportOption(
                option_id=mode,
                mode=mode,
                description=MODE_LABEL[mode],
                one_way_cost_inr=cost["one_way_cost_inr"],
                round_trip_cost_inr=cost["round_trip_cost_inr"],
                duration_hours_one_way=cost["duration_hours_one_way"],
                passengers=passengers,
                comfort_score=COMFORT_SCORE[mode],
                pros=pros,
                cons=cons,
                data_quality=distance_quality if distance_quality == DataQuality.VERIFIED else DataQuality.ESTIMATE,
                source="Fare model in tools/transport_tools.py (planning estimate)",
                assumptions=["Return fare assumed equal to outbound fare"]
                + cost["breakdown"],
            )
        )

    options.sort(key=lambda o: o.round_trip_cost_inr)
    return options


def recommend_by_rule(options: list[TransportOption], budget_hint_inr: float | None = None) -> str:
    """Fallback recommendation when no LLM decision is available.

    Value = comfort per rupee, with a hard preference for anything that fits the
    transport budget hint.
    """
    if not options:
        return ""
    pool = options
    if budget_hint_inr is not None:
        affordable = [o for o in options if o.round_trip_cost_inr <= budget_hint_inr]
        if affordable:
            pool = affordable

    def value(option: TransportOption) -> float:
        return option.comfort_score / max(option.round_trip_cost_inr, 1.0) * 100_000

    return max(pool, key=value).option_id


def build_transport_findings(
    origin: str,
    destination: str,
    distance: dict[str, Any],
    passengers: int,
    max_cost_inr: float | None = None,
) -> tuple[list[TransportOption], list[str]]:
    """Convenience wrapper: options + the warnings worth surfacing."""
    options = compare_transport_options(
        distance_km=distance["distance_km"],
        passengers=passengers,
        distance_quality=distance["quality"],
        max_cost_inr=max_cost_inr,
    )
    warnings: list[str] = []
    if not options:
        warnings.append(
            "No transport option fits the requested cost limit; showing all practical "
            "options instead."
        )
        options = compare_transport_options(
            distance_km=distance["distance_km"],
            passengers=passengers,
            distance_quality=distance["quality"],
        )
    return options, warnings


# --------------------------------------------------------------------------- #
# LLM-callable tools
# --------------------------------------------------------------------------- #


@tool
def road_distance(origin: str, destination: str) -> dict:
    """Get the road distance in km between two Indian cities."""
    try:
        distance = estimate_distance(origin, destination)
    except TransportToolError as exc:
        return {"error": str(exc)}
    return {
        "distance_km": distance["distance_km"],
        "quality": distance["quality"].value,
        "source": distance["source"],
    }


@tool
def transport_costs(distance_km: float, passengers: int) -> dict:
    """Compare estimated return-trip costs for flight, train, bus and car."""
    options = compare_transport_options(distance_km, max(passengers, 1))
    return {
        "distance_km": distance_km,
        "options": [
            {
                "mode": option.mode,
                "round_trip_cost_inr": option.round_trip_cost_inr,
                "hours_one_way": option.duration_hours_one_way,
                "comfort": option.comfort_score,
            }
            for option in options
        ],
    }


TRANSPORT_TOOLS = [road_distance, transport_costs]


def clear_caches() -> None:
    cached_geocode.cache_clear()
