"""
Accommodation tools: real hotel locations + a documented price model.

**What is researched:** the hotel names, their categories (OSM `tourism` tag)
and their coordinates, from OpenStreetMap. Distances to the destination centre
and to attractions are computed with the haversine formula.

**What is estimated:** the nightly price. OSM has no prices and we refuse to
invent "live" tariffs, so price = base rate for the property kind x star factor
x proximity factor, exactly as documented below. Every option carries
`price_quality = estimate` so the UI and report label it honestly.
"""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.tools import tool

from models.schemas import AccommodationOption, DataQuality
from tools import research
from tools.geo import haversine_km

# Nightly base rate per room for a standard 3-star property, by OSM kind.
KIND_BASE_RATE_INR: dict[str, float] = {
    "hostel": 900,
    "guest_house": 1800,
    "apartment": 2600,
    "hotel": 3200,
    "resort": 5200,
}

# Star rating multiplier. Unknown stars are treated as a 3-star property.
STAR_FACTOR: dict[int, float] = {1: 0.6, 2: 0.8, 3: 1.0, 4: 1.45, 5: 2.1}

MAX_OPTIONS = 6
ASSUMPTIONS = [
    "Nightly prices are model estimates, not live hotel tariffs or availability.",
    "One room is assumed to hold two travellers unless the user asked otherwise.",
    "Taxes and breakfast are assumed to be inside the estimated nightly rate.",
]


class AccommodationToolError(RuntimeError):
    """Accommodation data could not be produced."""


def calculate_room_requirement(people: int, rooms: int) -> dict[str, Any]:
    """Check the requested rooms against the number of travellers."""
    occupancy = people / rooms if rooms else float("inf")
    adequate = rooms * 2 >= people
    note = (
        f"{people} traveller(s) in {rooms} room(s) = {occupancy:.1f} per room."
        if rooms
        else "No rooms requested."
    )
    if not adequate:
        note += " That is tight; assume extra beds or a shared room."
    return {"rooms": rooms, "occupancy": round(occupancy, 2), "adequate": adequate, "note": note}


def calculate_room_cost(price_per_room_night_inr: float, rooms: int, nights: int) -> float:
    """Total accommodation cost for the stay."""
    if rooms < 1 or nights < 1:
        raise ValueError("rooms and nights must both be at least 1")
    if price_per_room_night_inr < 0:
        raise ValueError("price per room per night cannot be negative")
    return round(price_per_room_night_inr * rooms * nights, 2)


def _star_factor(stars: float | None) -> float:
    if stars is None:
        return STAR_FACTOR[3]
    return STAR_FACTOR.get(int(round(min(max(stars, 1), 5))), 1.0)


def proximity_factor(distance_km: float | None) -> float:
    """Central properties cost more; that is why they are more convenient."""
    if distance_km is None:
        return 1.0
    if distance_km <= 2:
        return 1.15
    if distance_km <= 5:
        return 1.0
    if distance_km <= 10:
        return 0.9
    return 0.8


def estimate_price_per_room_night(
    kind: str, stars: float | None, distance_km: float | None
) -> tuple[float, str]:
    """Estimated nightly rate and the one-line explanation of how it was derived."""
    base = KIND_BASE_RATE_INR.get(kind, KIND_BASE_RATE_INR["hotel"])
    factor = _star_factor(stars)
    prox = proximity_factor(distance_km)
    price = round(base * factor * prox, -1)
    label = f"{int(base)} base x {factor:.2f} star x {prox:.2f} proximity"
    return price, label


def _nearest_attraction_names(lat: float, lon: float, attractions: list[Any], limit: int = 3) -> list[str]:
    ranked = sorted(
        attractions,
        key=lambda a: haversine_km(lat, lon, a.lat, a.lon),
    )
    return [a.name for a in ranked[:limit]]


def build_accommodation_options(
    stays: list[dict[str, Any]],
    centre: dict[str, Any],
    attractions: list[Any],
    rooms: int,
    nights: int,
    people: int,
    max_total_inr: float | None = None,
    category_cap: str | None = None,
) -> list[AccommodationOption]:
    """Turn researched OSM stays into priced, scored options.

    `max_total_inr` and `category_cap` are how a budget revision is applied.
    """
    if not stays:
        raise AccommodationToolError("no researched stays to price")

    options: list[AccommodationOption] = []
    for index, stay in enumerate(stays):
        distance = haversine_km(centre["lat"], centre["lon"], stay["lat"], stay["lon"])
        if distance > 30:
            continue  # too far to be a useful base
        if category_cap == "budget" and stay["kind"] in ("resort",):
            continue
        price, derivation = estimate_price_per_room_night(stay["kind"], stay.get("stars"), distance)
        total = calculate_room_cost(price, rooms, nights)
        if max_total_inr is not None and total > max_total_inr:
            continue
        options.append(
            AccommodationOption(
                option_id=f"stay_{index}",
                name=stay["name"],
                area=str(stay.get("kind", "hotel")).replace("_", " ").title(),
                category=stay.get("kind", "hotel"),
                rooms=rooms,
                nights=nights,
                price_per_room_night_inr=price,
                total_cost_inr=total,
                distance_to_centre_km=round(distance, 1),
                nearest_attractions=_nearest_attraction_names(stay["lat"], stay["lon"], attractions),
                value_score=0.0,  # scored below, after all prices are known
                pros=[
                    f"{derivation}",
                    f"{distance:.1f} km from the destination centre",
                ],
                cons=["Nightly rate is an estimate, not a live tariff"],
                price_quality=DataQuality.ESTIMATE,
                location_quality=DataQuality.RESEARCHED,
                source="OpenStreetMap (name, kind, coordinates) + rate model (price)",
            )
        )

    if not options:
        return []

    options.sort(key=lambda o: o.distance_to_centre_km or 99)
    options = options[: MAX_OPTIONS * 3]

    cheapest = min(o.total_cost_inr for o in options) or 1.0
    dearest = max(o.total_cost_inr for o in options) or cheapest + 1.0
    for option in options:
        price_score = 1 - (option.total_cost_inr - cheapest) / max(dearest - cheapest, 1.0)
        distance = option.distance_to_centre_km or 15.0
        location_score = 1 - min(distance, 15.0) / 15.0
        option.value_score = round(10 * (0.6 * price_score + 0.4 * location_score), 2)

    options.sort(key=lambda o: o.value_score, reverse=True)
    return options


def synthetic_rate_band_options(
    rooms: int, nights: int, max_total_inr: float | None = None
) -> list[AccommodationOption]:
    """Fallback used only when OSM has no accommodation data for the area.

    These are *rate bands*, not researched properties, and are labelled as such.
    Prices are still real arithmetic so the budget maths stays valid.
    """
    bands = [
        ("Budget guest house (rate-band estimate)", "guest_house", 1800.0),
        ("Mid-range hotel (rate-band estimate)", "hotel", 3200.0),
        ("Premium hotel (rate-band estimate)", "resort", 5200.0),
    ]
    options: list[AccommodationOption] = []
    for index, (name, kind, price) in enumerate(bands):
        total = calculate_room_cost(price, rooms, nights)
        if max_total_inr is not None and total > max_total_inr:
            continue
        options.append(
            AccommodationOption(
                option_id=f"band_{index}",
                name=name,
                area="Destination centre",
                category=kind,
                rooms=rooms,
                nights=nights,
                price_per_room_night_inr=price,
                total_cost_inr=total,
                distance_to_centre_km=None,
                nearest_attractions=[],
                value_score=round(10 - index * 2.5, 2),
                pros=["Price band from the documented rate model"],
                cons=["Not a researched property - location unknown"],
                price_quality=DataQuality.ESTIMATE,
                location_quality=DataQuality.ASSUMPTION,
                source="Rate model in tools/accommodation_tools.py",
            )
        )
    return options


def compare_accommodation_options(
    options: list[AccommodationOption],
    max_total_inr: float | None = None,
) -> list[AccommodationOption]:
    """Apply a cost ceiling (if any) and rank by value score."""
    pool = options
    if max_total_inr is not None:
        filtered = [o for o in options if o.total_cost_inr <= max_total_inr]
        if filtered:
            pool = filtered
    return sorted(pool, key=lambda o: (o.value_score, -o.total_cost_inr), reverse=True)


def recommend_by_rule(options: list[AccommodationOption]) -> str:
    """Fallback recommendation: best value score, i.e. price vs. proximity."""
    if not options:
        return ""
    return max(options, key=lambda o: o.value_score).option_id


# --------------------------------------------------------------------------- #
# LLM-callable research tool
# --------------------------------------------------------------------------- #


@tool
def find_hotels_near(destination: str, radius_km: float = 8.0) -> dict:
    """Find real hotels, guest houses and resorts near a destination (OpenStreetMap)."""
    try:
        from tools.destination_tools import cached_geocode

        lat, lon, _ = cached_geocode(destination)
        stays = research.find_hotels(lat, lon, radius_km=radius_km, destination=destination)
    except research.ResearchError as exc:
        return {"error": str(exc)}
    return {
        "destination": destination,
        "count": len(stays),
        "stays": [{"name": s["name"], "kind": s["kind"], "stars": s["stars"]} for s in stays[:25]],
        "source": "OpenStreetMap Overpass API",
    }


ACCOMMODATION_TOOLS = [find_hotels_near]


def gather_accommodation_data(
    destination: str,
    centre: dict[str, Any],
    attractions: list[Any],
    rooms: int,
    nights: int,
    people: int,
    on_tool: Callable[[str, dict, Any, str | None], None] | None = None,
) -> dict[str, Any]:
    """Research stays and price them. Falls back to rate bands if OSM is empty."""
    def emit(name: str, args: dict, result: Any, error: str | None = None) -> None:
        if on_tool is not None:
            on_tool(name, args, result, error)

    warnings: list[str] = []
    requirement = calculate_room_requirement(people, rooms)
    emit("calculate_room_requirement", {"people": people, "rooms": rooms}, requirement)

    try:
        stays = research.find_hotels(
            centre["lat"], centre["lon"], radius_km=8.0, destination=destination
        )
        emit(
            "find_hotels",
            {"lat": centre["lat"], "lon": centre["lon"], "radius_km": 8.0},
            {"count": len(stays)},
        )
    except research.ResearchError as exc:
        emit("find_hotels", {"destination": destination}, None, str(exc))
        warnings.append(
            f"No accommodation could be researched ({exc}); using labelled rate bands."
        )
        stays = []

    options = build_accommodation_options(stays, centre, attractions, rooms, nights, people)
    if not options:
        options = synthetic_rate_band_options(rooms, nights)
        warnings.append(
            "Accommodation options are rate-band estimates, not researched properties."
        )

    return {
        "options": options,
        "requirement": requirement,
        "warnings": warnings,
        "assumptions": ASSUMPTIONS,
    }
