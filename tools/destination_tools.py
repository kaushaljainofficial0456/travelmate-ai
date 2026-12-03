"""
Destination tools: real research + real geographic processing.

Two kinds of functions live here:

* **research wrappers** (`research_attractions`, `research_climate`) that call
  the free public APIs in `tools/research.py` and are also exposed to the LLM
  as callable LangChain tools, and
* **analysis functions** (`score_attraction_relevance`,
  `estimate_visiting_duration`, `evaluate_seasonal_suitability`,
  `group_attractions_by_distance`) that do genuine computation.

Nothing here returns canned prose: durations, fees, scores and clusters are all
computed from researched OSM tags and Open-Meteo measurements.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable

from langchain_core.tools import tool

from models.schemas import (
    Attraction,
    AttractionCluster,
    DataQuality,
    RejectedAttraction,
    SeasonAssessment,
    TravelRequest,
)
from tools import research
from tools.geo import centroid, haversine_km

# --------------------------------------------------------------------------- #
# Rule tables (documented estimates, not measurements)
# --------------------------------------------------------------------------- #

# Expected time spent at a place, by category.
CATEGORY_HOURS: dict[str, float] = {
    "beach": 2.5,
    "museum": 2.0,
    "viewpoint": 1.0,
    "zoo": 3.5,
    "park": 1.5,
    "monument": 1.5,
    "fort": 2.0,
    "place_of_worship": 1.0,
    "artwork": 0.5,
    "market": 1.5,
    "attraction": 2.0,
}

# Typical entry fee in INR when OSM has no usable `fee` tag. Estimate only.
CATEGORY_FEES_INR: dict[str, float] = {
    "beach": 0,
    "museum": 250,
    "viewpoint": 50,
    "zoo": 300,
    "park": 50,
    "monument": 100,
    "fort": 150,
    "place_of_worship": 0,
    "artwork": 0,
    "market": 0,
    "attraction": 100,
}

# Keywords that match a user preference ("beaches", "history") to OSM tags.
PREFERENCE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "beach": ("beach", "coast", "sea", "sand", "sunset", "island"),
    "nature": ("park", "garden", "lake", "waterfall", "forest", "wildlife", "zoo", "viewpoint"),
    "history": ("fort", "monument", "museum", "heritage", "palace", "historic", "ruins", "temple"),
    "culture": ("temple", "church", "mosque", "museum", "art", "cultural", "festival", "market"),
    "food": ("market", "bazaar", "food", "restaurant", "cafe"),
    "adventure": ("trek", "hiking", "waterfall", "river", "adventure", "camp", "rafting"),
    "shopping": ("market", "bazaar", "mall", "shop"),
    "nightlife": ("bar", "nightclub", "beach", "promenade"),
    "relax": ("beach", "park", "viewpoint", "garden", "spa"),
    "photography": ("viewpoint", "beach", "fort", "lake", "sunset"),
}

MAX_ATTRACTIONS = 10
HOURS_PER_SIGHTSEEING_DAY = 7.0


class ToolError(RuntimeError):
    """A tool could not complete its work."""


# --------------------------------------------------------------------------- #
# Cache so one run does not geocode the same place repeatedly
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=32)
def cached_geocode(place: str) -> tuple[float, float, str]:
    data = research.geocode(place)
    return data["lat"], data["lon"], data["display_name"]


@lru_cache(maxsize=32)
def cached_climate(lat: float, lon: float, month: str) -> tuple:
    data = research.monthly_climate(lat, lon, month)
    return tuple(sorted(data.items()))


def clear_caches() -> None:
    """Used by tests so cached network results do not leak between cases."""
    cached_geocode.cache_clear()
    cached_climate.cache_clear()


def _climate_dict(lat: float, lon: float, month: str) -> dict[str, Any]:
    return dict(cached_climate(round(lat, 4), round(lon, 4), month))


# --------------------------------------------------------------------------- #
# Analysis tools (pure computation)
# --------------------------------------------------------------------------- #


def classify_category(tags: dict[str, Any]) -> str:
    """Map OSM tags onto one of our planning categories."""
    if tags.get("natural") == "beach":
        return "beach"
    if tags.get("historic") == "fort":
        return "fort"
    if tags.get("historic"):
        return "monument"
    if tags.get("amenity") == "place_of_worship":
        return "place_of_worship"
    if tags.get("tourism") == "museum":
        return "museum"
    if tags.get("tourism") == "viewpoint":
        return "viewpoint"
    if tags.get("tourism") == "zoo":
        return "zoo"
    if tags.get("tourism") == "artwork":
        return "artwork"
    if tags.get("leisure") == "park":
        return "park"
    if tags.get("amenity") == "marketplace" or tags.get("shop") == "mall":
        return "market"
    return "attraction"


def estimate_visiting_duration(category: str) -> float:
    """Hours a typical visitor spends there (documented rule table)."""
    return CATEGORY_HOURS.get(category, 2.0)


def estimate_entry_fee(category: str, tags: dict[str, Any]) -> float:
    """Entry fee: OSM `fee` tag when present, otherwise a documented estimate."""
    fee_tag = str(tags.get("fee", "")).lower()
    if fee_tag in ("no", "free"):
        return 0.0
    return CATEGORY_FEES_INR.get(category, 100.0)


def score_attraction_relevance(
    name: str, category: str, tags: dict[str, Any], preferences: list[str]
) -> float:
    """Score 0..1 for how well a place matches the traveller's interests.

    Pure keyword matching over the place name, its category and OSM tags. With
    no stated preferences every attraction gets a neutral 0.5, so ranking falls
    back to tag richness.
    """
    if not preferences:
        return 0.5

    haystack = " ".join(
        [
            name.lower(),
            category.replace("_", " "),
            " ".join(str(value).lower() for value in tags.values() if isinstance(value, str)),
        ]
    )
    matched = 0
    for preference in preferences:
        # "beaches" should behave like "beach".
        keywords: tuple[str, ...] = (preference,)
        for candidate in (preference, preference[:-1], preference[:-2]):
            if candidate in PREFERENCE_KEYWORDS:
                keywords = PREFERENCE_KEYWORDS[candidate]
                break
        if any(keyword in haystack for keyword in keywords):
            matched += 1
    base = matched / len(preferences)
    richness = min(len(tags) / 12.0, 1.0) * 0.1
    return round(min(1.0, base * 0.9 + richness), 3)


def evaluate_seasonal_suitability(month: str, climate: dict[str, Any]) -> SeasonAssessment:
    """Turn measured temperature and rainfall into a 0..100 suitability score.

    Model (documented in the README):
      * comfort is best when the average daily high is 20-30 C,
      * rain costs 8 points per mm/day,
      * score = 0.55 * temperature score + 0.45 * rain score.
    """
    t_max = climate.get("avg_temp_max_c")
    rain = climate.get("avg_rain_mm_per_day") or 0.0

    if t_max is None:
        return SeasonAssessment(
            month=month,
            score=50,
            verdict="fair",
            reason="Climate data unavailable for this month; assuming average conditions.",
            data_quality=DataQuality.ASSUMPTION,
        )

    if 20 <= t_max <= 30:
        temp_score = 100.0
    elif t_max < 20:
        temp_score = max(0.0, 100.0 - (20 - t_max) * 9)
    else:
        temp_score = max(0.0, 100.0 - (t_max - 30) * 10)

    rain_score = max(0.0, 100.0 - float(rain) * 8.0)
    score = round(0.55 * temp_score + 0.45 * rain_score, 1)

    if score >= 80:
        verdict = "excellent"
    elif score >= 60:
        verdict = "good"
    elif score >= 40:
        verdict = "fair"
    else:
        verdict = "poor"

    reason = (
        f"{month}: average high {t_max} C, low {climate.get('avg_temp_min_c')} C, "
        f"{round(float(rain), 2)} mm rain per day "
        f"({climate.get('years_covered', 'recent years')})."
    )
    if verdict == "poor":
        reason += " Heavy rain or extreme heat will disrupt outdoor sightseeing."
    elif verdict == "fair":
        reason += " Some days may need indoor alternatives."

    return SeasonAssessment(
        month=month,
        avg_temp_max_c=float(t_max),
        avg_temp_min_c=climate.get("avg_temp_min_c"),
        avg_rain_mm_per_day=float(rain) if rain is not None else None,
        score=score,
        verdict=verdict,
        reason=reason,
    )


def group_attractions_by_distance(
    attractions: list[Attraction], max_cluster_km: float = 8.0
) -> list[AttractionCluster]:
    """Greedy nearest-neighbour clustering of attractions by distance.

    Repeatedly take the highest-relevance unvisited attraction as a seed, then
    absorb every unvisited attraction within `max_cluster_km` of the cluster
    centroid, recomputing the centroid as the cluster grows. Clusters become
    sightseeing days.
    """
    remaining = sorted(attractions, key=lambda a: a.relevance, reverse=True)
    clusters: list[AttractionCluster] = []

    while remaining:
        members = [remaining.pop(0)]
        changed = True
        while changed:
            changed = False
            clat, clon = centroid([(m.lat, m.lon) for m in members])
            for candidate in list(remaining):
                if haversine_km(clat, clon, candidate.lat, candidate.lon) <= max_cluster_km:
                    members.append(candidate)
                    remaining.remove(candidate)
                    changed = True

        clat, clon = centroid([(m.lat, m.lon) for m in members])
        span = max((haversine_km(clat, clon, m.lat, m.lon) for m in members), default=0.0)
        anchor = max(members, key=lambda m: m.relevance)
        clusters.append(
            AttractionCluster(
                name=f"{anchor.name} area",
                attractions=sorted(members, key=lambda m: m.relevance, reverse=True),
                centre_lat=clat,
                centre_lon=clon,
                total_hours=round(sum(m.duration_hours for m in members), 1),
                max_span_km=round(span, 2),
            )
        )

    clusters.sort(key=lambda c: len(c.attractions), reverse=True)
    return clusters


def build_attractions(places: list[dict[str, Any]], preferences: list[str]) -> list[Attraction]:
    """Convert raw OSM places into scored `Attraction` models."""
    attractions: list[Attraction] = []
    for place in places:
        tags = place.get("tags") or {}
        category = classify_category(tags)
        attractions.append(
            Attraction(
                name=place["name"],
                category=category,
                lat=place["lat"],
                lon=place["lon"],
                duration_hours=estimate_visiting_duration(category),
                entry_fee_inr=estimate_entry_fee(category, tags),
                relevance=score_attraction_relevance(
                    place["name"], category, tags, preferences
                ),
            )
        )
    return attractions


def select_attractions(
    attractions: list[Attraction],
    max_attractions: int = MAX_ATTRACTIONS,
    minimum_relevance: float = 0.0,
    max_per_category: int = 3,
) -> tuple[list[Attraction], list[RejectedAttraction]]:
    """Rank by relevance and keep a realistic, varied set of places.

    Besides the total cap, a category cap prevents a one-note itinerary (ten
    waterfalls). A place that strongly matches the traveller's interests is
    allowed two extra slots, so a beach lover still gets more beaches.
    """
    ranked = sorted(attractions, key=lambda a: (a.relevance, -a.entry_fee_inr), reverse=True)
    kept: list[Attraction] = []
    rejected: list[RejectedAttraction] = []
    category_counts: dict[str, int] = {}

    for attraction in ranked:
        cap = max_per_category + (2 if attraction.relevance >= 0.6 else 0)
        if len(kept) >= max_attractions:
            rejected.append(
                RejectedAttraction(
                    name=attraction.name,
                    reason=f"Beyond the {max_attractions}-attraction cap for this trip length.",
                )
            )
        elif attraction.relevance < minimum_relevance:
            rejected.append(
                RejectedAttraction(
                    name=attraction.name,
                    reason=f"Relevance {attraction.relevance:.2f} below threshold {minimum_relevance:.2f}.",
                )
            )
        elif category_counts.get(attraction.category, 0) >= cap:
            rejected.append(
                RejectedAttraction(
                    name=attraction.name,
                    reason=f"Already {cap} {attraction.category} place(s) selected; variety is preferred.",
                )
            )
        else:
            kept.append(attraction)
            category_counts[attraction.category] = category_counts.get(attraction.category, 0) + 1

    if not kept and ranked:
        kept = [ranked[0]]
        rejected = rejected[1:]
    return kept, rejected


# --------------------------------------------------------------------------- #
# Research wrappers exposed to the LLM as callable tools
# --------------------------------------------------------------------------- #


@tool
def research_attractions(destination: str, radius_km: float = 25.0) -> dict:
    """Find real tourist attractions near a destination using OpenStreetMap.

    Returns attraction names, coordinates and categories. Use a larger radius
    when the first result set looks too small.
    """
    try:
        lat, lon, display = cached_geocode(destination)
        places = research.find_attractions(lat, lon, radius_km=radius_km)
    except research.ResearchError as exc:
        return {"error": str(exc)}
    compact = [
        {
            "name": place["name"],
            "category": classify_category(place.get("tags") or {}),
            "lat": place["lat"],
            "lon": place["lon"],
        }
        for place in places[:40]
    ]
    return {
        "destination": destination,
        "resolved_as": display,
        "count": len(compact),
        "attractions": compact,
        "source": "OpenStreetMap Overpass API",
    }


@tool
def research_climate(destination: str, month: str) -> dict:
    """Get measured average temperature and rainfall for a month at a destination."""
    try:
        lat, lon, _ = cached_geocode(destination)
        return research.monthly_climate(lat, lon, month)
    except research.ResearchError as exc:
        return {"error": str(exc)}


@tool
def distance_between(lat1: float, lon1: float, lat2: float, lon2: float) -> dict:
    """Straight-line distance in kilometres between two coordinates."""
    return {"distance_km": round(haversine_km(lat1, lon1, lat2, lon2), 2)}


DESTINATION_TOOLS = [research_attractions, research_climate, distance_between]


# --------------------------------------------------------------------------- #
# Deterministic research pipeline used by the agent node
# --------------------------------------------------------------------------- #


def gather_destination_data(
    request: TravelRequest,
    on_tool: Callable[[str, dict, Any, str | None], None] | None = None,
) -> dict[str, Any]:
    """Run the full destination research pipeline for one request.

    `on_tool(name, args, result, error)` is called after every step so the UI
    shows genuine tool execution. A failing optional source is recorded and the
    pipeline continues with a documented fallback; a failing *required* source
    raises `ToolError` so the orchestrator can retry or report honestly.
    """
    notes: list[str] = []
    warnings: list[str] = []

    def emit(name: str, args: dict, result: Any, error: str | None = None) -> None:
        if on_tool is not None:
            on_tool(name, args, result, error)

    # 1. Geocode - required by every later step.
    try:
        lat, lon, display = cached_geocode(request.destination)
    except (research.ResearchError, KeyError) as exc:
        emit("geocode", {"place": request.destination}, None, str(exc))
        raise ToolError(
            f"Could not resolve {request.destination!r} to coordinates, so attractions "
            f"cannot be researched. Research error: {exc}"
        ) from exc
    emit(
        "geocode",
        {"place": request.destination},
        {"lat": lat, "lon": lon, "display_name": display},
    )

    # 2. Attractions - required (real OSM data).
    try:
        radius = 25.0 if request.days <= 5 else 40.0
        places = research.find_attractions(
            lat, lon, radius_km=radius, destination=request.destination
        )
        emit(
            "find_attractions",
            {"lat": lat, "lon": lon, "radius_km": radius},
            {"count": len(places)},
        )
    except research.ResearchError as exc:
        emit("find_attractions", {"lat": lat, "lon": lon}, None, str(exc))
        raise ToolError(
            "OpenStreetMap attraction search failed, so the destination cannot be "
            f"researched right now. Research error: {exc}"
        ) from exc

    # 3. Climate - optional; degrade to a neutral seasonal score.
    try:
        climate = _climate_dict(lat, lon, request.month)
        emit("monthly_climate", {"month": request.month}, climate)
    except research.ResearchError as exc:
        emit("monthly_climate", {"month": request.month}, None, str(exc))
        climate = {}
        warnings.append(
            f"Climate data unavailable ({exc}); seasonal suitability is an assumption."
        )
        notes.append("Season suitability could not be measured; a neutral score was used.")

    season = evaluate_seasonal_suitability(request.month, climate)
    if season.verdict == "poor":
        warnings.append(
            f"{request.month} is a poor season at {request.destination}: {season.reason}"
        )

    attractions = build_attractions(places, request.preferences)

    # Outdoor spots are down-weighted when the season is bad.
    for attraction in attractions:
        if season.verdict in ("poor", "fair") and attraction.category in ("beach", "viewpoint"):
            attraction.seasonal_note = (
                f"Outdoor spot; {season.verdict} season in {request.month}."
            )
            attraction.relevance = round(max(0.05, attraction.relevance - 0.2), 3)

    selected, rejected = select_attractions(attractions)
    clusters = group_attractions_by_distance(selected, max_cluster_km=8.0)

    # Enough sightseeing days to cover the clusters, never more than the trip.
    hours_needed = sum(a.duration_hours for a in selected)
    sightseeing_days = min(
        request.days, max(1, round(hours_needed / HOURS_PER_SIGHTSEEING_DAY))
    )

    emit(
        "group_attractions_by_distance",
        {"count": len(selected), "max_cluster_km": 8.0},
        {"clusters": len(clusters), "sightseeing_days": sightseeing_days},
    )

    return {
        "centre": {"lat": lat, "lon": lon, "display_name": display},
        "season": season,
        "attractions": selected,
        "rejected": rejected,
        "clusters": clusters,
        "sightseeing_days": sightseeing_days,
        "warnings": warnings,
        "notes": notes,
        "sources": [
            "OpenStreetMap / Overpass API (attractions, coordinates)",
            "Open-Meteo historical archive (climate)",
        ],
    }
