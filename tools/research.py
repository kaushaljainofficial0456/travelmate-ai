"""
Real research clients built on free public APIs (no paid key required).

Sources actually used, and why:

* **Photon (komoot) - OpenStreetMap data.** Place geocoding *and* POI discovery.
  It indexes OSM and lets us query by name with a location bias, returning real
  OSM objects with their `osm_key`/`osm_value` tags and coordinates. The
  Overpass API was removed as the primary source because the public instances
  were persistently over capacity (HTTP 502 / broken mirrors), which made the
  whole workflow unreliable.
* **Nominatim (OpenStreetMap)** - first-choice geocoder. It may rate-limit or
  block hosts, so Photon is used automatically when it fails.
* **Open-Meteo historical archive** - measured temperature and rainfall for the
  requested month over the last five years.
* **OSRM public demo server** - real road distance and driving time.
* **Tavily** - *optional* web search, only used when a key is configured.

Every function raises `ResearchError` on failure so callers can degrade
gracefully: one unavailable source must never kill the whole workflow.
"""

from __future__ import annotations

from typing import Any

import requests

from config import get_settings
from models.schemas import MONTHS
from tools.geo import haversine_km

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
PHOTON_URL = "https://photon.komoot.io/api/"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OSRM_ROUTE_URL = "https://router.project-osrm.org/route/v1/driving"
TAVILY_URL = "https://api.tavily.com/search"

# Queries used to discover POIs through the OSM index, and the OSM tag each
# query is expected to produce. Keeping the tag lets us classify what we found
# instead of trusting the search text.
ATTRACTION_QUERIES: tuple[tuple[str, str, str], ...] = (
    ("beach", "natural", "beach"),
    ("museum", "tourism", "museum"),
    ("fort", "historic", "fort"),
    ("temple", "amenity", "place_of_worship"),
    ("viewpoint", "tourism", "viewpoint"),
    ("park", "leisure", "park"),
    ("waterfall", "waterway", "waterfall"),
    ("market", "amenity", "marketplace"),
    ("tourist attraction", "tourism", "attraction"),
)

# OSM sometimes stores a category word as the object's only name. Those hits are
# useless in an itinerary, so they are dropped.
GENERIC_NAMES = {
    "tourist",
    "tourist attraction",
    "attraction",
    "beach",
    "museum",
    "temple",
    "park",
    "viewpoint",
    "hotel",
    "resort",
    "guest house",
    "hostel",
    "apartment",
}

STAY_QUERIES: tuple[str, ...] = ("hotel", "resort", "guest house", "hostel")
STAY_KINDS = {"hotel", "resort", "guest_house", "hostel", "apartment"}


class ResearchError(RuntimeError):
    """A public data source could not be reached or returned unusable data."""


def _headers() -> dict[str, str]:
    return {"User-Agent": get_settings().user_agent}


def _get_json(url: str, params: dict[str, Any], timeout: int | None = None) -> Any:
    settings = get_settings()
    try:
        response = requests.get(
            url,
            params=params,
            timeout=timeout or settings.http_timeout_seconds,
            headers=_headers(),
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise ResearchError(f"request to {url} failed: {exc}") from exc
    except ValueError as exc:  # response was not JSON
        raise ResearchError(f"{url} returned non-JSON content") from exc


# --------------------------------------------------------------------------- #
# Geocoding
# --------------------------------------------------------------------------- #


def _geocode_nominatim(place: str) -> dict[str, Any]:
    payload = _get_json(
        NOMINATIM_URL,
        {"q": place, "format": "jsonv2", "limit": 1, "addressdetails": 0},
    )
    if not payload:
        raise ResearchError(f"could not find a location named {place!r}")
    item = payload[0]
    return {
        "name": place,
        "display_name": item.get("display_name", place),
        "lat": float(item["lat"]),
        "lon": float(item["lon"]),
        "source": "OpenStreetMap Nominatim",
    }


def _geocode_photon(place: str) -> dict[str, Any]:
    payload = _get_json(
        PHOTON_URL,
        {"q": place, "limit": 1, "lang": "en"},
        timeout=get_settings().http_timeout_seconds,
    )
    features = payload.get("features") or []
    if not features:
        raise ResearchError(f"could not find a location named {place!r}")
    properties = features[0].get("properties") or {}
    geometry = features[0].get("geometry") or {}
    if geometry.get("type") != "Point":
        raise ResearchError(f"Photon returned no coordinates for {place!r}")
    lon, lat = geometry["coordinates"][:2]
    parts = [
        properties.get("name"),
        properties.get("city") or properties.get("state"),
        properties.get("country"),
    ]
    return {
        "name": place,
        "display_name": ", ".join(str(p) for p in parts if p),
        "lat": float(lat),
        "lon": float(lon),
        "source": "OpenStreetMap via Photon",
    }


def geocode(place: str) -> dict[str, Any]:
    """Resolve a place name to coordinates, trying faster sources as needed."""
    errors = []
    for geocoder in (_geocode_nominatim, _geocode_photon):
        try:
            return geocoder(place)
        except (ResearchError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"{geocoder.__name__}: {exc}")
    raise ResearchError("; ".join(errors))


# --------------------------------------------------------------------------- #
# POI discovery (OpenStreetMap data via Photon)
# --------------------------------------------------------------------------- #


def _photon_features(query: str, lat: float, lon: float, limit: int = 12) -> list[dict[str, Any]]:
    payload = _get_json(
        PHOTON_URL,
        {"q": query, "lat": lat, "lon": lon, "limit": limit, "lang": "en"},
    )
    return payload.get("features") or []


def _feature_to_place(feature: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a Photon feature into our internal place dict."""
    properties = feature.get("properties") or {}
    geometry = feature.get("geometry") or {}
    if geometry.get("type") != "Point" or not properties.get("name"):
        return None
    lon, lat = geometry["coordinates"][:2]
    tags: dict[str, str] = {}
    if properties.get("osm_key") and properties.get("osm_value"):
        tags[str(properties["osm_key"])] = str(properties["osm_value"])
    return {
        "name": str(properties["name"]),
        "lat": float(lat),
        "lon": float(lon),
        "tags": tags,
        "osm_type": properties.get("osm_type"),
        "osm_id": properties.get("osm_id"),
    }


# OSM keys that describe a place a traveller would visit. Used to reject
# street furniture and businesses that happen to match a query word.
POI_KEYS = {"tourism", "historic", "natural", "leisure", "amenity", "waterway"}


def _looks_like_poi(tags: dict[str, str], name: str, query: str, key: str, value: str) -> bool:
    """Decide whether a search hit is really the kind of place we asked for."""
    if tags.get(key) == value:
        return True
    if value == "attraction" and tags.get("tourism") in {"attraction", "zoo", "artwork"}:
        return True
    word = query.split()[0].lower()
    return any(k in tags for k in POI_KEYS) and word in name.lower()


def find_attractions(
    lat: float,
    lon: float,
    radius_km: float = 25.0,
    limit: int = 40,
    destination: str | None = None,
) -> list[dict[str, Any]]:
    """Discover real attractions around a destination from OpenStreetMap data.

    Each category is searched separately (so a destination does not end up with
    ten beaches and no forts) and the destination name is included in the query,
    which matters for regions: searching "beach" near a state centroid misses
    the coast, whereas "beach Goa" finds it. Results are de-duplicated by name
    and sorted by distance from the reference point.
    """
    collected: dict[str, dict[str, Any]] = {}
    category_counts: dict[str, int] = {}
    failures = 0
    place_word = f" {destination}" if destination else ""
    # Cap how many entries one category can contribute, otherwise a place with
    # dozens of markets or waterfalls returns a one-note list.
    per_category_cap = 4

    for query, key, value in ATTRACTION_QUERIES:
        try:
            features = _photon_features(f"{query}{place_word}", lat, lon, limit=15)
        except ResearchError:
            failures += 1
            continue

        for feature in features:
            place = _feature_to_place(feature)
            if place is None:
                continue
            if place["name"].strip().lower() in GENERIC_NAMES or len(place["name"].strip()) < 4:
                continue
            # A hotel/resort is somewhere to sleep, not somewhere to visit.
            if place["tags"].get("tourism") in STAY_KINDS:
                continue
            if not _looks_like_poi(place["tags"], place["name"], query, key, value):
                continue
            distance = haversine_km(lat, lon, place["lat"], place["lon"])
            # Generous ceiling: a region's attractions can sit far from its centroid.
            if distance > max(radius_km * 3, 60.0):
                continue
            category_key = f"{key}:{value}"
            if category_counts.get(category_key, 0) >= per_category_cap:
                continue
            if place["name"].strip().lower() in collected:
                continue
            place["distance_km"] = round(distance, 2)
            collected[place["name"].strip().lower()] = place
            category_counts[category_key] = category_counts.get(category_key, 0) + 1

    if not collected:
        raise ResearchError(
            "no attractions could be found for this area"
            + (f" ({failures} category searches failed)" if failures else "")
        )

    places = sorted(collected.values(), key=lambda p: p["distance_km"])
    return places[:limit]


def find_hotels(
    lat: float,
    lon: float,
    radius_km: float = 8.0,
    limit: int = 30,
    destination: str | None = None,
) -> list[dict[str, Any]]:
    """Discover real accommodation listings (names, kinds, coordinates) from OSM.

    OSM holds no room prices, so only the property and its location are
    researched facts here; pricing is a separate documented model.
    """
    collected: dict[str, dict[str, Any]] = {}
    failures = 0
    place_word = f" {destination}" if destination else ""

    for query in STAY_QUERIES:
        try:
            features = _photon_features(f"{query}{place_word}", lat, lon, limit=15)
        except ResearchError:
            failures += 1
            continue

        for feature in features:
            place = _feature_to_place(feature)
            if place is None:
                continue
            if place["name"].strip().lower() in GENERIC_NAMES or len(place["name"].strip()) < 4:
                continue
            kind = place["tags"].get("tourism", "")
            if kind not in STAY_KINDS:
                continue
            distance = haversine_km(lat, lon, place["lat"], place["lon"])
            if distance > max(radius_km * 2, 20.0):
                continue
            collected.setdefault(
                place["name"].strip().lower(),
                {
                    "name": place["name"],
                    "lat": place["lat"],
                    "lon": place["lon"],
                    "kind": kind,
                    "stars": None,
                    "distance_km": round(distance, 2),
                },
            )

    if not collected:
        raise ResearchError(
            "no accommodation could be found for this area"
            + (f" ({failures} searches failed)" if failures else "")
        )

    stays = sorted(collected.values(), key=lambda s: s["distance_km"])
    return stays[:limit]


# --------------------------------------------------------------------------- #
# Climate
# --------------------------------------------------------------------------- #


def monthly_climate(lat: float, lon: float, month: str) -> dict[str, float | int | str | None]:
    """Observed climate for a month, averaged over the last five complete years.

    Uses Open-Meteo's free historical archive (real measurements, no key).
    """
    month_index = MONTHS.index(month) + 1
    end_year = 2024
    start_year = end_year - 4
    payload = _get_json(
        OPEN_METEO_ARCHIVE_URL,
        {
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "start_date": f"{start_year}-01-01",
            "end_date": f"{end_year}-12-31",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "auto",
        },
        timeout=get_settings().http_timeout_seconds + 20,
    )
    daily = payload.get("daily") or {}
    times = daily.get("time") or []
    t_max = daily.get("temperature_2m_max") or []
    t_min = daily.get("temperature_2m_min") or []
    rain = daily.get("precipitation_sum") or []

    maxes: list[float] = []
    mins: list[float] = []
    rains: list[float] = []
    for index, day in enumerate(times):
        if not day or int(day[5:7]) != month_index:
            continue
        if index < len(t_max) and t_max[index] is not None:
            maxes.append(float(t_max[index]))
        if index < len(t_min) and t_min[index] is not None:
            mins.append(float(t_min[index]))
        if index < len(rain) and rain[index] is not None:
            rains.append(float(rain[index]))

    if not maxes or not mins:
        raise ResearchError("Open-Meteo returned no usable climate data for that month")

    return {
        "month": month,
        "avg_temp_max_c": round(sum(maxes) / len(maxes), 1),
        "avg_temp_min_c": round(sum(mins) / len(mins), 1),
        "avg_rain_mm_per_day": round(sum(rains) / len(rains), 2) if rains else None,
        "sample_days": len(maxes),
        "years_covered": f"{start_year}-{end_year}",
        "source": "Open-Meteo historical archive",
    }


# --------------------------------------------------------------------------- #
# Routing
# --------------------------------------------------------------------------- #


def driving_route(lat1: float, lon1: float, lat2: float, lon2: float) -> dict[str, float]:
    """Real road distance (km) and driving time (hours) via the OSRM demo server."""
    url = f"{OSRM_ROUTE_URL}/{lon1:.5f},{lat1:.5f};{lon2:.5f},{lat2:.5f}"
    payload = _get_json(url, {"overview": "false", "alternatives": "false"})
    routes = payload.get("routes") or []
    if not routes:
        raise ResearchError("OSRM returned no route")
    route = routes[0]
    return {
        "distance_km": round(float(route["distance"]) / 1000.0, 1),
        "duration_hours": round(float(route["duration"]) / 3600.0, 2),
    }


# --------------------------------------------------------------------------- #
# Optional web search
# --------------------------------------------------------------------------- #


def web_search(query: str, max_results: int = 3) -> list[dict[str, str]]:
    """Optional Tavily search. Raises when no key is configured."""
    settings = get_settings()
    if not settings.tavily_api_key:
        raise ResearchError("web search is disabled: TAVILY_API_KEY is not set")
    try:
        response = requests.post(
            TAVILY_URL,
            json={
                "api_key": settings.tavily_api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "basic",
            },
            timeout=settings.http_timeout_seconds,
            headers=_headers(),
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise ResearchError(f"web search failed: {exc}") from exc
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
        }
        for item in payload.get("results", [])
    ]
