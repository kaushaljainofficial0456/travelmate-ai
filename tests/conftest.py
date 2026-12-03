"""
Shared test fixtures.

The agent workflow touches the network through `tools.research`. Tests replace
those functions with deterministic but *realistic shaped* data, so the graph,
the tools and the maths all run for real while the suite stays offline and fast.
"""

from __future__ import annotations

import pytest

from config import Settings
from tools import destination_tools, research, transport_tools

FAKE_CENTRE = {"lat": 15.2993, "lon": 74.1240}


def fake_attractions(lat: float, lon: float, radius_km: float = 25.0, limit: int = 40, destination=None):
    """Ten researched-looking attractions spread over ~5 km."""
    base = destination or "Destination"
    specs = [
        (f"{base} Beach", {"natural": "beach"}, 0.010, 0.010),
        (f"{base} Museum", {"tourism": "museum"}, 0.015, 0.020),
        (f"{base} Fort", {"historic": "fort"}, 0.020, 0.005),
        (f"{base} Viewpoint", {"tourism": "viewpoint"}, 0.005, 0.020),
        (f"{base} Park", {"leisure": "park"}, 0.030, 0.030),
        (f"Old {base} Temple", {"amenity": "place_of_worship"}, 0.012, 0.008),
        (f"{base} Market", {"amenity": "marketplace"}, 0.018, 0.012),
        (f"{base} Zoo", {"tourism": "zoo"}, 0.050, 0.050),
        (f"North {base} Beach", {"natural": "beach"}, 0.020, 0.025),
        (f"{base} Waterfall", {"waterway": "waterfall"}, 0.040, 0.040),
    ]
    return [
        {
            "name": name,
            "lat": lat + dlat,
            "lon": lon + dlon,
            "tags": tags,
            "distance_km": round((dlat**2 + dlon**2) ** 0.5 * 111, 2),
        }
        for name, tags, dlat, dlon in specs[:limit]
    ]


def fake_hotels(lat: float, lon: float, radius_km: float = 8.0, limit: int = 30, destination=None):
    base = destination or "Destination"
    specs = [
        (f"{base} Budget Guest House", "guest_house", 0.004),
        (f"{base} Comfort Hotel", "hotel", 0.006),
        (f"{base} Beach Resort", "resort", 0.008),
        (f"{base} Backpacker Hostel", "hostel", 0.003),
        (f"{base} Riverside Apartment", "apartment", 0.010),
        (f"Grand {base}", "hotel", 0.012),
    ]
    return [
        {
            "name": name,
            "lat": lat + offset,
            "lon": lon + offset,
            "kind": kind,
            "stars": None,
            "distance_km": round(offset * 111, 2),
        }
        for name, kind, offset in specs[:limit]
    ]


def fake_climate(lat: float, lon: float, month: str):
    if month in ("June", "July", "August", "September"):
        return {
            "month": month,
            "avg_temp_max_c": 28.0,
            "avg_temp_min_c": 23.0,
            "avg_rain_mm_per_day": 12.0,
            "sample_days": 600,
            "years_covered": "2020-2024",
        }
    return {
        "month": month,
        "avg_temp_max_c": 29.0,
        "avg_temp_min_c": 21.0,
        "avg_rain_mm_per_day": 0.4,
        "sample_days": 600,
        "years_covered": "2020-2024",
    }


@pytest.fixture
def offline_network(monkeypatch):
    """Replace public APIs with deterministic data and clear the geocode caches."""
    monkeypatch.setattr(
        research,
        "geocode",
        lambda place: {
            "name": place,
            "display_name": place,
            "lat": FAKE_CENTRE["lat"],
            "lon": FAKE_CENTRE["lon"],
            "source": "test fixture",
        },
    )
    monkeypatch.setattr(research, "find_attractions", fake_attractions)
    monkeypatch.setattr(research, "find_hotels", fake_hotels)
    monkeypatch.setattr(research, "monthly_climate", fake_climate)
    monkeypatch.setattr(
        research,
        "driving_route",
        lambda lat1, lon1, lat2, lon2: {"distance_km": 600.0, "duration_hours": 9.0},
    )
    destination_tools.clear_caches()
    transport_tools.clear_caches()
    yield
    destination_tools.clear_caches()
    transport_tools.clear_caches()


def make_settings(**overrides) -> Settings:
    """Settings object for tests, independent of any local .env file."""
    values = dict(
        gemini_api_key="",
        gemini_model="gemini-2.5-flash",
        llm_temperature=0.2,
        max_optimization_cycles=3,
        max_agent_retries=2,
        http_timeout_seconds=5,
        user_agent="travelmate-ai-tests",
        tavily_api_key="",
    )
    values.update(overrides)
    return Settings(**values)
