"""
Geographic helpers.

These are pure functions (no network), so they are cheap to unit test and are
reused by three agents.
"""

from __future__ import annotations

import math

EARTH_RADIUS_KM = 6371.0088

# Road is never a straight line. 1.25 is a documented planning factor, used
# only when a real routing service is unavailable.
ROAD_DETOUR_FACTOR = 1.25


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two WGS84 points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def centroid(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Average latitude/longitude of a set of points (good enough at city scale)."""
    if not points:
        raise ValueError("centroid needs at least one point")
    lat = sum(p[0] for p in points) / len(points)
    lon = sum(p[1] for p in points) / len(points)
    return lat, lon


def estimated_road_km(straight_km: float) -> float:
    """Convert a straight-line distance into a conservative road-distance guess."""
    return round(straight_km * ROAD_DETOUR_FACTOR, 1)


def walking_minutes(distance_km: float, speed_kmph: float = 4.5) -> float:
    """Walking time for a short hop, in minutes."""
    return round(distance_km / speed_kmph * 60, 0)
