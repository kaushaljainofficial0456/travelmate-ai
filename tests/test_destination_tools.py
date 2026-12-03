"""Destination tool maths: distance, scoring, seasonality, clustering."""

from __future__ import annotations

from models.schemas import Attraction
from tools.destination_tools import (
    classify_category,
    estimate_entry_fee,
    estimate_visiting_duration,
    evaluate_seasonal_suitability,
    group_attractions_by_distance,
    score_attraction_relevance,
    select_attractions,
)
from tools.geo import centroid, haversine_km


def attraction(name: str, lat: float, lon: float, category: str = "attraction", relevance: float = 0.5) -> Attraction:
    return Attraction(
        name=name,
        category=category,
        lat=lat,
        lon=lon,
        duration_hours=2.0,
        entry_fee_inr=100.0,
        relevance=relevance,
    )


def test_haversine_matches_a_known_city_pair() -> None:
    # Bengaluru -> Chennai is about 291 km straight line.
    distance = haversine_km(12.9716, 77.5946, 13.0827, 80.2707)
    assert 285 <= distance <= 295


def test_centroid_of_two_points() -> None:
    assert centroid([(10.0, 20.0), (12.0, 22.0)]) == (11.0, 21.0)


def test_category_classification_from_osm_tags() -> None:
    assert classify_category({"natural": "beach"}) == "beach"
    assert classify_category({"historic": "fort"}) == "fort"
    assert classify_category({"tourism": "museum"}) == "museum"
    assert classify_category({"leisure": "park"}) == "park"


def test_visiting_duration_follows_the_rule_table() -> None:
    assert estimate_visiting_duration("zoo") == 3.5
    assert estimate_visiting_duration("unknown-category") == 2.0


def test_entry_fee_respects_the_free_tag() -> None:
    assert estimate_entry_fee("museum", {"fee": "no"}) == 0
    assert estimate_entry_fee("museum", {}) == 250


def test_relevance_rewards_matching_interests() -> None:
    beach = score_attraction_relevance("Baga Beach", "beach", {"natural": "beach"}, ["beach"])
    museum = score_attraction_relevance("State Museum", "museum", {"tourism": "museum"}, ["beach"])
    assert beach > museum
    assert 0 <= museum <= 1


def test_relevance_is_neutral_without_preferences() -> None:
    assert score_attraction_relevance("Anything", "attraction", {}, []) == 0.5


def test_plural_preferences_still_match() -> None:
    beach = score_attraction_relevance("Baga Beach", "beach", {"natural": "beach"}, ["beaches"])
    assert beach > 0.5


def test_season_scoring_good_weather_vs_monsoon() -> None:
    good = evaluate_seasonal_suitability(
        "December", {"avg_temp_max_c": 29.0, "avg_temp_min_c": 21.0, "avg_rain_mm_per_day": 0.4}
    )
    bad = evaluate_seasonal_suitability(
        "July", {"avg_temp_max_c": 15.0, "avg_temp_min_c": 8.0, "avg_rain_mm_per_day": 14.0}
    )
    assert good.verdict == "excellent" and good.score >= 80
    assert bad.verdict == "poor" and bad.score < 40
    assert good.score > bad.score


def test_season_without_data_is_an_assumption() -> None:
    season = evaluate_seasonal_suitability("May", {})
    assert season.data_quality.value == "assumption"
    assert season.verdict in ("fair", "poor")


def test_clustering_keeps_nearby_places_together() -> None:
    nearby = [
        attraction("A", 15.3000, 74.1000),
        attraction("B", 15.3050, 74.1050),
        attraction("C", 16.5000, 75.5000),  # ~150 km away
    ]
    clusters = group_attractions_by_distance(nearby, max_cluster_km=8.0)
    assert len(clusters) == 2
    sizes = sorted(len(c.attractions) for c in clusters)
    assert sizes == [1, 2]


def test_cluster_hours_are_summed() -> None:
    clusters = group_attractions_by_distance([attraction("A", 15.30, 74.10)], max_cluster_km=8.0)
    assert clusters[0].total_hours == 2.0


def test_selection_caps_total_and_variety() -> None:
    candidates = [
        attraction(f"Beach {i}", 15.30 + i * 0.001, 74.10, "beach", relevance=0.4)
        for i in range(6)
    ] + [
        attraction(f"Museum {i}", 15.30 + i * 0.001, 74.11, "museum", relevance=0.4)
        for i in range(3)
    ]
    kept, rejected = select_attractions(candidates, max_attractions=10, max_per_category=2)
    assert sum(1 for a in kept if a.category == "beach") == 2
    assert len(rejected) == 5


def test_selection_always_keeps_something() -> None:
    kept, _ = select_attractions([attraction("Lonely", 15.3, 74.1, relevance=0.0)], minimum_relevance=0.9)
    assert len(kept) == 1
