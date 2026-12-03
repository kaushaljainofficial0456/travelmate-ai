"""
tools.py - plain Python helper functions ("tools") used by the agents.

- get_location()  : place name -> latitude/longitude  (OpenStreetMap, free)
- get_weather()   : average weather of a month        (Open-Meteo, free)
- distance_km()   : straight-line distance between two points
- transport_options() / hotel_cost() / budget totals : simple cost formulas
- ask_gemini()    : sends a prompt to Google Gemini and returns JSON
"""

import json
import math
import os
from datetime import date

import requests
from dotenv import load_dotenv

load_dotenv()

HEADERS = {"User-Agent": "TravelMate-AI college project"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


# ---------------------------------------------------------------- location
def get_location(place):
    """Return (lat, lon, full_name) of a place using OpenStreetMap."""
    url = "https://nominatim.openstreetmap.org/search"
    try:
        r = requests.get(url, params={"q": place, "format": "json", "limit": 1},
                         headers=HEADERS, timeout=15)
        data = r.json()
        if data:
            return float(data[0]["lat"]), float(data[0]["lon"]), data[0]["display_name"]
    except Exception:
        pass
    # backup service (also OpenStreetMap data)
    r = requests.get("https://photon.komoot.io/api/", params={"q": place, "limit": 1},
                     headers=HEADERS, timeout=15)
    features = r.json().get("features", [])
    if not features:
        raise ValueError(f"Could not find the place '{place}'. Please check the spelling.")
    lon, lat = features[0]["geometry"]["coordinates"]
    return lat, lon, features[0]["properties"].get("name", place)


def distance_km(lat1, lon1, lat2, lon2):
    """Straight-line distance on Earth (Haversine formula)."""
    R = 6371  # Earth radius in km
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


# ----------------------------------------------------------------- weather
def get_weather(lat, lon, month):
    """Average max/min temperature and total rain of that month last year."""
    m = MONTHS.index(month) + 1
    year = date.today().year - 1
    end_day = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
    try:
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
            "latitude": lat, "longitude": lon,
            "start_date": f"{year}-{m:02d}-01", "end_date": f"{year}-{m:02d}-{end_day}",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "auto"}, timeout=20)
        d = r.json()["daily"]
        tmax = [t for t in d["temperature_2m_max"] if t is not None]
        tmin = [t for t in d["temperature_2m_min"] if t is not None]
        rain = [x for x in d["precipitation_sum"] if x is not None]
        return {"max_temp": round(sum(tmax) / len(tmax), 1),
                "min_temp": round(sum(tmin) / len(tmin), 1),
                "rain_mm": round(sum(rain)),
                "rainy_days": sum(1 for x in rain if x > 2)}
    except Exception:
        return None  # weather is extra info, the plan still works without it


# --------------------------------------------------------------- transport
def transport_options(straight_km, people, has_train=True, has_airport=True):
    """Round-trip cost and one-way hours for each travel mode.
    Rates are approximate Indian prices (2025):
      train 3AC  ~ Rs 1.5 per km per person
      AC bus     ~ Rs 2 per km per person
      cab        ~ Rs 14 per km per car (1 car for every 4 people)
      flight     ~ Rs 2500 + Rs 2.5 per km per person (Rs 5 per km if very long / abroad)
    """
    road_km = straight_km * 1.25  # roads are not straight, ~25% longer
    cars = math.ceil(people / 4)
    options = []
    if road_km <= 3000 and has_train:
        options.append({"mode": "Train", "cost": 2 * people * max(300, 1.5 * road_km),
                        "hours": road_km / 55})
    if road_km <= 1200:
        options.append({"mode": "Bus", "cost": 2 * people * max(300, 2 * road_km),
                        "hours": road_km / 50})
    if road_km <= 800:
        options.append({"mode": "Cab", "cost": 2 * cars * 14 * road_km,
                        "hours": road_km / 55})
    if straight_km >= 300 and has_airport:
        fare = 2500 + 2.5 * straight_km if straight_km < 3000 else 5 * straight_km
        options.append({"mode": "Flight", "cost": 2 * people * fare,
                        "hours": straight_km / 700 + 3})  # +3 h for airport time
    if not options:  # no train/bus/flight possible: go by cab
        options.append({"mode": "Cab", "cost": 2 * cars * max(500, 14 * road_km),
                        "hours": max(0.5, road_km / 40)})
    for o in options:
        o["cost"] = round(o["cost"], -1)
        o["hours"] = round(o["hours"], 1)
    return round(road_km), options


# ------------------------------------------------------------- hotel/budget
# Comfort level decides hotel rate (per room per night), food (per person per
# day) and local travel (per group per day).
LEVELS = ["Budget", "Standard", "Premium"]
HOTEL_RATE = {"Budget": 1500, "Standard": 3500, "Premium": 7000}
FOOD_RATE = {"Budget": 600, "Standard": 1200, "Premium": 2500}
LOCAL_TRAVEL = {"Budget": 800, "Standard": 1500, "Premium": 3000}


def starting_level(budget, people, days):
    """Pick the comfort level from the money available per person per day."""
    per_day = budget / (people * days)
    if per_day >= 6000:
        return "Premium"
    if per_day >= 3000:
        return "Standard"
    return "Budget"


def hotel_cost(level, rooms, nights):
    return HOTEL_RATE[level] * rooms * nights


# ------------------------------------------------------------------ Gemini
def ask_gemini(prompt):
    """Send a prompt to Gemini and return the answer as a Python dict/list."""
    from google import genai

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to the .env file.")
    client = genai.Client(api_key=key)
    model = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
    reply = client.models.generate_content(
        model=model, contents=prompt,
        config={"response_mime_type": "application/json", "temperature": 0.3})
    return json.loads(reply.text)
