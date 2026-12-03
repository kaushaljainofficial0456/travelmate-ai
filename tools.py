"""
tools.py - plain Python helper functions ("tools") used by the agents.

- get_location()      : place name -> latitude/longitude    (OpenStreetMap)
- find_nearby()       : stations / airports / hotels nearby (OpenStreetMap)
- get_weather()       : average weather of a month          (Open-Meteo)
- wiki_attractions()  : real tourist places                 (Wikipedia)
- wiki_about()        : short description of the place     (Wikipedia)
- distance_km(), order_by_distance() : simple geography maths
- transport_options(), hotel_cost() ...: cost formulas
- ask_gemini()        : Generative AI (Google Gemini) - understands the user's
                        words, writes the trip story and answers chat questions
All data tools are free and need no API key. Gemini is optional.
"""

import json
import math
import os
import re
import time
from datetime import date

import requests
from dotenv import load_dotenv

load_dotenv()

HEADERS = {"User-Agent": "TravelMate-AI/1.0 (student project) python-requests"}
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


def find_nearby(what, lat, lon, km, limit=3):
    """Search OpenStreetMap for e.g. 'railway station' or 'hotel' inside a
    square of +-km around a point. Returns a list of names."""
    d = km / 111  # 1 degree is about 111 km
    time.sleep(1)  # OpenStreetMap allows 1 request per second
    try:
        r = requests.get("https://nominatim.openstreetmap.org/search", params={
            "q": what, "format": "json", "limit": limit, "bounded": 1,
            "viewbox": f"{lon - d},{lat + d},{lon + d},{lat - d}"},
            headers=HEADERS, timeout=15)
        return [x["name"] for x in r.json() if len(x.get("name", "")) > 5]
    except Exception:
        return []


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


# --------------------------------------------- Wikipedia (no-Gemini backup)
# words to search for each interest
INTEREST_WORDS = {
    "beach": ["beach"], "nature": ["lake", "falls", "valley"],
    "history": ["fort", "palace", "tomb"], "culture": ["museum", "temple"],
    "food": ["market"], "adventure": ["trek", "pass", "peak"],
    "shopping": ["market", "bazaar"], "nightlife": ["beach"],
    "religious": ["temple", "church", "mosque"], "photography": ["lake", "fort"],
}
# a Wikipedia page counts as an attraction if its title/description has one of these
PLACE_WORDS = ["mosque", "temple", "church", "tomb", "mausoleum", "garden",
               "museum", "beach", "lake", "falls", "waterfall", "valley", "peak",
               "pass", "trek", "sanctuary", "national park", "cave", "market",
               "bazaar", "monument", "memorial", "gate", "fort", "palace", "mahal"]
# typical Indian entry ticket (Rs per person) and hours needed, by type of place
ENTRY_FEE = {"fort": 50, "palace": 100, "tomb": 30, "mausoleum": 50, "mahal": 50,
             "museum": 50, "monument": 30, "memorial": 20, "cave": 40,
             "sanctuary": 100, "national park": 150, "garden": 20}
HOURS = {"fort": 2, "palace": 2, "mausoleum": 3, "mahal": 2, "museum": 2, "beach": 3, "valley": 4, "pass": 5,
         "peak": 5, "trek": 5, "sanctuary": 3, "national park": 4, "market": 2,
         "bazaar": 2}
SKIP = ["list of", "station", "district", "school", "college", "university",
        "hospital", "festival", "railway", "airport", "road", "resort", "hotel",
        "jail", "stadium", "constituency"]


def wiki_pages(params):
    """Run one Wikipedia API query and return the list of pages."""
    params.update({"action": "query", "format": "json", "formatversion": 2})
    for attempt in range(3):
        time.sleep(1 + 2 * attempt)  # Wikipedia blocks very fast requests (HTTP 429)
        try:
            r = requests.get("https://en.wikipedia.org/w/api.php", params=params,
                             headers=HEADERS, timeout=15)
            if r.status_code == 200:
                return r.json().get("query", {}).get("pages", [])
        except Exception:
            pass
    return []


def wiki_attractions(dest, lat, lon, interests, count):
    """Real attractions from Wikipedia:
    1) famous pages within 10 km of the destination centre
    2) searches like 'fort Agra', 'beach Goa' based on the user's interests
    Keep only places within 60 km (or, if a page has no coordinates, whose
    description names the destination, e.g. "Beach in Goa, India").
    Longer Wikipedia article = more famous place."""
    info = {"prop": "coordinates|description|info|pageimages", "pithumbsize": 400,
            "pilimit": 50}
    searches = [{"generator": "geosearch", "ggscoord": f"{lat}|{lon}",
                 "ggsradius": 10000, "ggslimit": 50, **info}]
    words = []
    for i in interests or ["history", "culture", "nature"]:
        words += [w for w in INTEREST_WORDS.get(i, []) if w not in words]
    for w in words[:4]:
        searches.append({"generator": "search", "gsrsearch": f"{w} {dest}",
                         "gsrlimit": 20, **info})

    found = {}
    for params in searches:
        for p in wiki_pages(params):
            title, desc, c = p["title"], p.get("description", ""), p.get("coordinates")
            text = (title + " " + desc).lower()
            kind = next((w for w in PLACE_WORDS if w in text), None)
            if not kind or any(s in title.lower() for s in SKIP):
                continue
            if c:
                p_lat, p_lon = c[0]["lat"], c[0]["lon"]
                if distance_km(lat, lon, p_lat, p_lon) > 60:
                    continue
            elif dest.lower() in desc.lower():
                p_lat, p_lon = lat, lon   # no coordinates: use destination centre
            else:
                continue
            found[title] = {"name": title, "type": kind,
                            "entry_fee_inr": ENTRY_FEE.get(kind, 0),
                            "hours": HOURS.get(kind, 1.5),
                            "why": desc or "From Wikipedia",
                            "lat": p_lat, "lon": p_lon, "size": p["length"],
                            "image": p.get("thumbnail", {}).get("source"),
                            "link": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")}
    best = sorted(found.values(), key=lambda a: a["size"], reverse=True)[:count]
    for a in best:
        del a["size"]
    return best


def wiki_about(dest):
    """First 3 sentences + main photo of the best-matching Wikipedia article."""
    pages = wiki_pages({"generator": "search", "gsrsearch": dest, "gsrlimit": 1,
                        "prop": "extracts|pageimages", "exintro": 1, "explaintext": 1,
                        "exsentences": 3, "pithumbsize": 1200})
    if not pages:
        return "", None
    text = re.sub(r"\s*\([^)]*\)", "", pages[0].get("extract", ""))  # drop (...) parts
    return text, pages[0].get("thumbnail", {}).get("source")


def order_by_distance(places, lat, lon):
    """Nearest-neighbour route: start at (lat, lon), always go to the closest
    place not visited yet. Places next to each other end up on the same day."""
    left, route = list(places), []
    while left:
        nxt = min(left, key=lambda p: distance_km(lat, lon, p["lat"], p["lon"]))
        route.append(nxt)
        left.remove(nxt)
        lat, lon = nxt["lat"], nxt["lon"]
    return route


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


# ------------------------------------------------------------- Gemini (GenAI)
def gemini_ready():
    """True if a Gemini API key is set (in .env or typed in the sidebar)."""
    return bool(os.getenv("GEMINI_API_KEY"))


def ask_gemini(prompt, as_json=True):
    """Send a prompt to Google Gemini (generative AI).
    as_json=True  -> answer is parsed into a Python dict/list
    as_json=False -> answer is plain text"""
    from google import genai

    if not gemini_ready():
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to the .env file.")
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    model = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
    config = {"temperature": 0.4}
    if as_json:
        config["response_mime_type"] = "application/json"
    reply = client.models.generate_content(model=model, contents=prompt, config=config)
    return json.loads(reply.text) if as_json else reply.text.strip()
