"""
agents.py - the AI agents and the LangGraph workflow that connects them.

Flow:
    destination -> transport -> hotel -> budget --(fits)--> itinerary -> END
                       ^          ^        |
                       |__________|________| (over budget: re-plan cheaper)

Every agent is a normal Python function: it reads the shared state, uses its
own tools (see tools.py) to make a decision, and returns only the keys it
wants to change. The agents find the facts with tools; Generative AI
(Gemini) only writes text from those facts, so the numbers stay correct.
"""

import math
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, StateGraph

import tools


class TripState(TypedDict, total=False):
    # ---- user input
    origin: str
    destination: str
    people: int
    budget: int
    month: str
    days: int
    rooms: int
    interests: list
    # ---- filled by the agents
    dest_info: dict          # destination agent
    dest_coords: tuple
    weather: dict
    distance_km: float       # transport agent
    transport: dict
    transport_options: list
    cheapest_transport: bool
    level: str               # comfort level: Budget / Standard / Premium
    hotel: dict              # hotel agent
    costs: dict              # budget agent
    total: int
    fits_budget: bool
    rounds: int
    itinerary: dict          # itinerary agent
    log: Annotated[list, operator.add]   # every agent adds lines to this list


# ------------------------------------------------------------------ agent 1
def destination_agent(state):
    """Finds the place on the map, checks the weather, finds real attractions
    on Wikipedia and checks if there is a railway station / airport nearby."""
    dest = state["destination"]
    lat, lon, _ = tools.get_location(dest)
    weather = tools.get_weather(lat, lon, state["month"])

    count = min(max(3, (state["days"] - 1) * 3), 12)   # about 3 places per day
    attractions = tools.wiki_attractions(dest, lat, lon, state["interests"], count)
    if not attractions:
        raise ValueError(f"No tourist places found for '{dest}'. Try a bigger city "
                         "or check the spelling.")

    stations = tools.find_nearby("railway station", lat, lon, km=30)
    airports = [a for a in tools.find_nearby("airport", lat, lon, km=60)
                if "airport" in a.lower()]   # ignore small airstrips

    about, photo = tools.wiki_about(dest)
    info = {"about": about, "photo": photo, "attractions": attractions,
            "station": stations[0] if stations else None,
            "airport": airports[0] if airports else None}
    return {"dest_info": info, "weather": weather, "dest_coords": (lat, lon),
            "log": [f"Destination agent: found {dest} on the map, checked "
                    f"{state['month']} weather, picked {len(attractions)} attractions "
                    f"from Wikipedia. Station: {info['station'] or 'none nearby'}, "
                    f"airport: {info['airport'] or 'none nearby'}."]}


# ------------------------------------------------------------------ agent 2
def transport_agent(state):
    """Calculates the distance and the cost of every travel mode, then picks one."""
    lat1, lon1, _ = tools.get_location(state["origin"])
    lat2, lon2 = state["dest_coords"]
    straight = tools.distance_km(lat1, lon1, lat2, lon2)
    info = state["dest_info"]
    road_km, options = tools.transport_options(
        straight, state["people"],
        has_train=info["station"] is not None,
        has_airport=info["airport"] is not None)

    if state.get("cheapest_transport"):
        choice = min(options, key=lambda o: o["cost"])
        reason = "cheapest option (asked by the budget agent)"
    else:
        # fastest option that uses at most 35% of the total budget
        affordable = [o for o in options if o["cost"] <= 0.35 * state["budget"]]
        if affordable:
            choice = min(affordable, key=lambda o: o["hours"])
            reason = "fastest option within 35% of the budget"
        else:
            choice = min(options, key=lambda o: o["cost"])
            reason = "cheapest option (no option fits 35% of the budget)"

    return {"distance_km": road_km, "transport_options": options, "transport": choice,
            "log": [f"Transport agent: distance about {road_km} km. Chose "
                    f"{choice['mode']} (Rs {choice['cost']:,.0f} return) - {reason}."]}


# ------------------------------------------------------------------ agent 3
def hotel_agent(state):
    """Chooses the comfort level, prices the rooms and finds real hotels
    near the attractions on OpenStreetMap."""
    level = state.get("level") or tools.starting_level(
        state["budget"], state["people"], state["days"])
    nights = max(state["days"] - 1, 1)
    cost = tools.hotel_cost(level, state["rooms"], nights)

    old = state.get("hotel") or {}
    if old:                                # hotels were already searched
        names = old["suggestions"]
    else:
        # search near the middle of all attractions, so travel each day is short
        places = state["dest_info"]["attractions"]
        mid_lat = sum(p["lat"] for p in places) / len(places)
        mid_lon = sum(p["lon"] for p in places) / len(places)
        names = tools.find_nearby("hotel", mid_lat, mid_lon, km=8, limit=5)[:3]

    hotel = {"level": level, "rate": tools.HOTEL_RATE[level], "nights": nights,
             "rooms": state["rooms"], "cost": cost, "suggestions": names}
    return {"level": level, "hotel": hotel,
            "log": [f"Hotel agent: {level} stay, {state['rooms']} room(s) x {nights} "
                    f"night(s) x Rs {tools.HOTEL_RATE[level]:,} = Rs {cost:,}."]}


# ------------------------------------------------------------------ agent 4
def budget_agent(state):
    """Adds up every cost. If the trip is over budget it asks the other
    agents to re-plan cheaper (cheaper transport first, then cheaper level)."""
    p, d, level = state["people"], state["days"], state["level"]
    entry = sum(a["entry_fee_inr"] for a in state["dest_info"]["attractions"])
    costs = {
        "Transport": state["transport"]["cost"],
        "Hotel": state["hotel"]["cost"],
        "Food": tools.FOOD_RATE[level] * p * d,
        "Local travel": tools.LOCAL_TRAVEL[level] * math.ceil(p / 4) * d,
        "Entry tickets": entry * p,
    }
    costs["Emergency (5%)"] = round(0.05 * sum(costs.values()))
    total = round(sum(costs.values()))
    update = {"costs": costs, "total": total, "fits_budget": total <= state["budget"],
              "rounds": state.get("rounds", 0) + 1}

    if total <= state["budget"]:
        update["log"] = [f"Budget agent: total Rs {total:,} fits the budget "
                         f"of Rs {state['budget']:,}."]
        return update

    # over budget -> decide what to make cheaper
    cheapest = min(o["cost"] for o in state["transport_options"])
    msg = f"Budget agent: total Rs {total:,} is over the budget of Rs {state['budget']:,}. "
    if state["transport"]["cost"] > cheapest:
        update["cheapest_transport"] = True
        msg += "Asking transport agent for the cheapest option."
    elif LEVEL_DOWN.get(level):
        update["level"] = LEVEL_DOWN[level]
        msg += f"Asking hotel agent to switch from {level} to {LEVEL_DOWN[level]}."
    else:
        msg += "Nothing cheaper is possible - showing the cheapest plan."
    update["log"] = [msg]
    return update


LEVEL_DOWN = {"Premium": "Standard", "Standard": "Budget"}


def after_budget(state):
    """Conditional edge: where to go after the budget agent."""
    if state["fits_budget"] or state["rounds"] >= 4:
        return "itinerary"
    if state.get("cheapest_transport") and state["transport"]["cost"] > min(
            o["cost"] for o in state["transport_options"]):
        return "transport"
    if state["level"] != state["hotel"]["level"]:
        return "hotel"
    return "itinerary"   # nothing left to reduce


# ------------------------------------------------------------------ agent 5
def itinerary_agent(state):
    """Orders the places by distance (nearby places on the same day), splits
    them over the days and writes tips from the weather."""
    lat, lon = state["dest_coords"]
    route = tools.order_by_distance(state["dest_info"]["attractions"], lat, lon)
    days = state["days"]

    # fill each day with up to 7 hours of sightseeing (3 hours on the travel
    # days). Go through the route nearest-first and take every place that
    # still fits in today's hours.
    left = list(route)
    plan = []
    for day in range(1, days + 1):
        limit = 3 if day in (1, days) else 7
        today, hours = [], 0
        for p in list(left):
            if hours + p["hours"] <= limit:
                today.append(p)
                hours += p["hours"]
                left.remove(p)
        steps = [f"Visit {p['name']} (~{p['hours']} h)" for p in today]
        if not steps:
            steps = ["Free time: explore local markets and food"]
        if day == 1:
            steps.insert(0, f"Travel from {state['origin']} by "
                            f"{state['transport']['mode']} and check in")
        if day == days:
            steps.append(f"Check out and travel back to {state['origin']}")
        title = " & ".join(p["name"] for p in today[:2]) or "Relax"
        plan.append({"day": day, "title": title, "plan": steps})
    left_out = [p["name"] for p in left]

    # tips made from simple rules on the real weather data
    tips = ["Book train/flight tickets early, prices rise close to the date."]
    w = state.get("weather")
    if w and w["max_temp"] >= 32:
        tips.append("It gets hot - carry water, a cap and sunscreen.")
    if w and w["min_temp"] <= 10:
        tips.append("Nights are cold - pack warm clothes.")
    if w and w["rainy_days"] >= 5:
        tips.append("Rain is likely - carry an umbrella and keep a spare day.")

    # GENERATIVE AI: Gemini writes a friendly trip story. It gets ONLY the
    # facts found by the agents (grounding), so it cannot invent prices.
    facts = {"from": state["origin"], "to": state["destination"],
             "month": state["month"], "people": state["people"],
             "transport": state["transport"], "hotel_level": state["level"],
             "total_cost_rs": state["total"], "budget_rs": state["budget"],
             "weather": w, "days": plan}
    try:
        story = tools.ask_gemini(
            "You are a friendly travel writer. Using ONLY these facts, write JSON "
            '{"summary": "3-4 exciting sentences about the trip", '
            '"day_notes": ["one short sentence per day describing the experience"], '
            '"tips": ["3 practical tips for this trip"]}. '
            f"Do not invent prices or new places. Facts: {facts}")
        tips += story.get("tips", [])[:3]
        source = "Gemini wrote the trip story"
    except Exception:
        # no Gemini: a simple template summary instead
        story = {"summary": (f"A {days}-day {state['level'].lower()} trip from "
                             f"{state['origin']} to {state['destination']} in "
                             f"{state['month']} by {state['transport']['mode']}, "
                             f"visiting {len(route) - len(left_out)} places for "
                             f"Rs {state['total']:,} in total."),
                 "day_notes": []}
        source = "template summary (Gemini not connected)"

    return {"itinerary": {"days": plan, "tips": tips, "left_out": left_out,
                          "story": story},
            "log": [f"Itinerary agent: {days}-day plan ready, places grouped by "
                    f"distance; {source}."]}


# --------------------------------------------------------------- the graph
def build_graph():
    g = StateGraph(TripState)
    g.add_node("destination", destination_agent)
    g.add_node("transport", transport_agent)
    g.add_node("hotel", hotel_agent)
    g.add_node("budget", budget_agent)
    g.add_node("itinerary", itinerary_agent)

    g.set_entry_point("destination")
    g.add_edge("destination", "transport")
    g.add_edge("transport", "hotel")
    g.add_edge("hotel", "budget")
    g.add_conditional_edges("budget", after_budget,
                            {"transport": "transport", "hotel": "hotel",
                             "itinerary": "itinerary"})
    g.add_edge("itinerary", END)
    return g.compile()
