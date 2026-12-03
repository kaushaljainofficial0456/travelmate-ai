"""
agents.py - the four AI agents and the LangGraph workflow that connects them.

Flow:
    destination -> transport -> hotel -> budget --(fits)--> itinerary -> END
                       ^          ^        |
                       |__________|________| (over budget: re-plan cheaper)

Every agent is a normal Python function: it reads the shared state and
returns only the keys it wants to change.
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
    distance_km: float
    transport: dict          # transport agent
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
    """Finds the place on the map, checks the weather and asks Gemini for
    the best attractions that match the traveller's interests."""
    lat, lon, full_name = tools.get_location(state["destination"])
    weather = tools.get_weather(lat, lon, state["month"])

    count = min(max(3, (state["days"] - 1) * 3), 12)
    weather_text = (f"Last year in {state['month']} it was {weather['min_temp']}-"
                    f"{weather['max_temp']} C with {weather['rain_mm']} mm rain."
                    if weather else "")
    prompt = f"""You are a travel expert. Destination: {state['destination']} ({full_name}).
Travel month: {state['month']}. {weather_text}
Traveller interests: {', '.join(state['interests']) or 'general sightseeing'}.

Return JSON with these keys:
"about": 2-3 sentences about the destination and whether {state['month']} is a good time to visit,
"attractions": list of exactly {count} REAL, well-known tourist places in or near
   {state['destination']} (within about 60 km), best matches to the interests first.
   Each item: {{"name": str, "type": str, "entry_fee_inr": number per person (0 if free),
   "hours": number of hours needed, "why": one short sentence}},
"stay_area": best area/locality in {state['destination']} to stay for these attractions,
"has_railway_station": true if a railway station is within 30 km of {state['destination']},
"has_airport": true if an airport is within 60 km of {state['destination']}."""
    info = tools.ask_gemini(prompt)

    return {"dest_info": info, "weather": weather,
            "dest_coords": (lat, lon),
            "log": [f"Destination agent: found {state['destination']} on the map, "
                    f"checked {state['month']} weather and picked "
                    f"{len(info['attractions'])} attractions."]}


# ------------------------------------------------------------------ agent 2
def transport_agent(state):
    """Calculates the distance and the cost of every travel mode, then picks one."""
    lat1, lon1, _ = tools.get_location(state["origin"])
    lat2, lon2 = state["dest_coords"]
    straight = tools.distance_km(lat1, lon1, lat2, lon2)
    info = state["dest_info"]
    road_km, options = tools.transport_options(
        straight, state["people"],
        has_train=info.get("has_railway_station", True),
        has_airport=info.get("has_airport", True))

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
    """Prices the rooms for the current comfort level and asks Gemini for
    real hotel names of that level in the recommended area."""
    level = state.get("level") or tools.starting_level(
        state["budget"], state["people"], state["days"])
    nights = max(state["days"] - 1, 1)
    cost = tools.hotel_cost(level, state["rooms"], nights)

    old = state.get("hotel") or {}
    if old.get("level") == level:          # nothing changed, no need to ask again
        names = old["suggestions"]
    else:
        area = state["dest_info"].get("stay_area", state["destination"])
        try:
            names = tools.ask_gemini(
                f"Suggest 3 real {level.lower()} hotels or homestays in {area}, "
                f"{state['destination']} costing around Rs {tools.HOTEL_RATE[level]} "
                f"per room per night. Return a JSON list of hotel names only.")
        except Exception:
            names = []

    hotel = {"level": level, "rate": tools.HOTEL_RATE[level], "nights": nights,
             "rooms": state["rooms"], "cost": cost, "suggestions": names[:3],
             "area": state["dest_info"].get("stay_area", "")}
    return {"level": level, "hotel": hotel,
            "log": [f"Hotel agent: {level} stay, {state['rooms']} room(s) x {nights} "
                    f"night(s) x Rs {tools.HOTEL_RATE[level]:,} = Rs {cost:,}."]}


# ------------------------------------------------------------------ agent 4
def budget_agent(state):
    """Adds up every cost. If the trip is over budget it asks the other
    agents to re-plan cheaper (cheaper transport first, then cheaper level)."""
    p, d, level = state["people"], state["days"], state["level"]
    entry = sum(a.get("entry_fee_inr", 0) or 0 for a in state["dest_info"]["attractions"])
    costs = {
        "Transport": state["transport"]["cost"],
        "Hotel": state["hotel"]["cost"],
        "Food": tools.FOOD_RATE[level] * p * d,
        "Local travel": tools.LOCAL_TRAVEL[level] * math.ceil(p / 4) * d,
        "Entry tickets": entry * p,
    }
    costs["Emergency (5%)"] = round(0.05 * sum(costs.values()))
    total = round(sum(costs.values()))
    rounds = state.get("rounds", 0)
    update = {"costs": costs, "total": total, "fits_budget": total <= state["budget"],
              "rounds": rounds + 1}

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


# ------------------------------------------------------------- final step
def itinerary_agent(state):
    """Asks Gemini to arrange the attractions into a day-wise plan."""
    places = [a["name"] for a in state["dest_info"]["attractions"]]
    prompt = f"""Make a {state['days']}-day itinerary for {state['people']} people visiting
{state['destination']} from {state['origin']} by {state['transport']['mode']}
({state['transport']['hours']} hours one way), staying in {state['hotel']['area']}.
Day 1 starts with arrival, the last day ends with the return journey.
Use ONLY these places and group nearby places on the same day: {places}.
Return JSON: {{"days": [{{"day": 1, "title": str, "plan": [list of short steps]}}],
"tips": [3 short practical tips for {state['month']}]}}"""
    try:
        plan = tools.ask_gemini(prompt)
    except Exception:
        # simple backup: 3 places per day
        plan = {"days": [{"day": i + 1, "title": f"Day {i + 1}",
                          "plan": places[i * 3:(i + 1) * 3] or ["Free time / travel"]}
                         for i in range(state["days"])], "tips": []}
    return {"itinerary": plan, "log": ["Itinerary agent: day-wise plan ready."]}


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
