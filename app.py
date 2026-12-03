"""
app.py - Streamlit web page for TravelMate AI.
Run:  streamlit run app.py
"""

import streamlit as st

from agents import build_graph
from tools import MONTHS

st.set_page_config(page_title="TravelMate AI", page_icon="🧭", layout="wide")
st.title("🧭 TravelMate AI")
st.caption("Multi-agent travel planner: Destination, Transport, Hotel, Budget and "
           "Itinerary agents working together with LangGraph, using free real data "
           "(OpenStreetMap, Wikipedia, Open-Meteo).")

# ------------------------------------------------------------------ form
with st.form("trip"):
    c1, c2, c3 = st.columns(3)
    origin = c1.text_input("From", "Bengaluru")
    destination = c1.text_input("To", "Goa")
    month = c1.selectbox("Month", MONTHS, index=11)
    people = c2.number_input("People", 1, 20, 4)
    budget = c2.number_input("Total budget (Rs)", 1000, 10_000_000, 40000, step=5000)
    days = c2.number_input("Days", 1, 15, 4)
    rooms = c3.number_input("Rooms", 1, 10, 2)
    interests = c3.multiselect("Interests", ["beach", "nature", "history", "culture",
                                             "food", "adventure", "shopping",
                                             "nightlife", "religious", "photography"],
                               default=["beach", "food"])
    go = st.form_submit_button("Plan my trip", type="primary")

if go:
    if rooms * 4 < people:
        st.warning("Too few rooms - at most 4 people can share one room.")
        st.stop()
    trip = {"origin": origin.strip(), "destination": destination.strip(),
            "people": int(people), "budget": int(budget), "month": month,
            "days": int(days), "rooms": int(rooms), "interests": interests, "log": []}
    try:
        with st.status("Agents are planning your trip...", expanded=True) as status:
            result = dict(trip)
            # stream() gives us the output of each agent as soon as it finishes
            for step in build_graph().stream(trip):
                for agent, update in step.items():
                    for line in update.get("log", []):
                        st.write("✅ " + line)
                    update = {k: v for k, v in update.items() if k != "log"}
                    result.update(update)
            status.update(label="Planning finished", state="complete", expanded=False)
        st.session_state.result = result
    except Exception as e:
        st.error(f"Something went wrong: {e}")

# --------------------------------------------------------------- results
r = st.session_state.get("result")
if r:
    info = r["dest_info"]
    if r["fits_budget"]:
        st.success(f"Trip cost Rs {r['total']:,} — fits your budget of Rs {r['budget']:,} "
                   f"(Rs {r['budget'] - r['total']:,} left).")
    else:
        st.warning(f"Cheapest possible plan costs Rs {r['total']:,}, which is "
                   f"Rs {r['total'] - r['budget']:,} more than your budget.")

    t1, t2, t3, t4 = st.tabs(["Overview", "Itinerary", "Transport & Hotel", "Budget"])

    with t1:
        st.subheader(f"{r['origin']} → {r['destination']}")
        st.write(info["about"])
        w = r.get("weather")
        if w:
            a, b, c = st.columns(3)
            a.metric("Day temperature", f"{w['max_temp']} °C")
            b.metric("Night temperature", f"{w['min_temp']} °C")
            c.metric("Rainy days", f"{w['rainy_days']}")
            st.caption(f"Real weather of {r['month']} last year (Open-Meteo).")
        st.markdown("**Attractions**")
        st.dataframe([{"Place": x["name"], "Type": x["type"], "Hours": x["hours"],
                       "Entry (Rs/person, approx)": x["entry_fee_inr"],
                       "About": x["why"]}
                      for x in info["attractions"]], hide_index=True)

    with t2:
        for d in r["itinerary"]["days"]:
            st.markdown(f"#### Day {d['day']}: {d['title']}")
            for s in d["plan"]:
                st.write("• " + s)
        if r["itinerary"]["left_out"]:
            st.caption("Not enough days for: " + ", ".join(r["itinerary"]["left_out"]))
        if r["itinerary"].get("tips"):
            st.markdown("#### Tips")
            for tip in r["itinerary"]["tips"]:
                st.write("💡 " + tip)

    with t3:
        st.markdown(f"Road distance: about **{r['distance_km']} km** · Nearest station: "
                    f"{info['station'] or 'none'} · Nearest airport: {info['airport'] or 'none'}")
        st.dataframe([{"Mode": o["mode"], "Return cost (Rs)": o["cost"],
                       "Hours (one way)": o["hours"],
                       "Chosen": "✅" if o["mode"] == r["transport"]["mode"] else ""}
                      for o in r["transport_options"]], hide_index=True)
        h = r["hotel"]
        st.markdown(f"**Stay:** {h['level']} level — {h['rooms']} room(s) × "
                    f"{h['nights']} night(s) × Rs {h['rate']:,} = **Rs {h['cost']:,}**")
        if h["suggestions"]:
            st.write("Real hotels near the attractions (OpenStreetMap): "
                     + ", ".join(h["suggestions"]))

    with t4:
        rows = [{"Item": k, "Cost (Rs)": round(v)} for k, v in r["costs"].items()]
        rows.append({"Item": "TOTAL", "Cost (Rs)": r["total"]})
        st.dataframe(rows, hide_index=True)
        st.caption(f"Per person: Rs {r['total'] // r['people']:,}. All prices are "
                   "estimates, not live bookings.")

    # simple text file download
    text = f"TravelMate AI plan: {r['origin']} to {r['destination']} ({r['month']})\n\n"
    for d in r["itinerary"]["days"]:
        text += f"Day {d['day']}: {d['title']}\n" + "".join(f"  - {s}\n" for s in d["plan"])
    text += "\nBudget:\n" + "".join(f"  {k}: Rs {round(v):,}\n" for k, v in r["costs"].items())
    text += f"  TOTAL: Rs {r['total']:,}\n"
    st.download_button("Download plan (.txt)", text, file_name="trip_plan.txt")
