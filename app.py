"""
app.py - Streamlit web page for TravelMate AI.
Run:  streamlit run app.py
"""

import streamlit as st

from agents import build_graph
from tools import MONTHS

st.set_page_config(page_title="TravelMate AI", page_icon="🧭", layout="wide",
                   initial_sidebar_state="expanded")

# a little CSS for the header banner and the photo cards
st.markdown("""
<style>
.hero {padding: 28px 32px; border-radius: 18px; color: white; margin-bottom: 18px;
       background: linear-gradient(120deg, #0f766e, #2563eb 60%, #7c3aed);}
.hero h1 {margin: 0; font-size: 2.4rem; color: white;}
.hero p {margin: 6px 0 0; font-size: 1.05rem; opacity: .9;}
.place img {width: 100%; height: 170px; object-fit: cover; border-radius: 12px;}
.noimg {height: 170px; border-radius: 12px; background: #e2e8f0; display: flex;
        align-items: center; justify-content: center; font-size: 3rem;}
.tag {display: inline-block; padding: 2px 10px; border-radius: 20px; font-size: .8rem;
      background: #dbeafe; color: #1e40af; margin-right: 4px;}
</style>
""", unsafe_allow_html=True)

AGENT_ICONS = {"Destination": "🗺️", "Transport": "🚆", "Hotel": "🏨",
               "Budget": "💰", "Itinerary": "📅"}

# ------------------------------------------------------------ sidebar form
with st.sidebar:
    st.header("🧳 Trip details")
    with st.form("trip"):
        origin = st.text_input("From", "Mumbai")
        destination = st.text_input("To", "Agra")
        month = st.selectbox("Month", MONTHS, index=11)
        c1, c2 = st.columns(2)
        people = c1.number_input("People", 1, 20, 4)
        rooms = c2.number_input("Rooms", 1, 10, 2)
        days = c1.number_input("Days", 1, 15, 4)
        budget = c2.number_input("Budget (Rs)", 1000, 10_000_000, 50000, step=5000)
        interests = st.multiselect("Interests", ["beach", "nature", "history", "culture",
                                                 "food", "adventure", "shopping",
                                                 "nightlife", "religious", "photography"],
                                   default=["history", "culture"])
        go = st.form_submit_button("✨ Plan my trip", type="primary", width="stretch")
    st.caption("Data: OpenStreetMap · Wikipedia · Open-Meteo. Prices are estimates.")

# ------------------------------------------------------------ run the agents
if go:
    if rooms * 4 < people:
        st.sidebar.error("Too few rooms - at most 4 people can share one room.")
        st.stop()
    trip = {"origin": origin.strip(), "destination": destination.strip(),
            "people": int(people), "budget": int(budget), "month": month,
            "days": int(days), "rooms": int(rooms), "interests": interests, "log": []}
    try:
        with st.status("🤖 Agents are planning your trip...", expanded=True) as status:
            result = dict(trip)
            # stream() gives us the output of each agent as soon as it finishes
            for step in build_graph().stream(trip):
                for agent, update in step.items():
                    new_lines = update.get("log", [])
                    for line in new_lines:
                        st.write(AGENT_ICONS[line.split()[0]] + " " + line)
                    result.update({k: v for k, v in update.items() if k != "log"})
                    result["log"] = result["log"] + new_lines
            status.update(label="✅ Planning finished", state="complete", expanded=False)
        st.session_state.result = result
    except Exception as e:
        st.error(f"Something went wrong: {e}")

r = st.session_state.get("result")

# ------------------------------------------------------------ home screen
if not r:
    st.markdown('<div class="hero"><h1>🧭 TravelMate AI</h1><p>Five AI agents plan '
                'your trip together - places, transport, hotel, budget and a '
                'day-wise plan.</p></div>', unsafe_allow_html=True)
    st.subheader("How the agents work together")
    jobs = ["Finds real places, weather, station & airport",
            "Compares train, bus, cab and flight costs",
            "Picks comfort level and real nearby hotels",
            "Checks the total and asks others to re-plan cheaper",
            "Groups nearby places into days"]
    for col, (name, icon), job in zip(st.columns(5), AGENT_ICONS.items(), jobs):
        with col.container(border=True):
            st.markdown(f"### {icon}\n**{name} agent**")
            st.caption(job)
    st.info("👈 Fill in the trip details on the left and press **Plan my trip**.")
    st.stop()

# ------------------------------------------------------------ results
info, w = r["dest_info"], r.get("weather")

left, right = st.columns([3, 2])
with left:
    st.markdown(f'<div class="hero"><h1>{r["origin"]} → {r["destination"]}</h1>'
                f'<p>{r["days"]} days · {r["people"]} travellers · {r["month"]} · '
                f'{r["level"]} comfort</p></div>', unsafe_allow_html=True)
    st.write(info["about"])
with right:
    if info.get("photo"):
        st.image(info["photo"], width="stretch")

used = r["total"] / r["budget"]
if r["fits_budget"]:
    st.success(f"✅ Trip fits your budget - Rs {r['budget'] - r['total']:,} left over.")
else:
    st.warning(f"⚠️ Cheapest possible plan is Rs {r['total'] - r['budget']:,} over budget.")
st.progress(min(used, 1.0), text=f"Budget used: {used:.0%}")

m1, m2, m3, m4 = st.columns(4)
m1.metric("💰 Total cost", f"Rs {r['total']:,}", f"of Rs {r['budget']:,}",
          delta_color="off", delta_arrow="off", border=True)
m2.metric("👤 Per person", f"Rs {r['total'] // r['people']:,}",
          f"{r['level']} comfort", delta_color="off", delta_arrow="off", border=True)
m3.metric("🛣️ Distance", f"{r['distance_km']:,} km", "by " + r["transport"]["mode"],
          delta_color="off", delta_arrow="off", border=True)
if w:
    m4.metric("🌡️ Day temperature", f"{w['max_temp']:.0f} °C",
              f"nights {w['min_temp']:.0f} °C · {w['rainy_days']} rainy days",
              delta_color="off", delta_arrow="off", border=True)

tabs = st.tabs(["📍 Places", "📅 Itinerary", "🚆 Transport & Stay",
                "💰 Budget", "🤖 Agent decisions"])

with tabs[0]:
    cols = st.columns(3)
    for i, p in enumerate(info["attractions"]):
        with cols[i % 3].container(border=True):
            img = (f'<img src="{p["image"]}">' if p.get("image")
                   else '<div class="noimg">🏞️</div>')
            st.markdown(f'<div class="place">{img}</div>', unsafe_allow_html=True)
            st.markdown(f"**[{p['name']}]({p['link']})**")
            st.markdown(f'<span class="tag">{p["type"]}</span>'
                        f'<span class="tag">⏱ {p["hours"]} h</span>'
                        f'<span class="tag">🎟 Rs {p["entry_fee_inr"]}</span>',
                        unsafe_allow_html=True)
            st.caption(p["why"])
    st.subheader("Map")
    st.map({"lat": [p["lat"] for p in info["attractions"]],
            "lon": [p["lon"] for p in info["attractions"]]}, size=300, color="#2563eb")

with tabs[1]:
    for d in r["itinerary"]["days"]:
        with st.container(border=True):
            st.markdown(f"#### Day {d['day']} · {d['title']}")
            for s in d["plan"]:
                st.markdown("- " + s)
    if r["itinerary"]["left_out"]:
        st.caption("Not enough days for: " + ", ".join(r["itinerary"]["left_out"]))
    st.info("**Tips**\n\n" + "\n".join("- " + t for t in r["itinerary"]["tips"]))

with tabs[2]:
    a, b = st.columns(2)
    with a.container(border=True):
        st.markdown("#### 🚆 Transport")
        st.caption(f"Station: {info['station'] or 'none nearby'} · "
                   f"Airport: {info['airport'] or 'none nearby'}")
        st.bar_chart({"Mode": [o["mode"] for o in r["transport_options"]],
                      "Return cost (Rs)": [o["cost"] for o in r["transport_options"]]},
                     x="Mode", y="Return cost (Rs)", height=220)
        st.dataframe([{"Mode": ("✅ " if o["mode"] == r["transport"]["mode"] else "")
                       + o["mode"], "Return cost (Rs)": f"{o['cost']:,.0f}",
                       "Hours one way": o["hours"]}
                      for o in r["transport_options"]], hide_index=True)
    with b.container(border=True):
        h = r["hotel"]
        st.markdown(f"#### 🏨 {h['level']} stay")
        st.metric("Hotel total", f"Rs {h['cost']:,}",
                  f"{h['rooms']} room × {h['nights']} night × Rs {h['rate']:,}",
                  delta_color="off", delta_arrow="off")
        if h["suggestions"]:
            st.markdown("**Real hotels near the places** (OpenStreetMap)")
            for name in h["suggestions"]:
                st.markdown(f"- 🏨 {name}")

with tabs[3]:
    a, b = st.columns([3, 2])
    a.bar_chart({"Item": list(r["costs"]), "Cost (Rs)": list(r["costs"].values())},
                x="Item", y="Cost (Rs)", horizontal=True, height=300)
    rows = [{"Item": k, "Cost (Rs)": f"{round(v):,}"} for k, v in r["costs"].items()]
    rows.append({"Item": "TOTAL", "Cost (Rs)": f"{r['total']:,}"})
    b.dataframe(rows, hide_index=True, width="stretch")

    # simple text file of the whole plan
    text = f"TravelMate AI plan: {r['origin']} to {r['destination']} ({r['month']})\n\n"
    for d in r["itinerary"]["days"]:
        text += f"Day {d['day']}: {d['title']}\n" + "".join(f"  - {s}\n" for s in d["plan"])
    text += "\nBudget:\n" + "".join(f"  {k}: Rs {round(v):,}\n" for k, v in r["costs"].items())
    text += f"  TOTAL: Rs {r['total']:,}\n"
    b.download_button("⬇️ Download plan (.txt)", text, file_name="trip_plan.txt")

with tabs[4]:
    st.caption("Every step the agents took, in order (LangGraph workflow).")
    for i, line in enumerate(r["log"], 1):
        st.markdown(f"**{i}.** {AGENT_ICONS[line.split()[0]]} {line}")
