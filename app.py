"""
app.py - Streamlit web page for TravelMate AI.
Run:  streamlit run app.py
"""

import os

import streamlit as st

import tools
from agents import build_graph
from tools import MONTHS

st.set_page_config(page_title="TravelMate AI", page_icon="🧭", layout="wide",
                   initial_sidebar_state="expanded")

# a little CSS for the header banner, badges, AI story box and photo cards
st.markdown("""
<style>
.hero {padding: 28px 32px; border-radius: 18px; color: white; margin-bottom: 18px;
       background: linear-gradient(120deg, #0f766e, #2563eb 60%, #7c3aed);}
.hero h1 {margin: 0; font-size: 2.4rem; color: white;}
.hero p {margin: 6px 0 0; font-size: 1.05rem; opacity: .9;}
.badge {display: inline-block; padding: 3px 12px; border-radius: 20px; font-size: .8rem;
        background: rgba(255,255,255,.2); margin: 10px 6px 0 0;}
.story {padding: 18px 22px; border-radius: 14px; margin: 8px 0 16px;
        border: 1px solid #a78bfa; background: rgba(124,58,237,.12);}
.place img {width: 100%; height: 170px; object-fit: cover; border-radius: 12px;}
.noimg {height: 170px; border-radius: 12px; background: #e2e8f0; display: flex;
        align-items: center; justify-content: center; font-size: 3rem;}
.tag {display: inline-block; padding: 2px 10px; border-radius: 20px; font-size: .8rem;
      background: #dbeafe; color: #1e40af; margin-right: 4px;}
</style>
""", unsafe_allow_html=True)

AGENT_ICONS = {"Destination": "🗺️", "Transport": "🚆", "Hotel": "🏨",
               "Budget": "💰", "Itinerary": "📅"}
INTERESTS = ["beach", "nature", "history", "culture", "food", "adventure",
             "shopping", "nightlife", "religious", "photography"]

# default form values (kept in session_state so the AI can fill them)
for k, v in {"origin": "Mumbai", "destination": "Agra", "month": "December",
             "people": 4, "rooms": 2, "days": 4, "budget": 50000,
             "interests": ["history", "culture"]}.items():
    st.session_state.setdefault(k, v)


def understand_request(text):
    """GENERATIVE AI: turn the user's own words into the form fields."""
    data = tools.ask_gemini(
        "Extract the trip details from this request as JSON with keys origin, "
        "destination, month (full English month name), people, rooms, days, "
        f"budget (rupees, number), interests (only from {INTERESTS}). "
        f"Use null for anything not mentioned. Request: {text}")
    if data.get("origin"):
        st.session_state.origin = data["origin"]
    if data.get("destination"):
        st.session_state.destination = data["destination"]
    if data.get("month") in MONTHS:
        st.session_state.month = data["month"]
    for key, low, high in [("people", 1, 20), ("rooms", 1, 10), ("days", 1, 15),
                           ("budget", 1000, 10_000_000)]:
        if data.get(key):
            st.session_state[key] = min(max(int(data[key]), low), high)
    if data.get("interests"):
        st.session_state.interests = [i for i in data["interests"] if i in INTERESTS]


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    key = st.text_input("🔑 Gemini API key (optional)", type="password",
                        help="Free key: aistudio.google.com/apikey. Or put it in .env")
    if key:
        os.environ["GEMINI_API_KEY"] = key
    if tools.gemini_ready():
        st.success("✨ Generative AI connected (Gemini)")
    else:
        st.caption("⚪ Offline mode: agents still plan with real data; "
                   "AI writing and chat are off.")

    st.header("✨ Describe your trip")
    request = st.text_area("In your own words", height=90,
                           placeholder="e.g. 4 friends from Pune to Goa for 5 days in "
                                       "January, budget 60k, we love beaches and food")
    if st.button("🪄 Fill the form with AI", width="stretch",
                 disabled=not tools.gemini_ready()):
        try:
            understand_request(request)
            st.toast("Form filled from your description ✨")
        except Exception as e:
            st.error(f"AI could not read that: {e}")

    st.header("🧳 Trip details")
    with st.form("trip"):
        origin = st.text_input("From", key="origin")
        destination = st.text_input("To", key="destination")
        month = st.selectbox("Month", MONTHS, key="month")
        c1, c2 = st.columns(2)
        people = c1.number_input("People", 1, 20, key="people")
        rooms = c2.number_input("Rooms", 1, 10, key="rooms")
        days = c1.number_input("Days", 1, 15, key="days")
        budget = c2.number_input("Budget (Rs)", 1000, 10_000_000, step=5000, key="budget")
        interests = st.multiselect("Interests", INTERESTS, key="interests")
        go = st.form_submit_button("🚀 Run the agents", type="primary", width="stretch")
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
        st.session_state.chat = []          # new plan -> new chat
    except Exception as e:
        st.error(f"Something went wrong: {e}")

r = st.session_state.get("result")
BADGES = ('<span class="badge">🧠 Agentic AI</span><span class="badge">✨ Generative AI'
          '</span><span class="badge">🔗 LangGraph</span><span class="badge">🛠️ Tool '
          'calling</span><span class="badge">🌍 Real data</span>')

# ------------------------------------------------------------ home screen
if not r:
    st.markdown('<div class="hero"><h1>🧭 TravelMate AI</h1><p>A multi-agent travel '
                'planner: five AI agents research, cost, optimise and plan your trip, '
                'and Generative AI explains it.</p>' + BADGES + '</div>',
                unsafe_allow_html=True)
    st.subheader("How the agents work together")
    jobs = ["Finds real places, weather, station & airport",
            "Compares train, bus, cab and flight costs",
            "Picks comfort level and real nearby hotels",
            "Checks the total and asks others to re-plan cheaper",
            "Groups places into days, AI writes the story"]
    for col, (name, icon), job in zip(st.columns(5), AGENT_ICONS.items(), jobs):
        with col.container(border=True):
            st.markdown(f"### {icon}\n**{name} agent**")
            st.caption(job)
    st.info("👈 Describe your trip in words (AI fills the form) or fill the form, "
            "then press **Run the agents**.")
    st.stop()

# ------------------------------------------------------------ results
info, w, story = r["dest_info"], r.get("weather"), r["itinerary"]["story"]

left, right = st.columns([3, 2])
with left:
    st.markdown(f'<div class="hero"><h1>{r["origin"]} → {r["destination"]}</h1>'
                f'<p>{r["days"]} days · {r["people"]} travellers · {r["month"]} · '
                f'{r["level"]} comfort</p>{BADGES}</div>', unsafe_allow_html=True)
    st.write(info["about"])
with right:
    if info.get("photo"):
        st.image(info["photo"], width="stretch")

label = "✨ AI trip story (Gemini)" if story.get("day_notes") else "📝 Trip summary"
st.markdown(f'<div class="story"><b>{label}</b><br>{story["summary"]}</div>',
            unsafe_allow_html=True)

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

tabs = st.tabs(["📍 Places", "📅 Itinerary", "🚆 Transport & Stay", "💰 Budget",
                "💬 Ask AI", "🧠 Agent workflow"])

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
    notes = story.get("day_notes", [])
    for i, d in enumerate(r["itinerary"]["days"]):
        with st.container(border=True):
            st.markdown(f"#### Day {d['day']} · {d['title']}")
            if i < len(notes):
                st.markdown(f"*✨ {notes[i]}*")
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
    text += story["summary"] + "\n\n"
    for d in r["itinerary"]["days"]:
        text += f"Day {d['day']}: {d['title']}\n" + "".join(f"  - {s}\n" for s in d["plan"])
    text += "\nBudget:\n" + "".join(f"  {k}: Rs {round(v):,}\n" for k, v in r["costs"].items())
    text += f"  TOTAL: Rs {r['total']:,}\n"
    b.download_button("⬇️ Download plan (.txt)", text, file_name="trip_plan.txt")

with tabs[4]:
    # GENERATIVE AI chat: Gemini answers using the plan as its knowledge
    st.caption("Ask anything about this plan, e.g. *How can we save Rs 5,000?* or "
               "*What should we pack?* The AI only uses the facts the agents found.")
    if not tools.gemini_ready():
        st.info("Add a Gemini API key in the sidebar to chat with your trip.")
    else:
        chat = st.session_state.setdefault("chat", [])
        box = st.container(height=380)
        for role, msg in chat:
            box.chat_message(role).write(msg)
        question = st.chat_input("Ask about your trip...")
        if question:
            chat.append(("user", question))
            box.chat_message("user").write(question)
            facts = {k: r[k] for k in ["origin", "destination", "month", "people",
                                       "days", "budget", "total", "costs", "transport",
                                       "transport_options", "hotel", "weather"]}
            facts["places"] = [p["name"] for p in info["attractions"]]
            facts["itinerary"] = r["itinerary"]["days"]
            try:
                answer = tools.ask_gemini(
                    "You are TravelMate AI, a helpful travel assistant. Answer in under "
                    "120 words using ONLY these trip facts (prices in Rs). If the user "
                    f"wants changes, suggest them using the facts.\nFacts: {facts}\n"
                    f"Previous chat: {chat[-6:-1]}\nQuestion: {question}", as_json=False)
            except Exception as e:
                answer = f"Sorry, Gemini is not reachable right now ({e})."
            chat.append(("assistant", answer))
            box.chat_message("assistant").write(answer)

with tabs[5]:
    st.caption("The LangGraph workflow. Numbers show how many times each agent ran - "
               "more than once means the budget agent sent work back to re-plan.")
    runs = {name: sum(line.startswith(name) for line in r["log"]) for name in AGENT_ICONS}
    node = {n: f'{n.lower()} [label="{AGENT_ICONS[n]} {n} agent\\nran {runs[n]}x", '
               f'style=filled, fillcolor="{"#bfdbfe" if runs[n] < 2 else "#fde68a"}"]'
            for n in AGENT_ICONS}
    st.graphviz_chart(f"""digraph {{
        rankdir=LR; node [shape=box, style=rounded, fontname=Arial];
        {'; '.join(node.values())};
        start [shape=circle, label="start"]; end [shape=doublecircle, label="end"];
        start -> destination -> transport -> hotel -> budget;
        budget -> itinerary [label="fits budget"]; itinerary -> end;
        budget -> transport [label="over budget:\\ncheaper mode", style=dashed, color=red];
        budget -> hotel [label="over budget:\\nlower level", style=dashed, color=red];
    }}""")
    st.markdown("**What each agent decided**")
    for i, line in enumerate(r["log"], 1):
        st.markdown(f"**{i}.** {AGENT_ICONS[line.split()[0]]} {line}")
