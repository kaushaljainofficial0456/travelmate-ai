# TravelMate AI — Multi-Agent Travel Planner

A college project combining **Agentic AI** and **Generative AI** that plans a
trip within a budget.

- **Agentic AI:** five agents share one state in a **LangGraph** workflow. Each
  agent uses its own **tools** (free real data + Python maths) to decide, and the
  budget agent can send work back to other agents (feedback loop).
- **Generative AI (Google Gemini):** understands a trip described in plain words,
  writes the trip story, and answers chat questions about the plan. Gemini only
  receives the facts found by the agents (grounding), so it cannot invent prices.
- Works **without any API key** too (offline mode: the agents still plan; only the
  AI writing and chat are switched off).

## Files

| File | What it does |
| --- | --- |
| `app.py` | Streamlit web page: input form, live agent log, results |
| `agents.py` | The agents + the LangGraph workflow |
| `tools.py` | The agents' tools: map search, weather, Wikipedia, distance, cost formulas |

## The agents

1. **Destination agent** – finds the place on the map (OpenStreetMap), gets last
   year's weather for that month (Open-Meteo), finds real tourist places on
   Wikipedia that match the user's interests (e.g. searches "fort Agra"), and
   checks if there is a railway station / airport nearby.
2. **Transport agent** – calculates the distance (Haversine formula × 1.25 for
   roads), costs Train / Bus / Cab / Flight (no train if there is no station,
   no flight if there is no airport) and picks the fastest option that uses at
   most 35% of the budget.
3. **Hotel agent** – picks a comfort level (Budget / Standard / Premium) from the
   money available per person per day, calculates `rooms × nights × rate`, and
   finds real hotels near the attractions on OpenStreetMap.
4. **Budget agent** – adds transport + hotel + food + local travel + entry
   tickets + 5% emergency. If the total is **over budget**, it sends the work
   back: first to the transport agent (cheapest mode), then to the hotel agent
   (lower comfort level). This feedback loop is the "agentic" part.
5. **Itinerary agent** – orders the places by distance (nearest-neighbour), so
   nearby places fall on the same day, fills each day with up to 7 hours
   (3 hours on travel days) and writes tips from the weather data.

```
destination → transport → hotel → budget ──fits──→ itinerary → END
                  ↑          ↑       │
                  └──────────┴───────┘  over budget → re-plan cheaper
```

## Generative AI features (need a free Gemini key)

| Feature | What Gemini does |
| --- | --- |
| ✨ Describe your trip | Turns a sentence into the form fields (text → structured JSON) |
| ✨ AI trip story | Writes a summary and one line per day from the agents' facts |
| 💬 Ask AI | Chat about the plan, answered only from the plan's facts |

The **🧠 Agent workflow** tab draws the LangGraph graph and shows how many times
each agent ran, plus every decision it made.

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional: paste a free Gemini key (<https://aistudio.google.com/apikey>) in the
sidebar, or copy `.env.example` to `.env` and put it there.

## Limitations

- Prices are estimates from simple formulas, not live booking prices.
- Attractions depend on Wikipedia; small towns may have only a few results.
- Needs internet (OpenStreetMap, Wikipedia, Open-Meteo). A plan takes about
  20–30 seconds because these free services allow only slow requests.
