# TravelMate AI — Multi-Agent Travel Planner

A college project (Agentic AI) that plans a trip within a budget.
Five agents work together and share information through a **LangGraph**
workflow. Each agent uses its own **tools** (free public data + Python maths)
to make decisions, so the app works **without any paid API key**.
Google Gemini is optional and only adds a few extra travel tips.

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

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional: copy `.env.example` to `.env` and add a free Gemini key for extra tips.

## Limitations

- Prices are estimates from simple formulas, not live booking prices.
- Attractions depend on Wikipedia; small towns may have only a few results.
- Needs internet (OpenStreetMap, Wikipedia, Open-Meteo). A plan takes about
  20–30 seconds because these free services allow only slow requests.
