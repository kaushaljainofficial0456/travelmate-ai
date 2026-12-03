# TravelMate AI — Multi-Agent Travel Planner

A college project (Agentic AI) that plans a trip within a budget.
Four AI agents work one after another and share information through a
**LangGraph** workflow. **Google Gemini** is used for the "thinking" parts
(attractions, hotel names, itinerary) and plain Python is used for all the
maths (distance, costs, budget), so the numbers are always correct.

## Files

| File | What it does |
| --- | --- |
| `app.py` | Streamlit web page: input form and results |
| `agents.py` | The agents + the LangGraph workflow |
| `tools.py` | Helper functions: map location, weather, distance, cost formulas, Gemini call |

## The agents

1. **Destination agent** – finds the place on the map (OpenStreetMap), gets last
   year's weather for that month (Open-Meteo) and asks Gemini for real attractions
   that match the user's interests.
2. **Transport agent** – calculates the distance (Haversine formula × 1.25 for
   roads), costs Train / Bus / Cab / Flight and picks the fastest one that uses at
   most 35% of the budget.
3. **Hotel agent** – chooses a comfort level (Budget / Standard / Premium) from
   money available per person per day, calculates
   `rooms × nights × rate`, and asks Gemini for real hotel names.
4. **Budget agent** – adds transport + hotel + food + local travel + entry
   tickets + 5% emergency. If the total is **over budget**, it sends the work
   back: first to the transport agent (cheapest mode), then to the hotel agent
   (lower comfort level). This loop is the "agentic" feedback part.
5. **Itinerary step** – Gemini arranges the attractions into a day-wise plan.

```
destination → transport → hotel → budget ──fits──→ itinerary → END
                  ↑          ↑       │
                  └──────────┴───────┘  over budget → re-plan cheaper
```

## How to run

```bash
pip install -r requirements.txt
copy .env.example .env        # then paste your Gemini key inside .env
streamlit run app.py
```

Get a free Gemini key at <https://aistudio.google.com/apikey>.

## Limitations

- Prices are estimates from simple formulas, not live booking prices.
- Needs internet (OpenStreetMap, Open-Meteo and Gemini).
