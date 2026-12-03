# TravelMate AI — A Multi-Agent Autonomous Travel Planning System

**7th-semester Agentic AI academic project.** TravelMate AI takes a trip request
and produces a costed, day-wise travel plan through four specialist agents that
research real data, call real Python tools, negotiate with each other under a
hard budget, and log every decision.

This is a demonstration system for agentic architecture — not a commercial travel
product. Prices are **estimates** unless a field is explicitly labelled
`verified` or `researched`, and nothing here is a booking.

---

## 1. Introduction

A traveller supplies a start point, destination, group size, total budget in INR,
month, duration, number of rooms and interests. Producing a *feasible* plan means
combining four different kinds of reasoning: what is worth seeing, how to get
there, where to sleep, and whether the arithmetic actually fits the money
available. Those four questions need different tools and different data, and they
constrain each other.

TravelMate AI splits that work across four independent agents and puts a
LangGraph orchestrator on top. The point of the project is not the interface: it
is the **control flow** — tool calling, shared state, conditional routing,
delegation and a bounded optimization loop that can honestly report that no
feasible plan exists.

## 2. Problem statement

Given a fixed budget and a fixed number of days, a travel plan must satisfy
several constraints simultaneously:

* the destination must actually be worth visiting in the chosen month,
* attractions must be geographically sensible to combine,
* transport and accommodation must be costed for the whole group,
* the sum of all costs must fit the budget, or the plan must explain why not.

A single LLM call cannot do this reliably: it invents prices, ignores geography,
and cannot verify its own arithmetic. The problem is therefore one of
**constraint-driven planning with real data**, which is exactly what a
multi-agent workflow with tool use is for.

## 3. Objectives

1. Research a destination using genuine public data, not LLM recall.
2. Cost transport and accommodation with auditable arithmetic.
3. Detect budget violations arithmetically and let agents re-plan.
4. Enforce a hard limit on optimization rounds and never fabricate success.
5. Keep all numbers attributable: every cost is labelled
   `verified` / `researched` / `estimate` / `assumption`.
6. Stay runnable without paid APIs (and without an LLM key, in degraded mode).

## 4. Why this qualifies as Agentic AI

The project demonstrates each property the phrase implies, and each one is
implemented in code rather than described in prose:

| Property | Where it happens |
| --- | --- |
| **Independent agents** | Four LangGraph nodes, each with its own tools, prompt and structured output schema (`agents/*.py`) |
| **LLM reasoning + tool calling** | `run_tool_loop()` gives each agent its own tool set via `bind_tools`; tool results are fed back and the model may call more tools (bounded to 3 rounds) |
| **Structured inter-agent communication** | Agents exchange Pydantic models (`TransportFindings`, `RevisionRequest`, …), never raw chat |
| **Shared state** | One typed `TravelState` with reducers for events, histories, retry counters (`orchestration/state.py`) |
| **Autonomous decision making** | Destination selection, transport choice, stay choice and budget strategy are LLM decisions validated against real data |
| **Task delegation** | The budget agent emits `RevisionRequest`s naming the agent that must re-plan; the supervisor routes there |
| **Conditional routing** | `decide_next_agent()` picks the next node from actual state, not a fixed sequence |
| **Feedback loop** | budget → revision → agent → budget → … capped at 3 rounds |
| **Error handling + retry limits** | Every agent is wrapped; failures increment counters and the graph gives up with a reason instead of looping |
| **Constraint optimization** | Real arithmetic in `tools/budget_tools.py`; the LLM only chooses *strategy*, never the numbers |

Crucially, the agents cannot invent facts. An LLM never supplies a coordinate, a
distance, an attraction name or a rupee total in the final plan: those come from
tools, and the model's decisions are **validated against the tool output** (e.g.
a recommended option id must exist in the option list, or the rule-based
fallback is used).

## 5. System architecture

```
                    ┌────────────────────────────────────────────┐
   Streamlit form → │  LangGraph StateGraph (orchestration/graph) │
                    │                                            │
                    │   START → supervisor ──conditional edges──┐ │
                    │              ▲                            │ │
                    │              │ (every agent returns)      │ │
                    │   ┌──────────┴───────────────────────┐    │ │
                    │   │ destination │ transport │ accom. │    │ │
                    │   │   budget    │ finalize  │ give_up│    │ │
                    │   └───────────────────────────────────┘    │ │
                    └────────────┬───────────────────────────────┘
                                 │ typed TravelState (Pydantic models)
                                 ▼
                    real tools: OSM/Photon, Open-Meteo, OSRM,
                    fare model, room-rate model, budget maths,
                    clustering, itinerary packing, validation
```

### 5.1 Shared state

`orchestration/state.py` defines `TravelState` with two kinds of keys:

* **replace keys** — `destination`, `transport`, `accommodation`, `budget`
  (the current findings) plus control fields (`cycles`, `next_agent`, `status`).
* **reducer keys** — `events`, `errors`, `warnings`, `optimization_history`,
  `revision_requests`, `applied_revision_ids`, `*_history`, and `attempts`
  (merged with a `merge_counts` reducer). These form the audit trail.

### 5.2 The supervisor is the orchestrator

`decide_next_agent()` is a pure function over state, which makes routing easy to
unit test. Its rules, in order:

1. a pending `RevisionRequest` wins → route to the agent named in it;
2. an applied revision that has not been re-totalled → route to `budget`;
3. otherwise run whichever required finding is missing, in dependency order
   (transport and accommodation need destination research first);
4. everything present → `finalize`;
5. a repeatedly failing agent → `give_up` with an explicit error.

## 6. The four agents

### Agent 1 — Destination Research (`agents/destination_agent.py`)

1. Announces the task (including any revision constraint).
2. May call its own tools through the LLM (`research_attractions`,
   `research_climate`, `distance_between`).
3. Runs the required pipeline: geocode → discover attractions → measured climate
   → relevance scoring → duration/fee rules → geographic clustering.
4. Asks the LLM for a structured `DestinationDecision` (overview + keep/drop).
5. Enforces any activity-cost ceiling from the budget agent by dropping the
   priciest entries and reporting what it dropped.

### Agent 2 — Transport Planning (`agents/transport_agent.py`)

1. Gets the **real road distance** from OSRM (fallback: great-circle × 1.25).
2. Costs every practical mode with the documented fare model, filtering out
   nonsensical options (a 1,900 km bus, a 200 km flight).
3. Asks the LLM to recommend one option id; validates it exists.
4. Applies a revision ceiling by *filtering* options, then compares old vs new.

### Agent 3 — Accommodation Planning (`agents/accommodation_agent.py`)

1. Checks the room requirement against the group size.
2. Recentres the search on the researched attractions, not the city centroid.
3. Discovers real OSM properties; prices them with the documented rate model;
   scores value = 0.6 × price + 0.4 × proximity.
4. Asks the LLM to choose; validates; compares with the previous stay on revision.

### Agent 4 — Budget & Itinerary Optimization (`agents/budget_agent.py`)

1. Rebuilds the entire budget from the other agents' structured findings.
2. Detects violations **arithmetically** (`find_budget_violations`).
3. Asks the LLM for a strategy (`BudgetDecision`) but clamps every request to
   `min(requested, overspend, category × CUT_CAP)`; falls back to a deterministic
   policy if the LLM output is unusable.
4. Emits `RevisionRequest`s, records an `OptimizationCycle` (before/after/savings)
   when the re-total arrives, and stops at `MAX_OPTIMIZATION_CYCLES`.
5. Builds the day-wise itinerary (proximity-ordered, max 4 visits/day) and
   validates the finished plan before it is shown.

## 7. Agent communication workflow

```
supervisor → destination ──► supervisor → transport ──► supervisor
   → accommodation ──► supervisor → budget
        ├─ fits budget ──────────────► supervisor → finalize
        └─ over budget ──► RevisionRequest(target="transport")
                                 supervisor → transport (cheaper option)
                                 supervisor → budget  (re-total + cycle record)
                                 ... up to 3 rounds ...
                                 supervisor → finalize  (feasible or honest shortfall)
```

Every arrow produces `handoff` events; every tool call produces `tool_call` and
`tool_result` events; every decision produces a `decision` event. The Streamlit
log renders these events directly from the graph stream.

## 8. LangGraph implementation

* `StateGraph(TravelState)` with nodes `supervisor`, `destination`, `transport`,
  `accommodation`, `budget`, `finalize`, `give_up`.
* `add_conditional_edges("supervisor", …)` maps the supervisor's decision to the
  next node; every agent has a fixed edge back to `supervisor`.
* `graph.stream(..., stream_mode="values")` powers the live UI log;
  `graph.invoke` powers tests and the CLI usage in `tests/`.
* `recursion_limit=120` guards against any unforeseen cycle.

## 9. Tool calling

The LLM is given LangChain tools per agent (`bind_tools`) and the runtime executes
whatever it asks for, feeding results back as `ToolMessage`s
(`agents/runtime.py:run_tool_loop`). Execution errors are returned to the model as
tool errors, so it can adapt; after three rounds the loop stops.

**Deterministic tools do the real work** — they never return canned strings:

| Tool | What it actually computes |
| --- | --- |
| `geocode` | Nominatim first, Photon fallback |
| `find_attractions` / `find_hotels` | OSM POIs via Photon, de-duplicated, distance-filtered, category-capped |
| `monthly_climate` | Open-Meteo archive: mean daily max/min and rainfall for that month over 2020–2024 |
| `driving_route` | OSRM road distance and duration |
| `calculate_transport_cost` | fare bands, ₹/km rates, per-passenger vs per-vehicle, round trip |
| `calculate_travel_duration` | mode speed + fixed overheads |
| `compute_room_cost` / `estimate_price_per_room_night` | rooms × nights × modelled nightly rate |
| `group_attractions_by_distance` | greedy nearest-neighbour clustering with centroid recomputation |
| `evaluate_seasonal_suitability` | 0.55 × temperature score + 0.45 × rain score |
| `score_attraction_relevance` | keyword matching over name/category/OSM tags |
| `calculate_total_budget` | five cost lines + 5% buffer, remaining, per-person |
| `find_budget_violations` | overspend amount, share of each line |
| `plan_revisions` | largest optimisable categories, capped, never above the overspend |
| `distribute_visits` | even packing of attractions across sightseeing days (max 4/day) |
| `validate_final_plan` | day count, line sums, recommended-option consistency, feasibility flag |

### Data sources actually used (and why)

* **Photon (komoot) — OpenStreetMap data.** Primary source for geocoding *and*
  POI discovery. The public **Overpass API was removed as the primary source**
  because both public instances were persistently failing in testing (HTTP 502
  "at capacity", and a mirror whose database was offline), which made the whole
  workflow unreliable.
* **Nominatim** — first-choice geocoder, with Photon as the fallback (it was
  returning "Access denied" for this network during development).
* **Open-Meteo historical archive** — measured temperature/rainfall, no key.
* **OSRM demo server** — real routing distances.
* **Tavily** — optional; only used if `TAVILY_API_KEY` is set.

## 10. Budget optimization example

Input: **Goa, 4 people, ₹40,000, 5 days, December, 2 rooms.**

1. Destination agent researches attractions and the December climate.
2. Transport agent finds the road distance, costs flight/train/bus/car.
3. Accommodation agent prices 2 rooms × 4 nights for several real properties.
4. Budget agent totals transport + stay + food + local travel + activities + 5%
   buffer. Suppose the total is ₹46,000 → overspend ₹6,000.
5. It ranks optimisable lines (transport, accommodation, activities), applies
   `CUT_CAP` (35% / 40% / 50%), and emits e.g.
   `RevisionRequest(target="transport", max_allowed_inr=…, savings_needed_inr=…)`.
6. The transport agent re-plans *within that ceiling* and reports what changed;
   the budget agent re-totals and records an `OptimizationCycle`
   (before → after → savings → outcome).
7. Repeats at most three times. If it still does not fit, the plan is marked
   **infeasible**, the shortfall is reported, and the closest achievable plan is
   shown — never a fabricated success.

## 11. Technology and why

| Choice | Reason |
| --- | --- |
| LangGraph 1.2 | Explicit graph with shared state, reducers and conditional edges — the coursework topic |
| LangChain Core 1.8 | Tool binding, message protocol, structured output |
| Gemini 2.5 Flash (`langchain-google-genai`) | Free tier, reliable tool calling and JSON schema output |
| Pydantic 2 | Validated agent-to-agent contracts |
| Streamlit | Fastest way to show live agent execution |
| ReportLab | PDF generation with no external service |
| requests | Direct access to free public APIs |
| pytest | Unit + integration tests, offline by default |

`pandas` is deliberately **not** used (its install was broken in the development
environment and the project only needs plain Python structures).

## 12. Installation

Requires Python 3.12 (developed on 3.12.10, Windows).

```bash
python -m venv .venv
source .venv/Scripts/activate     # Git Bash on Windows
python -m pip install -r requirements.txt
```

> On this machine the `pip` shim on `PATH` is blocked, so always use
> `python -m pip`.

## 13. Environment configuration

```bash
cp .env.example .env
```

| Variable | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Enables LLM reasoning (free key: <https://aistudio.google.com/apikey>) |
| `GEMINI_MODEL` | Default `gemini-2.5-flash` |
| `LLM_TEMPERATURE` | Default `0.2` |
| `MAX_OPTIMIZATION_CYCLES` | Default/hard maximum `3` |
| `MAX_AGENT_RETRIES` | Retries per failing agent, default `2` |
| `HTTP_TIMEOUT_SECONDS` | Timeout for public APIs, default `20` |
| `USER_AGENT` | Descriptive UA (required by Nominatim policy) |
| `TAVILY_API_KEY` | Optional web search; leave empty |

Without a key the app still runs: agents use their deterministic policies, log
"How? No LLM decision available", and the UI says so. Nothing pretends the model
was consulted.

## 14. Running

```bash
python -m streamlit run app.py
# then open http://127.0.0.1:8501
```

The interface has one form, a live agent-activity table (real events), tabs for
overview / itinerary / transport / stay / budget / decisions, and a PDF download.

## 15. Testing

```bash
python -m pytest tests/ -v          # offline suite
python -m pytest tests/ -m live -v  # requires a real GEMINI_API_KEY
```

What the offline suite covers (130 tests, network mocked with realistically shaped
data, the real graph and real arithmetic still executing):

* input validation and month/preference normalisation,
* state reducers and event helpers,
* every tool's maths: distance, fare bands, room rates, season scoring,
  clustering, budget totals, revision caps, itinerary packing, plan validation,
* the runtime: tool execution, unknown tool, failing tool, LLM failure,
  invalid structured output and its retry limit, missing API key,
* routing: dependency order, delegation priority, re-total after a revision,
  retry limits and give-up,
* three end-to-end scenarios (Goa / Manali / Kerala) generated from their real
  inputs, plus overspend → revision → re-total cycles, the 3-cycle cap,
  LLM decisions flowing into the plan, LLM failure degradation, research failure
  with retries, PDF generation and streaming progress.

The live test (`tests/test_live_llm.py`) is **skipped without a key** and is never
reported as passing.

## 16. Limitations

* **No live prices or availability.** Fares, hotel rates, food and local transport
  are planning estimates from documented models. Live flight/hotel prices require
  paid APIs, which this project deliberately avoids.
* **Attraction quality depends on OpenStreetMap.** OSM coverage varies by region;
  some entries are named weakly or lack tags, so a plan can include a minor sight.
* **Overpass removed.** Public instances were unreliable during development, so
  Photon (also OSM data) is the research source.
* **Optimization is bounded.** Three rounds with category caps; if the budget is
  genuinely impossible, the system says so instead of inventing a plan.
* **LLM decisions are advisory-but-validated.** Models never supply facts or
  arithmetic; when output is invalid the deterministic policy runs and the log
  records the fallback.
* **No booking, payment or user accounts.** Out of scope by design.

## 17. Future improvements

* Add a real pricing API (with caching) and mark those numbers `verified`.
* Use Overpass/other mirrors when they are healthy, behind a health check.
* Learn the `CUT_CAP` values from historical data instead of fixing them.
* Multi-city trips (a second destination node with transfer costs).
* Persist runs with a LangGraph checkpointer to resume long optimizations.
* Add a small evaluation harness comparing plans against a human-written baseline.

---

## Project structure

```
travelmate-ai/
├── app.py                        # Streamlit demo interface
├── config.py                     # central .env loading + limits
├── requirements.txt
├── .env.example
├── pytest.ini
├── docs/
│   └── ACADEMIC_REPORT.md        # project report + demo/viva guide
├── reporting/
│   └── pdf_report.py             # ReportLab PDF generation
├── models/
│   └── schemas.py                # all Pydantic contracts
├── orchestration/
│   ├── state.py                  # TravelState + reducers
│   └── graph.py                  # supervisor, nodes, routing, retries
├── agents/
│   ├── runtime.py                # LLM factory, tool loop, structured decisions, event log
│   ├── destination_agent.py
│   ├── transport_agent.py
│   ├── accommodation_agent.py
│   └── budget_agent.py           # includes the finalize step
├── tools/
│   ├── geo.py                    # haversine, centroid
│   ├── research.py               # Photon/Nominatim/Open-Meteo/OSRM clients
│   ├── destination_tools.py      # scoring, clustering, research pipeline
│   ├── transport_tools.py        # distance + fare model + comparison
│   ├── accommodation_tools.py    # room maths + rate model + comparison
│   └── budget_tools.py           # budget, revisions, itinerary, validation
└── tests/                        # 130 offline tests + 1 live test
```

## Academic notes

* Every cost carries a `DataQuality` label, shown in the UI and the PDF legend.
* The PDF contains no booking language and repeats that prices are estimates.
* The event log is produced by `AgentLog` inside the running graph; the UI never
  writes its own status messages.
