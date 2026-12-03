# TravelMate AI — Academic Project Report

**Course:** Agentic AI (7th semester)
**System:** Multi-agent autonomous travel planning with LangGraph
**Stack:** Python 3.12, LangGraph, LangChain Core, Google Gemini, Pydantic, Streamlit, ReportLab
**Evidence base:** 130 offline tests (network mocked, real graph) + 1 live LLM test that skips without an API key.

---

## 1. Problem and motivation

Planning a trip under a fixed budget is a **constraint satisfaction problem with
real-world data**. Four questions must be answered together:

1. What is worth seeing, given the month and the traveller's interests?
2. How do we get there, for this many people, at a sane cost?
3. Where do we stay, for this many rooms and nights?
4. Does the total actually fit the money available — and if not, what changes?

A single prompt cannot do this competently. Language models invent tariffs,
forget geography, and cannot audit their own arithmetic. The correct architecture
is a set of specialised agents, each with its own tools and its own data, that
communicate through a shared state and are coordinated by an explicit workflow.

## 2. System overview

```
Streamlit form
      │ TravelRequest (validated)
      ▼
LangGraph StateGraph ── supervisor (routing) ──┬─ destination agent ─┐
                                               ├─ transport agent ───┤
                                               ├─ accommodation ─────┤ shared
                                               ├─ budget agent ──────┤ state
                                               └─ finalize / give_up┘
      │
      ▼
FinalPlan → Streamlit tabs + PDF report
```

## 3. Data model (agent-to-agent contracts)

`models/schemas.py` defines every message between agents. The important design
decision: **the LLM returns decisions, tools return facts.**

| Group | Models |
| --- | --- |
| Input | `TravelRequest` (validated: month normalisation, rooms ≤ people, positive budget) |
| Research | `Attraction`, `AttractionCluster`, `SeasonAssessment`, `DestinationFindings` |
| Transport | `TransportOption`, `TransportFindings` |
| Stay | `AccommodationOption`, `AccommodationFindings` |
| Budget | `BudgetLine`, `BudgetBreakdown`, `RevisionRequest`, `OptimizationCycle` |
| Plan | `ItineraryActivity`, `ItineraryDay`, `FinalPlan` |
| LLM decisions | `DestinationDecision`, `TransportDecision`, `AccommodationDecision`, `BudgetDecision`, `TripNarrative` |
| Observability | `AgentEvent`, `DataQuality` |

`DataQuality` has four values — `verified`, `researched`, `estimate`,
`assumption` — attached to every cost and every researched fact. This is what
makes the report honest: an estimated hotel tariff can never be presented as a
quoted price.

## 4. Shared state and reducers

`orchestration/state.py` uses a `TypedDict` with two categories of keys:

* **replace keys**: the current `destination`, `transport`, `accommodation`,
  `budget` findings, plus control fields (`cycles`, `next_agent`, `status`).
* **reducer keys**: `events`, `warnings`, `errors`, `optimization_history`,
  `revision_requests`, `applied_revision_ids`, `destination_history`,
  `transport_history`, `accommodation_history`, and `attempts`
  (merged by `merge_counts`).

The reducers matter: without them, each node's return value would erase the
audit trail. With them, the UI can diff the growing event list and show progress
as it happens.

## 5. The orchestrator (supervisor)

`orchestration/graph.py:decide_next_agent` is a pure function of state, which
makes it directly unit-testable. Priority order:

1. **Pending revision** → route to the agent the budget agent asked for.
2. **Applied revision not yet re-totalled** → route back to `budget`.
3. **Missing required finding** → route in dependency order
   (`destination → transport → accommodation → budget`).
4. **All present** → `finalize`.
5. **Agent exceeding its retry budget** → `give_up` with a specific error.

This is conditional routing driven by data, not a fixed chain of LLM calls.

## 6. The four agents

### 6.1 Destination Research Agent

**Task:** decide which researched places to include, in what groups.

**Tool work:** geocode → OSM POI discovery across nine categories (beach,
museum, fort, temple, viewpoint, park, waterfall, market, attraction) →
Open-Meteo climate for the requested month → relevance scoring → duration and
entry-fee rules → greedy distance clustering.

**LLM work:** an optional tool loop, then a `DestinationDecision`
(overview, keep list, drop list with reasons). If the model returns fewer than
two real names the ranked default selection is kept, and the log says so.

**Optimization hook:** when the budget agent asks for cheaper activities, the
agent removes the highest-fee attractions until the per-person total fits, and
records which ones it dropped and why.

### 6.2 Transport Planning Agent

**Tool work:** real OSRM road distance (fallback: haversine × 1.25, quality
downgraded), then a fare model per mode:

* flight: distance-band base fare + airport transfers, per passenger;
* train: ₹150 + ₹0.55/km, per passenger;
* bus: ₹200 + ₹0.95/km, per passenger;
* car: ₹14/km hire + ₹0.8/km tolls, per vehicle (not per passenger).

Practicality filters stop nonsense options (flight under 350 km, bus over
800 km, car over 1,500 km, train over 2,200 km).

**LLM work:** `TransportDecision` naming one existing option id.

**Optimization hook:** a revision ceiling filters the option list, so an
over-budget option cannot be recommended; the agent logs old vs new cost.

### 6.3 Accommodation Planning Agent

**Tool work:** room-requirement check, OSM property discovery recentred on the
researched attractions, then a rate model:

`nightly = base(kind) × star_factor × proximity_factor`, where
`base(hotel)=₹3200`, `base(resort)=₹5200`, `base(guest_house)=₹1800`,
`base(hostel)=₹900`, and proximity pays 1.15× inside 2 km and 0.8× beyond 10 km.

Value score = `10 × (0.6 × price_score + 0.4 × proximity_score)`.

**Honesty:** property names and coordinates are `researched`; prices are
`estimate`; the fallback rate bands (used only if OSM has no properties) are
marked `assumption` for location.

### 6.4 Budget & Itinerary Optimization Agent

**Tool work:** rebuild all six cost lines (transport, stay, food, local travel,
activities, 5% buffer), compute remaining/per-person, detect violations, plan
revisions with category caps (35% / 40% / 50%), compare before/after, pack
attractions into days (max four visits per day, proximity order), and validate the
finished plan.

**LLM work:** `BudgetDecision` — acceptable or not, which categories to attack,
how much, and the rationale. Its numbers are **clamped** by the code:
`savings = min(requested, overspend_remaining, category × CUT_CAP)`. A model that
says "acceptable" while the arithmetic says otherwise is overruled and the
conflict is logged.

**Stopping rule:** at most `MAX_OPTIMIZATION_CYCLES` (3) rounds. Afterwards the
plan is reported as infeasible with an explicit shortfall, never as a success.

## 7. Tool calling mechanics

`agents/runtime.py:run_tool_loop` is a bounded ReAct loop:

```
messages = [system, task]
for round in range(3):
    ai = llm.bind_tools(tools).invoke(messages)
    if not ai.tool_calls: break
    for call in ai.tool_calls:
        result = registry[call.name].invoke(call.args)   # real execution
        messages.append(ToolMessage(result, call.id))    # fed back to the model
```

Each call logs a `tool_call` event and a `tool_result` event (with success/failure
and a result summary). Unknown tools and tool exceptions are returned to the model
as errors rather than crashing the agent. `decide()` performs structured output
with validation and a bounded retry.

## 8. Optimization loop — worked example

Request: `Goa, 4 people, ₹40,000, 5 days, December, 2 rooms`.

| Step | What happens | Evidence in the log |
| --- | --- | --- |
| 1 | Destination agent finds attractions + December climate (29 °C, ~0.4 mm/day → "excellent") | `tool_result`, `decision` |
| 2 | Transport agent gets road distance and costs 4 modes | `tool_result`, `decision` (option chosen) |
| 3 | Stay agent prices real properties for 2 rooms × 4 nights | `tool_result`, `decision` |
| 4 | Budget agent totals and finds ₹6,000 overspend | `decision` + `warning` per violation |
| 5 | Budget agent requests a cheaper transport plan | `revision_requested`, `handoff` |
| 6 | Transport agent re-plans under the ceiling | `decision` ("compared with previous…") |
| 7 | Budget re-totals, records the cycle | `cycle` event, `OptimizationCycle` |
| 8 | Within budget → finalize; otherwise repeat up to 3 rounds | `agent_completed` |

In the offline test suite this exact mechanism is asserted end-to-end
(`tests/test_workflow.py::test_overspend_triggers_revisions_and_records_cycles`)
and the cycle cap is asserted too
(`test_optimization_is_capped_at_three_cycles`).

## 9. Error handling and retry limits

| Failure | Behaviour |
| --- | --- |
| Missing API key | No LLM is built; agents run deterministic policies and log it; UI states it |
| LLM provider error | Logged as a `warning`, decision falls back to the rule-based policy |
| Invalid structured output | Retried once (configurable), then falls back |
| Tool exception | Returned to the model as a tool error; agent continues |
| Required research source down | Agent raises; supervisor retries up to `MAX_AGENT_RETRIES`, then `give_up` with the reason |
| Optional source down (climate) | Degrades to a neutral seasonal score, recorded as an assumption |
| Optimization impossible | Reported as infeasible with the shortfall amount |
| Runaway workflow | `node_runs` guard and `recursion_limit=120` |

## 10. Evaluation

**Automated.** 130 offline tests execute the real graph with mocked research data
(realistically shaped), so all arithmetic, routing, reducers and PDF generation
are genuinely exercised. Coverage highlights:

* every tool formula (fare bands, room rates, season score, budget totals,
  revision caps, visit packing, plan validation),
* routing priority, re-total after revision, retry exhaustion,
* the three required scenarios generated from their real inputs,
* overspend → revision → cycle recording, and the 3-cycle cap,
* LLM decisions reaching the final plan, LLM failure degradation,
  research failure with retries, PDF bytes, streaming progress.

**Manual / live.** With a key configured, `pytest -m live` runs the real Gemini +
real public APIs path. In this development environment no key was available, so
the live test is skipped; the interface and workflow were exercised in
deterministic mode against the live public data sources.

## 11. Observations from live data

1. **Overpass was unusable.** Both public instances failed during testing
   (`502 … at capacity`, and a mirror whose database was offline), so the
   research layer uses **Photon**, which indexes the same OpenStreetMap data and
   answered reliably.
2. **Nominatim blocked the network** ("Access denied"), which is exactly why the
   geocoder has a fallback chain rather than one hard dependency.
3. **Region destinations are awkward.** Geocoding "Goa" returns a state centroid
   in the interior, tens of kilometres from the coast. Fixing this needed two
   design changes: destination-aware text queries ("beach Goa") and a
   location filter scaled to the search radius. This is a good example of an
   agent adapting to the quality of its data instead of trusting it.

## 12. Limitations

* Costs are planning estimates; no live fares or availability (no paid APIs).
* OSM data quality varies; weakly tagged places can appear in a plan.
* Three optimization rounds with fixed category caps — a very small budget can
  legitimately end as "no feasible plan".
* An LLM decision can be overruled by the arithmetic; this is deliberate, but it
  means the final plan is not purely model-driven.
* No multi-city trips, no booking, no user accounts.

## 13. Demonstration script (for the faculty evaluation)

1. **Setup (30 s):** show `.env`, `pip install -r requirements.txt`,
   `python -m pytest tests/ -q` → 130 passed, 1 skipped (live test needs a key).
2. **Run the app:** `python -m streamlit run app.py`, fill the form with
   *Goa / Bengaluru / 4 people / ₹40,000 / December / 5 days / 2 rooms /
   beach, food*.
3. **Watch the log:** point out `task_received` → `tool_call`
   (`find_attractions`, `monthly_climate`) → `tool_result` → `decision` →
   `handoff` between agents. Emphasise that these come from the graph stream.
4. **Show the plan:** itinerary days grouped by proximity, transport comparison
   table, stay options with value scores, budget lines with quality labels.
5. **Force an optimization:** set the budget to ₹20,000 and run again. Show
   `revision_requested`, the agent's cheaper alternative, the `cycle` event with
   before/after/savings, and (with a very low budget) the honest "no feasible
   plan" outcome with the shortfall.
6. **Download the PDF** and point at the data-quality legend.
7. **Explain the code:** `orchestration/graph.py` (routing), `agents/runtime.py`
   (tool loop), `agents/budget_agent.py` (clamping + cycle limit),
   `tools/budget_tools.py` (auditable arithmetic).

## 14. Likely viva questions

* **Why is this agentic rather than a prompt chain?** Because routing is computed
  from state, agents choose their own tools, and the budget agent delegates work
  that changes what other agents do; a chain cannot revisit an earlier step.
* **What stops the loop from running forever?** `MAX_OPTIMIZATION_CYCLES`,
  `MAX_AGENT_RETRIES`, the `node_runs` guard and `recursion_limit`.
* **Why does the LLM not compute money?** LLM arithmetic is unreliable and
  unauditable; the model chooses strategy, tools compute, code clamps.
* **How do you know the numbers are not invented?** Attractions carry OSM
  coordinates and a source string; costs are produced by named functions whose
  formulas are documented and unit-tested; every line carries a quality label.
