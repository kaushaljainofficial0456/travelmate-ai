"""
TravelMate AI - Streamlit demonstration interface.

This is an academic demo, not a product: one form, a live agent activity log
taken from real graph events, the finished plan, and a PDF download.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st
from pydantic import ValidationError

from config import get_settings
from models.schemas import MONTHS, FinalPlan, TravelRequest
from orchestration.graph import stream_planning
from reporting.pdf_report import build_pdf

PREFERENCE_OPTIONS = [
    "beach",
    "nature",
    "history",
    "culture",
    "food",
    "adventure",
    "shopping",
    "nightlife",
    "relax",
    "photography",
]

QUALITY_TEXT = {
    "verified": "verified (live source)",
    "researched": "researched (public data)",
    "estimate": "estimate (model)",
    "assumption": "assumption (planner default)",
}

st.set_page_config(page_title="TravelMate AI", page_icon="🧭", layout="wide")


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #

if "events" not in st.session_state:
    st.session_state.events = []
if "plan" not in st.session_state:
    st.session_state.plan = None
if "status" not in st.session_state:
    st.session_state.status = ""
if "errors" not in st.session_state:
    st.session_state.errors = []
if "cycles" not in st.session_state:
    st.session_state.cycles = 0


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #

settings = get_settings()
st.title("🧭 TravelMate AI")
st.caption(
    "A four-agent autonomous travel planner: destination research, transport, "
    "accommodation, and budget optimization coordinated by a LangGraph orchestrator."
)

if not settings.has_llm_key:
    st.info(
        "No `GEMINI_API_KEY` is configured, so the agents will use their deterministic "
        "policies (all research tools, calculations and routing still run). Add a key to "
        "`.env` to enable LLM reasoning and tool-calling decisions.",
        icon="ℹ️",
    )


# --------------------------------------------------------------------------- #
# Input form
# --------------------------------------------------------------------------- #

with st.form("trip_form"):
    st.subheader("Trip details")
    col1, col2, col3 = st.columns(3)
    with col1:
        origin = st.text_input("Starting location", value="Bengaluru")
        destination = st.text_input("Destination", value="Goa")
        month = st.selectbox("Month of visit", MONTHS, index=11)
    with col2:
        people = st.number_input("Number of people", min_value=1, max_value=20, value=4)
        budget_inr = st.number_input(
            "Total budget (INR)", min_value=5000, max_value=5_000_000, value=40_000, step=5_000
        )
        days = st.number_input("Travel days", min_value=1, max_value=21, value=5)
    with col3:
        rooms = st.number_input("Hotel rooms", min_value=1, max_value=10, value=2)
        preferences = st.multiselect(
            "Travel preferences", PREFERENCE_OPTIONS, default=["beach", "food"]
        )
        additional = st.text_area(
            "Additional requirements", placeholder="e.g. avoid long drives, vegetarian food", height=68
        )

    submitted = st.form_submit_button("Start planning", type="primary")


# --------------------------------------------------------------------------- #
# Activity log (real execution events only)
# --------------------------------------------------------------------------- #

activity_header = st.empty()
activity_table = st.empty()


def render_activity(events: list) -> None:
    """Draw the live log, replacing the previous frame instead of appending."""
    activity_header.subheader("Agent activity")
    if not events:
        activity_table.caption("No activity yet - press Start planning.")
        return
    rows = [
        {
            "time": event.timestamp[11:19],
            "agent": event.agent,
            "event": event.kind,
            "message": event.message,
        }
        for event in events
    ]
    activity_table.dataframe(rows, width="stretch", height=340, hide_index=True)

if submitted:
    try:
        request = TravelRequest(
            origin=origin,
            destination=destination,
            people=int(people),
            budget_inr=float(budget_inr),
            month=month,
            days=int(days),
            rooms=int(rooms),
            preferences=preferences,
            additional_requirements=additional or None,
        )
    except ValidationError as exc:
        st.session_state.errors = [str(exc)]
        st.error("Please fix the trip details: " + "; ".join(
            f"{'.'.join(str(p) for p in error['loc'])}: {error['msg']}" for error in exc.errors()
        ))
    else:
        st.session_state.events = []
        st.session_state.plan = None
        st.session_state.errors = []
        st.session_state.status = "running"

        live_events: list = []
        with st.spinner("Agents are working: researching, costing and optimizing..."):
            final_state = {}
            for state in stream_planning(request):
                final_state = state
                events = state.get("events") or []
                if len(events) > len(live_events):
                    live_events = events
                    render_activity(live_events)

        render_activity(live_events)

        st.session_state.events = final_state.get("events") or []
        st.session_state.plan = final_state.get("final_plan")
        st.session_state.status = final_state.get("status", "")
        st.session_state.errors = final_state.get("errors") or []
        st.session_state.cycles = final_state.get("cycles", 0)

if st.session_state.errors and st.session_state.status == "failed":
    st.error("Planning stopped: " + st.session_state.errors[-1])

if not submitted:
    render_activity(st.session_state.events)


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

plan: FinalPlan | None = st.session_state.plan
if plan is not None:
    st.divider()
    if plan.feasible:
        st.success(
            f"Plan ready: estimated {plan.budget.total_inr:,.0f} INR of a "
            f"{plan.budget.budget_inr:,.0f} INR budget "
            f"({plan.budget.remaining_inr:,.0f} INR remaining)."
        )
    else:
        st.warning(
            f"No plan fits the budget. The closest achievable plan costs "
            f"{plan.budget.total_inr:,.0f} INR, which is {plan.shortfall_inr:,.0f} INR over."
        )

    tabs = st.tabs(
        ["Overview", "Itinerary", "Transport", "Stay", "Budget", "Decisions & log", "Download"]
    )

    with tabs[0]:
        st.markdown(f"### {plan.request.origin} → {plan.request.destination}")
        st.write(plan.overview)
        season = plan.destination.season
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Season", f"{season.verdict} ({season.score}/100)")
        col_b.metric("Estimated total", f"₹{plan.budget.total_inr:,.0f}")
        col_c.metric("Per person", f"₹{plan.budget.per_person_inr:,.0f}")
        st.caption(season.reason)
        st.markdown("**Researched attractions**")
        st.dataframe(
            [
                {
                    "attraction": a.name,
                    "type": a.category,
                    "hours": a.duration_hours,
                    "entry (per person)": a.entry_fee_inr,
                    "relevance": a.relevance,
                }
                for a in plan.destination.attractions
            ],
            width="stretch",
            hide_index=True,
        )
        if plan.destination.rejected:
            with st.expander(f"Removed from the plan ({len(plan.destination.rejected)})"):
                st.dataframe(
                    [{"place": r.name, "reason": r.reason} for r in plan.destination.rejected],
                    width="stretch",
                    hide_index=True,
                )

    with tabs[1]:
        for day in plan.days:
            st.markdown(f"#### Day {day.day} — {day.title}")
            st.table(
                [
                    {
                        "block": activity.block,
                        "activity": activity.title,
                        "hours": activity.duration_hours,
                        "cost (₹)": round(activity.cost_inr),
                    }
                    for activity in day.activities
                ]
            )
            if day.notes:
                st.caption(day.notes)

    with tabs[2]:
        st.markdown(
            f"Road distance **{plan.transport.distance_km} km** "
            f"({QUALITY_TEXT[plan.transport.distance_quality.value]})."
        )
        st.dataframe(
            [
                {
                    "mode": option.mode,
                    "return cost (₹)": round(option.round_trip_cost_inr),
                    "hours each way": option.duration_hours_one_way,
                    "comfort": option.comfort_score,
                    "chosen": option.option_id == plan.transport.recommended_id,
                    "data": option.data_quality.value,
                }
                for option in plan.transport.options
            ],
            width="stretch",
            hide_index=True,
        )
        st.info(plan.transport.reasoning)

    with tabs[3]:
        st.markdown(
            f"{plan.accommodation.rooms} room(s) for {plan.accommodation.people} traveller(s), "
            f"{plan.accommodation.nights} night(s)."
        )
        st.dataframe(
            [
                {
                    "option": option.name,
                    "type": option.category,
                    "per room/night (₹)": round(option.price_per_room_night_inr),
                    "total (₹)": round(option.total_cost_inr),
                    "distance to centre (km)": option.distance_to_centre_km,
                    "value": option.value_score,
                    "chosen": option.option_id == plan.accommodation.recommended_id,
                }
                for option in plan.accommodation.options
            ],
            width="stretch",
            hide_index=True,
        )
        st.info(plan.accommodation.reasoning)
        st.caption("Prices are estimates from a documented rate model; property names and locations are researched.")

    with tabs[4]:
        st.dataframe(
            [
                {
                    "category": line.category,
                    "amount (₹)": round(line.amount_inr),
                    "data quality": QUALITY_TEXT[line.quality.value],
                    "calculation": line.explanation,
                }
                for line in plan.budget.lines
            ]
            + [
                {"category": "TOTAL", "amount (₹)": round(plan.budget.total_inr), "data quality": "", "calculation": ""},
                {"category": "budget", "amount (₹)": round(plan.budget.budget_inr), "data quality": "", "calculation": ""},
                {
                    "category": "remaining" if plan.budget.remaining_inr >= 0 else "shortfall",
                    "amount (₹)": round(abs(plan.budget.remaining_inr)),
                    "data quality": "",
                    "calculation": "",
                },
            ],
            width="stretch",
            hide_index=True,
        )
        st.markdown("**Optimization history**")
        if plan.optimization_history:
            st.dataframe(
                [
                    {
                        "round": cycle.cycle,
                        "trigger": cycle.reason,
                        "before (₹)": round(cycle.before_total_inr),
                        "after (₹)": round(cycle.after_total_inr),
                        "savings (₹)": round(cycle.savings_inr),
                        "outcome": cycle.outcome,
                    }
                    for cycle in plan.optimization_history
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("The first plan already fit the budget; no optimization round was needed.")
        if plan.warnings:
            st.markdown("**Warnings**")
            for warning in plan.warnings:
                st.warning(warning)
        if plan.validation_issues:
            st.markdown("**Validation issues**")
            for issue in plan.validation_issues:
                st.error(issue)

    with tabs[5]:
        st.markdown("**Reasons behind the final decisions**")
        for reason in plan.decision_reasons:
            st.markdown(f"- {reason}")
        st.markdown("**Full execution log**")
        st.dataframe(
            [
                {
                    "time": event.timestamp[11:19],
                    "agent": event.agent,
                    "event": event.kind,
                    "message": event.message,
                }
                for event in st.session_state.events
            ],
            width="stretch",
            height=420,
            hide_index=True,
        )

    with tabs[6]:
        st.write("Download the complete plan as a PDF, including data-quality labels.")
        st.download_button(
            "Download PDF report",
            data=build_pdf(plan),
            file_name=f"travelmate_{plan.request.destination.lower().replace(' ', '_')}.pdf",
            mime="application/pdf",
        )
