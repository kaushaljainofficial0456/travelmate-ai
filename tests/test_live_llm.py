"""
Live integration tests. These only run when a real Gemini key is configured.

They are skipped otherwise - a skipped test is never reported as a pass, so the
project never claims live LLM integration was verified without a key.
"""

from __future__ import annotations

import os

import pytest

from models.schemas import TravelRequest
from orchestration.graph import run_planning

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not API_KEY, reason="no GEMINI_API_KEY / GOOGLE_API_KEY configured"),
]


def test_live_gemini_produces_a_plan() -> None:
    request = TravelRequest(
        origin="Bengaluru",
        destination="Goa",
        people=2,
        budget_inr=35000,
        month="December",
        days=4,
        rooms=1,
        preferences=["beach"],
    )
    state = run_planning(request)  # real LLM + real public research APIs

    plan = state["final_plan"]
    assert state["status"] == "completed"
    assert plan is not None
    assert plan.transport.recommended_id
    assert plan.accommodation.recommended_id
    # The LLM must actually have been consulted, not silently skipped.
    assert any(
        event.kind == "decision" and event.agent in {"destination", "transport", "accommodation", "budget"}
        for event in state["events"]
    )
    assert not any(
        "No LLM decision available" in event.message for event in state["events"]
    ), "LLM was configured but no decision was used"
