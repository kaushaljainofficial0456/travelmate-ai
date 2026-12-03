"""
Pydantic schemas for TravelMate AI.

Everything that moves between agents and the orchestrator is a validated
model. Facts discovered by tools (coordinates, climate, distances, OSM hotel
names) live in these models too, so an LLM can never invent them: agents
return *decisions*, and the code fills in the factual fields.

`DataQuality` is attached to every cost or fact so the UI and report can label
it honestly: verified / researched / estimate / assumption.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

MONTHS: list[str] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

_MONTH_ALIASES = {
    m.lower(): m for m in MONTHS
} | {m[:3].lower(): m for m in MONTHS}

AgentName = Literal[
    "destination",
    "transport",
    "accommodation",
    "budget",
    "orchestrator",
]

EventKind = Literal[
    "agent_started",
    "task_received",
    "tool_call",
    "tool_result",
    "decision",
    "handoff",
    "revision_requested",
    "cycle",
    "agent_completed",
    "warning",
    "error",
]


class DataQuality(str, Enum):
    """How trustworthy a number is. Used everywhere a cost is reported."""

    VERIFIED = "verified"        # live authoritative source (e.g. OSRM distance)
    RESEARCHED = "researched"    # real public data (OSM place, Open-Meteo climate)
    ESTIMATE = "estimate"        # computed from a documented rate model
    ASSUMPTION = "assumption"    # planner default, not researched


# --------------------------------------------------------------------------- #
# User input
# --------------------------------------------------------------------------- #


class TravelRequest(BaseModel):
    """Validated trip request coming from the Streamlit form."""

    model_config = ConfigDict(str_strip_whitespace=True)

    origin: str = Field(min_length=2, max_length=80)
    destination: str = Field(min_length=2, max_length=80)
    people: int = Field(ge=1, le=20)
    budget_inr: float = Field(gt=0, le=5_000_000)
    month: str
    days: int = Field(ge=1, le=21)
    rooms: int = Field(ge=1, le=10)
    preferences: list[str] = Field(default_factory=list)
    additional_requirements: str | None = None

    @field_validator("month")
    @classmethod
    def _normalise_month(cls, value: str) -> str:
        key = value.strip().lower()
        if key in _MONTH_ALIASES:
            return _MONTH_ALIASES[key]
        # Accept numeric months "1".."12".
        if key.isdigit() and 1 <= int(key) <= 12:
            return MONTHS[int(key) - 1]
        raise ValueError(f"month must be one of {MONTHS} or 1-12, got {value!r}")

    @field_validator("preferences", mode="before")
    @classmethod
    def _split_preferences(cls, value: object) -> object:
        """Accept a comma separated string as well as a list."""
        if isinstance(value, str):
            parts = [p.strip() for p in value.replace(";", ",").split(",")]
            return [p for p in parts if p]
        return value

    @field_validator("preferences")
    @classmethod
    def _lowercase_preferences(cls, value: list[str]) -> list[str]:
        seen: list[str] = []
        for item in value:
            clean = item.strip().lower()
            if clean and clean not in seen:
                seen.append(clean)
        return seen

    @model_validator(mode="after")
    def _check_consistency(self) -> "TravelRequest":
        if self.origin.lower() == self.destination.lower():
            raise ValueError("origin and destination must be different places")
        if self.rooms > self.people:
            raise ValueError("number of rooms cannot exceed number of travellers")
        return self

    @property
    def month_number(self) -> int:
        return MONTHS.index(self.month) + 1

    @property
    def nights(self) -> int:
        """Hotel nights: one fewer than travel days, minimum one."""
        return max(self.days - 1, 1)


# --------------------------------------------------------------------------- #
# Event log (real execution events only - never hand-written UI strings)
# --------------------------------------------------------------------------- #


class AgentEvent(BaseModel):
    """One thing that actually happened during a run."""

    agent: AgentName
    kind: EventKind
    message: str
    detail: dict | None = None
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


# --------------------------------------------------------------------------- #
# Agent 1 - destination research
# --------------------------------------------------------------------------- #


class Attraction(BaseModel):
    """A real place found through OpenStreetMap (never invented by the LLM)."""

    name: str
    category: str = "attraction"
    lat: float
    lon: float
    duration_hours: float = Field(gt=0, le=12)
    entry_fee_inr: float = Field(ge=0)
    relevance: float = Field(ge=0, le=1)
    seasonal_note: str = ""
    data_quality: DataQuality = DataQuality.RESEARCHED
    source: str = "OpenStreetMap via Overpass API"


class RejectedAttraction(BaseModel):
    name: str
    reason: str


class AttractionCluster(BaseModel):
    """Geographically grouped attractions (greedy distance clustering)."""

    name: str
    attractions: list[Attraction]
    centre_lat: float
    centre_lon: float
    total_hours: float
    max_span_km: float


class SeasonAssessment(BaseModel):
    month: str
    avg_temp_max_c: float | None = None
    avg_temp_min_c: float | None = None
    avg_rain_mm_per_day: float | None = None
    score: float = Field(ge=0, le=100)
    verdict: Literal["excellent", "good", "fair", "poor"]
    reason: str
    data_quality: DataQuality = DataQuality.RESEARCHED
    source: str = "Open-Meteo historical archive"


class DestinationFindings(BaseModel):
    destination: str
    overview: str
    season: SeasonAssessment
    attractions: list[Attraction] = Field(default_factory=list)
    clusters: list[AttractionCluster] = Field(default_factory=list)
    rejected: list[RejectedAttraction] = Field(default_factory=list)
    sightseeing_days: int = Field(ge=0)
    sources: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    data_quality: DataQuality = DataQuality.RESEARCHED


# --------------------------------------------------------------------------- #
# Agent 2 - transport
# --------------------------------------------------------------------------- #

TransportMode = Literal["flight", "train", "bus", "car"]


class TransportOption(BaseModel):
    """One way of getting there, costed by a deterministic tool."""

    option_id: str
    mode: TransportMode
    description: str
    one_way_cost_inr: float = Field(ge=0)      # for all passengers
    round_trip_cost_inr: float = Field(ge=0)
    duration_hours_one_way: float = Field(gt=0)
    passengers: int = Field(ge=1)
    comfort_score: float = Field(ge=0, le=10)
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)
    data_quality: DataQuality = DataQuality.ESTIMATE
    source: str = ""
    assumptions: list[str] = Field(default_factory=list)


class TransportFindings(BaseModel):
    origin: str = ""
    destination: str = ""
    distance_km: float = Field(ge=0)
    distance_quality: DataQuality = DataQuality.ESTIMATE
    options: list[TransportOption] = Field(default_factory=list)
    recommended_id: str = ""
    total_cost_inr: float = Field(ge=0)
    reasoning: str = ""
    warnings: list[str] = Field(default_factory=list)
    data_quality: DataQuality = DataQuality.ESTIMATE
    revision_applied: str = ""


# --------------------------------------------------------------------------- #
# Agent 3 - accommodation
# --------------------------------------------------------------------------- #


class AccommodationOption(BaseModel):
    option_id: str
    name: str
    area: str = ""
    category: str = "hotel"
    rooms: int = Field(ge=1)
    nights: int = Field(ge=1)
    price_per_room_night_inr: float = Field(ge=0)
    total_cost_inr: float = Field(ge=0)
    distance_to_centre_km: float | None = None
    nearest_attractions: list[str] = Field(default_factory=list)
    value_score: float = Field(ge=0, le=10)
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)
    price_quality: DataQuality = DataQuality.ESTIMATE
    location_quality: DataQuality = DataQuality.RESEARCHED
    source: str = ""


class AccommodationFindings(BaseModel):
    destination: str = ""
    rooms: int = Field(ge=1)
    people: int = Field(ge=1)
    nights: int = Field(ge=1)
    options: list[AccommodationOption] = Field(default_factory=list)
    recommended_id: str = ""
    total_cost_inr: float = Field(ge=0)
    reasoning: str = ""
    assumptions: list[str] = Field(default_factory=list)
    data_quality: DataQuality = DataQuality.ESTIMATE
    revision_applied: str = ""


# --------------------------------------------------------------------------- #
# Agent 4 - budget and itinerary
# --------------------------------------------------------------------------- #

BudgetCategory = Literal[
    "transport",
    "accommodation",
    "food",
    "local_transport",
    "activities",
    "buffer",
]


class BudgetLine(BaseModel):
    category: BudgetCategory
    amount_inr: float = Field(ge=0)
    quality: DataQuality
    explanation: str


class BudgetBreakdown(BaseModel):
    budget_inr: float = Field(gt=0)
    lines: list[BudgetLine] = Field(default_factory=list)
    total_inr: float = Field(ge=0)
    remaining_inr: float
    per_person_inr: float = Field(ge=0)
    over_budget: bool
    overspend_inr: float = Field(ge=0)

    def line(self, category: str) -> BudgetLine | None:
        for item in self.lines:
            if item.category == category:
                return item
        return None

    def amount(self, category: str) -> float:
        item = self.line(category)
        return item.amount_inr if item else 0.0


class RevisionRequest(BaseModel):
    """A structured task the budget agent hands to another agent."""

    request_id: str
    target: Literal["destination", "transport", "accommodation"]
    category: BudgetCategory
    savings_needed_inr: float = Field(gt=0)
    max_allowed_inr: float = Field(ge=0)
    instructions: str
    cycle: int = Field(ge=1)


class OptimizationCycle(BaseModel):
    """Before/after comparison recorded for every optimization round."""

    cycle: int = Field(ge=1)
    reason: str
    requests: list[RevisionRequest] = Field(default_factory=list)
    before_total_inr: float = Field(ge=0)
    after_total_inr: float = Field(ge=0)
    savings_inr: float
    outcome: str
    decisions: list[str] = Field(default_factory=list)


class ItineraryActivity(BaseModel):
    block: Literal["Morning", "Afternoon", "Evening"]
    title: str
    location: str = ""
    duration_hours: float = Field(ge=0, le=16)
    cost_inr: float = Field(ge=0)
    note: str = ""


class ItineraryDay(BaseModel):
    day: int = Field(ge=1)
    title: str
    activities: list[ItineraryActivity] = Field(default_factory=list)
    day_cost_inr: float = Field(ge=0)
    notes: str = ""


class FinalPlan(BaseModel):
    """Everything the UI and the PDF report need."""

    request: TravelRequest
    feasible: bool
    overview: str
    days: list[ItineraryDay] = Field(default_factory=list)
    destination: DestinationFindings
    transport: TransportFindings
    accommodation: AccommodationFindings
    budget: BudgetBreakdown
    optimization_history: list[OptimizationCycle] = Field(default_factory=list)
    decision_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    validation_issues: list[str] = Field(default_factory=list)
    shortfall_inr: float = Field(ge=0, default=0.0)
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


# --------------------------------------------------------------------------- #
# LLM decision objects
# --------------------------------------------------------------------------- #
# These are what the LLM is allowed to decide. Facts (coordinates, prices from
# rate models, distances) are supplied to it and copied back by code, so the
# model chooses, but cannot make numbers up.


class ToolPlan(BaseModel):
    """Optional explicit tool plan an agent may return."""

    tool_names: list[str] = Field(default_factory=list)
    reason: str = ""


class AttractionDrop(BaseModel):
    name: str
    reason: str


class DestinationDecision(BaseModel):
    overview: str
    keep: list[str] = Field(default_factory=list)
    drop: list[AttractionDrop] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class TransportDecision(BaseModel):
    recommended_option_id: str
    reasoning: str
    notes: list[str] = Field(default_factory=list)


class AccommodationDecision(BaseModel):
    recommended_option_id: str
    reasoning: str
    backup_option_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class RevisionInstruction(BaseModel):
    target: Literal["destination", "transport", "accommodation"]
    category: BudgetCategory
    savings_target_inr: float = Field(ge=0)
    instructions: str


class BudgetDecision(BaseModel):
    is_acceptable: bool
    rationale: str
    decisions: list[str] = Field(default_factory=list)
    revisions: list[RevisionInstruction] = Field(default_factory=list)


class TripNarrative(BaseModel):
    """The final agent's prose: overview plus the reasons behind its decisions."""

    overview: str
    decision_reasons: list[str] = Field(default_factory=list)
