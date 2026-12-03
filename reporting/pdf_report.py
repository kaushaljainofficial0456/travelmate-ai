"""
PDF report generation for the finished plan.

Uses ReportLab (already installed, no external service). The report is a plain
academic-style document: overview, transport, stay, budget, day-wise itinerary,
optimization history and an explicit data-quality legend, so nothing in the PDF
can be mistaken for a confirmed booking.
"""

from __future__ import annotations

from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from models.schemas import FinalPlan

QUALITY_LABEL = {
    "verified": "verified (live source)",
    "researched": "researched (public data)",
    "estimate": "estimate (model)",
    "assumption": "assumption (planner default)",
}


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": base["Title"],
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontSize=15, spaceBefore=12, spaceAfter=6
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4
        ),
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontSize=9.5, leading=13),
        "small": ParagraphStyle("Small", parent=base["BodyText"], fontSize=8, leading=10),
    }


def _money(value: float) -> str:
    return f"INR {value:,.0f}"


def _table(rows: list[list[str]], widths: list[float], header: bool = True) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#BBBBBB")),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
        ]
    table.setStyle(TableStyle(style))
    return table


def build_pdf(plan: FinalPlan) -> bytes:
    """Render the whole plan as a PDF and return the file bytes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"TravelMate AI - {plan.request.destination}",
    )
    styles = _styles()
    request = plan.request
    story: list = []

    # --- Title ---------------------------------------------------------------
    story.append(Paragraph("TravelMate AI - Travel Plan", styles["title"]))
    story.append(
        Paragraph(
            f"{request.origin} to {request.destination} | {request.days} days in "
            f"{request.month} | {request.people} traveller(s) | {request.rooms} room(s)",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            f"Generated {plan.generated_at}. Budget {_money(request.budget_inr)}, "
            f"estimated cost {_money(plan.budget.total_inr)}, "
            f"remaining {_money(plan.budget.remaining_inr)}. "
            + ("<b>Within budget.</b>" if plan.feasible else
               f"<b>Over budget by {_money(plan.shortfall_inr)}: no feasible plan was found.</b>"),
            styles["body"],
        )
    )
    story.append(Spacer(1, 6))
    story.append(Paragraph(plan.overview, styles["body"]))

    # --- Data honesty legend -------------------------------------------------
    story.append(Paragraph("How to read the data in this report", styles["h1"]))
    legend_rows = [["Label", "Meaning"]]
    for key, text in QUALITY_LABEL.items():
        legend_rows.append([key, text])
    story.append(
        _table(
            legend_rows,
            [40 * mm, 130 * mm],
        )
    )
    story.append(
        Paragraph(
            "Attraction names and coordinates come from OpenStreetMap, and climate "
            "figures from the Open-Meteo historical archive. Fares, hotel tariffs, food "
            "and local transport are planning estimates from documented models, not live "
            "prices or availability, and nothing in this report is a booking.",
            styles["small"],
        )
    )

    # --- Transport -----------------------------------------------------------
    story.append(Paragraph("Transport", styles["h1"]))
    chosen = next(
        (o for o in plan.transport.options if o.option_id == plan.transport.recommended_id), None
    )
    story.append(
        Paragraph(
            f"Road distance {plan.transport.distance_km} km "
            f"({plan.transport.distance_quality.value}). Recommended: "
            f"<b>{chosen.description if chosen else 'n/a'}</b> at "
            f"<b>{_money(plan.transport.total_cost_inr)}</b> return for "
            f"{request.people} traveller(s).",
            styles["body"],
        )
    )
    rows = [["Mode", "Return cost", "Hours each way", "Comfort", "Data"]]
    for option in plan.transport.options:
        rows.append(
            [
                f"{option.mode.upper()}{' (chosen)' if option.option_id == plan.transport.recommended_id else ''}",
                _money(option.round_trip_cost_inr),
                f"{option.duration_hours_one_way:.1f}",
                f"{option.comfort_score:.1f}/10",
                option.data_quality.value,
            ]
        )
    story.append(_table(rows, [35 * mm, 35 * mm, 32 * mm, 22 * mm, 30 * mm]))
    story.append(Paragraph(f"Reasoning: {plan.transport.reasoning}", styles["small"]))

    # --- Accommodation -------------------------------------------------------
    story.append(Paragraph("Accommodation", styles["h1"]))
    stay = next(
        (o for o in plan.accommodation.options if o.option_id == plan.accommodation.recommended_id),
        None,
    )
    if stay:
        story.append(
            Paragraph(
                f"<b>{stay.name}</b> ({stay.category}) - {request.rooms} room(s) x "
                f"{request.nights} night(s) at about {_money(stay.price_per_room_night_inr)} "
                f"per room per night = <b>{_money(stay.total_cost_inr)}</b>. "
                f"{stay.distance_to_centre_km} km from the attraction centre. "
                f"Price is an estimate; the property and its location are researched.",
                styles["body"],
            )
        )
    rows = [["Option", "Category", "Per room/night", "Total", "Distance", "Value"]]
    for option in plan.accommodation.options[:5]:
        rows.append(
            [
                option.name[:38],
                option.category,
                _money(option.price_per_room_night_inr),
                _money(option.total_cost_inr),
                f"{option.distance_to_centre_km} km" if option.distance_to_centre_km is not None else "n/a",
                f"{option.value_score}/10",
            ]
        )
    story.append(_table(rows, [45 * mm, 24 * mm, 28 * mm, 24 * mm, 20 * mm, 16 * mm]))

    # --- Budget --------------------------------------------------------------
    story.append(Paragraph("Budget breakdown", styles["h1"]))
    rows = [["Category", "Amount", "Data quality", "How it was calculated"]]
    for line in plan.budget.lines:
        rows.append(
            [
                line.category.replace("_", " "),
                _money(line.amount_inr),
                line.quality.value,
                Paragraph(line.explanation, styles["small"]),
            ]
        )
    rows.append(["Total", _money(plan.budget.total_inr), "", ""])
    rows.append(["Budget", _money(plan.budget.budget_inr), "", ""])
    rows.append(
        [
            "Remaining" if plan.budget.remaining_inr >= 0 else "Shortfall",
            _money(abs(plan.budget.remaining_inr)),
            "",
            "",
        ]
    )
    story.append(_table(rows, [28 * mm, 26 * mm, 24 * mm, 92 * mm]))
    story.append(
        Paragraph(
            f"Per person: {_money(plan.budget.per_person_inr)}.", styles["small"]
        )
    )

    story.append(PageBreak())

    # --- Itinerary -----------------------------------------------------------
    story.append(Paragraph("Day-wise itinerary", styles["h1"]))
    for day in plan.days:
        story.append(Paragraph(f"Day {day.day} - {day.title}", styles["h2"]))
        rows = [["Block", "Activity", "Hours", "Cost"]]
        for activity in day.activities:
            rows.append(
                [
                    activity.block,
                    Paragraph(activity.title, styles["small"]),
                    f"{activity.duration_hours:.1f}" if activity.duration_hours else "-",
                    _money(activity.cost_inr) if activity.cost_inr else "-",
                ]
            )
        story.append(_table(rows, [22 * mm, 110 * mm, 16 * mm, 22 * mm]))
        if day.notes:
            story.append(Paragraph(f"Note: {day.notes}", styles["small"]))
        story.append(Spacer(1, 4))

    # --- Attractions ---------------------------------------------------------
    story.append(Paragraph("Researched attractions", styles["h1"]))
    rows = [["Attraction", "Type", "Hours", "Entry (per person)", "Relevance"]]
    for attraction in plan.destination.attractions:
        rows.append(
            [
                Paragraph(attraction.name, styles["small"]),
                attraction.category,
                f"{attraction.duration_hours:.1f}",
                _money(attraction.entry_fee_inr),
                f"{attraction.relevance:.2f}",
            ]
        )
    story.append(_table(rows, [60 * mm, 28 * mm, 16 * mm, 32 * mm, 24 * mm]))
    story.append(
        Paragraph(
            f"Season: {plan.destination.season.verdict} "
            f"({plan.destination.season.score}/100). {plan.destination.season.reason}",
            styles["small"],
        )
    )

    # --- Optimization history ------------------------------------------------
    story.append(Paragraph("Optimization history", styles["h1"]))
    if plan.optimization_history:
        rows = [["Round", "Trigger", "Before", "After", "Savings", "Outcome"]]
        for cycle in plan.optimization_history:
            rows.append(
                [
                    str(cycle.cycle),
                    Paragraph(cycle.reason, styles["small"]),
                    _money(cycle.before_total_inr),
                    _money(cycle.after_total_inr),
                    _money(cycle.savings_inr),
                    Paragraph(cycle.outcome, styles["small"]),
                ]
            )
        story.append(_table(rows, [14 * mm, 42 * mm, 24 * mm, 24 * mm, 22 * mm, 44 * mm]))
    else:
        story.append(
            Paragraph(
                "The first plan already fit the budget, so no optimization round was needed.",
                styles["body"],
            )
        )

    # --- Reasons -------------------------------------------------------------
    story.append(Paragraph("Why these decisions", styles["h1"]))
    story.append(
        ListFlowable(
            [ListItem(Paragraph(reason, styles["small"])) for reason in plan.decision_reasons],
            bulletType="bullet",
        )
    )

    # --- Warnings ------------------------------------------------------------
    if plan.warnings or plan.validation_issues:
        story.append(Paragraph("Warnings and limitations", styles["h1"]))
        items = [ListItem(Paragraph(w, styles["small"])) for w in plan.warnings]
        items += [ListItem(Paragraph(v, styles["small"])) for v in plan.validation_issues]
        story.append(ListFlowable(items, bulletType="bullet"))

    doc.build(story)
    return buffer.getvalue()
