"""
BioSage — Streamlit interface (product-oriented redesign).

Preserves the deterministic reasoning stack exactly as built:
  - Causal knowledge graph, eligibility rules engine, intervention ranking,
    evidence retrieval, citation system, session memory, verification layer
    all stay untouched in app/knowledge/ and app/agent/. This file only
    changes how that reasoning is PRESENTED.

Product changes made here:
  1. Eligibility Analysis tab — every intervention's pass/fail is now
     inspectable with observed vs. required values (app/knowledge/scoring.py
     `evaluate_all_for_transparency`, no LLM involved).
  2. Friendly data-source messaging — raw exception text never reaches the
     user; see app/services/geo.py. A Data Source Status panel shows what
     succeeded.
  3. Scoring breakdown — every recommendation shows the leverage, confidence,
     context-match and feasibility components that produced its final score.
  4. Executive Dashboard — a Site Health Score, major risks and the priority
     recommendation, computed deterministically (app/knowledge/scoring.py
     `compute_site_health`), shown before the detailed cards.
  5. Product terminology — "Environmental Factors" / "Ecological
     Relationships" / "Management Strategies" / "Evidence Records" /
     "Environmental Intelligence Library" replace the research-prototype
     nouns in every user-facing label. Code and schema names are unchanged.
  6. Visualizations — a site risk radar, a recommendation score comparison
     chart, and a causal-pathway diagram, instead of raw tables alone.
  7. Sidebar reorganized around what a user cares about first: their site,
     its risks, the current analysis, then data sources; technical detail is
     one click away, not the default view.
  8. A product-scope statement at startup so nobody is surprised by what
     BioSage does and does not do.
  9. One-click PDF report export (app/reporting.py).

Run:  streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

# Make `app` importable when Streamlit runs this file directly.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.db import init_db, session_scope  # noqa: E402
from app.llm import llm_available  # noqa: E402
from app.models import Chunk, Document, Intervention, Metric, MetricRelation  # noqa: E402
from app.reporting import build_pdf_report  # noqa: E402

st.set_page_config(
    page_title="BioSage — Environmental Intelligence Platform",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Product-facing terminology (Part 4 of the redesign).
# Internal code, files and the schema keep their original technical names —
# only user-visible labels change.
# ---------------------------------------------------------------------------
LABEL_METRICS = "Environmental Factors"
LABEL_RELATIONS = "Ecological Relationships"
LABEL_INTERVENTIONS = "Management Strategies"
LABEL_CHUNKS = "Evidence Records"
LABEL_KB = "Environmental Intelligence Library"

FAMILY_LABEL = {
    "soil": "Soil", "water": "Water", "land_use": "Land use",
    "biodiversity": "Biodiversity", "climate": "Climate",
    "human_impact": "Human impact", "context": "Context",
}
FAMILY_ICON = {
    "soil": "🌱", "water": "💧", "biodiversity": "🦋",
    "climate": "🌡️", "human_impact": "🧑‍🌾", "land_use": "🌾",
}

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1400px;}
      .bs-hero {
        background: linear-gradient(105deg, #14532d 0%, #166534 45%, #3f6212 100%);
        padding: 1.4rem 1.7rem; border-radius: 14px; color: #f0fdf4;
        margin-bottom: 1.2rem;
      }
      .bs-hero h1 {margin: 0; font-size: 1.75rem; font-weight: 700; color: #f0fdf4;}
      .bs-hero p  {margin: .35rem 0 0; opacity: .88; font-size: .93rem;}
      .bs-card {
        border: 1px solid rgba(128,128,128,.22); border-left: 4px solid #16a34a;
        border-radius: 12px; padding: 1.1rem 1.3rem; margin-bottom: 1rem;
        background: rgba(22,163,74,.04);
      }
      .bs-exec {
        border: 1px solid rgba(128,128,128,.22); border-radius: 14px;
        padding: 1.2rem 1.4rem; margin-bottom: 1.2rem;
        background: linear-gradient(135deg, rgba(22,163,74,.07), rgba(101,163,13,.05));
      }
      .bs-chip {
        display: inline-block; padding: .18rem .6rem; border-radius: 999px;
        font-size: .74rem; font-weight: 600; margin: .15rem .3rem .15rem 0;
        border: 1px solid rgba(128,128,128,.3);
      }
      .bs-chip-soil {background: rgba(180,83,9,.16); color: #b45309;}
      .bs-chip-water {background: rgba(2,132,199,.16); color: #0284c7;}
      .bs-chip-biodiversity {background: rgba(22,163,74,.16); color: #16a34a;}
      .bs-chip-land_use {background: rgba(101,163,13,.16); color: #65a30d;}
      .bs-chip-climate {background: rgba(124,58,237,.16); color: #7c3aed;}
      .bs-chip-human_impact {background: rgba(220,38,38,.16); color: #dc2626;}
      .bs-chip-risk {background: rgba(220,38,38,.14); color: #b91c1c; border-color: rgba(220,38,38,.3);}
      .bs-chip-ok {background: rgba(22,163,74,.14); color: #15803d; border-color: rgba(22,163,74,.3);}
      .bs-chip-warn {background: rgba(217,119,6,.14); color: #b45309; border-color: rgba(217,119,6,.3);}
      .bs-chain {
        font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: .8rem;
        background: rgba(128,128,128,.09); padding: .55rem .75rem;
        border-radius: 8px; line-height: 1.75;
      }
      .bs-muted {color: rgba(128,128,128,.9); font-size: .82rem;}
      .bs-elig-pass {border-left: 4px solid #16a34a; padding: .6rem .9rem; border-radius: 8px;
                     background: rgba(22,163,74,.05); margin-bottom: .5rem;}
      .bs-elig-fail {border-left: 4px solid #dc2626; padding: .6rem .9rem; border-radius: 8px;
                     background: rgba(220,38,38,.05); margin-bottom: .5rem;}
      div[data-testid="stMetricValue"] {font-size: 1.35rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Connecting to the Environmental Intelligence Library…")
def bootstrap() -> dict:
    """Initialise the DB once per server process and read KB statistics."""
    init_db()
    with session_scope() as session:
        stats = {
            "metrics": session.query(Metric).count(),
            "relations": session.query(MetricRelation).count(),
            "interventions": session.query(Intervention).count(),
            "documents": session.query(Document).count(),
            "chunks": session.query(Chunk).count(),
        }
        stats["families"] = sorted({m.family for m in session.query(Metric).all()})
    return stats


@st.cache_data(show_spinner=False)
def metric_catalogue() -> list[dict]:
    """Metric list for the goal picker and the profile editor."""
    with session_scope() as session:
        return [
            {
                "key": m.key,
                "label": m.display_name,
                "family": m.family,
                "unit": m.unit,
                "description": m.description,
                "typical_min": m.typical_min,
                "typical_max": m.typical_max,
            }
            for m in session.query(Metric).order_by(Metric.family, Metric.key).all()
        ]


def _agent():
    """Import the agent lazily so the page renders before LangGraph loads."""
    from app.agent.graph import run_agent

    return run_agent


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def init_state() -> None:
    defaults = {
        "session_id": None,
        "messages": [],        # [{role, content, response?}]
        "last_response": None,
        "profile": {},
        "pending_slots": {},
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


# ---------------------------------------------------------------------------
# Small rendering helpers
# ---------------------------------------------------------------------------
def chip(text: str, family: str = "") -> str:
    return f'<span class="bs-chip bs-chip-{family}">{text}</span>'


def render_product_scoping() -> None:
    """Part 8 — a plain statement of scope so nobody is surprised."""
    with st.expander("What BioSage helps with (and what it doesn't)", expanded=False):
        cols = st.columns(2)
        with cols[0]:
            st.markdown("**BioSage helps with**")
            for line in (
                "Soil health", "Biodiversity", "Pollinators",
                "Drought resilience", "Environmental restoration planning",
            ):
                st.markdown(f"✅ {line}")
        with cols[1]:
            st.markdown("**BioSage does not provide**")
            for line in (
                "Weather forecasting", "Crop price forecasts",
                "Market predictions", "Financial planning",
            ):
                st.markdown(f"❌ {line}")
        st.caption(
            "It reasons over a curated ecological knowledge graph and cited "
            "evidence — it is not a general-purpose chatbot."
        )


def render_data_source_status(status: dict[str, str]) -> None:
    """Part 2 — plain-language status per external data source."""
    if not status:
        return
    st.markdown("**Data sources**")
    for source, state in status.items():
        icon = "✅" if state == "ok" else "⚠️"
        st.markdown(f"{icon} {source}")


def render_executive_dashboard(payload: dict) -> None:
    """Part 5 — the non-technical summary, shown before the detailed cards."""
    health = payload.get("site_health") or {}
    if not health:
        return

    st.markdown('<div class="bs-exec">', unsafe_allow_html=True)
    cols = st.columns([1, 2])

    with cols[0]:
        score = health.get("score", 0)
        colour = "#16a34a" if score >= 70 else ("#d97706" if score >= 45 else "#dc2626")
        st.markdown(
            f"<div style='text-align:center'>"
            f"<div style='font-size:.85rem;color:rgba(128,128,128,.9)'>SITE HEALTH SCORE</div>"
            f"<div style='font-size:3rem;font-weight:800;color:{colour}'>{score}</div>"
            f"<div style='font-size:.85rem;color:rgba(128,128,128,.9)'>out of 100</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with cols[1]:
        if health.get("major_risks"):
            st.markdown("**Major risks**")
            st.markdown(
                " ".join(chip(r, "risk" if False else "human_impact") for r in health["major_risks"]),
                unsafe_allow_html=True,
            )
        priority = health.get("priority_recommendation")
        if priority:
            st.markdown("**Priority recommendation**")
            st.markdown(f"**{priority['name']}** — expected confidence {priority['confidence']:.0%}")
            if priority.get("impacted_families"):
                st.markdown(
                    "Expected impact: " + "  ".join(
                        f"{FAMILY_ICON.get(f, '•')} {FAMILY_LABEL.get(f, f)}"
                        for f in priority["impacted_families"]
                    )
                )
    st.markdown("</div>", unsafe_allow_html=True)


def _normalise(value: float | None, lo: float | None, hi: float | None) -> float:
    """0-100 normalisation for the radar chart. Missing data -> neutral 50."""
    if value is None or lo is None or hi is None or hi <= lo:
        return 50.0
    return max(0.0, min(100.0, (value - lo) / (hi - lo) * 100.0))


def render_risk_radar(profile: dict, catalogue: list[dict]) -> None:
    """Part 6.3 — a five-axis visual read of the site.

    This is a VISUALIZATION AID derived from whichever of the five proxy
    metrics are currently known, not a new scoring model — the authoritative
    numbers are the Site Health Score and the ranked recommendations. Axes
    with no data default to a neutral midpoint and are labelled as such.
    """
    by_key = {m["key"]: m for m in catalogue}
    slots = profile.get("slots", {})

    def value_of(key: str) -> float | None:
        raw = slots.get(key)
        if raw is None:
            return None
        v = raw.get("value") if isinstance(raw, dict) else raw
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    axes = [
        ("Soil health", "soil_organic_carbon"),
        ("Water availability", "water_holding_capacity"),
        ("Biodiversity", "plant_species_richness"),
        ("Pollinators", "pollinator_abundance"),
        ("Drought resilience", "drought_resilience"),
    ]
    labels, values, known = [], [], []
    for label, key in axes:
        meta = by_key.get(key, {})
        v = value_of(key)
        labels.append(label if v is not None else f"{label} (est.)")
        values.append(_normalise(v, meta.get("typical_min"), meta.get("typical_max")))
        known.append(v is not None)

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values + values[:1], theta=labels + labels[:1],
        fill="toself", name="Site", line_color="#16a34a",
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False, margin=dict(l=30, r=30, t=20, b=20), height=340,
    )
    st.plotly_chart(fig, use_container_width=True)
    if not all(known):
        st.caption(
            "Axes marked (est.) default to a neutral midpoint because that "
            "value isn't known yet — not a measured result."
        )


def render_score_comparison(candidates: list[dict]) -> None:
    """Part 6.4 — why the top strategies ranked where they did."""
    if not candidates:
        return
    names = [c.get("title") or c.get("name", "") for c in candidates]
    breakdown = [c.get("score_breakdown", {}) for c in candidates]
    if not any(breakdown):
        return

    fig = go.Figure()
    for component, colour in (
        ("leverage_score", "#16a34a"), ("confidence_score", "#0284c7"),
        ("context_match_score", "#7c3aed"), ("feasibility_score", "#d97706"),
    ):
        fig.add_trace(go.Bar(
            name=component.replace("_score", "").replace("_", " ").title(),
            x=names, y=[b.get(component, 0) for b in breakdown], marker_color=colour,
        ))
    fig.update_layout(
        barmode="group", height=320, margin=dict(l=10, r=10, t=20, b=10),
        yaxis_title="Score component",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_causal_diagram(pathways: list[dict]) -> None:
    """Part 6.1 — the causal chain as a diagram instead of arrow-text only."""
    if not pathways:
        st.caption("No pathway met the strength threshold.")
        return
    dot = ["digraph G {", 'rankdir="LR"; node [shape=box, style="rounded,filled", '
           'fillcolor="#f0fdf4", fontname="Helvetica", fontsize=11];']
    seen_edges = set()
    for pathway in pathways[:5]:
        for step in pathway["steps"]:
            edge = (step["from_metric"], step["to_metric"])
            if edge in seen_edges:
                continue
            seen_edges.add(edge)
            colour = "#16a34a" if step["direction"] == "increases" else "#dc2626"
            arrow = "+" if step["direction"] == "increases" else "-"
            dot.append(
                f'"{step["from_metric"]}" -> "{step["to_metric"]}" '
                f'[color="{colour}", label="{arrow} {step["strength"]:.2f}", fontsize=9];'
            )
    dot.append("}")
    st.graphviz_chart("\n".join(dot), use_container_width=True)


def render_eligibility_analysis(trace: list[dict]) -> None:
    """Part 1 — full pass/fail transparency for every strategy considered."""
    if not trace:
        st.caption("Eligibility analysis was not computed for this run.")
        return
    eligible = [r for r in trace if r["eligible"]]
    rejected = [r for r in trace if not r["eligible"]]
    st.caption(f"{len(eligible)} eligible · {len(rejected)} rejected · {len(trace)} evaluated")

    for report in trace:
        css = "bs-elig-pass" if report["eligible"] else "bs-elig-fail"
        icon = "✅" if report["eligible"] else "❌"
        with st.expander(f"{icon} {report['name']}", expanded=False):
            st.markdown(f'<div class="{css}">{report["summary"]}</div>', unsafe_allow_html=True)
            if report["checks"]:
                st.markdown("**Requirements checked**")
                for check in report["checks"]:
                    if check["passed"] is True:
                        badge = "✅"
                    elif check["passed"] is False:
                        badge = "❌"
                    else:
                        badge = "❓"
                    st.markdown(
                        f"{badge} **{check['requirement']}** — "
                        f"observed: `{check['observed']}`"
                        + (f" · {check['note']}" if check['note'] else "")
                    )


def render_recommendation(rec: dict, index: int) -> None:
    """One recommendation card: headline, metrics, mechanism, evidence, scoring."""
    horizon_label = {
        "short": "Short term (<1 yr)",
        "medium": "Medium term (1–3 yr)",
        "long": "Long term (3 yr+)",
    }.get(rec.get("time_horizon", "medium"), "Medium term")

    families = sorted({m.get("family") for m in rec["impacted_metrics"] if m.get("family")})
    impact_line = "  ".join(f"{FAMILY_ICON.get(f, '•')} {FAMILY_LABEL.get(f, f)}" for f in families)

    st.markdown(
        f'<div class="bs-card"><h4 style="margin:0 0 .2rem">'
        f'{index}. {rec["title"]}</h4>'
        f'<span class="bs-muted">{horizon_label} &nbsp;·&nbsp; '
        f'{rec["confidence_label"]} ({rec["confidence"]:.0%}) &nbsp;·&nbsp; '
        f'{len(rec["impacted_metrics"])} factors affected</span><br>'
        f'<span class="bs-muted">Expected impact: {impact_line}</span></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown("**What to do**")
        st.write(rec["what_to_do"])
        st.markdown("**Why it works**")
        st.write(rec["why_it_works"])
        if rec.get("non_obvious_because"):
            st.info(f"**Why this isn't the obvious answer** — {rec['non_obvious_because']}")

    with right:
        st.markdown("**Projected changes**")
        for impact in rec["impacted_metrics"]:
            arrow = "↑" if impact["direction"] == "increase" else "↓"
            colour = "normal" if impact["direction"] == "increase" else "inverse"
            st.metric(
                label=impact["display_name"] or impact["metric"],
                value=f"{arrow} {impact['magnitude_low']:g}–{impact['magnitude_high']:g}",
                delta=impact["unit"].replace("_", " "),
                delta_color=colour,
            )

    if rec.get("causal_pathway"):
        st.markdown("**Causal chain**")
        chain_html = ""
        for step in rec["causal_pathway"]:
            arrow = "──▶" if step["direction"] == "increases" else "──▷"
            chain_html += (
                f"<div>{step['from_metric']} {arrow} {step['to_metric']} "
                f"<span class='bs-muted'>(strength {step['strength']:.2f})</span><br>"
                f"<span class='bs-muted'>&nbsp;&nbsp;↳ {step['mechanism']}</span></div>"
            )
        st.markdown(f'<div class="bs-chain">{chain_html}</div>', unsafe_allow_html=True)

    cols = st.columns(4)
    with cols[0]:
        with st.expander(f"Citations ({len(rec['citations'])})"):
            for citation in rec["citations"]:
                year = f" ({citation['year']})" if citation.get("year") else ""
                st.markdown(f"**{citation['source']}**{year}")
                if citation.get("publisher"):
                    st.caption(citation["publisher"])
                if citation.get("locator"):
                    st.caption(f"Section: {citation['locator']}")
                if citation.get("url"):
                    st.caption(citation["url"])
                st.divider()
    with cols[1]:
        if rec.get("caveats"):
            with st.expander(f"Caveats ({len(rec['caveats'])})"):
                for caveat in rec["caveats"]:
                    st.markdown(f"- {caveat}")
    with cols[2]:
        if rec.get("monitoring_indicators"):
            with st.expander("How to verify it worked"):
                for indicator in rec["monitoring_indicators"]:
                    st.markdown(f"- {indicator}")
    with cols[3]:
        breakdown = rec.get("score_breakdown")
        if breakdown:
            with st.expander("Scoring breakdown"):
                st.markdown(f"- Leverage: **{breakdown['leverage_score']:.2f}**")
                st.markdown(f"- Confidence: **{breakdown['confidence_score']:.2f}**")
                st.markdown(f"- Context match: **{breakdown['context_match_score']:.2f}**")
                st.markdown(f"- Feasibility: **{breakdown['feasibility_score']:.2f}**")
                st.markdown(f"- **Final score: {breakdown['final_score']:.2f}**")
                st.caption(
                    "Final = leverage × feasibility × context match. "
                    "See the Scoring tab below to compare across all strategies shown."
                )
    st.divider()


def render_response(response, render_key: str = "response") -> None:
    """Render a full AnalysisResponse.

    `render_key` must be a stable identifier (a message index, session id, or
    similar) — NOT a value that changes on every rerun — because it is used
    to give the PDF download button a unique widget key. Streamlit's history
    replay means every past turn's `render_response` call happens again on
    each rerun; without a stable per-call key, two turns that both show a
    download button collide with `StreamlitDuplicateElementId`.
    """
    payload = response.model_dump() if hasattr(response, "model_dump") else response

    # --- follow-up / profile-query branches -----------------------------------
    # Neither ran the reasoning pipeline for this turn, so there is nothing to
    # show beyond the direct answer: no dashboard, no cards, no PDF button.
    if payload["mode"] in ("followup", "profile"):
        st.write(payload.get("diagnosis", ""))
        return

    # --- clarification branch ---------------------------------------------
    if payload["mode"] == "clarify":
        if payload.get("diagnosis"):
            st.write(payload["diagnosis"])
        st.markdown("#### Before I can answer specifically, I need:")
        for question in payload["clarifying_questions"]:
            with st.container(border=True):
                st.markdown(f"**{question['question']}**")
                st.caption(question["why_it_matters"])
                if question.get("unlocks_interventions"):
                    st.caption(
                        f"Unlocks {question['unlocks_interventions']} strategy option(s) "
                        f"· information value {question['information_value']:.2f}"
                    )
        st.caption(
            "You can answer in the chat box, fill the sidebar profile, or give "
            "coordinates on the **Coordinates** tab and let BioSage measure it."
        )
        return

    # --- executive summary --------------------------------------------------
    render_executive_dashboard(payload)

    # --- headline ----------------------------------------------------------
    top = st.columns(3)
    top[0].metric("Recommendations", len(payload["recommendations"]))
    top[1].metric("Ecological pathways", len(payload["causal_pathways"]))
    top[2].metric("Analysis time", f"{payload['elapsed_seconds']:.1f}s")

    if payload.get("site_summary"):
        st.markdown("### Site")
        st.write(payload["site_summary"])
    if payload.get("diagnosis"):
        st.markdown("### Diagnosis")
        st.write(payload["diagnosis"])

    for warning in payload.get("warnings", []):
        st.warning(warning, icon="⚠️")

    if payload["recommendations"]:
        st.markdown("### Recommendations")
        cols = st.columns(2)
        with cols[0]:
            st.caption("Site risk profile")
            render_risk_radar(payload.get("profile", {}), metric_catalogue())
        with cols[1]:
            st.caption("Why each strategy ranked where it did")
            render_score_comparison(payload["recommendations"])

        for index, rec in enumerate(payload["recommendations"], 1):
            render_recommendation(rec, index)
    else:
        synthesis_failed = any(
            "Synthesis failed" in w or "synthesis" in w.lower() for w in payload.get("warnings", [])
        )
        if synthesis_failed:
            st.error(
                "The analysis engine computed a diagnosis, but the write-up step "
                "hit a temporary issue reaching the language model. Your site "
                "profile is saved — try asking again in a moment."
            )
        else:
            st.error(
                "No management strategy passed the evidence and eligibility checks "
                "for this site. See the Eligibility Analysis tab below for exactly "
                "why, or add detail in the sidebar profile and try again."
            )

    # --- report export -------------------------------------------------------
    pdf_bytes = build_pdf_report(payload)
    st.download_button(
        "📄 Download report (PDF)", data=pdf_bytes,
        file_name="biosage_report.pdf", mime="application/pdf",
        use_container_width=False,
        key=f"download_report_{render_key}",
    )

    render_reasoning_trace(payload)


def render_reasoning_trace(payload: dict) -> None:
    """The transparency panel."""
    st.markdown("### Reasoning trace")
    tabs = st.tabs([
        "Eligibility Analysis", "Ecological pathways", "Evidence retrieval",
        "Verification", "Site state",
    ])

    with tabs[0]:
        render_eligibility_analysis(payload.get("eligibility_trace", []))

    with tabs[1]:
        if not payload["causal_pathways"]:
            st.caption("No pathways above the strength threshold.")
        else:
            render_causal_diagram(payload["causal_pathways"])
            st.divider()
        for pathway in payload["causal_pathways"]:
            st.markdown(
                f"**{' → '.join(pathway['nodes'])}**  "
                f"<span class='bs-muted'>strength {pathway['strength']:.3f} · "
                f"~{pathway['lag_months']} months to propagate</span>",
                unsafe_allow_html=True,
            )
            for step in pathway["steps"]:
                st.caption(f"↳ {step['mechanism']}")
            st.divider()

    with tabs[2]:
        trace = payload["retrieval_trace"]
        cols = st.columns(4)
        cols[0].metric("Backend", trace.get("backend", "—"))
        cols[1].metric("Dense hits", trace.get("dense_hits", 0))
        cols[2].metric("Sparse hits", trace.get("sparse_hits", 0))
        cols[3].metric("Curated links", trace.get("structured_hits", 0))
        st.caption("Queries: " + " · ".join(trace.get("queries", [])[:4]))
        for chunk in trace.get("chunks", []):
            badge = "📌 curated" if chunk["structured"] else "🔍 searched"
            with st.expander(
                f"{badge} — {chunk['document_title'][:70]} · {chunk['section_path']}"
            ):
                st.caption(
                    f"{chunk['publisher']} ({chunk['year']}) · "
                    f"fused score {chunk['fused_score']:.4f} · "
                    f"dense rank {chunk['dense_rank']} · sparse rank {chunk['sparse_rank']}"
                )
                st.write(chunk["content"])
                if chunk.get("url"):
                    st.caption(chunk["url"])

    with tabs[3]:
        report = payload["verifier_report"]
        if report.get("passed"):
            st.success("All recommendations passed verification.", icon="✅")
        else:
            st.warning("Some drafts were rejected before you saw them.", icon="🛡️")
        cols = st.columns(3)
        cols[0].metric("Accepted", report.get("accepted", 0))
        cols[1].metric("Rejected", report.get("rejected", 0))
        cols[2].metric("Synthesis retries", report.get("retries_used", 0))
        checks = report.get("deterministic_checks", {})
        if checks:
            st.markdown("**Hard gates applied to every recommendation**")
            st.markdown(
                f"- Minimum factors affected: **{checks.get('min_metrics_per_recommendation')}**\n"
                f"- Citation required: **{checks.get('citation_required')}**\n"
                f"- Generic-phrase filter: **{checks.get('generic_phrase_filter')}**\n"
                f"- Minimum action detail: **{checks.get('min_action_words')} words**"
            )
        if report.get("issues"):
            st.markdown("**Issues caught**")
            for issue in report["issues"]:
                st.caption(
                    f"`{issue.get('issue_type')}` — {issue.get('recommendation_title')}: "
                    f"{issue.get('detail')}"
                )

    with tabs[4]:
        profile = payload["profile"]
        if profile.get("deficient"):
            st.markdown("**Environmental factors below their healthy threshold**")
            st.markdown(
                " ".join(chip(m, "soil") for m in profile["deficient"]),
                unsafe_allow_html=True,
            )
        if profile.get("leverage"):
            st.markdown("**Highest-leverage factors for your goals**")
            for key, score in list(profile["leverage"].items())[:8]:
                st.progress(
                    min(1.0, score / max(profile["leverage"].values())),
                    text=f"{key} — {score:.2f}",
                )
        st.markdown("**Known site values**")
        st.json(profile.get("slots", {}), expanded=False)
        st.markdown("**Site context**")
        st.json(profile.get("context", {}), expanded=False)
        render_data_source_status(payload.get("data_source_status", {}))


# ---------------------------------------------------------------------------
# Sidebar (Part 7 — reorganized around what a user cares about)
# ---------------------------------------------------------------------------
def render_sidebar(stats: dict) -> None:
    with st.sidebar:
        profile = st.session_state.profile or {}
        last = st.session_state.last_response or {}

        # --- Current Site ----------------------------------------------------
        st.markdown("### 📍 Current site")
        if profile.get("latitude") is not None:
            st.markdown(f"Location: `{profile['latitude']:.3f}, {profile['longitude']:.3f}`")
        if profile.get("area_hectares"):
            st.markdown(f"Area: **{profile['area_hectares']:g} ha**")
        if (profile.get("context") or {}).get("land_use_type"):
            st.markdown(f"Land use: **{profile['context']['land_use_type']}**")
        if not profile:
            st.caption("Nothing known yet — describe your land to begin.")

        st.divider()

        # --- Key Risks --------------------------------------------------------
        health = last.get("site_health") or {}
        if health.get("major_risks"):
            st.markdown("### ⚠️ Key risks")
            for risk in health["major_risks"]:
                st.markdown(f"- {risk}")
            st.divider()

        # --- Current Analysis ---------------------------------------------------
        if last.get("recommendations") is not None:
            st.markdown("### 📊 Current analysis")
            cols = st.columns(3)
            cols[0].metric("Strategies", len(last.get("recommendations", [])))
            avg_conf = (
                sum(r["confidence"] for r in last["recommendations"]) / len(last["recommendations"])
                if last.get("recommendations") else 0
            )
            cols[1].metric("Avg. confidence", f"{avg_conf:.0%}" if avg_conf else "—")
            cols[2].metric("Health score", health.get("score", "—"))
            st.divider()

        # --- Data Sources -----------------------------------------------------
        if last.get("data_source_status"):
            render_data_source_status(last["data_source_status"])
            st.divider()

        # --- Full site profile (kept, moved down) ------------------------------
        with st.expander("Full site profile", expanded=False):
            slots = profile.get("slots", {})
            if slots:
                for key, slot in slots.items():
                    value = slot.get("value") if isinstance(slot, dict) else slot
                    provenance = slot.get("provenance", "") if isinstance(slot, dict) else ""
                    icon = {"user_stated": "👤", "measured_api": "🛰️",
                            "modelled": "📐", "assumed": "❓"}.get(provenance, "")
                    st.markdown(
                        f"{icon} **{key}** · `{value}` "
                        f"<span class='bs-muted'>{slot.get('unit','') if isinstance(slot, dict) else ''}</span>",
                        unsafe_allow_html=True,
                    )
                st.caption("👤 you · 🛰️ measured from APIs · 📐 modelled")
            if profile.get("goals"):
                st.markdown("**Goals**")
                st.markdown(" ".join(chip(g, "biodiversity") for g in profile["goals"]),
                            unsafe_allow_html=True)

        # --- Technical / system details (collapsed, preserved in full) ---------
        with st.expander("Technical details", expanded=False):
            llm_ok = llm_available()
            st.markdown(
                f"{'🟢' if llm_ok else '🔴'} **LLM** · `{settings.groq_model}`"
                if llm_ok else "🔴 **LLM** · no `GROQ_API_KEY` set"
            )
            st.markdown(
                f"🟢 **Database** · "
                f"`{'PostgreSQL + pgvector' if settings.is_postgres else 'SQLite'}`"
            )
            st.markdown(f"🟢 **Embeddings** · `{settings.embedding_backend}`")
            if not llm_ok:
                st.error(
                    "Add a Groq API key to `.env` to enable analysis. "
                    "Free key: https://console.groq.com/keys", icon="🔑",
                )
            if stats["chunks"] == 0:
                st.error("The Environmental Intelligence Library is empty. "
                          "Run `python scripts/seed_kb.py --reset`.")
            cols = st.columns(2)
            cols[0].metric(LABEL_METRICS, stats["metrics"])
            cols[1].metric(LABEL_RELATIONS, stats["relations"])
            cols[0].metric(LABEL_INTERVENTIONS, stats["interventions"])
            cols[1].metric(LABEL_CHUNKS, stats["chunks"])
            st.caption("Domains: " + ", ".join(FAMILY_LABEL.get(f, f) for f in stats["families"]))
            if st.session_state.session_id:
                st.caption(f"Session `{st.session_state.session_id[:8]}…`")

        st.divider()
        if st.button("Start a new site", use_container_width=True):
            for key in ("session_id", "messages", "last_response", "profile"):
                st.session_state[key] = None if key == "session_id" else (
                    [] if key == "messages" else {}
                )
            st.rerun()


# ---------------------------------------------------------------------------
# Analysis runner (shared by all input tabs)
# ---------------------------------------------------------------------------
def execute(**kwargs):
    """Run the agent with a live progress narration."""
    run_agent = _agent()
    with st.status("Analysing site…", expanded=True) as status:
        st.write("Parsing input and merging with what's already known…")
        started = time.perf_counter()
        try:
            response = run_agent(session_id=st.session_state.session_id, **kwargs)
        except Exception as exc:
            status.update(label="Analysis failed", state="error")
            st.exception(exc)
            return None
        st.write("Traversing the ecological relationship graph for leverage points…")
        st.write("Checking eligibility of every management strategy…")
        st.write("Retrieving and verifying supporting evidence…")
        status.update(
            label=f"Analysis complete in {time.perf_counter() - started:.1f}s",
            state="complete", expanded=False,
        )

    st.session_state.session_id = response.session_id
    st.session_state.profile = response.profile
    st.session_state.last_response = response.model_dump()
    return response


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    init_state()
    stats = bootstrap()
    render_sidebar(stats)

    st.markdown(
        '<div class="bs-hero"><h1>🌿 BioSage</h1>'
        "<p>An environmental intelligence platform for land management. "
        "Deterministic causal-graph reasoning over a curated knowledge base, "
        "grounded in cited evidence — not a chatbot with opinions.</p></div>",
        unsafe_allow_html=True,
    )
    render_product_scoping()

    tab_chat, tab_json, tab_geo, tab_kb = st.tabs(
        ["💬 Describe your land", "🧾 Structured input", "📍 Coordinates",
         f"📚 {LABEL_KB}"]
    )

    # ---------------- Chat -------------------------------------------------
    with tab_chat:
        if not st.session_state.messages:
            st.caption("Try one of these, or describe your own site:")
            examples = [
                "I have 5 hectares of wheat in a semi-arid area. Soil organic carbon "
                "is 0.3%, rainfall about 420mm a year, and pollinators have "
                "disappeared over the last few seasons.",
                "40 hectares of communal grazing land. Ground cover is down to about "
                "20%, we're overstocked, and the grass species we used to have are gone.",
                "Citrus orchard, 6 ha, heavy spray programme. Fruit set is getting "
                "worse each year and I barely see bees anymore.",
            ]
            for index, example in enumerate(examples):
                if st.button(example, key=f"ex{index}", use_container_width=True):
                    st.session_state.messages.append({"role": "user", "content": example})
                    st.rerun()

        for index, message in enumerate(st.session_state.messages):
            with st.chat_message(message["role"], avatar="🌿" if message["role"] == "assistant" else None):
                if message["role"] == "user":
                    st.write(message["content"])
                else:
                    render_response(message["response"], render_key=f"chat_{index}")

        if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
            with st.chat_message("assistant", avatar="🌿"):
                response = execute(message=st.session_state.messages[-1]["content"])
                if response is not None:
                    st.session_state.messages.append(
                        {"role": "assistant", "content": response.diagnosis,
                         "response": response.model_dump()}
                    )
                    st.rerun()

        if prompt := st.chat_input("Describe your land, or answer the question above…"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.rerun()

    # ---------------- Structured JSON -------------------------------------
    with tab_json:
        st.markdown(
            "Paste a site profile as JSON, or build one with the form. "
            "Unknown values are fine — BioSage will tell you which ones matter most."
        )
        catalogue = metric_catalogue()
        mode = st.radio("Input style", ["Form", "Raw JSON"], horizontal=True,
                        label_visibility="collapsed")

        if mode == "Form":
            cols = st.columns(3)
            land_use = cols[0].selectbox(
                "Land use",
                ["cropland", "pasture", "fallow", "degraded", "agroforestry",
                 "forest", "peri_urban", "wetland"],
            )
            area = cols[1].number_input("Area (hectares)", min_value=0.1, value=5.0, step=0.5)
            crop = cols[2].text_input("Main crop (optional)", "")

            cols = st.columns(3)
            irrigated = cols[0].checkbox("Irrigated")
            watercourse = cols[1].checkbox("Watercourse on site")
            slope = cols[2].number_input("Slope (%)", min_value=0.0, value=0.0, step=0.5)

            goal_options = [m for m in catalogue if m["family"] in ("biodiversity", "soil", "water", "human_impact")]
            goals = st.multiselect(
                f"What {LABEL_METRICS.lower()} do you want to improve?",
                options=[m["key"] for m in goal_options],
                format_func=lambda k: next(m["label"] for m in goal_options if m["key"] == k),
                default=["pollinator_abundance", "plant_species_richness"],
            )

            st.markdown("**Measured values** — fill in whatever you know")
            measurable = [m for m in catalogue if m["unit"] not in ("category", "")]
            chosen = st.multiselect(
                "Add a measurement",
                options=[m["key"] for m in measurable],
                format_func=lambda k: next(
                    f"{m['label']} ({m['unit']})" for m in measurable if m["key"] == k
                ),
                default=["soil_organic_carbon", "rainfall_annual", "crop_diversity"],
            )
            slots: dict = {}
            for row_start in range(0, len(chosen), 3):
                cols = st.columns(3)
                for offset, key in enumerate(chosen[row_start:row_start + 3]):
                    meta = next(m for m in measurable if m["key"] == key)
                    value = cols[offset].number_input(
                        f"{meta['label']} ({meta['unit']})", key=f"slot_{key}", value=0.0,
                        help=meta["description"][:180],
                    )
                    if value:
                        slots[key] = {
                            "value": value, "unit": meta["unit"],
                            "provenance": "user_stated", "confidence": 0.9,
                        }

            context = {"land_use_type": land_use, "is_irrigated": irrigated,
                       "has_watercourse": watercourse}
            if crop:
                context["crop"] = crop
            if slope:
                context["slope_percent"] = slope

            if st.button("Analyse site", type="primary", use_container_width=True):
                response = execute(message="", slots=slots, context=context,
                                   goals=goals, area_hectares=area)
                if response:
                    render_response(response, render_key="json_form")

        else:
            default_payload = {
                "slots": {
                    "soil_organic_carbon": 0.3,
                    "rainfall_annual": 420,
                    "crop_diversity": 1,
                    "pollinator_abundance": 0.2,
                },
                "context": {"land_use_type": "cropland", "crop": "wheat"},
                "goals": ["pollinator_abundance", "plant_species_richness", "yield_stability"],
                "area_hectares": 5,
            }
            raw = st.text_area(
                "Site profile JSON", json.dumps(default_payload, indent=2), height=320
            )
            if st.button("Analyse JSON", type="primary", use_container_width=True):
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError as exc:
                    st.error(f"Invalid JSON: {exc}")
                else:
                    slots = {
                        k: (v if isinstance(v, dict)
                            else {"value": v, "unit": "", "provenance": "user_stated",
                                  "confidence": 0.9})
                        for k, v in payload.get("slots", {}).items()
                    }
                    response = execute(
                        message="", slots=slots,
                        context=payload.get("context", {}),
                        goals=payload.get("goals", []),
                        area_hectares=payload.get("area_hectares"),
                        latitude=payload.get("latitude"),
                        longitude=payload.get("longitude"),
                    )
                    if response:
                        render_response(response, render_key="json_raw")

    # ---------------- Coordinates ------------------------------------------
    with tab_geo:
        st.markdown(
            "Give coordinates and BioSage fetches real measurements instead of "
            "asking you for numbers: **ISRIC SoilGrids** for soil properties, "
            "**Open-Meteo ERA5** for rainfall and temperature normals, and "
            "**GBIF** for observed species records nearby."
        )
        cols = st.columns(4)
        latitude = cols[0].number_input("Latitude", value=19.8762, format="%.5f")
        longitude = cols[1].number_input("Longitude", value=75.3433, format="%.5f")
        area = cols[2].number_input("Area (ha)", min_value=0.1, value=5.0, key="geo_area")
        radius = cols[3].number_input("GBIF radius (km)", min_value=1.0, value=10.0)

        catalogue = metric_catalogue()
        biodiversity_goals = [m for m in catalogue if m["family"] == "biodiversity"]
        goals = st.multiselect(
            "Goals",
            options=[m["key"] for m in biodiversity_goals],
            format_func=lambda k: next(
                m["label"] for m in biodiversity_goals if m["key"] == k
            ),
            default=["pollinator_abundance", "plant_species_richness"],
            key="geo_goals",
        )
        land_use = st.selectbox(
            "Land use", ["cropland", "pasture", "fallow", "degraded", "agroforestry"],
            key="geo_landuse",
        )

        if st.button("Fetch data and analyse", type="primary", use_container_width=True):
            response = execute(
                message="", latitude=latitude, longitude=longitude,
                area_hectares=area, goals=goals,
                context={"land_use_type": land_use, "gbif_radius_km": radius},
            )
            if response:
                render_response(response, render_key="geo")

    # ---------------- Knowledge base ---------------------------------------
    with tab_kb:
        st.markdown(
            f"The {LABEL_KB} is inspectable. This is the substrate the "
            "reasoning runs on — not a black box behind the model."
        )
        cols = st.columns(5)
        cols[0].metric(LABEL_METRICS, stats["metrics"])
        cols[1].metric(LABEL_RELATIONS, stats["relations"])
        cols[2].metric(LABEL_INTERVENTIONS, stats["interventions"])
        cols[3].metric("Source documents", stats["documents"])
        cols[4].metric(LABEL_CHUNKS, stats["chunks"])

        kb_tabs = st.tabs([LABEL_RELATIONS, LABEL_INTERVENTIONS, "Sources", "Search evidence"])

        with kb_tabs[0]:
            from app.knowledge.causal_graph import get_causal_graph

            graph = get_causal_graph()
            view = st.radio("View as", ["Table", "Diagram"], horizontal=True)
            family_filter = st.multiselect(
                "Filter by source domain",
                options=sorted({graph.family.get(n, "") for n in graph.graph.nodes} - {""}),
                format_func=lambda f: FAMILY_LABEL.get(f, f),
            )
            edges = [
                (source, target, data)
                for source, target, data in graph.graph.edges(data=True)
                if not family_filter or graph.family.get(source) in family_filter
            ]
            if view == "Table":
                rows = [
                    {
                        "From": graph.display.get(source, source),
                        "Effect": "increases" if data["direction"] == "increases" else "decreases",
                        "To": graph.display.get(target, target),
                        "Strength": data["strength"],
                        "Lag (mo)": data["lag_months"],
                        "Mechanism": data["mechanism"],
                    }
                    for source, target, data in edges
                ]
                st.dataframe(rows, use_container_width=True, hide_index=True, height=420)
            else:
                shown = edges[:40]
                dot = ['digraph G {', 'rankdir="LR"; node [shape=box, style="rounded,filled", '
                       'fillcolor="#f0fdf4", fontname="Helvetica", fontsize=10];']
                for source, target, data in shown:
                    colour = "#16a34a" if data["direction"] == "increases" else "#dc2626"
                    dot.append(
                        f'"{graph.display.get(source, source)}" -> '
                        f'"{graph.display.get(target, target)}" '
                        f'[color="{colour}", fontsize=8];'
                    )
                dot.append("}")
                st.graphviz_chart("\n".join(dot), use_container_width=True)
                if len(edges) > 40:
                    st.caption(f"Showing 40 of {len(edges)} relationships — narrow with a domain filter to see more legibly.")

        with kb_tabs[1]:
            with session_scope() as session:
                interventions = session.query(Intervention).order_by(Intervention.category).all()
                for intervention in interventions:
                    with st.expander(f"{intervention.name}  ·  `{intervention.key}`"):
                        st.caption(
                            f"{intervention.category} · cost {intervention.cost_tier} · "
                            f"labour {intervention.labour_tier} · {intervention.reversibility}"
                        )
                        st.write(intervention.description)
                        st.markdown(f"**Mechanism** — {intervention.mechanism}")
                        if intervention.non_obvious_note:
                            st.info(intervention.non_obvious_note)

        with kb_tabs[2]:
            with session_scope() as session:
                documents = session.query(Document).order_by(Document.year.desc()).all()
                st.dataframe(
                    [
                        {
                            "Title": d.title, "Publisher": d.publisher, "Year": d.year,
                            "Type": d.doc_type, "Tier": d.evidence_tier, "URL": d.url,
                        }
                        for d in documents
                    ],
                    use_container_width=True, hide_index=True,
                )
            st.caption(
                "Corpus documents are curated paraphrased summaries of the cited "
                "primary sources, written for this project — see the README for how "
                "to replace them with the original PDFs."
            )

        with kb_tabs[3]:
            query = st.text_input("Search the evidence corpus",
                                  "soil carbon and drought resilience")
            if query:
                from app.knowledge.retriever import HybridRetriever

                with session_scope() as session:
                    trace = HybridRetriever(session).retrieve(queries=[query], top_k=5)
                st.caption(
                    f"Backend `{trace.backend}` · dense {trace.dense_hits} · "
                    f"sparse {trace.sparse_hits}"
                )
                for chunk in trace.chunks:
                    with st.expander(
                        f"{chunk.document_title[:70]} · {chunk.section_path} "
                        f"(score {chunk.fused_score:.4f})"
                    ):
                        st.write(chunk.content)
                        st.caption(f"{chunk.publisher} ({chunk.year}) · {chunk.url}")


if __name__ == "__main__":
    main()
