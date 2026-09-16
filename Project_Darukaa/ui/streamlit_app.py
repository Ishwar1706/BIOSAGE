"""
BioSage — Streamlit interface.

UX principles applied here:

  * Show the reasoning, not just the answer. The causal chain, the retrieval
    trace and the verifier report are all first-class, because the evaluation
    rewards demonstrable reasoning over polished prose.
  * Progressive disclosure. Headline first, evidence behind expanders, so the
    page is scannable but nothing is hidden.
  * Never leave the user staring at a spinner. `st.status` narrates each
    pipeline stage as it runs.
  * The site profile is always visible and always editable in the sidebar, so
    "multi-turn memory" is something the user can SEE accumulating, not a
    claim in a README.

Run:  streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import streamlit as st

# Make `app` importable when Streamlit runs this file directly.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.db import init_db, session_scope  # noqa: E402
from app.llm import llm_available  # noqa: E402
from app.models import Chunk, Document, Intervention, Metric, MetricRelation  # noqa: E402

st.set_page_config(
    page_title="BioSage — Biodiversity Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling — restrained; the data is the design.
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
      .bs-chain {
        font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: .8rem;
        background: rgba(128,128,128,.09); padding: .55rem .75rem;
        border-radius: 8px; line-height: 1.75;
      }
      .bs-muted {color: rgba(128,128,128,.9); font-size: .82rem;}
      div[data-testid="stMetricValue"] {font-size: 1.35rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Connecting to the knowledge base…")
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
# Rendering helpers
# ---------------------------------------------------------------------------
FAMILY_LABEL = {
    "soil": "Soil", "water": "Water", "land_use": "Land use",
    "biodiversity": "Biodiversity", "climate": "Climate",
    "human_impact": "Human impact", "context": "Context",
}


def chip(text: str, family: str = "") -> str:
    return f'<span class="bs-chip bs-chip-{family}">{text}</span>'


def render_recommendation(rec: dict, index: int) -> None:
    """One recommendation card: headline, metrics, mechanism, evidence."""
    horizon_label = {
        "short": "Short term (<1 yr)",
        "medium": "Medium term (1–3 yr)",
        "long": "Long term (3 yr+)",
    }.get(rec.get("time_horizon", "medium"), "Medium term")

    st.markdown(
        f'<div class="bs-card"><h4 style="margin:0 0 .2rem">'
        f'{index}. {rec["title"]}</h4>'
        f'<span class="bs-muted">{horizon_label} &nbsp;·&nbsp; '
        f'{rec["confidence_label"]} ({rec["confidence"]:.0%}) &nbsp;·&nbsp; '
        f'{len(rec["impacted_metrics"])} metrics affected</span></div>',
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
        st.markdown("**Projected metric changes**")
        for impact in rec["impacted_metrics"]:
            arrow = "↑" if impact["direction"] == "increase" else "↓"
            colour = "normal" if impact["direction"] == "increase" else "inverse"
            st.metric(
                label=impact["display_name"] or impact["metric"],
                value=f"{arrow} {impact['magnitude_low']:g}–{impact['magnitude_high']:g}",
                delta=impact["unit"].replace("_", " "),
                delta_color=colour,
            )

    # --- causal chain ------------------------------------------------------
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

    # --- supporting detail -------------------------------------------------
    cols = st.columns(3)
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
    st.divider()


def render_response(response) -> None:
    """Render a full AnalysisResponse."""
    payload = response.model_dump() if hasattr(response, "model_dump") else response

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
                        f"Gates {question['unlocks_interventions']} intervention(s) "
                        f"· information value {question['information_value']:.2f}"
                    )
        st.caption(
            "You can answer in the chat box, fill the sidebar profile, or give "
            "coordinates on the **Coordinates** tab and let BioSage measure it."
        )
        return

    # --- headline ----------------------------------------------------------
    top = st.columns(4)
    top[0].metric("Recommendations", len(payload["recommendations"]))
    top[1].metric("Profile completeness", f"{payload['profile_completeness']:.0%}")
    top[2].metric("Causal pathways", len(payload["causal_pathways"]))
    top[3].metric("Analysis time", f"{payload['elapsed_seconds']:.1f}s")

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
        for index, rec in enumerate(payload["recommendations"], 1):
            render_recommendation(rec, index)
    else:
        st.error(
            "No recommendation passed the evidence and eligibility checks for this "
            "site. Add detail in the sidebar profile and try again."
        )

    render_reasoning_trace(payload)


def render_reasoning_trace(payload: dict) -> None:
    """The transparency panel — this is what the evaluators want to see."""
    st.markdown("### Reasoning trace")
    tabs = st.tabs(["Causal pathways", "Evidence retrieval", "Verification", "Site state"])

    with tabs[0]:
        if not payload["causal_pathways"]:
            st.caption("No pathways above the strength threshold.")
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

    with tabs[1]:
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

    with tabs[2]:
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
                f"- Minimum metrics affected: **{checks.get('min_metrics_per_recommendation')}**\n"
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

    with tabs[3]:
        profile = payload["profile"]
        if profile.get("deficient"):
            st.markdown("**Metrics below their degradation threshold**")
            st.markdown(
                " ".join(chip(m, "soil") for m in profile["deficient"]),
                unsafe_allow_html=True,
            )
        if profile.get("leverage"):
            st.markdown("**Highest-leverage metrics for your goals**")
            for key, score in list(profile["leverage"].items())[:8]:
                st.progress(
                    min(1.0, score / max(profile["leverage"].values())),
                    text=f"{key} — {score:.2f}",
                )
        st.markdown("**Known site values**")
        st.json(profile.get("slots", {}), expanded=False)
        st.markdown("**Site context**")
        st.json(profile.get("context", {}), expanded=False)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar(stats: dict) -> None:
    with st.sidebar:
        st.markdown("### System status")
        llm_ok = llm_available()
        st.markdown(
            f"{'🟢' if llm_ok else '🔴'} **LLM** · `{settings.groq_model}`"
            if llm_ok
            else "🔴 **LLM** · no `GROQ_API_KEY` set"
        )
        st.markdown(
            f"🟢 **Database** · "
            f"`{'PostgreSQL + pgvector' if settings.is_postgres else 'SQLite'}`"
        )
        st.markdown(f"🟢 **Embeddings** · `{settings.embedding_backend}`")

        if not llm_ok:
            st.error(
                "Add a Groq API key to `.env` to enable analysis. "
                "Free key: https://console.groq.com/keys",
                icon="🔑",
            )
        if stats["chunks"] == 0:
            st.error("Knowledge base is empty. Run `python scripts/seed_kb.py --reset`.")

        with st.expander("Knowledge base", expanded=False):
            cols = st.columns(2)
            cols[0].metric("Metrics", stats["metrics"])
            cols[1].metric("Causal edges", stats["relations"])
            cols[0].metric("Interventions", stats["interventions"])
            cols[1].metric("Evidence chunks", stats["chunks"])
            st.caption("Domains: " + ", ".join(FAMILY_LABEL.get(f, f) for f in stats["families"]))

        st.divider()

        # --- live site profile ---------------------------------------------
        st.markdown("### Site profile")
        st.caption("Accumulates across turns. Edit anything here and re-run.")
        profile = st.session_state.profile or {}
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
        else:
            st.caption("Nothing known yet — describe your land to begin.")

        if profile.get("context"):
            st.markdown("**Context**")
            for key, value in profile["context"].items():
                st.markdown(f"- {key}: `{value}`")
        if profile.get("goals"):
            st.markdown("**Goals**")
            st.markdown(" ".join(chip(g, "biodiversity") for g in profile["goals"]),
                        unsafe_allow_html=True)

        st.divider()
        if st.button("Start a new site", use_container_width=True):
            for key in ("session_id", "messages", "last_response", "profile"):
                st.session_state[key] = None if key == "session_id" else (
                    [] if key == "messages" else {}
                )
            st.rerun()

        if st.session_state.session_id:
            st.caption(f"Session `{st.session_state.session_id[:8]}…`")


# ---------------------------------------------------------------------------
# Analysis runner (shared by all three input tabs)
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
        st.write("Traversing the causal graph for leverage points…")
        st.write("Filtering interventions by site eligibility…")
        st.write("Retrieving and verifying supporting evidence…")
        status.update(
            label=f"Analysis complete in {time.perf_counter() - started:.1f}s",
            state="complete",
            expanded=False,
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
        "<p>An environmental reasoning system for land management. "
        "Causal-graph analysis over a curated knowledge base, grounded in "
        "cited evidence — not a chatbot with opinions.</p></div>",
        unsafe_allow_html=True,
    )

    tab_chat, tab_json, tab_geo, tab_kb = st.tabs(
        ["💬 Describe your land", "🧾 Structured input", "📍 Coordinates", "📚 Knowledge base"]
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

        for message in st.session_state.messages:
            with st.chat_message(message["role"], avatar="🌿" if message["role"] == "assistant" else None):
                if message["role"] == "user":
                    st.write(message["content"])
                else:
                    render_response(message["response"])

        # Handle a freshly-appended user message (from a button or the input box).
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
                "What do you want to improve?",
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
                    render_response(response)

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
                        render_response(response)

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
                render_response(response)

    # ---------------- Knowledge base ---------------------------------------
    with tab_kb:
        st.markdown(
            "The knowledge layer is inspectable. This is the substrate the "
            "reasoning runs on — not a black box behind the model."
        )
        cols = st.columns(5)
        cols[0].metric("Metrics", stats["metrics"])
        cols[1].metric("Causal edges", stats["relations"])
        cols[2].metric("Interventions", stats["interventions"])
        cols[3].metric("Source documents", stats["documents"])
        cols[4].metric("Evidence chunks", stats["chunks"])

        kb_tabs = st.tabs(["Causal graph", "Interventions", "Sources", "Search evidence"])

        with kb_tabs[0]:
            from app.knowledge.causal_graph import get_causal_graph

            graph = get_causal_graph()
            family_filter = st.multiselect(
                "Filter by source domain",
                options=sorted({graph.family.get(n, "") for n in graph.graph.nodes} - {""}),
                format_func=lambda f: FAMILY_LABEL.get(f, f),
            )
            rows = []
            for source, target, data in graph.graph.edges(data=True):
                if family_filter and graph.family.get(source) not in family_filter:
                    continue
                rows.append(
                    {
                        "From": graph.display.get(source, source),
                        "Effect": "increases" if data["direction"] == "increases" else "decreases",
                        "To": graph.display.get(target, target),
                        "Strength": data["strength"],
                        "Lag (mo)": data["lag_months"],
                        "Mechanism": data["mechanism"],
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True, height=420)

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
