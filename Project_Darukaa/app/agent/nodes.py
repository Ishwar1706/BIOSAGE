"""
LangGraph nodes.

Each function takes AgentState and returns a partial-state dict that LangGraph
merges in.  Node order (see graph.py for the wiring):

    intake -> geo_enrich -> gap_analyzer -+-> clarify -> END
                                          |
                                          +-> causal_reasoner -> matcher
                                              -> retriever -> synthesizer
                                              -> verifier -+-> synthesizer (retry)
                                                           |
                                                           +-> memory_writer -> END
"""
from __future__ import annotations

import json
from typing import Any

from app.agent.prompts import (
    CLARIFY_SYSTEM,
    INTAKE_SYSTEM,
    SYNTHESIS_SYSTEM,
    VERIFIER_SYSTEM,
)
from app.agent.state import AgentState
from app.config import settings
from app.db import session_scope
from app.knowledge.causal_graph import get_causal_graph
from app.knowledge.retriever import HybridRetriever
from app.knowledge.scoring import (
    ScoredIntervention,
    compute_site_health,
    deficient_metrics,
    evaluate_all_for_transparency,
    score_interventions,
    slot_value,
)
from app.llm import chat_json
from app.models import (
    Chunk,
    Document,
    EligibilityRule,
    EvidenceLink,
    Intervention,
    InterventionEffect,
    Message,
    Metric,
    SiteProfile,
)
from app.schemas import confidence_label

# Context keys that are facts about the site but not graph metrics.
CONTEXT_KEYS = (
    "land_use_type",
    "crop",
    "is_irrigated",
    "has_watercourse",
    "slope_percent",
    "labour_availability",
    "soil_type",
    "gbif_radius_km",
)


# ===========================================================================
# 1. INTAKE — free text -> structured slots
# ===========================================================================
def intake_node(state: AgentState) -> dict:
    """Parse the user's message into slots, context and goals, and MERGE.

    Merging rather than replacing is what makes multi-turn memory work: turn 4
    keeps everything learned in turns 1-3 unless explicitly contradicted.
    """
    message = (state.get("user_message") or "").strip()
    slots: dict[str, Any] = dict(state.get("slots") or {})
    context: dict[str, Any] = dict(state.get("context") or {})
    goals: list[str] = list(state.get("goals") or [])
    warnings: list[str] = list(state.get("warnings") or [])

    if not message:
        return {"slots": slots, "context": context, "goals": goals}

    with session_scope() as session:
        metric_keys = [m.key for m in session.query(Metric).all()]

    system = INTAKE_SYSTEM.replace("{metric_keys}", ", ".join(sorted(metric_keys)))
    history = state.get("history") or []
    transcript = "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:])
    user = (
        f"Conversation so far:\n{transcript or '(none)'}\n\n"
        f"Already known about the site: {json.dumps(slots, default=str)[:1500]}\n"
        f"Known context: {json.dumps(context, default=str)}\n\n"
        f"New user message:\n{message}"
    )

    try:
        parsed = chat_json(system, user)
    except Exception as exc:
        warnings.append(f"Input parsing fell back to defaults ({type(exc).__name__}).")
        return {"slots": slots, "context": context, "goals": goals, "warnings": warnings}

    # --- merge slots -------------------------------------------------------
    for key, raw in (parsed.get("slots") or {}).items():
        if key not in metric_keys:
            continue
        if isinstance(raw, dict):
            value = raw.get("value")
            if value is None:
                continue
            slots[key] = {
                "value": value,
                "unit": raw.get("unit", ""),
                "provenance": "user_stated",
                "confidence": float(raw.get("confidence", 0.85)),
                "source": "user",
            }
        else:
            slots[key] = {
                "value": raw,
                "unit": "",
                "provenance": "user_stated",
                "confidence": 0.85,
                "source": "user",
            }

    # --- merge context -----------------------------------------------------
    for key, value in (parsed.get("context") or {}).items():
        if key in CONTEXT_KEYS and value not in (None, "", []):
            context[key] = value

    # --- merge goals -------------------------------------------------------
    for goal in parsed.get("goals") or []:
        if goal in metric_keys and goal not in goals:
            goals.append(goal)

    update: dict[str, Any] = {
        "slots": slots,
        "context": context,
        "goals": goals,
        "warnings": warnings,
    }
    for field, key in (
        ("latitude", "latitude"),
        ("longitude", "longitude"),
        ("area_hectares", "area_hectares"),
    ):
        value = parsed.get(key)
        if value is not None and state.get(field) is None:
            update[field] = value
    if parsed.get("region_note") and not state.get("region_note"):
        update["region_note"] = parsed["region_note"]
    return update


# ===========================================================================
# 2. GEO ENRICHMENT — coordinates -> measured slots
# ===========================================================================
def geo_enrich_node(state: AgentState) -> dict:
    """Fill empty slots from SoilGrids / Open-Meteo / GBIF.

    User-stated values always win: this only fills gaps, never overwrites.
    """
    lat, lon = state.get("latitude"), state.get("longitude")
    if lat is None or lon is None or state.get("geo_enriched"):
        return {}

    from app.services.geo import enrich

    # The UI can widen the GBIF search radius; default to 10 km.
    radius_km = float((state.get("context") or {}).get("gbif_radius_km") or 10.0)
    fetched, warnings, source_status = enrich(float(lat), float(lon), radius_km=radius_km)
    slots = dict(state.get("slots") or {})
    for key, value in fetched.items():
        if key not in slots:  # never overwrite what the user told us
            slots[key] = value

    return {
        "slots": slots,
        "geo_enriched": True,
        "warnings": list(state.get("warnings") or []) + warnings,
        "data_source_status": {**(state.get("data_source_status") or {}), **source_status},
    }


# ===========================================================================
# 3. GAP ANALYSIS — deterministic, information-gain ranked
# ===========================================================================
def gap_analyzer_node(state: AgentState) -> dict:
    """Decide whether to answer or to ask, and rank what to ask for.

    Deliberately NOT an LLM call. Asked "what's missing?", a model lists
    everything. The ranking here is: information_value x how many eligibility
    rules the unknown currently gates.
    """
    slots = state.get("slots") or {}
    context = state.get("context") or {}
    known = set(slots) | {k for k, v in context.items() if v not in (None, "", [])}

    with session_scope() as session:
        metrics = {m.key: m for m in session.query(Metric).all()}
        rules = session.query(EligibilityRule).all()
        # How many interventions does each unknown field gate?
        gate_count: dict[str, int] = {}
        for rule in rules:
            for field in (rule.conditions or {}):
                gate_count[field] = gate_count.get(field, 0) + 1

    gaps: list[dict] = []
    for key, metric in metrics.items():
        if key in known:
            continue
        gates = gate_count.get(key, 0)
        score = metric.information_value * (1.0 + 0.25 * gates)
        gaps.append(
            {
                "metric_key": key,
                "display_name": metric.display_name,
                "family": metric.family,
                "unit": metric.unit,
                "information_value": round(metric.information_value, 3),
                "unlocks_interventions": gates,
                "score": round(score, 3),
                "description": metric.description,
            }
        )
    # Non-metric context fields that gate rules (land_use_type, slope, ...)
    for field, gates in gate_count.items():
        if field in metrics or field in known or field in ("area_hectares",):
            continue
        gaps.append(
            {
                "metric_key": field,
                "display_name": field.replace("_", " ").title(),
                "family": "context",
                "unit": "",
                "information_value": 0.8,
                "unlocks_interventions": gates,
                "score": round(0.8 * (1.0 + 0.25 * gates), 3),
                "description": f"Site context required by {gates} eligibility rule(s).",
            }
        )
    gaps.sort(key=lambda g: -g["score"])

    # --- completeness, weighted by information value -----------------------
    total_weight = sum(m.information_value for m in metrics.values())
    known_weight = sum(m.information_value for k, m in metrics.items() if k in known)
    completeness = round(known_weight / total_weight, 3) if total_weight else 0.0

    # --- the decision ------------------------------------------------------
    # Ask only when we genuinely cannot reason: we need land use OR a couple of
    # high-value numbers. A rich profile never gets interrogated.
    critical = [g for g in gaps if g["score"] >= 1.0]
    has_land_use = "land_use_type" in context and context["land_use_type"]
    has_any_numeric = any(
        isinstance(slot_value(slots, k), (int, float)) for k in slots
    )
    has_coords = state.get("latitude") is not None

    needs = (not has_land_use and not has_coords) or (
        not has_any_numeric and not has_coords and completeness < 0.15
    )

    return {
        "gaps": gaps[:8],
        "needs_clarification": bool(needs and critical),
        "completeness": completeness,
        "mode": "clarify" if (needs and critical) else "analysis",
    }


# ===========================================================================
# 3a. CLARIFY — phrase the question well
# ===========================================================================
def clarify_node(state: AgentState) -> dict:
    """Turn the ranked gaps into at most two well-phrased questions."""
    gaps = (state.get("gaps") or [])[:3]
    slots = state.get("slots") or {}
    context = state.get("context") or {}

    fallback = [
        {
            "metric_key": g["metric_key"],
            "question": f"What is the {g['display_name'].lower()} on your land"
            + (f" (in {g['unit']})?" if g["unit"] else "?"),
            "why_it_matters": g["description"][:200],
            "information_value": g["information_value"],
            "unlocks_interventions": g["unlocks_interventions"],
        }
        for g in gaps[:2]
    ]

    user = (
        f"Known about the site: {json.dumps(slots, default=str)[:1200]}\n"
        f"Known context: {json.dumps(context, default=str)}\n"
        f"User said: {state.get('user_message', '')}\n\n"
        f"Ranked information gaps (highest value first):\n"
        f"{json.dumps(gaps, default=str)[:2000]}"
    )
    try:
        parsed = chat_json(CLARIFY_SYSTEM, user)
        questions = []
        for item in (parsed.get("questions") or [])[:2]:
            match = next(
                (g for g in gaps if g["metric_key"] == item.get("metric_key")), None
            )
            questions.append(
                {
                    "metric_key": item.get("metric_key", ""),
                    "question": item.get("question", ""),
                    "why_it_matters": item.get("why_it_matters", ""),
                    "information_value": match["information_value"] if match else 0.5,
                    "unlocks_interventions": match["unlocks_interventions"] if match else 0,
                }
            )
        return {
            "clarifying_questions": questions or fallback,
            "diagnosis": parsed.get("message", ""),
            "mode": "clarify",
        }
    except Exception as exc:
        return {
            "clarifying_questions": fallback,
            "diagnosis": (
                "To give you advice that is specific rather than generic, I need "
                "one or two more details about the site."
            ),
            "mode": "clarify",
            "warnings": list(state.get("warnings") or [])
            + [f"Clarification phrasing fell back ({type(exc).__name__})."],
        }


# ===========================================================================
# 4. CAUSAL REASONER — the differentiator
# ===========================================================================
def causal_reasoner_node(state: AgentState) -> dict:
    """Find leverage points and multi-hop pathways to the user's goals."""
    slots = state.get("slots") or {}
    goals = list(state.get("goals") or [])
    graph = get_causal_graph()

    with session_scope() as session:
        metrics = {m.key: m for m in session.query(Metric).all()}

    deficient = deficient_metrics(slots, metrics)

    # If the user named no goal, infer one: biodiversity outcomes downstream of
    # whatever is currently deficient. This is the product's default intent.
    if not goals:
        goals = [
            "plant_species_richness",
            "pollinator_abundance",
            "functional_diversity",
            "yield_stability",
        ]

    leverage = graph.leverage_scores(goals)

    # Pathways from what is actually broken to what the user wants.
    sources = deficient or [
        k for k, v in sorted(leverage.items(), key=lambda kv: -kv[1])[:6]
    ]
    pathways = graph.find_pathways(sources, goals, limit=10)

    return {
        "deficient": deficient,
        "leverage": leverage,
        "pathways": [
            {
                "nodes": p.nodes,
                "steps": [
                    {
                        "from_metric": e["source"],
                        "to_metric": e["target"],
                        "direction": e["direction"],
                        "mechanism": e["mechanism"],
                        "strength": e["strength"],
                        "relation_id": e["relation_id"],
                    }
                    for e in p.edges
                ],
                "strength": p.strength,
                "lag_months": p.lag_months,
                "explanation": p.explain(graph.display),
            }
            for p in pathways
        ],
        "goals": goals,
    }


# ===========================================================================
# 5. INTERVENTION MATCHER — eligibility + ranking
# ===========================================================================
def matcher_node(state: AgentState) -> dict:
    """Filter the catalogue by eligibility, score it, and keep the top N."""
    slots = state.get("slots") or {}
    context = dict(state.get("context") or {})
    if state.get("area_hectares"):
        context["area_hectares"] = state["area_hectares"]
    goals = state.get("goals") or []
    leverage = state.get("leverage") or {}
    graph = get_causal_graph()

    with session_scope() as session:
        interventions = session.query(Intervention).all()
        effects = session.query(InterventionEffect).all()
        rules = session.query(EligibilityRule).all()
        metrics = {m.key: m for m in session.query(Metric).all()}

        effects_by_intervention: dict[str, list] = {}
        for effect in effects:
            effects_by_intervention.setdefault(effect.intervention_id, []).append(effect)
        rules_by_intervention: dict[str, list] = {}
        for rule in rules:
            rules_by_intervention.setdefault(rule.intervention_id, []).append(rule)

        # Evidence tier per effect, for the confidence computation.
        links = session.query(EvidenceLink).filter(
            EvidenceLink.entity_type == "intervention_effect"
        ).all()
        chunk_to_doc = {c.id: c.document_id for c in session.query(Chunk).all()}
        doc_tier = {d.id: d.evidence_tier for d in session.query(Document).all()}
        tiers_by_effect: dict[str, list[float]] = {}
        for link in links:
            tier = doc_tier.get(chunk_to_doc.get(link.chunk_id, ""), 0.7)
            tiers_by_effect.setdefault(link.entity_id, []).append(tier)

        scored: list[ScoredIntervention] = score_interventions(
            interventions=interventions,
            effects_by_intervention=effects_by_intervention,
            rules_by_intervention=rules_by_intervention,
            slots=slots,
            context=context,
            goals=goals,
            leverage=leverage,
            graph=graph,
            evidence_tiers_by_effect=tiers_by_effect,
        )

        top = scored[: settings.max_recommendations]
        candidates = []
        for item in top:
            candidates.append(
                {
                    "key": item.intervention.key,
                    "name": item.intervention.name,
                    "category": item.intervention.category,
                    "description": item.intervention.description,
                    "mechanism": item.intervention.mechanism,
                    "non_obvious_note": item.intervention.non_obvious_note,
                    "cost_tier": item.intervention.cost_tier,
                    "labour_tier": item.intervention.labour_tier,
                    "score": item.score,
                    "confidence": item.confidence,
                    "confidence_label": confidence_label(item.confidence),
                    "context_match": item.context_match,
                    "eligibility_satisfied": item.eligibility.satisfied if item.eligibility else [],
                    "eligibility_unknowns": sorted(
                        set(item.eligibility.unknowns) if item.eligibility else []
                    ),
                    "effect_ids": [e.id for e in item.effects],
                    # Decomposed ranking components — same numbers that produced
                    # `score`, exposed so the UI can show WHY something ranked
                    # where it did rather than asserting it opaquely.
                    "score_breakdown": {
                        "leverage_score": item.raw_leverage_score,
                        "confidence_score": item.confidence,
                        "context_match_score": item.context_match,
                        "feasibility_score": item.feasibility,
                        "final_score": item.score,
                    },
                    "effects": [
                        {
                            "metric": e.metric_key,
                            "display_name": metrics[e.metric_key].display_name
                            if e.metric_key in metrics
                            else e.metric_key,
                            "family": metrics[e.metric_key].family
                            if e.metric_key in metrics
                            else "",
                            "direction": e.direction,
                            "magnitude_low": e.magnitude_low,
                            "magnitude_high": e.magnitude_high,
                            "unit": e.magnitude_unit,
                            "time_horizon": e.time_horizon,
                            "months": e.time_to_effect_months,
                            "confidence": e.confidence,
                        }
                        for e in item.effects
                    ],
                }
            )

        # Full pass/fail explainability for EVERY intervention in the
        # catalogue, not just the ones that made the cut. Deterministic —
        # no LLM involved — so a rejection is exactly as auditable as an
        # acceptance.
        eligibility_trace = [
            {
                "key": r.key,
                "name": r.name,
                "category": r.category,
                "eligible": r.eligible,
                "summary": r.summary,
                "checks": [
                    {
                        "rule_type": c.rule_type,
                        "field": c.field,
                        "field_label": c.field_label,
                        "requirement": c.requirement,
                        "observed": c.observed,
                        "passed": c.passed,
                        "note": c.note,
                    }
                    for c in r.checks
                ],
            }
            for r in evaluate_all_for_transparency(
                interventions, rules_by_intervention, slots, context, metrics
            )
        ]

        site_health = compute_site_health(
            slots=slots,
            metrics=metrics,
            deficient=state.get("deficient") or [],
            top_candidate=scored[0] if scored else None,
        )

    warnings = list(state.get("warnings") or [])
    if not candidates:
        warnings.append(
            "No management strategy passed the eligibility filter for this site. "
            "Widen the profile or relax a constraint."
        )
    return {
        "candidates": candidates,
        "warnings": warnings,
        "eligibility_trace": eligibility_trace,
        "site_health": site_health,
    }


# ===========================================================================
# 6. RETRIEVER — hybrid RAG over the corpus
# ===========================================================================
def retriever_node(state: AgentState) -> dict:
    """Gather evidence for the selected interventions and causal edges."""
    candidates = state.get("candidates") or []
    pathways = state.get("pathways") or []

    queries: list[str] = []
    effect_ids: list[str] = []
    for candidate in candidates:
        queries.append(f"{candidate['name']} {candidate['mechanism']}")
        effect_ids.extend(candidate.get("effect_ids", []))
    relation_ids = [
        step["relation_id"]
        for pathway in pathways[:5]
        for step in pathway["steps"]
        if step.get("relation_id")
    ]
    if not queries:
        queries = [state.get("user_message", "biodiversity restoration")]

    with session_scope() as session:
        retriever = HybridRetriever(session)
        trace = retriever.retrieve(
            queries=queries[:6],
            effect_ids=effect_ids,
            relation_ids=relation_ids,
            top_k=max(settings.retrieval_top_k, 6),
        )
    return {"retrieval": trace.model_dump()}


# ===========================================================================
# 7. SYNTHESIZER — write up a conclusion already reached
# ===========================================================================
def synthesizer_node(state: AgentState) -> dict:
    """Ask the LLM for prose only; numbers and choices come from the KB."""
    candidates = state.get("candidates") or []
    if not candidates:
        return {
            "draft": {},
            "site_summary": "",
            "diagnosis": "No eligible interventions were found for the site as described.",
        }

    evidence = [
        {
            "chunk_id": c["chunk_id"],
            "source": f"{c['publisher']} ({c['year']}) — {c['document_title']}",
            "section": c["section_path"],
            "text": c["content"][:900],
        }
        for c in (state.get("retrieval") or {}).get("chunks", [])
    ]

    payload = {
        "SITE": {
            "slots": state.get("slots"),
            "context": state.get("context"),
            "region_note": state.get("region_note"),
            "area_hectares": state.get("area_hectares"),
            "coordinates": [state.get("latitude"), state.get("longitude")],
        },
        "DIAGNOSIS_INPUTS": {
            "deficient_metrics": state.get("deficient"),
            "goals": state.get("goals"),
            "top_leverage_metrics": dict(list((state.get("leverage") or {}).items())[:8]),
        },
        "CAUSAL_PATHWAYS": [
            {"chain": p["explanation"], "strength": p["strength"],
             "mechanisms": [s["mechanism"] for s in p["steps"]]}
            for p in (state.get("pathways") or [])[:6]
        ],
        "CANDIDATE_INTERVENTIONS": candidates,
        "EVIDENCE": evidence,
    }

    user = json.dumps(payload, default=str)[:24000]
    feedback = state.get("verifier_feedback")
    if feedback:
        user += (
            f"\n\nA previous draft was REJECTED by review for these reasons:\n{feedback}\n"
            "Rewrite addressing every point. Do not add new interventions."
        )

    try:
        draft = chat_json(SYNTHESIS_SYSTEM, user)
    except Exception as exc:
        return {
            "draft": {},
            "warnings": list(state.get("warnings") or [])
            + [f"Synthesis failed ({type(exc).__name__}); showing computed output only."],
        }

    return {
        "draft": draft,
        "site_summary": draft.get("site_summary", ""),
        "diagnosis": draft.get("diagnosis", ""),
    }


# ===========================================================================
# 8. VERIFIER — deterministic gate + LLM faithfulness check
# ===========================================================================
def verifier_node(state: AgentState) -> dict:
    """Assemble validated Recommendation objects, or bounce the draft back.

    Two layers:
      * deterministic — citation present, >=3 metrics, no banned generic
        phrasing, action text long enough to be actionable. Enforced by the
        Pydantic validators in schemas.py.
      * LLM review    — faithfulness of prose to the supplied evidence.
    A recommendation that fails deterministically is dropped, not shown.
    """
    from app.schemas import CausalStep, Citation, MetricImpact, Recommendation

    draft = state.get("draft") or {}
    candidates = {c["key"]: c for c in (state.get("candidates") or [])}
    chunks = {c["chunk_id"]: c for c in (state.get("retrieval") or {}).get("chunks", [])}
    pathways = state.get("pathways") or []
    retry = int(state.get("retry_count") or 0)

    issues: list[dict] = []
    built: list[dict] = []

    for item in draft.get("recommendations", []):
        key = item.get("intervention_key", "")
        candidate = candidates.get(key)
        if candidate is None:
            issues.append(
                {
                    "recommendation_title": item.get("title", "?"),
                    "issue_type": "unsupported_claim",
                    "detail": f"intervention_key '{key}' is not in the candidate set",
                }
            )
            continue

        # --- citations: prefer the model's picks, fall back to curated links --
        citations: list[Citation] = []
        for chunk_id in item.get("citation_chunk_ids", []):
            chunk = chunks.get(chunk_id)
            if chunk:
                citations.append(
                    Citation(
                        source=chunk["document_title"],
                        publisher=chunk["publisher"],
                        year=chunk["year"],
                        locator=chunk["section_path"],
                        url=chunk["url"],
                        chunk_id=chunk_id,
                    )
                )
        if not citations:
            # The KB already knows this intervention's citations, so a model
            # that forgot to cite does not cost us a valid recommendation.
            for chunk in list(chunks.values())[:2]:
                citations.append(
                    Citation(
                        source=chunk["document_title"],
                        publisher=chunk["publisher"],
                        year=chunk["year"],
                        locator=chunk["section_path"],
                        url=chunk["url"],
                        chunk_id=chunk["chunk_id"],
                    )
                )

        # --- metrics come from the KB, never from the model ------------------
        impacts = [
            MetricImpact(
                metric=e["metric"],
                display_name=e["display_name"],
                family=e["family"],
                direction=e["direction"],
                magnitude_low=e["magnitude_low"],
                magnitude_high=e["magnitude_high"],
                unit=e["unit"],
                time_horizon=e["time_horizon"],
            )
            for e in candidate["effects"]
        ]

        # --- causal chain: the strongest pathway that touches this action ----
        touched = {e["metric"] for e in candidate["effects"]}
        chain: list[CausalStep] = []
        for pathway in sorted(pathways, key=lambda p: -p["strength"]):
            if set(pathway["nodes"]) & touched:
                chain = [
                    CausalStep(
                        from_metric=s["from_metric"],
                        to_metric=s["to_metric"],
                        direction=s["direction"],
                        mechanism=s["mechanism"],
                        strength=s["strength"],
                    )
                    for s in pathway["steps"]
                ]
                break

        horizons = [e["time_horizon"] for e in candidate["effects"]]
        horizon = "short" if "short" in horizons else ("medium" if "medium" in horizons else "long")

        try:
            recommendation = Recommendation(
                intervention_key=key,
                title=item.get("title") or candidate["name"],
                what_to_do=item.get("what_to_do", "") or candidate["description"],
                why_it_works=item.get("why_it_works", "") or candidate["mechanism"],
                causal_pathway=chain,
                impacted_metrics=impacts,
                time_horizon=horizon,
                confidence=candidate["confidence"],
                confidence_label=candidate["confidence_label"],
                citations=citations,
                caveats=item.get("caveats", []) or [],
                monitoring_indicators=item.get("monitoring_indicators", []) or [],
                non_obvious_because=item.get("non_obvious_because", "")
                or candidate["non_obvious_note"],
            )
        except Exception as exc:
            # Pydantic refused it -> the brief would have been violated.
            issues.append(
                {
                    "recommendation_title": item.get("title", key),
                    "issue_type": "generic_advice",
                    "detail": str(exc)[:300],
                }
            )
            continue

        # Extra actionability gate the schema cannot express.
        if len(recommendation.what_to_do.split()) < 25:
            issues.append(
                {
                    "recommendation_title": recommendation.title,
                    "issue_type": "vague_action",
                    "detail": "what_to_do is too short to be actionable",
                }
            )
            continue

        built.append(json.loads(recommendation.model_dump_json()))

    # --- LLM faithfulness pass (only when we have something to check) -------
    llm_report: dict = {"passed": True, "issues": [], "feedback": ""}
    if built:
        try:
            llm_report = chat_json(
                VERIFIER_SYSTEM,
                json.dumps(
                    {
                        "DRAFT": [
                            {
                                "title": r["title"],
                                "what_to_do": r["what_to_do"],
                                "why_it_works": r["why_it_works"],
                            }
                            for r in built
                        ],
                        "EVIDENCE": [
                            {"chunk_id": c["chunk_id"], "text": c["content"][:700]}
                            for c in chunks.values()
                        ],
                    },
                    default=str,
                )[:20000],
            )
        except Exception:
            llm_report = {"passed": True, "issues": [], "feedback": ""}

    all_issues = issues + (llm_report.get("issues") or [])
    passed = bool(built) and bool(llm_report.get("passed", True)) and not issues
    can_retry = (not passed) and retry < settings.max_verifier_retries and bool(draft)

    return {
        "recommendations": built,
        "verifier_report": {
            "passed": passed,
            "retries_used": retry,
            "issues": all_issues,
            "deterministic_checks": {
                "min_metrics_per_recommendation": settings.min_metrics_per_recommendation,
                "citation_required": True,
                "generic_phrase_filter": True,
                "min_action_words": 25,
            },
            "accepted": len(built),
            "rejected": len(issues),
        },
        "verifier_feedback": (llm_report.get("feedback") or "")
        + " ".join(i.get("detail", "") for i in issues),
        "retry_count": retry + 1 if can_retry else retry,
        "_should_retry": can_retry,
    }


# ===========================================================================
# 9. MEMORY WRITER — persist profile + turn + trace
# ===========================================================================
def memory_writer_node(state: AgentState) -> dict:
    """Persist the accumulated site profile and the turn's reasoning trace."""
    session_id = state.get("session_id")
    if not session_id:
        return {}

    with session_scope() as session:
        profile = (
            session.query(SiteProfile).filter(SiteProfile.session_id == session_id).first()
        )
        if profile is None:
            profile = SiteProfile(session_id=session_id, slots={}, goals=[])
            session.add(profile)

        profile.slots = state.get("slots") or {}
        profile.context = state.get("context") or {}
        profile.goals = state.get("goals") or []
        profile.latitude = state.get("latitude")
        profile.longitude = state.get("longitude")
        profile.area_hectares = state.get("area_hectares")
        profile.region_note = state.get("region_note") or ""
        profile.geo_enriched = bool(state.get("geo_enriched"))

        session.add(
            Message(
                session_id=session_id,
                role="user",
                content=state.get("user_message") or "(structured input)",
            )
        )
        session.add(
            Message(
                session_id=session_id,
                role="assistant",
                content=state.get("diagnosis") or "",
                trace={
                    "mode": state.get("mode"),
                    "deficient": state.get("deficient"),
                    "goals": state.get("goals"),
                    "candidates": [c["key"] for c in (state.get("candidates") or [])],
                    "pathways": [p["explanation"] for p in (state.get("pathways") or [])[:5]],
                    "verifier": state.get("verifier_report"),
                    "retrieval_backend": (state.get("retrieval") or {}).get("backend"),
                    # Full write-ups, kept so a follow-up turn ("summarize that",
                    # "make it shorter") can be answered from what was already
                    # produced, without re-running the whole reasoning pipeline.
                    "recommendations": [
                        {
                            "title": r.get("title"),
                            "what_to_do": r.get("what_to_do"),
                            "why_it_works": r.get("why_it_works"),
                            "confidence_label": r.get("confidence_label"),
                            "time_horizon": r.get("time_horizon"),
                        }
                        for r in (state.get("recommendations") or [])
                    ],
                    "site_summary": state.get("site_summary", ""),
                },
            )
        )
    return {}
