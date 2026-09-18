"""
LangGraph assembly and the public entry points.

The graph is cyclic by design: the verifier can send a failed draft back to the
synthesiser with structured feedback, up to `MAX_VERIFIER_RETRIES` times. That
loop is the hallucination control, and it is the reason LangGraph is the right
tool here rather than a linear chain.

    intake ──► geo_enrich ──► gap_analyzer ──┬─(gaps)──► clarify ──► END
                                             │
                                             └─(ok)────► causal_reasoner
                                                          │
                                                          ▼
                                                        matcher
                                                          │
                                                          ▼
                                                       retriever
                                                          │
                                                          ▼
                                            ┌──────► synthesizer
                                            │             │
                                     (retry)│             ▼
                                            └────────  verifier ──► memory_writer ──► END
"""
from __future__ import annotations

import re
import time
import uuid
from functools import lru_cache
from typing import Any

from langgraph.graph import END, StateGraph

from app.agent.nodes import (
    causal_reasoner_node,
    clarify_node,
    gap_analyzer_node,
    geo_enrich_node,
    intake_node,
    matcher_node,
    memory_writer_node,
    retriever_node,
    synthesizer_node,
    verifier_node,
)
from app.agent.state import AgentState
from app.db import session_scope
from app.llm import chat
from app.models import Message, Session, SiteProfile
from app.schemas import AnalysisResponse


# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------
def _route_after_gaps(state: AgentState) -> str:
    """Ask for more information, or proceed to reasoning."""
    return "clarify" if state.get("needs_clarification") else "reason"


def _route_after_verify(state: AgentState) -> str:
    """Retry the write-up, or commit."""
    return "retry" if state.get("_should_retry") else "commit"


@lru_cache(maxsize=1)
def build_graph():
    """Compile the agent once per process."""
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake_node)
    builder.add_node("geo_enrich", geo_enrich_node)
    builder.add_node("gap_analyzer", gap_analyzer_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("causal_reasoner", causal_reasoner_node)
    builder.add_node("matcher", matcher_node)
    builder.add_node("retriever", retriever_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("verifier", verifier_node)
    builder.add_node("memory_writer", memory_writer_node)

    builder.set_entry_point("intake")
    builder.add_edge("intake", "geo_enrich")
    builder.add_edge("geo_enrich", "gap_analyzer")

    builder.add_conditional_edges(
        "gap_analyzer",
        _route_after_gaps,
        {"clarify": "clarify", "reason": "causal_reasoner"},
    )
    builder.add_edge("clarify", "memory_writer")

    builder.add_edge("causal_reasoner", "matcher")
    builder.add_edge("matcher", "retriever")
    builder.add_edge("retriever", "synthesizer")
    builder.add_edge("synthesizer", "verifier")

    builder.add_conditional_edges(
        "verifier",
        _route_after_verify,
        {"retry": "synthesizer", "commit": "memory_writer"},
    )
    builder.add_edge("memory_writer", END)

    return builder.compile()


# ---------------------------------------------------------------------------
# Session helpers — multi-turn memory lives here
# ---------------------------------------------------------------------------
def ensure_session(session_id: str | None) -> str:
    """Return an existing session id, or create a new session row."""
    with session_scope() as session:
        if session_id:
            existing = session.get(Session, session_id)
            if existing:
                return existing.id
        new = Session(id=session_id or str(uuid.uuid4()))
        session.add(new)
        session.flush()
        return new.id


def load_session_state(session_id: str) -> dict[str, Any]:
    """Rehydrate accumulated site knowledge and conversation history.

    This is the multi-turn memory: turn N starts from everything turns 1..N-1
    established, so the user never has to repeat themselves.
    """
    with session_scope() as session:
        profile = (
            session.query(SiteProfile).filter(SiteProfile.session_id == session_id).first()
        )
        messages = (
            session.query(Message)
            .filter(Message.session_id == session_id)
            .order_by(Message.created_at.asc())
            .all()
        )
        history = [{"role": m.role, "content": m.content} for m in messages][-10:]

        last_trace: dict[str, Any] = {}
        for message in reversed(messages):
            if message.role == "assistant" and (message.trace or {}).get("recommendations"):
                last_trace = message.trace or {}
                break

        if profile is None:
            return {"history": history, "slots": {}, "goals": [], "context": {},
                     "last_trace": last_trace}
        return {
            "history": history,
            "slots": profile.slots or {},
            "goals": profile.goals or [],
            "latitude": profile.latitude,
            "longitude": profile.longitude,
            "area_hectares": profile.area_hectares,
            "last_trace": last_trace,
            "region_note": profile.region_note or "",
            "geo_enriched": bool(profile.geo_enriched),
            "context": profile.context or {},
        }


# ---------------------------------------------------------------------------
# Follow-up detection
#
# A message like "summarize that in bullets" or "make it shorter" is a
# question ABOUT the previous answer, not a new site description. Running the
# full pipeline for it wastes several LLM calls, frequently returns an empty
# result (nothing new to score), and — as observed in practice — can surface
# a confusing "no recommendation passed eligibility" message that has nothing
# to do with eligibility. This heuristic catches the common phrasings so those
# turns are answered directly from what was already produced.
# ---------------------------------------------------------------------------
_FOLLOWUP_PATTERNS = re.compile(
    r"\b(summar|in short|in brief|shorter|simplify|simpler|simple language|"
    r"tl;?dr|rephrase|re-?word|condense|bullet points?|fewer words|"
    r"explain (that|it|this) again|what does that mean|say that again|"
    r"can you shorten|make it shorter|in plain (english|language))\b",
    re.IGNORECASE,
)


def _looks_like_followup(message: str) -> bool:
    return bool(message.strip()) and bool(_FOLLOWUP_PATTERNS.search(message))


# ---------------------------------------------------------------------------
# Profile-query detection
#
# "What do you already know about my site?" is a request to READ the stored
# profile, not a new site description and not a question about a previous
# recommendation. It must never touch the reasoning pipeline: no causal
# traversal, no eligibility check, no ranking, no retrieval, no LLM call.
# The answer is assembled directly from `site_profiles`, deterministically.
# ---------------------------------------------------------------------------
_PROFILE_QUERY_PATTERNS = re.compile(
    r"("
    r"what (do you|have you) (know|got|stored) about (my|the) (site|land|farm|property)|"
    r"what (information|details|data) (do you (already )?(know|have)|have (i|you) (already )?"
    r"(told|shared|provided|stored))|"
    r"show (my |the )?(current )?(site )?profile|"
    r"what have (i|you) (already )?(told you|provided|shared|stored)|"
    r"summar\w* (the |my )?(known )?site (information|profile|details)|"
    r"what('?s| is) on file (for|about) my (site|land)|"
    r"recap (my|the) site"
    r")",
    re.IGNORECASE,
)


def _looks_like_profile_query(message: str) -> bool:
    return bool(message.strip()) and bool(_PROFILE_QUERY_PATTERNS.search(message))


def _provenance_phrase(slot: Any) -> str:
    """'0.3 (user-provided, confidence 90%)' style suffix for one slot."""
    if not isinstance(slot, dict):
        return ""
    provenance = slot.get("provenance", "")
    confidence = slot.get("confidence")
    source = slot.get("source", "")
    label = {
        "user_stated": "user-provided",
        "measured_api": f"measured via {source}" if source else "measured",
        "modelled": "modelled estimate",
        "assumed": "assumed default",
    }.get(provenance, provenance or "")
    conf_text = f", confidence {confidence:.0%}" if isinstance(confidence, (int, float)) else ""
    return f" ({label}{conf_text})" if label or conf_text else ""


def _answer_profile_query(
    session_id: str, message: str, prior: dict[str, Any], started: float
) -> AnalysisResponse:
    """Answer directly from the persisted site profile. No LLM, no pipeline.

    Deliberately reuses only pure, side-effect-free helpers (Metric lookups,
    `deficient_metrics`) — never the LangGraph nodes — so this path cannot
    overwrite the stored profile and cannot fail on an LLM/API error.
    """
    from app.knowledge.scoring import _pretty_unit, deficient_metrics, slot_value
    from app.models import Metric

    slots = prior.get("slots") or {}
    context = prior.get("context") or {}
    goals = prior.get("goals") or []

    with session_scope() as session:
        metrics = {m.key: m for m in session.query(Metric).all()}
        deficient = set(deficient_metrics(slots, metrics))

    lines: list[str] = []

    if prior.get("area_hectares"):
        lines.append(f"Area: {prior['area_hectares']:g} hectares")

    land_use = context.get("land_use_type")
    crop = context.get("crop")
    if land_use:
        lines.append(f"Land use: {(crop + ' ' if crop else '')}{land_use}")

    if prior.get("region_note"):
        lines.append(f"Region: {prior['region_note']}")

    if prior.get("latitude") is not None:
        lines.append(f"Location: {prior['latitude']:.3f}, {prior['longitude']:.3f}")

    for key, value in context.items():
        if key in ("land_use_type", "crop", "gbif_radius_km"):
            continue
        if value in (None, "", False):
            continue
        lines.append(f"{key.replace('_', ' ').capitalize()}: {value}")

    for key, slot in slots.items():
        metric = metrics.get(key)
        label = metric.display_name if metric else key.replace("_", " ").capitalize()
        value = slot_value(slots, key)
        unit = (slot.get("unit") if isinstance(slot, dict) else "") or (metric.unit if metric else "")
        unit_text = _pretty_unit(unit) if unit and unit != "category" else ""
        risk_note = " — below typical healthy range" if key in deficient else ""
        lines.append(f"{label}: {value}{(' ' + unit_text) if unit_text else ''}{_provenance_phrase(slot)}{risk_note}")

    if goals:
        with session_scope() as session:
            metrics2 = {m.key: m for m in session.query(Metric).all()}
        goal_labels = [metrics2[g].display_name if g in metrics2 else g for g in goals]
        lines.append("Goals: " + ", ".join(goal_labels))

    if lines:
        reply = "Here's what I currently have on file for your site:\n\n" + "\n".join(
            f"- {line}" for line in lines
        )
    else:
        reply = (
            "I don't have any information about your site yet. Tell me about "
            "it — land use, rainfall, soil condition, or anything else you "
            "know — and I'll remember it for next time."
        )

    with session_scope() as session:
        session.add(Message(session_id=session_id, role="user", content=message))
        session.add(
            Message(
                session_id=session_id, role="assistant", content=reply,
                trace={"mode": "profile"},
            )
        )

    return AnalysisResponse(
        session_id=session_id,
        mode="profile",
        diagnosis=reply,
        profile={
            "slots": slots, "context": context, "goals": goals,
            "latitude": prior.get("latitude"), "longitude": prior.get("longitude"),
            "area_hectares": prior.get("area_hectares"),
        },
        elapsed_seconds=round(time.perf_counter() - started, 2),
    )


def _answer_followup(
    session_id: str, message: str, last_trace: dict[str, Any], prior: dict[str, Any], started: float
) -> AnalysisResponse:
    """Answer a follow-up question from the previous turn's output only.

    No graph invocation, no re-scoring, no re-retrieval — just one plain-text
    LLM call constrained to the material already produced, which is both
    cheaper and immune to the "no recommendation passed eligibility" failure
    mode that a full re-run of an empty-diff message could hit.
    """
    from app.agent.prompts import FOLLOWUP_SYSTEM

    context = {
        "previous_site_summary": last_trace.get("site_summary", ""),
        "previous_recommendations": last_trace.get("recommendations", []),
    }
    try:
        reply = chat(
            FOLLOWUP_SYSTEM,
            f"Previous analysis:\n{context}\n\nFollow-up question: {message}",
        )
    except Exception as exc:
        reply = (
            "I couldn't reach the model to answer that follow-up "
            f"({type(exc).__name__}). Your site profile is still saved — "
            "try asking again, or start a new analysis."
        )

    with session_scope() as session:
        session.add(Message(session_id=session_id, role="user", content=message))
        session.add(
            Message(
                session_id=session_id, role="assistant", content=reply,
                trace={"mode": "followup", "recommendations": last_trace.get("recommendations", [])},
            )
        )

    return AnalysisResponse(
        session_id=session_id,
        mode="followup",
        diagnosis=reply,
        profile={
            "slots": prior.get("slots", {}), "context": prior.get("context", {}),
            "goals": prior.get("goals", []), "latitude": prior.get("latitude"),
            "longitude": prior.get("longitude"), "area_hectares": prior.get("area_hectares"),
        },
        elapsed_seconds=round(time.perf_counter() - started, 2),
    )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def run_agent(
    message: str = "",
    session_id: str | None = None,
    slots: dict | None = None,
    context: dict | None = None,
    goals: list[str] | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    area_hectares: float | None = None,
    region_note: str = "",
) -> AnalysisResponse:
    """Run one full turn of the agent and return a validated response.

    Accepts both input modes required by the brief:
      * free text  -> `message`
      * structured -> `slots` / `context` / `goals` / coordinates
    They can be combined; structured values take precedence at merge time.
    """
    started = time.perf_counter()
    session_id = ensure_session(session_id)
    prior = load_session_state(session_id)

    # A plain chat follow-up ("summarize that", "make it shorter") about an
    # existing analysis is answered directly, without re-running the pipeline.
    # A profile-information question ("what do you know about my site?") is
    # answered directly from the stored profile — it never depends on a
    # previous analysis existing. Structured input (slots/context/goals/
    # coordinates) always means the user is providing new site data, so it
    # never takes either of these paths.
    is_pure_chat = not any([slots, context, goals, latitude, longitude, area_hectares])
    if is_pure_chat and _looks_like_profile_query(message):
        return _answer_profile_query(session_id, message, prior, started)
    if is_pure_chat and _looks_like_followup(message) and prior.get("last_trace", {}).get("recommendations"):
        return _answer_followup(session_id, message, prior["last_trace"], prior, started)

    merged_slots = {**(prior.get("slots") or {}), **(slots or {})}
    merged_context = {**(prior.get("context") or {}), **(context or {})}
    merged_goals = list(dict.fromkeys((prior.get("goals") or []) + (goals or [])))

    initial: AgentState = {
        "session_id": session_id,
        "user_message": message,
        "history": prior.get("history", []),
        "slots": merged_slots,
        "context": merged_context,
        "goals": merged_goals,
        "latitude": latitude if latitude is not None else prior.get("latitude"),
        "longitude": longitude if longitude is not None else prior.get("longitude"),
        "area_hectares": area_hectares
        if area_hectares is not None
        else prior.get("area_hectares"),
        "region_note": region_note or prior.get("region_note", ""),
        "geo_enriched": bool(prior.get("geo_enriched")) and latitude is None,
        "warnings": [],
        "retry_count": 0,
    }

    final = build_graph().invoke(initial)

    return AnalysisResponse(
        session_id=session_id,
        mode=final.get("mode", "analysis"),
        site_summary=final.get("site_summary", ""),
        diagnosis=final.get("diagnosis", ""),
        recommendations=final.get("recommendations", []),
        clarifying_questions=final.get("clarifying_questions", []),
        causal_pathways=[
            {
                "nodes": p["nodes"],
                "steps": [
                    {
                        "from_metric": s["from_metric"],
                        "to_metric": s["to_metric"],
                        "direction": s["direction"],
                        "mechanism": s["mechanism"],
                        "strength": s["strength"],
                    }
                    for s in p["steps"]
                ],
                "strength": p["strength"],
                "lag_months": p["lag_months"],
                "explanation": p["explanation"],
            }
            for p in (final.get("pathways") or [])[:6]
        ],
        retrieval_trace=final.get("retrieval") or {},
        profile={
            "slots": final.get("slots", {}),
            "context": final.get("context", {}),
            "goals": final.get("goals", []),
            "latitude": final.get("latitude"),
            "longitude": final.get("longitude"),
            "area_hectares": final.get("area_hectares"),
            "region_note": final.get("region_note", ""),
            "deficient": final.get("deficient", []),
            "leverage": dict(list((final.get("leverage") or {}).items())[:12]),
        },
        profile_completeness=final.get("completeness", 0.0),
        verifier_report=final.get("verifier_report", {}),
        warnings=final.get("warnings", []),
        elapsed_seconds=round(time.perf_counter() - started, 2),
        eligibility_trace=final.get("eligibility_trace", []),
        data_source_status=final.get("data_source_status", {}),
        site_health=final.get("site_health", {}),
    )
