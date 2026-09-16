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
        if profile is None:
            return {"history": history, "slots": {}, "goals": [], "context": {}}
        return {
            "history": history,
            "slots": profile.slots or {},
            "goals": profile.goals or [],
            "latitude": profile.latitude,
            "longitude": profile.longitude,
            "area_hectares": profile.area_hectares,
            "region_note": profile.region_note or "",
            "geo_enriched": bool(profile.geo_enriched),
            "context": {},
        }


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
    )
