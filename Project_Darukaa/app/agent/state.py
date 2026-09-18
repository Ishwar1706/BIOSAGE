"""
Agent state — the object that flows through every LangGraph node.

LangGraph merges the dict each node returns into this TypedDict, so nodes stay
pure-ish: read what you need, return only what you changed.
"""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # --- conversation ------------------------------------------------------
    session_id: str
    user_message: str
    history: list[dict[str, str]]

    # --- site knowledge (accumulates across turns = the memory) ------------
    slots: dict[str, Any]
    goals: list[str]
    latitude: float | None
    longitude: float | None
    area_hectares: float | None
    region_note: str
    context: dict[str, Any]          # non-metric facts: land_use_type, is_irrigated...
    geo_enriched: bool

    # --- reasoning intermediates ------------------------------------------
    deficient: list[str]
    leverage: dict[str, float]
    pathways: list[dict]
    candidates: list[dict]           # serialised ScoredIntervention summaries
    retrieval: dict                  # RetrievalTrace as dict
    eligibility_trace: list[dict]    # pass/fail explainability for EVERY intervention
    data_source_status: dict[str, str]   # {"SoilGrids": "ok", ...}
    site_health: dict                # {"score": int, "major_risks": [...], "priority_recommendation": {...}}

    # --- clarification -----------------------------------------------------
    gaps: list[dict]
    needs_clarification: bool
    clarifying_questions: list[dict]

    # --- output ------------------------------------------------------------
    draft: dict                      # raw synthesiser JSON
    recommendations: list[dict]
    diagnosis: str
    site_summary: str
    verifier_report: dict
    verifier_feedback: str
    retry_count: int
    warnings: list[str]
    completeness: float
    mode: str
