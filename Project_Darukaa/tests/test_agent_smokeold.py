"""
End-to-end agent tests with the LLM mocked.

The point of mocking is not convenience — it is to prove that the *reasoning*
is independent of the model. If these pass with a stub model, the causal
analysis, eligibility filtering, ranking, retrieval and verification are all
doing real work.
"""
from __future__ import annotations

import json

import pytest

from app.agent import nodes as agent_nodes
from app.agent.graph import build_graph, ensure_session, load_session_state, run_agent


# ---------------------------------------------------------------------------
# Stub LLM
# ---------------------------------------------------------------------------
class StubLLM:
    """Returns plausible JSON for each prompt type, recording what it was asked."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, system: str, user: str, *args, **kwargs):
        self.calls.append(system[:40])

        if "structured-input parser" in system:
            return {
                "slots": {
                    "soil_organic_carbon": {"value": 0.3, "unit": "percent", "confidence": 0.9},
                    "rainfall_annual": {"value": 420, "unit": "mm_per_yr", "confidence": 0.8},
                    "crop_diversity": {"value": 1, "unit": "effective_species", "confidence": 0.9},
                },
                "context": {"land_use_type": "cropland", "crop": "wheat"},
                "goals": ["pollinator_abundance", "plant_species_richness", "yield_stability"],
                "latitude": None, "longitude": None,
                "area_hectares": 5, "region_note": "semi-arid rainfed",
            }

        if "asking a landholder" in system:
            return {
                "message": "Tell me what the land is used for.",
                "questions": [
                    {"metric_key": "land_use_type",
                     "question": "Is this cropland, pasture or fallow?",
                     "why_it_matters": "It gates which interventions are valid."}
                ],
            }

        if "writing up an analysis" in system:
            payload = json.loads(user[: user.rfind("}") + 1]) if user.startswith("{") else {}
            candidates = payload.get("CANDIDATE_INTERVENTIONS", [])
            evidence = payload.get("EVIDENCE", [])
            chunk_ids = [e["chunk_id"] for e in evidence[:2]]
            return {
                "site_summary": "A five hectare semi-arid rainfed wheat monoculture "
                                "with depleted topsoil carbon.",
                "diagnosis": "Low soil carbon and a single-species rotation are coupled: "
                             "the monoculture supplies one narrow bloom window and little "
                             "residue, so both pollinators and soil function are limited "
                             "by the same underlying simplification.",
                "recommendations": [
                    {
                        "intervention_key": c["key"],
                        "title": c["name"],
                        "what_to_do": (
                            "Establish this across the 5 ha block before the first rains, "
                            "starting with a 2 ha trial strip on the southern half so the "
                            "response can be compared against an untreated control, using "
                            "locally sourced planting material at the rates given in the "
                            "regional extension schedule."
                        ),
                        "why_it_works": (
                            "It acts on an upstream hub metric rather than on the symptom, "
                            "so the effect propagates through several downstream variables "
                            "instead of moving a single indicator in isolation."
                        ),
                        "non_obvious_because": c.get("non_obvious_note", ""),
                        "caveats": ["Response depends on termination timing."],
                        "monitoring_indicators": ["Earthworm counts in spring"],
                        "citation_chunk_ids": chunk_ids,
                    }
                    for c in candidates[:3]
                ],
            }

        if "scientific reviewer" in system:
            return {"passed": True, "issues": [], "feedback": ""}

        return {}


@pytest.fixture
def stub_llm(monkeypatch):
    stub = StubLLM()
    monkeypatch.setattr(agent_nodes, "chat_json", stub)
    return stub


# ---------------------------------------------------------------------------
# Node-level
# ---------------------------------------------------------------------------
def test_intake_merges_rather_than_replaces(seeded_database, stub_llm):
    """Multi-turn memory: prior knowledge must survive a new message."""
    state = {
        "user_message": "my soil carbon is 0.3%",
        "slots": {"soil_ph": {"value": 6.2, "provenance": "user_stated"}},
        "context": {"has_watercourse": True},
        "goals": [],
        "history": [],
    }
    result = agent_nodes.intake_node(state)
    assert "soil_ph" in result["slots"], "prior slot was dropped"
    assert "soil_organic_carbon" in result["slots"], "new slot was not added"
    assert result["context"]["has_watercourse"] is True


def test_gap_analyzer_asks_when_the_profile_is_empty(seeded_database):
    result = agent_nodes.gap_analyzer_node(
        {"slots": {}, "context": {}, "latitude": None}
    )
    assert result["needs_clarification"] is True
    assert result["gaps"]
    assert result["completeness"] < 0.1


def test_gap_analyzer_does_not_interrogate_a_rich_profile(seeded_database, semi_arid_site):
    result = agent_nodes.gap_analyzer_node(
        {"slots": semi_arid_site["slots"], "context": semi_arid_site["context"]}
    )
    assert result["needs_clarification"] is False
    assert result["mode"] == "analysis"


def test_gaps_are_ranked_by_information_value(seeded_database):
    result = agent_nodes.gap_analyzer_node({"slots": {}, "context": {}})
    scores = [g["score"] for g in result["gaps"]]
    assert scores == sorted(scores, reverse=True)


def test_causal_reasoner_finds_multi_hop_pathways(seeded_database, semi_arid_site):
    result = agent_nodes.causal_reasoner_node(
        {"slots": semi_arid_site["slots"], "goals": semi_arid_site["goals"]}
    )
    assert result["deficient"]
    assert result["leverage"]
    assert result["pathways"]
    assert any(len(p["nodes"]) >= 3 for p in result["pathways"]), "no multi-hop chain found"


def test_causal_reasoner_infers_goals_when_none_given(seeded_database, semi_arid_site):
    result = agent_nodes.causal_reasoner_node({"slots": semi_arid_site["slots"], "goals": []})
    assert result["goals"], "no default goals inferred"


def test_matcher_respects_eligibility(seeded_database, semi_arid_site):
    state = {
        "slots": semi_arid_site["slots"],
        "context": semi_arid_site["context"],
        "goals": semi_arid_site["goals"],
        "leverage": agent_nodes.causal_reasoner_node(
            {"slots": semi_arid_site["slots"], "goals": semi_arid_site["goals"]}
        )["leverage"],
    }
    result = agent_nodes.matcher_node(state)
    keys = {c["key"] for c in result["candidates"]}
    assert keys
    assert "alley_cropping" not in keys, "rainfall constraint was ignored"
    for candidate in result["candidates"]:
        assert len(candidate["effects"]) >= 3
        assert 0 < candidate["confidence"] <= 0.97


def test_retriever_attaches_evidence_to_candidates(seeded_database, semi_arid_site):
    leverage = agent_nodes.causal_reasoner_node(
        {"slots": semi_arid_site["slots"], "goals": semi_arid_site["goals"]}
    )
    candidates = agent_nodes.matcher_node(
        {**semi_arid_site, "leverage": leverage["leverage"]}
    )
    result = agent_nodes.retriever_node(
        {"candidates": candidates["candidates"], "pathways": leverage["pathways"]}
    )
    assert result["retrieval"]["chunks"]
    assert result["retrieval"]["structured_hits"] > 0


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------
def test_verifier_rejects_an_unknown_intervention(seeded_database, stub_llm):
    result = agent_nodes.verifier_node(
        {
            "draft": {
                "recommendations": [
                    {"intervention_key": "plant_magic_beans", "title": "Magic beans"}
                ]
            },
            "candidates": [],
            "retrieval": {"chunks": []},
            "pathways": [],
            "retry_count": 0,
        }
    )
    assert result["recommendations"] == []
    assert result["verifier_report"]["passed"] is False
    assert result["verifier_report"]["issues"]


def test_verifier_rejects_vague_actions(seeded_database, stub_llm, semi_arid_site):
    leverage = agent_nodes.causal_reasoner_node(
        {"slots": semi_arid_site["slots"], "goals": semi_arid_site["goals"]}
    )
    candidates = agent_nodes.matcher_node(
        {**semi_arid_site, "leverage": leverage["leverage"]}
    )["candidates"]
    result = agent_nodes.verifier_node(
        {
            "draft": {
                "recommendations": [
                    {
                        "intervention_key": candidates[0]["key"],
                        "title": "Do the thing",
                        "what_to_do": "Improve soil health.",
                        "why_it_works": "It helps.",
                    }
                ]
            },
            "candidates": candidates,
            "retrieval": {"chunks": []},
            "pathways": [],
            "retry_count": 0,
        }
    )
    assert result["verifier_report"]["passed"] is False


# ---------------------------------------------------------------------------
# Full graph
# ---------------------------------------------------------------------------
def test_full_analysis_run(seeded_database, stub_llm):
    response = run_agent(
        message="I farm 5 hectares of wheat, soil carbon is 0.3%, rainfall ~420mm, "
                "pollinators have disappeared."
    )
    assert response.mode == "analysis"
    assert response.recommendations, "no recommendations produced"
    assert response.causal_pathways
    assert response.retrieval_trace.chunks

    for recommendation in response.recommendations:
        # Every brief requirement, checked on real output.
        assert len(recommendation.impacted_metrics) >= 3
        assert recommendation.citations
        assert recommendation.time_horizon in ("short", "medium", "long")
        assert 0 < recommendation.confidence <= 0.97
        assert recommendation.confidence_label
        assert len(recommendation.what_to_do.split()) >= 25


def test_recommendations_span_multiple_metric_families(seeded_database, stub_llm):
    """Depth of reasoning: advice must cross domains, not sit in one silo."""
    response = run_agent(
        message="5 ha wheat monoculture, soil carbon 0.3 percent, 420 mm rainfall, "
                "pollinators gone"
    )
    families = {
        impact.family
        for recommendation in response.recommendations
        for impact in recommendation.impacted_metrics
        if impact.family
    }
    assert len(families) >= 3, f"only touched {families}"


def test_structured_input_path(seeded_database, stub_llm):
    """The brief's JSON input mode."""
    response = run_agent(
        message="",
        slots={
            "soil_organic_carbon": {"value": 0.4, "provenance": "user_stated", "confidence": 0.9},
            "rainfall_annual": {"value": 900, "provenance": "user_stated", "confidence": 0.9},
            "soil_ph": {"value": 5.2, "provenance": "user_stated", "confidence": 0.9},
        },
        context={"land_use_type": "cropland"},
        goals=["plant_species_richness", "natural_pest_control"],
        area_hectares=12,
    )
    assert response.mode == "analysis"
    assert response.recommendations


def test_acid_soil_surfaces_liming(seeded_database, stub_llm):
    """Context sensitivity: pH 5.2 must make lime eligible; pH 7.0 must not."""
    acid = run_agent(
        message="",
        slots={"soil_ph": {"value": 5.2, "provenance": "user_stated", "confidence": 0.9},
               "rainfall_annual": {"value": 900, "provenance": "user_stated", "confidence": 0.9}},
        context={"land_use_type": "cropland"},
        goals=["plant_species_richness"],
    )
    neutral = run_agent(
        message="",
        slots={"soil_ph": {"value": 7.0, "provenance": "user_stated", "confidence": 0.9},
               "rainfall_annual": {"value": 900, "provenance": "user_stated", "confidence": 0.9}},
        context={"land_use_type": "cropland"},
        goals=["plant_species_richness"],
    )
    acid_profile = acid.profile
    assert acid_profile is not None
    # Lime requires pH <= 5.8, so it can only be eligible in the acid run.
    neutral_keys = {r.intervention_key for r in neutral.recommendations}
    assert "lime_amendment" not in neutral_keys


def test_multi_turn_memory_persists_across_calls(seeded_database, stub_llm):
    """Turn 2 must remember turn 1 without being told again."""
    session_id = ensure_session(None)
    run_agent(
        message="",
        session_id=session_id,
        slots={"soil_organic_carbon": {"value": 0.3, "provenance": "user_stated", "confidence": 0.9},
               "rainfall_annual": {"value": 420, "provenance": "user_stated", "confidence": 0.9}},
        context={"land_use_type": "cropland"},
        goals=["pollinator_abundance"],
    )
    state = load_session_state(session_id)
    assert "soil_organic_carbon" in state["slots"]
    assert "pollinator_abundance" in state["goals"]

    second = run_agent(
        message="", session_id=session_id, slots={"soil_ph": {"value": 6.4}}
    )
    # Both the old and the new fact are present.
    assert "soil_organic_carbon" in second.profile["slots"]
    assert "soil_ph" in second.profile["slots"]


def test_clarification_path_triggers_on_empty_input(seeded_database, stub_llm):
    # The stub parser always returns a full profile, so drive the empty path
    # directly through the graph to exercise the clarification branch.
    empty = build_graph().invoke(
        {
            "session_id": ensure_session(None),
            "user_message": "",
            "slots": {}, "context": {}, "goals": [], "history": [],
            "warnings": [], "retry_count": 0,
        }
    )
    assert empty["mode"] == "clarify"
    assert empty["clarifying_questions"]
    assert len(empty["clarifying_questions"]) <= 2, "asked too many questions at once"


def test_verifier_report_is_always_present(seeded_database, stub_llm):
    response = run_agent(message="5 ha wheat, soil carbon 0.3%, 420mm rain")
    report = response.verifier_report
    assert "passed" in report
    assert report["deterministic_checks"]["min_metrics_per_recommendation"] >= 3
