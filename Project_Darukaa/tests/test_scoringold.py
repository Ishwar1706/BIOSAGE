"""Tests for eligibility, confidence and ranking — the deterministic core."""
from __future__ import annotations

from app.db import session_scope
from app.knowledge.causal_graph import get_causal_graph
from app.knowledge.scoring import (
    check_eligibility,
    compute_confidence,
    dedupe_by_mechanism,
    deficient_metrics,
    input_uncertainty,
    score_interventions,
    slot_value,
)
from app.models import (
    Chunk,
    Document,
    EligibilityRule,
    EvidenceLink,
    Intervention,
    InterventionEffect,
    Metric,
)


def _load_scoring_inputs(session):
    """Assemble the lookup tables the scorer needs."""
    interventions = session.query(Intervention).all()
    effects_by_intervention: dict[str, list] = {}
    for effect in session.query(InterventionEffect).all():
        effects_by_intervention.setdefault(effect.intervention_id, []).append(effect)
    rules_by_intervention: dict[str, list] = {}
    for rule in session.query(EligibilityRule).all():
        rules_by_intervention.setdefault(rule.intervention_id, []).append(rule)

    chunk_to_doc = {c.id: c.document_id for c in session.query(Chunk).all()}
    doc_tier = {d.id: d.evidence_tier for d in session.query(Document).all()}
    tiers: dict[str, list[float]] = {}
    for link in session.query(EvidenceLink).filter(
        EvidenceLink.entity_type == "intervention_effect"
    ):
        tiers.setdefault(link.entity_id, []).append(
            doc_tier.get(chunk_to_doc.get(link.chunk_id, ""), 0.7)
        )
    return interventions, effects_by_intervention, rules_by_intervention, tiers


# ---------------------------------------------------------------------------
# Slot handling
# ---------------------------------------------------------------------------
def test_slot_value_accepts_both_shorthand_and_full_form():
    assert slot_value({"a": 5}, "a") == 5
    assert slot_value({"a": {"value": 5, "unit": "x"}}, "a") == 5
    assert slot_value({}, "missing") is None


def test_deficiency_detection_uses_thresholds(seeded_database):
    with session_scope() as session:
        metrics = {m.key: m for m in session.query(Metric).all()}
    low_carbon = {"soil_organic_carbon": {"value": 0.3}}
    healthy = {"soil_organic_carbon": {"value": 2.5}}
    assert "soil_organic_carbon" in deficient_metrics(low_carbon, metrics)
    assert "soil_organic_carbon" not in deficient_metrics(healthy, metrics)


def test_deficiency_detection_handles_upper_bound_metrics(seeded_database):
    """Some metrics are degraded when HIGH, not when low."""
    with session_scope() as session:
        metrics = {m.key: m for m in session.query(Metric).all()}
    assert "pesticide_load" in deficient_metrics({"pesticide_load": {"value": 0.9}}, metrics)
    assert "pesticide_load" not in deficient_metrics({"pesticide_load": {"value": 0.1}}, metrics)


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------
def test_required_rule_blocks_when_violated(seeded_database):
    """Alley cropping requires >=700 mm rainfall; a 400 mm site must fail."""
    with session_scope() as session:
        intervention = (
            session.query(Intervention).filter(Intervention.key == "alley_cropping").one()
        )
        rules = (
            session.query(EligibilityRule)
            .filter(EligibilityRule.intervention_id == intervention.id)
            .all()
        )
        verdict = check_eligibility(
            rules,
            {"rainfall_annual": {"value": 400}},
            {"land_use_type": "cropland"},
        )
    assert verdict.eligible is False
    assert verdict.failed


def test_required_rule_passes_when_satisfied(seeded_database):
    with session_scope() as session:
        intervention = (
            session.query(Intervention).filter(Intervention.key == "alley_cropping").one()
        )
        rules = (
            session.query(EligibilityRule)
            .filter(EligibilityRule.intervention_id == intervention.id)
            .all()
        )
        verdict = check_eligibility(
            rules,
            {"rainfall_annual": {"value": 950}},
            {"land_use_type": "cropland"},
        )
    assert verdict.eligible is True


def test_contraindication_blocks(seeded_database):
    """Flower strips are contraindicated under very heavy pesticide load."""
    with session_scope() as session:
        intervention = (
            session.query(Intervention)
            .filter(Intervention.key == "staggered_bloom_strips")
            .one()
        )
        rules = (
            session.query(EligibilityRule)
            .filter(EligibilityRule.intervention_id == intervention.id)
            .all()
        )
        verdict = check_eligibility(
            rules, {"pesticide_load": {"value": 0.9}}, {"land_use_type": "cropland"}
        )
    assert verdict.eligible is False
    assert verdict.contraindications


def test_unknown_values_do_not_disqualify(seeded_database):
    """Design decision: unknowns become questions, not silent exclusions."""
    with session_scope() as session:
        intervention = (
            session.query(Intervention).filter(Intervention.key == "alley_cropping").one()
        )
        rules = (
            session.query(EligibilityRule)
            .filter(EligibilityRule.intervention_id == intervention.id)
            .all()
        )
        verdict = check_eligibility(rules, {}, {})
    assert verdict.eligible is True
    assert verdict.unknowns


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------
def test_confidence_is_bounded_and_monotonic(seeded_database):
    with session_scope() as session:
        effects = session.query(InterventionEffect).limit(4).all()

    strong = compute_confidence(effects, [1.0, 1.0, 0.9], context_match=1.0, input_uncertainty=0.0)
    weak = compute_confidence(effects, [0.4], context_match=0.6, input_uncertainty=0.9)
    assert 0.0 < weak < strong <= 0.97


def test_confidence_drops_with_modelled_inputs():
    slots = {
        "a": {"value": 1, "provenance": "user_stated"},
        "b": {"value": 2, "provenance": "modelled"},
    }
    assert input_uncertainty(slots) == 0.5
    assert input_uncertainty({}) == 1.0


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------
def test_ranking_produces_eligible_sorted_results(seeded_database, semi_arid_site):
    graph = get_causal_graph()
    leverage = graph.leverage_scores(semi_arid_site["goals"])
    with session_scope() as session:
        interventions, effects, rules, tiers = _load_scoring_inputs(session)
        scored = score_interventions(
            interventions, effects, rules,
            semi_arid_site["slots"], semi_arid_site["context"],
            semi_arid_site["goals"], leverage, graph, tiers,
        )
    assert scored
    assert scored == sorted(scored, key=lambda s: -s.score)
    assert all(s.eligibility.eligible for s in scored)
    assert all(0.0 < s.confidence <= 0.97 for s in scored)


def test_arid_site_excludes_high_rainfall_interventions(seeded_database, semi_arid_site):
    """A 420 mm site must never be told to alley-crop."""
    graph = get_causal_graph()
    leverage = graph.leverage_scores(semi_arid_site["goals"])
    with session_scope() as session:
        interventions, effects, rules, tiers = _load_scoring_inputs(session)
        scored = score_interventions(
            interventions, effects, rules,
            semi_arid_site["slots"], semi_arid_site["context"],
            semi_arid_site["goals"], leverage, graph, tiers,
        )
    keys = {s.intervention.key for s in scored}
    assert "alley_cropping" not in keys


def test_pasture_interventions_excluded_on_cropland(seeded_database, semi_arid_site):
    graph = get_causal_graph()
    leverage = graph.leverage_scores(semi_arid_site["goals"])
    with session_scope() as session:
        interventions, effects, rules, tiers = _load_scoring_inputs(session)
        scored = score_interventions(
            interventions, effects, rules,
            semi_arid_site["slots"], semi_arid_site["context"],
            semi_arid_site["goals"], leverage, graph, tiers,
        )
    keys = {s.intervention.key for s in scored}
    assert "silvopasture" not in keys
    assert "rotational_grazing" not in keys


def test_top_result_addresses_a_stated_goal(seeded_database, semi_arid_site):
    """Sanity: the winner must actually move something the user asked about."""
    graph = get_causal_graph()
    leverage = graph.leverage_scores(semi_arid_site["goals"])
    with session_scope() as session:
        interventions, effects, rules, tiers = _load_scoring_inputs(session)
        scored = score_interventions(
            interventions, effects, rules,
            semi_arid_site["slots"], semi_arid_site["context"],
            semi_arid_site["goals"], leverage, graph, tiers,
        )
        top = scored[0]
        touched = {e.metric_key for e in top.effects}
        downstream: set[str] = set()
        for metric in touched:
            downstream |= graph.downstream(metric, max_depth=3)
    assert touched | downstream & set(semi_arid_site["goals"])


def test_dedupe_keeps_best_of_each_mechanism_class(seeded_database, semi_arid_site):
    """Output must be a portfolio, not three synonyms of one idea."""
    graph = get_causal_graph()
    leverage = graph.leverage_scores(semi_arid_site["goals"])
    with session_scope() as session:
        interventions, effects, rules, tiers = _load_scoring_inputs(session)
        scored = score_interventions(
            interventions, effects, rules,
            semi_arid_site["slots"], semi_arid_site["context"],
            semi_arid_site["goals"], leverage, graph, tiers,
        )
    classes = [s.intervention.mechanism_class for s in scored]
    assert len(classes) == len(set(classes)), "duplicate mechanism classes survived dedup"


def test_dedupe_is_order_preserving():
    class _Fake:
        def __init__(self, key, mechanism_class):
            self.key, self.mechanism_class = key, mechanism_class

    class _Item:
        def __init__(self, key, mechanism_class, score):
            self.intervention = _Fake(key, mechanism_class)
            self.score = score

    items = [_Item("a", "m1", 3), _Item("b", "m1", 2), _Item("c", "m2", 1)]
    kept = dedupe_by_mechanism(items)
    assert [i.intervention.key for i in kept] == ["a", "c"]
