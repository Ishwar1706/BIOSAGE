"""
Eligibility filtering, intervention ranking and confidence computation.

This is the deterministic half of the system.  By the time the LLM is invoked,
the set of recommendations, their ranking and their confidence scores are
already fixed — the model writes them up, it does not choose them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.knowledge.causal_graph import CausalGraph, Pathway
from app.models import EligibilityRule, Intervention, InterventionEffect, Metric

# Feasibility penalties: cheap, low-labour, reversible actions score higher for
# equal ecological effect, because adoptability is part of impact.
COST_PENALTY = {"low": 1.0, "medium": 0.88, "high": 0.72}
LABOUR_PENALTY = {"low": 1.0, "medium": 0.92, "high": 0.8, "very_high": 0.7}
HORIZON_WEIGHT = {"short": 1.0, "medium": 0.9, "long": 0.78}


@dataclass
class EligibilityVerdict:
    eligible: bool
    satisfied: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    contraindications: list[str] = field(default_factory=list)
    unknowns: list[str] = field(default_factory=list)


@dataclass
class ScoredIntervention:
    intervention: Intervention
    score: float
    effects: list[InterventionEffect]
    pathways: list[Pathway] = field(default_factory=list)
    eligibility: EligibilityVerdict | None = None
    confidence: float = 0.0
    context_match: float = 1.0
    rationale: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Site state helpers
# ---------------------------------------------------------------------------
def slot_value(slots: dict[str, Any], key: str) -> Any:
    """Read a slot's scalar value regardless of shorthand or full form."""
    raw = slots.get(key)
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw.get("value")
    return raw


def deficient_metrics(slots: dict[str, Any], metrics: dict[str, Metric]) -> list[str]:
    """Metrics whose known value crosses the degradation threshold.

    These are the entry points for causal path search: the system reasons from
    what is actually wrong, not from what the user happened to mention.
    """
    out: list[str] = []
    for key, metric in metrics.items():
        value = slot_value(slots, key)
        if value is None or isinstance(value, str):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if metric.degraded_below is not None and numeric < metric.degraded_below:
            out.append(key)
        elif metric.degraded_above is not None and numeric > metric.degraded_above:
            out.append(key)
    return out


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------
def _test_condition(observed: Any, predicate: dict) -> bool | None:
    """Evaluate one predicate. Returns None when the value is unknown."""
    if observed is None:
        return None
    if "equals" in predicate:
        return observed == predicate["equals"]
    if "in" in predicate:
        return str(observed) in [str(x) for x in predicate["in"]]
    if "not_in" in predicate:
        return str(observed) not in [str(x) for x in predicate["not_in"]]
    try:
        numeric = float(observed)
    except (TypeError, ValueError):
        return None
    if "min" in predicate and numeric < float(predicate["min"]):
        return False
    if "max" in predicate and numeric > float(predicate["max"]):
        return False
    return True


def check_eligibility(
    rules: list[EligibilityRule], slots: dict[str, Any], context: dict[str, Any]
) -> EligibilityVerdict:
    """Decide whether an intervention is valid for this site.

    Design choice: an UNKNOWN value does not disqualify.  Disqualifying on
    unknowns would silently hide most of the catalogue on a sparse profile;
    instead unknowns are recorded and fed to the clarifying-question ranker,
    which is the correct place for them.
    """
    verdict = EligibilityVerdict(eligible=True)
    lookup = {**{k: slot_value(slots, k) for k in slots}, **context}

    for rule in rules:
        for field_name, predicate in (rule.conditions or {}).items():
            observed = lookup.get(field_name)
            result = _test_condition(observed, predicate)
            label = f"{field_name} {predicate}"

            if result is None:
                verdict.unknowns.append(field_name)
                continue
            if rule.rule_type == "contraindication":
                if result:
                    verdict.eligible = False
                    verdict.contraindications.append(rule.note or label)
            elif rule.rule_type == "required":
                if result:
                    verdict.satisfied.append(label)
                else:
                    verdict.eligible = False
                    verdict.failed.append(rule.note or label)
            else:  # preferred
                if result:
                    verdict.satisfied.append(label)
    return verdict


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------
def compute_confidence(
    effects: list[InterventionEffect],
    evidence_tiers: list[float],
    context_match: float,
    input_uncertainty: float,
) -> float:
    """Confidence is COMPUTED, not invented by the language model.

        confidence = 0.40 * evidence_tier
                   + 0.25 * mean effect confidence
                   + 0.20 * context_match
                   + 0.15 * source_agreement
                   - 0.20 * input_uncertainty
    """
    tier = sum(evidence_tiers) / len(evidence_tiers) if evidence_tiers else 0.5
    effect_conf = sum(e.confidence for e in effects) / len(effects) if effects else 0.5
    # Agreement proxy: more independent sources backing the claim set.
    agreement = min(1.0, len(set(evidence_tiers)) / 3.0) if evidence_tiers else 0.3

    score = (
        0.40 * tier
        + 0.25 * effect_conf
        + 0.20 * context_match
        + 0.15 * agreement
        - 0.20 * input_uncertainty
    )
    return round(max(0.05, min(0.97, score)), 3)


def input_uncertainty(slots: dict[str, Any]) -> float:
    """Fraction of slots that were modelled or assumed rather than measured."""
    if not slots:
        return 1.0
    weak = 0
    for raw in slots.values():
        provenance = raw.get("provenance") if isinstance(raw, dict) else "user_stated"
        if provenance in ("modelled", "assumed"):
            weak += 1
    return round(weak / len(slots), 3)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------
def score_interventions(
    interventions: list[Intervention],
    effects_by_intervention: dict[str, list[InterventionEffect]],
    rules_by_intervention: dict[str, list[EligibilityRule]],
    slots: dict[str, Any],
    context: dict[str, Any],
    goals: list[str],
    leverage: dict[str, float],
    graph: CausalGraph,
    evidence_tiers_by_effect: dict[str, list[float]],
) -> list[ScoredIntervention]:
    """Rank the catalogue for this site.

    score = Σ_effects [ leverage(metric) × normalised_magnitude × effect_conf
                        × horizon_weight ]
            × feasibility_penalty
            × context_match

    Leverage comes from the causal graph, so an intervention that moves an
    upstream hub metric outscores one that nudges a goal metric directly but
    changes nothing else.
    """
    scored: list[ScoredIntervention] = []

    for intervention in interventions:
        effects = effects_by_intervention.get(intervention.id, [])
        if not effects:
            continue
        rules = rules_by_intervention.get(intervention.id, [])
        verdict = check_eligibility(rules, slots, context)
        if not verdict.eligible:
            continue

        raw_score = 0.0
        rationale: list[str] = []
        for effect in effects:
            weight = leverage.get(effect.metric_key, 0.0)
            if effect.metric_key in goals:
                weight = max(weight, 1.0)
            if weight <= 0:
                continue
            # Normalise magnitude: units differ across metrics, so we use a
            # bounded log-ish transform rather than the raw number.
            midpoint = (effect.magnitude_low + effect.magnitude_high) / 2.0
            magnitude = min(1.0, midpoint / 50.0) if midpoint > 3 else min(1.0, midpoint / 2.0)
            contribution = (
                weight
                * max(0.15, magnitude)
                * effect.confidence
                * HORIZON_WEIGHT.get(effect.time_horizon, 0.85)
            )
            raw_score += contribution
            if contribution > 0.12:
                rationale.append(
                    f"moves {effect.metric_key} (leverage {weight:.2f}) "
                    f"by {effect.magnitude_low:g}–{effect.magnitude_high:g} "
                    f"{effect.magnitude_unit}"
                )

        if raw_score <= 0:
            continue

        # Context match: how many preferred conditions were satisfied, and
        # whether the site's region matches the evidence scope.
        context_match = 0.7 + 0.1 * min(3, len(verdict.satisfied))
        context_match = min(1.0, context_match)

        feasibility = COST_PENALTY.get(intervention.cost_tier, 0.85) * LABOUR_PENALTY.get(
            intervention.labour_tier, 0.9
        )
        final = raw_score * feasibility * context_match

        tiers: list[float] = []
        for effect in effects:
            tiers.extend(evidence_tiers_by_effect.get(effect.id, []))

        confidence = compute_confidence(
            effects=effects,
            evidence_tiers=tiers,
            context_match=context_match,
            input_uncertainty=input_uncertainty(slots),
        )

        scored.append(
            ScoredIntervention(
                intervention=intervention,
                score=round(final, 4),
                effects=effects,
                eligibility=verdict,
                confidence=confidence,
                context_match=round(context_match, 3),
                rationale=rationale[:4],
            )
        )

    scored.sort(key=lambda s: -s.score)
    return dedupe_by_mechanism(scored)


def dedupe_by_mechanism(scored: list[ScoredIntervention]) -> list[ScoredIntervention]:
    """Collapse interventions that act through the same mechanism class.

    Without this the output degenerates into three near-synonyms of the same
    idea.  Keeping the best of each class turns the answer into a portfolio.
    """
    seen: set[str] = set()
    kept: list[ScoredIntervention] = []
    for item in scored:
        mechanism = item.intervention.mechanism_class or item.intervention.key
        if mechanism in seen:
            continue
        seen.add(mechanism)
        kept.append(item)
    return kept
