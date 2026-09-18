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
    # Decomposed components of `score`, kept for transparency in the UI.
    # score == raw_leverage_score * feasibility * context_match (rounded).
    # Exposing them separately answers "why did this rank where it did?"
    # without changing the ranking formula itself.
    raw_leverage_score: float = 0.0
    feasibility: float = 1.0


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
                raw_leverage_score=round(raw_score, 4),
                feasibility=round(feasibility, 3),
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


# ===========================================================================
# ELIGIBILITY EXPLAINABILITY
#
# Added so that a REJECTED intervention is as inspectable as an accepted one.
# This produces a human-readable, per-rule breakdown of exactly which
# condition passed or failed, with the observed and expected values — no LLM
# involved. The eligibility logic already decided pass/fail; this only
# renders that decision legibly.
# ===========================================================================
_FIELD_LABELS = {
    "rainfall_annual": "Annual rainfall",
    "land_use_type": "Land use",
    "soil_ph": "Soil pH",
    "soil_salinity": "Soil salinity",
    "area_hectares": "Area",
    "slope_percent": "Slope",
    "is_irrigated": "Irrigation",
    "has_watercourse": "Watercourse present",
    "pesticide_load": "Pesticide load",
    "fertilizer_runoff": "Fertiliser runoff",
    "tillage_intensity": "Tillage intensity",
    "soil_erosion_rate": "Soil erosion rate",
    "labour_availability": "Labour availability",
}


def _field_label(field_name: str, metrics: dict[str, Metric] | None = None) -> str:
    """Human-readable label for a condition field, preferring the metric catalogue."""
    if metrics and field_name in metrics:
        return metrics[field_name].display_name
    return _FIELD_LABELS.get(field_name, field_name.replace("_", " ").capitalize())


def _pretty_unit(unit: str) -> str:
    """'mm_per_yr' -> 'mm/yr'; 'percent' -> '%'. Cosmetic only."""
    if not unit:
        return ""
    if unit == "percent":
        return "%"
    return unit.replace("_per_", "/").replace("_", " ")


def _predicate_text(field_label: str, predicate: dict, unit: str = "") -> str:
    """Render a JSON predicate as a plain-English requirement, e.g.
    'Annual rainfall >= 700 mm'.
    """
    unit = _pretty_unit(unit)
    suffix = f" {unit}" if unit else ""
    if "equals" in predicate:
        return f"{field_label} = {predicate['equals']}"
    if "in" in predicate:
        return f"{field_label} in {', '.join(str(v) for v in predicate['in'])}"
    if "not_in" in predicate:
        return f"{field_label} not in {', '.join(str(v) for v in predicate['not_in'])}"
    parts = []
    if "min" in predicate:
        parts.append(f">= {predicate['min']:g}{suffix}")
    if "max" in predicate:
        parts.append(f"<= {predicate['max']:g}{suffix}")
    return f"{field_label} {' and '.join(parts)}" if parts else field_label


def _observed_text(observed: Any, unit: str = "") -> str:
    unit = _pretty_unit(unit)
    if observed is None:
        return "Unknown (not provided)"
    if isinstance(observed, (int, float)):
        return f"{observed:g}{f' {unit}' if unit else ''}"
    return f"{observed}{f' {unit}' if unit else ''}"


@dataclass
class RuleCheck:
    """One evaluated eligibility rule, fully explained."""

    rule_type: str
    field: str
    field_label: str
    requirement: str
    observed: str
    passed: bool | None   # None = unknown, could not be evaluated
    note: str = ""


@dataclass
class InterventionEligibilityReport:
    """Full transparency record for ONE intervention, whether it passed or not."""

    key: str
    name: str
    category: str
    eligible: bool
    checks: list[RuleCheck] = field(default_factory=list)
    failed_checks: list[RuleCheck] = field(default_factory=list)
    unknown_checks: list[RuleCheck] = field(default_factory=list)
    summary: str = ""


def evaluate_all_for_transparency(
    interventions: list[Intervention],
    rules_by_intervention: dict[str, list[EligibilityRule]],
    slots: dict[str, Any],
    context: dict[str, Any],
    metrics: dict[str, Metric] | None = None,
) -> list[InterventionEligibilityReport]:
    """Evaluate EVERY intervention in the catalogue (not just eligible ones).

    This is what powers the "Eligibility Analysis" view: a rejected
    intervention is exactly as inspectable as an accepted one. No LLM is
    involved — every line here comes directly from the eligibility rules.
    """
    lookup = {**{k: slot_value(slots, k) for k in slots}, **context}
    reports: list[InterventionEligibilityReport] = []

    for intervention in interventions:
        rules = rules_by_intervention.get(intervention.id, [])
        checks: list[RuleCheck] = []
        eligible = True

        for rule in rules:
            for field_name, predicate in (rule.conditions or {}).items():
                observed = lookup.get(field_name)
                result = _test_condition(observed, predicate)
                metric = metrics.get(field_name) if metrics else None
                unit = metric.unit if metric else ""
                label = _field_label(field_name, metrics)
                requirement = _predicate_text(label, predicate, unit)

                if rule.rule_type == "contraindication":
                    passed = (not result) if result is not None else None
                    note = rule.note or f"Contraindicated when {requirement.lower()}"
                else:
                    passed = result
                    note = rule.note or ""

                if passed is False:
                    eligible = False

                checks.append(
                    RuleCheck(
                        rule_type=rule.rule_type,
                        field=field_name,
                        field_label=label,
                        requirement=requirement,
                        observed=_observed_text(observed, unit),
                        passed=passed,
                        note=note,
                    )
                )

        failed = [c for c in checks if c.passed is False]
        unknown = [c for c in checks if c.passed is None]

        if not checks:
            summary = "No site-specific requirements — eligible by default."
        elif eligible and not unknown:
            summary = "All requirements satisfied."
        elif eligible and unknown:
            summary = (
                f"Eligible so far; {len(unknown)} condition(s) unverified "
                "because the value is not yet known."
            )
        else:
            summary = failed[0].note or f"Failed: {failed[0].requirement}"

        reports.append(
            InterventionEligibilityReport(
                key=intervention.key,
                name=intervention.name,
                category=intervention.category,
                eligible=eligible,
                checks=checks,
                failed_checks=failed,
                unknown_checks=unknown,
                summary=summary,
            )
        )

    # Eligible first, then by how close a rejected one came (fewest failures).
    reports.sort(key=lambda r: (not r.eligible, len(r.failed_checks)))
    return reports


# ===========================================================================
# SITE HEALTH SCORE (executive summary)
#
# A single 0-100 number and a short risk list, computed deterministically
# from the same deficiency thresholds the reasoning engine already uses — no
# separate model, no new subjective judgement introduced.
# ===========================================================================
def _severity(value: float, metric: Metric) -> float:
    """0..1 how far past its threshold a deficient value sits, capped at 1."""
    if metric.degraded_below is not None and value < metric.degraded_below:
        span = metric.degraded_below - (metric.typical_min or 0)
        return min(1.0, (metric.degraded_below - value) / span) if span > 0 else 0.5
    if metric.degraded_above is not None and value > metric.degraded_above:
        span = (metric.typical_max or metric.degraded_above * 2) - metric.degraded_above
        return min(1.0, (value - metric.degraded_above) / span) if span > 0 else 0.5
    return 0.0


def _risk_phrase(metric: Metric, value: float) -> str:
    """'Low Soil Organic Carbon' / 'Elevated Pesticide Load' style label."""
    if metric.degraded_below is not None and value < metric.degraded_below:
        return f"Low {metric.display_name}"
    return f"Elevated {metric.display_name}"


def compute_site_health(
    slots: dict[str, Any],
    metrics: dict[str, Metric],
    deficient: list[str],
    top_candidate: ScoredIntervention | None,
) -> dict[str, Any]:
    """Roll the deterministic diagnosis up into one executive-summary object.

    Deliberately simple and auditable: 100 minus a capped penalty per
    deficient metric, weighted by how far past its threshold the value sits.
    This is a communication aid, not a new reasoning layer — it reads the
    same thresholds `deficient_metrics()` already used.
    """
    penalty = 0.0
    risks: list[tuple[str, float]] = []
    for key in deficient:
        metric = metrics.get(key)
        value = slot_value(slots, key)
        if metric is None or value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        severity = _severity(numeric, metric)
        penalty += 12.0 + 10.0 * severity
        risks.append((_risk_phrase(metric, numeric), severity))

    penalty = min(75.0, penalty)
    score = round(max(10.0, 100.0 - penalty))
    risks.sort(key=lambda r: -r[1])

    priority = None
    if top_candidate is not None:
        priority = {
            "key": top_candidate.intervention.key,
            "name": top_candidate.intervention.name,
            "confidence": top_candidate.confidence,
            "impacted_families": sorted(
                {metrics[e.metric_key].family for e in top_candidate.effects if e.metric_key in metrics}
            ),
        }

    return {
        "score": score,
        "major_risks": [label for label, _ in risks[:3]],
        "priority_recommendation": priority,
    }
