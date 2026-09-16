#!/usr/bin/env python3
"""
Evaluation harness.

Scores the system against `golden_set.jsonl` on the dimensions the hackathon
brief is graded on, plus a deterministic-core mode that needs no LLM at all.

    python eval/run_eval.py                 # deterministic core only (no API key needed)
    python eval/run_eval.py --with-llm      # full agent, calls Groq
    python eval/run_eval.py --json out.json # machine-readable results

Metrics reported
----------------
eligibility_precision   fraction of cases where nothing forbidden was recommended
expectation_recall      fraction of cases where an expected intervention appeared
multi_variable_rate     fraction of recommendations touching >=3 metrics
cross_domain_rate       fraction touching >=2 metric families
citation_coverage       fraction of recommendations carrying >=1 citation
non_obvious_rate        fraction carrying a non-obvious rationale
mean_causal_depth       mean hops in the justifying causal chain
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.db import session_scope  # noqa: E402
from app.knowledge.causal_graph import get_causal_graph  # noqa: E402
from app.knowledge.scoring import score_interventions  # noqa: E402
from app.models import (  # noqa: E402
    Chunk,
    Document,
    EligibilityRule,
    EvidenceLink,
    Intervention,
    InterventionEffect,
    Metric,
)

GOLDEN = Path(__file__).parent / "golden_set.jsonl"


def _normalise(slots: dict) -> dict:
    """Golden cases use shorthand scalars; the scorer wants full slots."""
    return {
        k: {"value": v, "unit": "", "provenance": "user_stated", "confidence": 0.9}
        for k, v in slots.items()
    }


def run_deterministic(cases: list[dict]) -> dict:
    """Evaluate the reasoning core with zero LLM calls."""
    graph = get_causal_graph()
    results = []

    with session_scope() as session:
        metrics = {m.key: m for m in session.query(Metric).all()}
        interventions = session.query(Intervention).all()
        effects_by: dict[str, list] = {}
        for effect in session.query(InterventionEffect).all():
            effects_by.setdefault(effect.intervention_id, []).append(effect)
        rules_by: dict[str, list] = {}
        for rule in session.query(EligibilityRule).all():
            rules_by.setdefault(rule.intervention_id, []).append(rule)

        chunk_to_doc = {c.id: c.document_id for c in session.query(Chunk).all()}
        doc_tier = {d.id: d.evidence_tier for d in session.query(Document).all()}
        tiers: dict[str, list[float]] = {}
        for link in session.query(EvidenceLink).filter(
            EvidenceLink.entity_type == "intervention_effect"
        ):
            tiers.setdefault(link.entity_id, []).append(
                doc_tier.get(chunk_to_doc.get(link.chunk_id, ""), 0.7)
            )
        cited_effects = set(tiers)

        for case in cases:
            slots = _normalise(case["slots"])
            context = dict(case["context"])
            context["area_hectares"] = case.get("area_hectares")
            leverage = graph.leverage_scores(case["goals"])

            scored = score_interventions(
                interventions, effects_by, rules_by, slots, context,
                case["goals"], leverage, graph, tiers,
            )[:4]
            keys = [s.intervention.key for s in scored]

            per_rec = []
            for item in scored:
                touched = [e.metric_key for e in item.effects]
                families = {
                    metrics[m].family for m in touched if m in metrics
                }
                chains = graph.find_pathways(touched, case["goals"], limit=1)
                per_rec.append(
                    {
                        "key": item.intervention.key,
                        "n_metrics": len(touched),
                        "n_families": len(families),
                        "cited": any(e.id in cited_effects for e in item.effects),
                        "non_obvious": bool(item.intervention.non_obvious_note.strip()),
                        "causal_depth": chains[0].hops if chains else 0,
                        "confidence": item.confidence,
                    }
                )

            results.append(
                {
                    "id": case["id"],
                    "recommended": keys,
                    "forbidden_hits": [k for k in keys if k in case["must_not_recommend"]],
                    "expectation_met": (
                        not case["expect_any_of"]
                        or any(k in keys for k in case["expect_any_of"])
                    ),
                    "recommendations": per_rec,
                }
            )
    return _aggregate(results)


def run_with_llm(cases: list[dict]) -> dict:
    """Evaluate the full agent, including synthesis and verification."""
    from app.agent.graph import run_agent

    results = []
    for index, case in enumerate(cases, 1):
        print(f"  [{index}/{len(cases)}] {case['id']}", flush=True)
        try:
            response = run_agent(
                message="",
                slots=_normalise(case["slots"]),
                context=case["context"],
                goals=case["goals"],
                area_hectares=case.get("area_hectares"),
            )
        except Exception as exc:
            print(f"      failed: {type(exc).__name__}: {exc}")
            continue

        keys = [r.intervention_key for r in response.recommendations]
        per_rec = [
            {
                "key": r.intervention_key,
                "n_metrics": len(r.impacted_metrics),
                "n_families": len({m.family for m in r.impacted_metrics if m.family}),
                "cited": bool(r.citations),
                "non_obvious": bool(r.non_obvious_because.strip()),
                "causal_depth": len(r.causal_pathway),
                "confidence": r.confidence,
            }
            for r in response.recommendations
        ]
        results.append(
            {
                "id": case["id"],
                "recommended": keys,
                "forbidden_hits": [k for k in keys if k in case["must_not_recommend"]],
                "expectation_met": (
                    not case["expect_any_of"] or any(k in keys for k in case["expect_any_of"])
                ),
                "recommendations": per_rec,
                "verifier_passed": response.verifier_report.get("passed"),
                "elapsed": response.elapsed_seconds,
            }
        )
    return _aggregate(results)


def _aggregate(results: list[dict]) -> dict:
    """Roll per-case results up into the headline metrics."""
    recs = [r for case in results for r in case["recommendations"]]
    if not recs:
        return {"cases": len(results), "error": "no recommendations produced"}

    def rate(predicate) -> float:
        return round(sum(1 for r in recs if predicate(r)) / len(recs), 3)

    return {
        "cases": len(results),
        "total_recommendations": len(recs),
        "eligibility_precision": round(
            sum(1 for c in results if not c["forbidden_hits"]) / len(results), 3
        ),
        "expectation_recall": round(
            sum(1 for c in results if c["expectation_met"]) / len(results), 3
        ),
        "multi_variable_rate": rate(lambda r: r["n_metrics"] >= 3),
        "cross_domain_rate": rate(lambda r: r["n_families"] >= 2),
        "citation_coverage": rate(lambda r: r["cited"]),
        "non_obvious_rate": rate(lambda r: r["non_obvious"]),
        "mean_causal_depth": round(statistics.mean(r["causal_depth"] for r in recs), 2),
        "mean_confidence": round(statistics.mean(r["confidence"] for r in recs), 3),
        "mean_recs_per_case": round(len(recs) / len(results), 2),
        "failures": [
            {"id": c["id"], "forbidden": c["forbidden_hits"], "missed": not c["expectation_met"]}
            for c in results
            if c["forbidden_hits"] or not c["expectation_met"]
        ],
        "per_case": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BioSage.")
    parser.add_argument("--with-llm", action="store_true", help="run the full agent")
    parser.add_argument("--json", type=str, help="write full results to this path")
    args = parser.parse_args()

    cases = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    mode = "full agent (LLM)" if args.with_llm else "deterministic core (no LLM)"
    print(f"Evaluating {len(cases)} cases — {mode}\n")

    report = run_with_llm(cases) if args.with_llm else run_deterministic(cases)

    print("\n" + "=" * 58)
    for key, value in report.items():
        if key in ("per_case", "failures"):
            continue
        print(f"  {key:<26} {value}")
    if report.get("failures"):
        print("\n  Failures:")
        for failure in report["failures"]:
            print(f"    - {failure}")
    print("=" * 58)

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, default=str))
        print(f"\nFull results -> {args.json}")


if __name__ == "__main__":
    main()
