"""Integrity tests for the seeded knowledge base."""
from __future__ import annotations

from app.db import session_scope
from app.models import (
    Chunk,
    Document,
    EligibilityRule,
    EvidenceLink,
    Intervention,
    InterventionEffect,
    Metric,
    MetricRelation,
)

REQUIRED_FAMILIES = {"soil", "water", "land_use", "biodiversity", "climate", "human_impact"}


def test_all_five_brief_domains_are_covered(seeded_database):
    """The brief names five domains the KB must cover."""
    with session_scope() as session:
        families = {m.family for m in session.query(Metric).all()}
    assert REQUIRED_FAMILIES.issubset(families)


def test_knowledge_base_has_meaningful_scale(seeded_database):
    assert seeded_database["metrics"] >= 30
    assert seeded_database["relations"] >= 60
    assert seeded_database["interventions"] >= 20
    assert seeded_database["effects"] >= 100
    assert seeded_database["documents"] >= 15


def test_every_causal_edge_references_real_metrics(seeded_database):
    with session_scope() as session:
        keys = {m.key for m in session.query(Metric).all()}
        for relation in session.query(MetricRelation).all():
            assert relation.source_key in keys
            assert relation.target_key in keys


def test_every_effect_references_a_real_metric(seeded_database):
    with session_scope() as session:
        keys = {m.key for m in session.query(Metric).all()}
        for effect in session.query(InterventionEffect).all():
            assert effect.metric_key in keys


def test_every_intervention_has_effects_and_eligibility(seeded_database):
    with session_scope() as session:
        for intervention in session.query(Intervention).all():
            effects = (
                session.query(InterventionEffect)
                .filter(InterventionEffect.intervention_id == intervention.id)
                .count()
            )
            rules = (
                session.query(EligibilityRule)
                .filter(EligibilityRule.intervention_id == intervention.id)
                .count()
            )
            assert effects >= 3, f"{intervention.key} has too few effects"
            assert rules >= 1, f"{intervention.key} has no eligibility rules"


def test_every_effect_has_at_least_one_citation(seeded_database):
    """The core grounding guarantee: no uncited quantitative claim in the KB."""
    with session_scope() as session:
        cited = {
            link.entity_id
            for link in session.query(EvidenceLink).filter(
                EvidenceLink.entity_type == "intervention_effect"
            )
        }
        uncited = [
            e.id for e in session.query(InterventionEffect).all() if e.id not in cited
        ]
    assert not uncited, f"{len(uncited)} effects have no evidence link"


def test_every_chunk_is_embedded_and_attributed(seeded_database):
    with session_scope() as session:
        documents = {d.id for d in session.query(Document).all()}
        for chunk in session.query(Chunk).all():
            assert chunk.embedding is not None
            assert chunk.document_id in documents
            assert len(chunk.content.split()) > 20


def test_magnitude_ranges_are_ordered(seeded_database):
    with session_scope() as session:
        for effect in session.query(InterventionEffect).all():
            assert effect.magnitude_low <= effect.magnitude_high, effect.metric_key
            assert 0.0 < effect.confidence <= 1.0
