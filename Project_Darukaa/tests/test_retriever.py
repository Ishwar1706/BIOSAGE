"""Tests for hybrid retrieval and Reciprocal Rank Fusion."""
from __future__ import annotations

from app.db import session_scope
from app.knowledge.retriever import HybridRetriever
from app.models import EvidenceLink, Intervention, InterventionEffect


def test_dense_retrieval_returns_results(seeded_database):
    with session_scope() as session:
        ids = HybridRetriever(session)._dense("soil organic carbon and water retention", 10)
    assert ids


def test_sparse_retrieval_catches_exact_terms(seeded_database):
    """Lexical leg exists to find rare proper nouns dense search blurs."""
    with session_scope() as session:
        ids = HybridRetriever(session)._sparse("Faidherbia albida reverse phenology", 10)
    assert ids


def test_structured_leg_returns_curated_citations(seeded_database):
    """The structured leg needs no query — the claim already owns its citation."""
    with session_scope() as session:
        intervention = (
            session.query(Intervention)
            .filter(Intervention.key == "legume_cover_cropping")
            .one()
        )
        effects = (
            session.query(InterventionEffect)
            .filter(InterventionEffect.intervention_id == intervention.id)
            .all()
        )
        ids = HybridRetriever(session).structured(
            "intervention_effect", [e.id for e in effects]
        )
    assert ids
    assert len(ids) == len(set(ids)), "structured leg returned duplicates"


def test_hybrid_retrieval_populates_a_full_trace(seeded_database):
    with session_scope() as session:
        trace = HybridRetriever(session).retrieve(
            queries=["cover crops nitrogen fixation soil carbon"], top_k=5
        )
    assert trace.chunks
    assert trace.dense_hits > 0
    assert trace.backend in ("sqlite+numpy/bm25", "postgres+pgvector")
    for chunk in trace.chunks:
        assert chunk.document_title and chunk.content
        assert chunk.fused_score > 0


def test_rrf_rewards_agreement_across_legs():
    """A document ranked by several legs must outscore one ranked by only one."""
    fused = HybridRetriever._rrf([["a", "b"], ["a", "c"], ["a"]], k=60)
    assert fused["a"] > fused["b"]
    assert fused["a"] > fused["c"]


def test_rrf_respects_rank_order():
    fused = HybridRetriever._rrf([["first", "second", "third"]], k=60)
    assert fused["first"] > fused["second"] > fused["third"]


def test_structured_hits_are_flagged_in_the_trace(seeded_database):
    """UI transparency: the user must be able to tell curated from searched."""
    with session_scope() as session:
        effect = session.query(InterventionEffect).first()
        link = (
            session.query(EvidenceLink)
            .filter(EvidenceLink.entity_id == effect.id)
            .first()
        )
        assert link is not None
        trace = HybridRetriever(session).retrieve(
            queries=["soil organic carbon"], effect_ids=[effect.id], top_k=8
        )
    assert trace.structured_hits > 0
    assert any(c.structured for c in trace.chunks)


def test_empty_query_does_not_crash(seeded_database):
    with session_scope() as session:
        trace = HybridRetriever(session).retrieve(queries=[""], top_k=3)
    assert trace.backend
