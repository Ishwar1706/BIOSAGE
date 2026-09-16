"""
Hybrid retrieval over the evidence corpus.

Three retrieval legs are fused with Reciprocal Rank Fusion:

  1. DENSE       semantic similarity over chunk embeddings.
                 PostgreSQL: pgvector `<=>` cosine distance with an HNSW index.
                 SQLite:     numpy dot product (vectors are pre-normalised).

  2. SPARSE      lexical match, which catches exact terms ("GSOCseq",
                 "Faidherbia", "vetiver") that dense retrieval blurs.
                 PostgreSQL: `ts_rank_cd` over a GIN full-text index.
                 SQLite:     BM25 (rank_bm25) computed in Python.

  3. STRUCTURED  direct SQL join from an intervention effect or causal edge to
                 its curated `evidence_links`. No search involved — the claim
                 already knows its citation. This leg is what makes BioSage a
                 knowledge system rather than a search box.

RRF is used instead of score normalisation because the three legs produce
incomparable score scales; ranks are comparable, scores are not.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sqlalchemy import text

from app.config import settings
from app.embeddings import get_embedder
from app.models import Chunk, Document, EvidenceLink
from app.schemas import RetrievalTrace, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class _Hit:
    chunk: Chunk
    document: Document


class HybridRetriever:
    """Backend-agnostic hybrid retriever."""

    def __init__(self, session):
        self.session = session
        self._bm25 = None
        self._bm25_chunks: list[Chunk] = []
        self._dense_matrix: np.ndarray | None = None
        self._dense_chunks: list[Chunk] = []

    # -- leg 1: dense -------------------------------------------------------
    def _dense(self, query: str, limit: int) -> list[str]:
        """Return chunk ids ordered by semantic similarity."""
        vector = get_embedder().encode([query])[0]

        if settings.is_postgres:
            # pgvector cosine distance; `<=>` returns distance so ASC is best-first.
            rows = self.session.execute(
                text(
                    "SELECT id FROM chunks "
                    "WHERE embedding IS NOT NULL "
                    "ORDER BY embedding <=> CAST(:vec AS vector) LIMIT :lim"
                ),
                {"vec": list(map(float, vector)), "lim": limit},
            ).fetchall()
            return [row[0] for row in rows]

        # SQLite: brute-force cosine in numpy. The corpus is small enough that
        # this is a few milliseconds; swap to pgvector for production scale.
        self._ensure_dense_matrix()
        if self._dense_matrix is None or not len(self._dense_chunks):
            return []
        scores = self._dense_matrix @ vector
        order = np.argsort(-scores)[:limit]
        return [self._dense_chunks[i].id for i in order]

    def _ensure_dense_matrix(self) -> None:
        if self._dense_matrix is not None:
            return
        chunks = self.session.query(Chunk).filter(Chunk.embedding.isnot(None)).all()
        if not chunks:
            self._dense_chunks, self._dense_matrix = [], np.zeros((0, 1), dtype=np.float32)
            return
        self._dense_chunks = chunks
        self._dense_matrix = np.vstack(
            [np.frombuffer(c.embedding, dtype=np.float32) for c in chunks]
        )

    # -- leg 2: sparse ------------------------------------------------------
    def _sparse(self, query: str, limit: int) -> list[str]:
        """Return chunk ids ordered by lexical relevance."""
        if settings.is_postgres:
            rows = self.session.execute(
                text(
                    "SELECT id FROM chunks "
                    "WHERE to_tsvector('english', content) @@ plainto_tsquery('english', :q) "
                    "ORDER BY ts_rank_cd(to_tsvector('english', content), "
                    "                    plainto_tsquery('english', :q)) DESC "
                    "LIMIT :lim"
                ),
                {"q": query, "lim": limit},
            ).fetchall()
            return [row[0] for row in rows]

        self._ensure_bm25()
        if self._bm25 is None:
            return []
        tokens = _TOKEN_RE.findall(query.lower())
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = np.argsort(-scores)[:limit]
        return [self._bm25_chunks[i].id for i in order if scores[i] > 0]

    def _ensure_bm25(self) -> None:
        if self._bm25 is not None:
            return
        from rank_bm25 import BM25Okapi

        chunks = self.session.query(Chunk).all()
        if not chunks:
            return
        self._bm25_chunks = chunks
        self._bm25 = BM25Okapi([_TOKEN_RE.findall(c.content.lower()) for c in chunks])

    # -- leg 3: structured --------------------------------------------------
    def structured(self, entity_type: str, entity_ids: list[str]) -> list[str]:
        """Curated citations attached to specific knowledge-layer rows."""
        if not entity_ids:
            return []
        links = (
            self.session.query(EvidenceLink)
            .filter(
                EvidenceLink.entity_type == entity_type,
                EvidenceLink.entity_id.in_(entity_ids),
            )
            .order_by(EvidenceLink.relevance.desc())
            .all()
        )
        # Preserve order, drop duplicates.
        seen, out = set(), []
        for link in links:
            if link.chunk_id not in seen:
                seen.add(link.chunk_id)
                out.append(link.chunk_id)
        return out

    # -- fusion -------------------------------------------------------------
    @staticmethod
    def _rrf(rank_lists: list[list[str]], k: int) -> dict[str, float]:
        """Reciprocal Rank Fusion: score = Σ 1 / (k + rank)."""
        fused: dict[str, float] = {}
        for ranks in rank_lists:
            for position, chunk_id in enumerate(ranks):
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + position + 1)
        return fused

    def retrieve(
        self,
        queries: list[str],
        effect_ids: list[str] | None = None,
        relation_ids: list[str] | None = None,
        top_k: int | None = None,
    ) -> RetrievalTrace:
        """Run all three legs, fuse, and return a fully populated trace."""
        top_k = top_k or settings.retrieval_top_k
        candidates = settings.retrieval_candidates

        dense_lists, sparse_lists = [], []
        for query in queries:
            dense_lists.append(self._dense(query, candidates))
            sparse_lists.append(self._sparse(query, candidates))

        structured_ids = self.structured("intervention_effect", effect_ids or [])
        structured_ids += self.structured("metric_relation", relation_ids or [])
        # Deduplicate while preserving priority order.
        structured_ids = list(dict.fromkeys(structured_ids))

        # Structured hits are given the strongest single rank list because they
        # are curated rather than inferred.
        fused = self._rrf(dense_lists + sparse_lists + [structured_ids] * 2, settings.rrf_k)
        if not fused:
            return RetrievalTrace(
                queries=queries,
                backend="postgres+pgvector" if settings.is_postgres else "sqlite+numpy/bm25",
            )

        ordered = sorted(fused.items(), key=lambda kv: -kv[1])[: max(top_k, len(structured_ids))]
        ids = [chunk_id for chunk_id, _ in ordered][: max(top_k, 8)]

        rows = (
            self.session.query(Chunk, Document)
            .join(Document, Chunk.document_id == Document.id)
            .filter(Chunk.id.in_(ids))
            .all()
        )
        by_id = {chunk.id: (chunk, document) for chunk, document in rows}

        dense_rank = {cid: i for lst in dense_lists for i, cid in enumerate(lst)}
        sparse_rank = {cid: i for lst in sparse_lists for i, cid in enumerate(lst)}
        structured_set = set(structured_ids)

        retrieved: list[RetrievedChunk] = []
        for chunk_id, score in ordered:
            if chunk_id not in by_id:
                continue
            chunk, document = by_id[chunk_id]
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_key=document.key,
                    document_title=document.title,
                    publisher=document.publisher,
                    year=document.year,
                    url=document.url,
                    section_path=chunk.section_path,
                    content=chunk.content,
                    dense_rank=dense_rank.get(chunk_id),
                    sparse_rank=sparse_rank.get(chunk_id),
                    structured=chunk_id in structured_set,
                    fused_score=round(score, 5),
                )
            )

        return RetrievalTrace(
            queries=queries,
            backend="postgres+pgvector" if settings.is_postgres else "sqlite+numpy/bm25",
            dense_hits=len({c for lst in dense_lists for c in lst}),
            sparse_hits=len({c for lst in sparse_lists for c in lst}),
            structured_hits=len(structured_set),
            chunks=retrieved,
        )
