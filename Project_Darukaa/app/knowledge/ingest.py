"""
Knowledge-base ingestion.

Loads four things into the database:

  1. seed/metrics.yaml        -> metrics
  2. seed/relations.yaml      -> metric_relations   (the causal DAG)
  3. seed/interventions.yaml  -> interventions + intervention_effects + eligibility_rules
  4. seed/corpus/*.md         -> documents + chunks (embedded)

...and then builds `evidence_links`, which is the step that turns a pile of
documents into a knowledge system: each effect and each causal edge is matched
to the most semantically similar chunk WITHIN its declared source document, so
every quantitative claim in the KB already owns a citation before any user
query arrives.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from app.config import settings
from app.db import session_scope
from app.embeddings import get_embedder, vector_to_bytes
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

# Markdown front-matter delimiter.
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


def _load_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _split_markdown_sections(body: str) -> list[tuple[str, str]]:
    """Split a corpus document into (section_heading, text) chunks.

    We chunk on `##` headings rather than by fixed token count: the corpus
    documents are written so that each heading is one self-contained finding,
    which keeps chunks semantically coherent and makes citations meaningful.
    """
    sections: list[tuple[str, str]] = []
    current_heading, buffer = "Preamble", []
    for line in body.splitlines():
        if line.startswith("## "):
            if buffer and "".join(buffer).strip():
                sections.append((current_heading, "\n".join(buffer).strip()))
            current_heading, buffer = line[3:].strip(), []
        else:
            buffer.append(line)
    if buffer and "".join(buffer).strip():
        sections.append((current_heading, "\n".join(buffer).strip()))
    # Drop the boilerplate "Note on this file" section from retrieval.
    return [
        (h, t)
        for h, t in sections
        if not h.lower().startswith("note on this file") and len(t.split()) > 25
    ]


# ---------------------------------------------------------------------------
# Individual loaders
# ---------------------------------------------------------------------------
def load_metrics(session) -> int:
    rows = _load_yaml(settings.seed_dir / "metrics.yaml")
    for row in rows:
        session.add(
            Metric(
                key=row["key"],
                display_name=row["display_name"],
                family=row["family"],
                unit=row.get("unit", ""),
                typical_min=row.get("typical_min"),
                typical_max=row.get("typical_max"),
                degraded_below=row.get("degraded_below"),
                degraded_above=row.get("degraded_above"),
                information_value=row.get("information_value", 0.5),
                description=row.get("description", ""),
            )
        )
    session.flush()
    return len(rows)


def load_relations(session) -> int:
    rows = _load_yaml(settings.seed_dir / "relations.yaml")
    for row in rows:
        session.add(
            MetricRelation(
                source_key=row["source"],
                target_key=row["target"],
                direction=row["direction"],
                strength=float(row.get("strength", 0.5)),
                lag_months=int(row.get("lag_months", 12)),
                mechanism=row["mechanism"].strip(),
                confidence=float(row.get("confidence", 0.7)),
            )
        )
    session.flush()
    return len(rows)


def load_interventions(session) -> tuple[int, int]:
    rows = _load_yaml(settings.seed_dir / "interventions.yaml")
    effect_count = 0
    for row in rows:
        intervention = Intervention(
            key=row["key"],
            name=row["name"],
            category=row.get("category", ""),
            description=row.get("description", "").strip(),
            mechanism=row.get("mechanism", "").strip(),
            mechanism_class=row.get("mechanism_class", row["key"]),
            cost_tier=row.get("cost_tier", "medium"),
            labour_tier=row.get("labour_tier", "medium"),
            reversibility=row.get("reversibility", "reversible"),
            min_area_ha=float(row.get("min_area_ha", 0.0)),
            non_obvious_note=row.get("non_obvious_note", "").strip(),
        )
        session.add(intervention)
        session.flush()  # assign PK before children

        for eff in row.get("effects", []):
            session.add(
                InterventionEffect(
                    intervention_id=intervention.id,
                    metric_key=eff["metric"],
                    direction=eff["direction"],
                    magnitude_low=float(eff.get("low", 0)),
                    magnitude_high=float(eff.get("high", 0)),
                    magnitude_unit=eff.get("unit", "percent_relative"),
                    time_horizon=eff.get("time_horizon", "medium"),
                    time_to_effect_months=int(eff.get("months", 24)),
                    confidence=float(eff.get("confidence", 0.7)),
                    evidence_note=eff.get("note", ""),
                )
            )
            effect_count += 1

        for rule in row.get("eligibility", []):
            session.add(
                EligibilityRule(
                    intervention_id=intervention.id,
                    rule_type=rule.get("type", "required"),
                    conditions=rule.get("conditions", {}),
                    note=rule.get("note", ""),
                )
            )
    session.flush()
    return len(rows), effect_count


def load_corpus(session) -> tuple[int, int]:
    """Parse corpus markdown, chunk it, embed it, store it."""
    embedder = get_embedder()
    doc_count = chunk_count = 0
    texts: list[str] = []
    pending: list[Chunk] = []

    for path in sorted(settings.corpus_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        match = _FRONTMATTER_RE.match(raw)
        if not match:
            print(f"[ingest] skipping {path.name}: no YAML front-matter")
            continue
        meta = yaml.safe_load(match.group(1))
        body = match.group(2)

        document = Document(
            key=meta["key"],
            title=meta["title"],
            publisher=meta.get("publisher", ""),
            doc_type=meta.get("doc_type", "report"),
            year=int(meta.get("year", 0)),
            url=meta.get("url", ""),
            evidence_tier=float(meta.get("evidence_tier", 0.7)),
            geo_scope=meta.get("geo_scope", "global"),
        )
        session.add(document)
        session.flush()
        doc_count += 1

        for ordinal, (heading, text) in enumerate(_split_markdown_sections(body)):
            chunk = Chunk(
                document_id=document.id,
                content=text,
                section_path=heading,
                ordinal=ordinal,
                token_count=len(text.split()),
            )
            pending.append(chunk)
            texts.append(f"{meta['title']} — {heading}\n{text}")
            chunk_count += 1

    # Batch-embed everything in one pass (far faster than per-chunk).
    if texts:
        vectors = embedder.encode(texts)
        for chunk, vector in zip(pending, vectors):
            chunk.embedding = (
                list(map(float, vector)) if settings.is_postgres else vector_to_bytes(vector)
            )
            session.add(chunk)
    session.flush()
    return doc_count, chunk_count


def build_evidence_links(session) -> int:
    """Attach the best-matching chunk of each declared source to each claim.

    For every intervention effect and every causal edge, the YAML declares
    which corpus documents support it.  Here we pick, within those documents,
    the chunk most semantically similar to the claim text.  The result is a
    pre-computed citation — the reason BioSage can cite without searching.
    """
    embedder = get_embedder()
    intervention_rows = _load_yaml(settings.seed_dir / "interventions.yaml")
    relation_rows = _load_yaml(settings.seed_dir / "relations.yaml")

    # Index chunks by document key, with their vectors in memory.
    chunks_by_doc: dict[str, list[tuple[Chunk, np.ndarray]]] = {}
    documents = {d.id: d for d in session.query(Document).all()}
    for chunk in session.query(Chunk).all():
        doc = documents[chunk.document_id]
        vector = (
            np.asarray(chunk.embedding, dtype=np.float32)
            if settings.is_postgres
            else np.frombuffer(chunk.embedding, dtype=np.float32)
        )
        chunks_by_doc.setdefault(doc.key, []).append((chunk, vector))

    def best_chunk(doc_key: str, claim: str) -> Chunk | None:
        pool = chunks_by_doc.get(doc_key)
        if not pool:
            return None
        query = embedder.encode([claim])[0]
        scores = [float(np.dot(query, vec)) for _, vec in pool]
        return pool[int(np.argmax(scores))][0]

    link_count = 0

    # --- effects -----------------------------------------------------------
    effects_by_key: dict[tuple[str, str], InterventionEffect] = {}
    interventions = {i.id: i for i in session.query(Intervention).all()}
    for effect in session.query(InterventionEffect).all():
        effects_by_key[(interventions[effect.intervention_id].key, effect.metric_key)] = effect

    for row in intervention_rows:
        for eff in row.get("effects", []):
            effect = effects_by_key.get((row["key"], eff["metric"]))
            if effect is None:
                continue
            claim = (
                f"{row['name']}: {row.get('mechanism', '')} "
                f"Effect on {eff['metric']}: {eff['direction']} "
                f"{eff.get('low')}-{eff.get('high')} {eff.get('unit', '')}. "
                f"{eff.get('note', '')}"
            )
            for doc_key in eff.get("evidence", []):
                chunk = best_chunk(doc_key, claim)
                if chunk is None:
                    continue
                doc = documents[chunk.document_id]
                session.add(
                    EvidenceLink(
                        entity_type="intervention_effect",
                        entity_id=effect.id,
                        chunk_id=chunk.id,
                        citation_text=f"{doc.publisher} ({doc.year}), {doc.title} — {chunk.section_path}",
                        relevance=0.9,
                    )
                )
                link_count += 1

    # --- causal edges ------------------------------------------------------
    relations = {(r.source_key, r.target_key): r for r in session.query(MetricRelation).all()}
    for row in relation_rows:
        relation = relations.get((row["source"], row["target"]))
        if relation is None:
            continue
        claim = f"{row['source']} {row['direction']} {row['target']}. {row['mechanism']}"
        for doc_key in row.get("evidence", []):
            chunk = best_chunk(doc_key, claim)
            if chunk is None:
                continue
            doc = documents[chunk.document_id]
            session.add(
                EvidenceLink(
                    entity_type="metric_relation",
                    entity_id=relation.id,
                    chunk_id=chunk.id,
                    citation_text=f"{doc.publisher} ({doc.year}), {doc.title} — {chunk.section_path}",
                    relevance=0.85,
                )
            )
            link_count += 1

    session.flush()
    return link_count


def ingest_all(verbose: bool = True) -> dict[str, int]:
    """Run the full ingestion pipeline. Idempotent only after a reset."""
    stats: dict[str, int] = {}
    with session_scope() as session:
        stats["metrics"] = load_metrics(session)
        stats["relations"] = load_relations(session)
        interventions, effects = load_interventions(session)
        stats["interventions"] = interventions
        stats["effects"] = effects
        documents, chunks = load_corpus(session)
        stats["documents"] = documents
        stats["chunks"] = chunks
        stats["evidence_links"] = build_evidence_links(session)
    if verbose:
        for key, value in stats.items():
            print(f"  {key:<16} {value}")
    return stats
