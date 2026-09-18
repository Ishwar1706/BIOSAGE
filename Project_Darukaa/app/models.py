"""
SQLAlchemy ORM models — the physical schema of BioSage.

The schema has three logically separate layers that deliberately live in ONE
database, because the highest-value queries join across them:

  1. EVIDENCE LAYER      documents -> chunks          (the vector / RAG store)
  2. KNOWLEDGE LAYER     metrics, metric_relations,   (the deterministic
                         interventions,                reasoning substrate)
                         intervention_effects,
                         eligibility_rules,
                         evidence_links
  3. SESSION LAYER       sessions, site_profiles,     (conversational memory)
                         messages

Portability note: the `embedding` column is a pgvector VECTOR on PostgreSQL and
a raw float32 BLOB on SQLite.  The column type is chosen at import time from
`settings.is_postgres` so the same ORM classes work on both backends.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import settings


def _uuid() -> str:
    """UUID4 as a string — portable across SQLite and Postgres."""
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


# --- Backend-dependent embedding column -----------------------------------
if settings.is_postgres:  # pragma: no cover - exercised only on the PG path
    from pgvector.sqlalchemy import Vector

    EMBEDDING_COLUMN_TYPE = Vector(settings.embedding_dim)
else:
    # SQLite: store the vector as raw little-endian float32 bytes.
    EMBEDDING_COLUMN_TYPE = LargeBinary


class Base(DeclarativeBase):
    """Declarative base for every BioSage table."""


# ===========================================================================
# 1. EVIDENCE LAYER
# ===========================================================================
class Document(Base):
    """A source publication (FAO report, IPCC chapter, meta-analysis, ...)."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    key: Mapped[str] = mapped_column(String(120), unique=True, index=True)
    title: Mapped[str] = mapped_column(Text)
    publisher: Mapped[str] = mapped_column(String(160), default="")
    doc_type: Mapped[str] = mapped_column(String(60), default="report")
    year: Mapped[int] = mapped_column(Integer, default=0)
    url: Mapped[str] = mapped_column(Text, default="")
    # Evidence tier feeds the confidence score:
    #   1.00 IPCC/FAO assessment or large meta-analysis
    #   0.70 single peer-reviewed field study
    #   0.40 grey literature / technical note
    evidence_tier: Mapped[float] = mapped_column(Float, default=0.7)
    geo_scope: Mapped[str] = mapped_column(String(80), default="global")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class Chunk(Base):
    """A retrievable passage of a document, with its embedding."""

    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    content: Mapped[str] = mapped_column(Text)
    section_path: Mapped[str] = mapped_column(Text, default="")  # e.g. "Ch.7 > 7.4.2"
    ordinal: Mapped[int] = mapped_column(Integer, default=0)
    embedding = mapped_column(EMBEDDING_COLUMN_TYPE, nullable=True)
    token_count: Mapped[int] = mapped_column(Integer, default=0)

    document: Mapped[Document] = relationship(back_populates="chunks")


# ===========================================================================
# 2. KNOWLEDGE LAYER
# ===========================================================================
class Metric(Base):
    """An environmental variable the system can reason about."""

    __tablename__ = "metrics"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    key: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(160))
    # One of: soil | water | land_use | biodiversity | climate | human_impact
    family: Mapped[str] = mapped_column(String(40), index=True)
    unit: Mapped[str] = mapped_column(String(40), default="")
    typical_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    typical_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    degraded_below: Mapped[float | None] = mapped_column(Float, nullable=True)
    degraded_above: Mapped[float | None] = mapped_column(Float, nullable=True)
    # How much asking the user for this value narrows the answer (0..1).
    information_value: Mapped[float] = mapped_column(Float, default=0.5)
    description: Mapped[str] = mapped_column(Text, default="")


class MetricRelation(Base):
    """A directed causal edge between two metrics.  THE reasoning substrate.

    Multi-metric reasoning in BioSage is a traversal over these edges, not an
    assertion made by the language model.
    """

    __tablename__ = "metric_relations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    source_key: Mapped[str] = mapped_column(String(80), index=True)
    target_key: Mapped[str] = mapped_column(String(80), index=True)
    direction: Mapped[str] = mapped_column(String(20))  # increases | decreases
    strength: Mapped[float] = mapped_column(Float, default=0.5)      # 0..1 edge weight
    lag_months: Mapped[int] = mapped_column(Integer, default=12)     # propagation delay
    mechanism: Mapped[str] = mapped_column(Text)                     # surfaced in output
    confidence: Mapped[float] = mapped_column(Float, default=0.7)


class Intervention(Base):
    """A management action that can be recommended."""

    __tablename__ = "interventions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    key: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(60), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    # `mechanism` is the "why it works" core and is also the dedup key:
    # two interventions acting through the same mechanism are collapsed.
    mechanism: Mapped[str] = mapped_column(Text, default="")
    mechanism_class: Mapped[str] = mapped_column(String(80), default="")
    cost_tier: Mapped[str] = mapped_column(String(20), default="medium")
    labour_tier: Mapped[str] = mapped_column(String(20), default="medium")
    reversibility: Mapped[str] = mapped_column(String(20), default="reversible")
    min_area_ha: Mapped[float] = mapped_column(Float, default=0.0)
    non_obvious_note: Mapped[str] = mapped_column(Text, default="")

    effects: Mapped[list["InterventionEffect"]] = relationship(
        back_populates="intervention", cascade="all, delete-orphan"
    )
    rules: Mapped[list["EligibilityRule"]] = relationship(
        back_populates="intervention", cascade="all, delete-orphan"
    )


class InterventionEffect(Base):
    """A quantified, time-bounded effect of one intervention on one metric."""

    __tablename__ = "intervention_effects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    intervention_id: Mapped[str] = mapped_column(
        ForeignKey("interventions.id", ondelete="CASCADE")
    )
    metric_key: Mapped[str] = mapped_column(String(80), index=True)
    direction: Mapped[str] = mapped_column(String(20))            # increase | decrease
    magnitude_low: Mapped[float] = mapped_column(Float, default=0.0)
    magnitude_high: Mapped[float] = mapped_column(Float, default=0.0)
    magnitude_unit: Mapped[str] = mapped_column(String(60), default="percent_relative")
    time_horizon: Mapped[str] = mapped_column(String(20), default="medium")
    time_to_effect_months: Mapped[int] = mapped_column(Integer, default=24)
    confidence: Mapped[float] = mapped_column(Float, default=0.7)
    evidence_note: Mapped[str] = mapped_column(Text, default="")

    intervention: Mapped[Intervention] = relationship(back_populates="effects")


class EligibilityRule(Base):
    """Site conditions under which an intervention is valid / invalid.

    `conditions` is a JSON predicate, e.g.
        {"rainfall_annual": {"min": 300, "max": 900},
         "soil_ph":        {"min": 5.5, "max": 8.2},
         "land_use_type":  {"in": ["cropland", "fallow"]}}
    """

    __tablename__ = "eligibility_rules"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    intervention_id: Mapped[str] = mapped_column(
        ForeignKey("interventions.id", ondelete="CASCADE")
    )
    # required | preferred | contraindication
    rule_type: Mapped[str] = mapped_column(String(30), default="required")
    conditions: Mapped[dict] = mapped_column(JSON, default=dict)
    note: Mapped[str] = mapped_column(Text, default="")

    intervention: Mapped[Intervention] = relationship(back_populates="rules")


class EvidenceLink(Base):
    """Joins a knowledge-layer row to a specific evidence chunk.

    This is what makes BioSage a knowledge system rather than a search box: an
    intervention effect already knows its canonical citation before any
    semantic search happens.
    """

    __tablename__ = "evidence_links"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    # intervention_effect | metric_relation
    entity_type: Mapped[str] = mapped_column(String(40), index=True)
    entity_id: Mapped[str] = mapped_column(String(36), index=True)
    chunk_id: Mapped[str] = mapped_column(ForeignKey("chunks.id", ondelete="CASCADE"))
    citation_text: Mapped[str] = mapped_column(Text, default="")
    relevance: Mapped[float] = mapped_column(Float, default=0.8)


# ===========================================================================
# 3. SESSION LAYER
# ===========================================================================
class Session(Base):
    """One conversation thread."""

    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class SiteProfile(Base):
    """Accumulated structured knowledge about the user's land.

    `slots` is the multi-turn memory that actually matters.  Each slot records
    value + unit + provenance + confidence, e.g.

        {"soil_organic_carbon": {"value": 0.3, "unit": "percent",
                                 "provenance": "user_stated", "confidence": 0.9}}
    """

    __tablename__ = "site_profiles"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    area_hectares: Mapped[float | None] = mapped_column(Float, nullable=True)
    region_note: Mapped[str] = mapped_column(Text, default="")
    slots: Mapped[dict] = mapped_column(JSON, default=dict)
    # Non-metric site facts: land_use_type, crop, is_irrigated, has_watercourse,
    # slope_percent, labour_availability, soil_type. Previously this was only
    # ever held in-memory for a single turn and never written to storage, so
    # it silently disappeared as soon as the request completed — this column
    # is what actually gives it multi-turn persistence.
    context: Mapped[dict] = mapped_column(JSON, default=dict)
    goals: Mapped[list] = mapped_column(JSON, default=list)
    geo_enriched: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class Message(Base):
    """A single conversational turn plus its full reasoning trace."""

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(20))  # user | assistant
    content: Mapped[str] = mapped_column(Text)
    trace: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
