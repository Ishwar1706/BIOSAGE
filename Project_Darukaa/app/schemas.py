"""
Pydantic contracts — the quality-enforcement mechanism of BioSage.

The hackathon brief demands that every recommendation carry (a) what to do,
(b) why it works, (c) which metric improves, (d) a citation, and that answers
never be single-variable.  Rather than *asking* the LLM for that in a prompt,
those requirements are encoded as validators here.  A response that would
violate the brief cannot be serialised.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.config import settings

TimeHorizon = Literal["short", "medium", "long"]
Provenance = Literal["user_stated", "measured_api", "modelled", "assumed"]

# Phrases that indicate an empty, non-actionable recommendation.  The verifier
# rejects any recommendation whose text matches one of these without adding
# specifics.  Directly targets the brief's "Not acceptable: 'Use sustainable
# practices'".
BANNED_GENERIC_PHRASES: tuple[str, ...] = (
    "use sustainable practices",
    "adopt sustainable agriculture",
    "improve soil health",
    "plant more trees",
    "practice good land management",
    "follow best practices",
    "consider organic farming",
    "reduce environmental impact",
    "promote biodiversity",
)


# ===========================================================================
# INPUT CONTRACTS
# ===========================================================================
class Slot(BaseModel):
    """One environmental variable known about the site."""

    value: Any
    unit: str = ""
    provenance: Provenance = "user_stated"
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    source: str = ""  # e.g. "SoilGrids v2.0"


class SiteProfileIn(BaseModel):
    """Structured site input.  This is the JSON-input path of the brief."""

    session_id: str | None = None
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    area_hectares: float | None = Field(default=None, gt=0)
    region_note: str = ""
    # Accepts either {"soil_organic_carbon": 0.3} or the full Slot dict.
    slots: dict[str, Any] = Field(default_factory=dict)
    goals: list[str] = Field(default_factory=list)

    @field_validator("slots")
    @classmethod
    def _normalise_slots(cls, raw: dict[str, Any]) -> dict[str, Any]:
        """Allow shorthand scalars and upgrade them to full Slot dicts."""
        out: dict[str, Any] = {}
        for key, val in raw.items():
            if isinstance(val, dict) and "value" in val:
                out[key] = Slot(**val).model_dump()
            else:
                out[key] = Slot(value=val).model_dump()
        return out


class ChatIn(BaseModel):
    """Free-text conversational input."""

    session_id: str | None = None
    message: str = Field(min_length=1)


class GeoIn(BaseModel):
    """Coordinate-only input — everything else is auto-enriched."""

    session_id: str | None = None
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    radius_km: float = Field(default=10.0, gt=0, le=100)
    goals: list[str] = Field(default_factory=list)
    area_hectares: float | None = None


# ===========================================================================
# OUTPUT CONTRACTS
# ===========================================================================
class Citation(BaseModel):
    """A traceable pointer back into the evidence corpus."""

    source: str
    publisher: str = ""
    year: int | None = None
    locator: str = ""
    url: str = ""
    chunk_id: str = ""
    evidence_tier: float = 0.7


class MetricImpact(BaseModel):
    """Quantified effect on one environmental metric."""

    metric: str
    display_name: str = ""
    family: str = ""
    direction: Literal["increase", "decrease"]
    magnitude_low: float
    magnitude_high: float
    unit: str = "percent_relative"
    time_horizon: TimeHorizon = "medium"

    def as_text(self) -> str:
        arrow = "↑" if self.direction == "increase" else "↓"
        return (
            f"{self.display_name or self.metric} {arrow} "
            f"{self.magnitude_low:g}–{self.magnitude_high:g} {self.unit}"
        )


class CausalStep(BaseModel):
    """One hop in the causal chain that justifies a recommendation."""

    from_metric: str
    to_metric: str
    direction: str = "increases"
    mechanism: str
    strength: float = 0.5


class Recommendation(BaseModel):
    """A single evidence-backed, multi-metric recommendation.

    Validators enforce the brief's mandatory fields.
    """

    intervention_key: str = ""
    title: str
    what_to_do: str
    why_it_works: str
    causal_pathway: list[CausalStep] = Field(default_factory=list)
    impacted_metrics: list[MetricImpact] = Field(default_factory=list)
    time_horizon: TimeHorizon = "medium"
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_label: str = "medium confidence"
    citations: list[Citation] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    monitoring_indicators: list[str] = Field(default_factory=list)
    non_obvious_because: str = ""

    @model_validator(mode="after")
    def _enforce_brief(self) -> "Recommendation":
        """Structural enforcement of the hackathon's mandatory requirements."""
        if len(self.impacted_metrics) < settings.min_metrics_per_recommendation:
            raise ValueError(
                f"recommendation '{self.title}' touches "
                f"{len(self.impacted_metrics)} metrics; at least "
                f"{settings.min_metrics_per_recommendation} required "
                "(brief: 'no single-variable answers')"
            )
        if not self.citations:
            raise ValueError(
                f"recommendation '{self.title}' has no citation "
                "(brief: every recommendation must reference a study/report)"
            )
        blob = f"{self.title} {self.what_to_do}".lower()
        for phrase in BANNED_GENERIC_PHRASES:
            # Generic phrasing is only rejected when the text is ALSO short,
            # i.e. the phrase is the whole advice rather than a passing clause.
            if phrase in blob and len(self.what_to_do.split()) < 25:
                raise ValueError(
                    f"recommendation '{self.title}' is generic ('{phrase}')"
                )
        return self


class RetrievedChunk(BaseModel):
    """One retrieved evidence passage, with its fused score breakdown."""

    chunk_id: str
    document_key: str
    document_title: str
    publisher: str = ""
    year: int | None = None
    url: str = ""
    section_path: str = ""
    content: str
    dense_rank: int | None = None
    sparse_rank: int | None = None
    structured: bool = False
    fused_score: float = 0.0


class RetrievalTrace(BaseModel):
    """Transparency object: exactly what the knowledge layer did."""

    queries: list[str] = Field(default_factory=list)
    backend: str = "sqlite"
    dense_hits: int = 0
    sparse_hits: int = 0
    structured_hits: int = 0
    chunks: list[RetrievedChunk] = Field(default_factory=list)


class CausalPathway(BaseModel):
    """A ranked multi-hop chain found by the causal reasoner."""

    nodes: list[str]
    steps: list[CausalStep]
    strength: float
    lag_months: int = 0
    explanation: str = ""


class ClarifyingQuestion(BaseModel):
    """A single, information-gain-ranked question."""

    metric_key: str
    question: str
    why_it_matters: str
    information_value: float = 0.5
    unlocks_interventions: int = 0


class AnalysisResponse(BaseModel):
    """The full agent output."""

    session_id: str
    mode: Literal["analysis", "clarify", "followup", "profile"] = "analysis"
    site_summary: str = ""
    diagnosis: str = ""
    recommendations: list[Recommendation] = Field(default_factory=list)
    clarifying_questions: list[ClarifyingQuestion] = Field(default_factory=list)
    causal_pathways: list[CausalPathway] = Field(default_factory=list)
    retrieval_trace: RetrievalTrace = Field(default_factory=RetrievalTrace)
    profile: dict[str, Any] = Field(default_factory=dict)
    profile_completeness: float = 0.0
    verifier_report: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    elapsed_seconds: float = 0.0
    # Full pass/fail explainability for every intervention considered,
    # deterministic and LLM-free — powers the "Eligibility Analysis" view.
    eligibility_trace: list[dict[str, Any]] = Field(default_factory=list)
    # {"SoilGrids": "ok", "Open-Meteo climate": "unavailable", ...}
    data_source_status: dict[str, str] = Field(default_factory=dict)
    # Executive summary: {"score": int, "major_risks": [...], "priority_recommendation": {...}}
    site_health: dict[str, Any] = Field(default_factory=dict)


# ===========================================================================
# CONFIDENCE LABELLING (IPCC calibrated language)
# ===========================================================================
def confidence_label(score: float) -> str:
    """Map a 0..1 confidence score onto IPCC-style calibrated language."""
    if score >= 0.90:
        return "virtually certain"
    if score >= 0.78:
        return "very likely"
    if score >= 0.64:
        return "likely"
    if score >= 0.45:
        return "medium confidence"
    if score >= 0.30:
        return "low confidence"
    return "very low confidence"
