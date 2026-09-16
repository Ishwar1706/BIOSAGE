"""
Central configuration.

Everything tunable lives here and is driven by environment variables so that
nothing about the deployment target is hard-coded in the logic.  Values are
read once at import time and exposed as a single `settings` object.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# Load .env from the project root (parent of the `app` package).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    """Typed view over the environment."""

    # --- LLM ---------------------------------------------------------------
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "4096"))

    # --- Database ----------------------------------------------------------
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./biosage.db")

    # --- Embeddings --------------------------------------------------------
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "local")  # local | hash
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "384"))

    # --- Retrieval ---------------------------------------------------------
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "5"))
    retrieval_candidates: int = int(os.getenv("RETRIEVAL_CANDIDATES", "20"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))

    # --- Reasoning ---------------------------------------------------------
    max_causal_depth: int = int(os.getenv("MAX_CAUSAL_DEPTH", "4"))
    min_path_strength: float = float(os.getenv("MIN_PATH_STRENGTH", "0.12"))
    min_metrics_per_recommendation: int = int(
        os.getenv("MIN_METRICS_PER_RECOMMENDATION", "3")
    )
    max_recommendations: int = int(os.getenv("MAX_RECOMMENDATIONS", "4"))
    max_verifier_retries: int = int(os.getenv("MAX_VERIFIER_RETRIES", "2"))

    # --- External APIs -----------------------------------------------------
    enable_geo_enrichment: bool = (
        os.getenv("ENABLE_GEO_ENRICHMENT", "true").lower() == "true"
    )
    geo_timeout_seconds: float = float(os.getenv("GEO_TIMEOUT_SECONDS", "12"))

    # --- Paths -------------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    seed_dir: Path = PROJECT_ROOT / "seed"
    corpus_dir: Path = PROJECT_ROOT / "seed" / "corpus"

    @property
    def is_postgres(self) -> bool:
        """True when the configured database is PostgreSQL.

        This drives two branches in the codebase:
          * the `embedding` column type (pgvector `VECTOR` vs raw bytes)
          * the retrieval implementation (SQL `<=>` / `ts_rank_cd` vs numpy/BM25)
        """
        return self.database_url.startswith("postgresql")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor so config is parsed exactly once per process."""
    return Settings()


settings = get_settings()
