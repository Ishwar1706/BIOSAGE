"""
Pytest configuration.

Tests run against a throwaway SQLite database with the deterministic
HashEmbedder, so the suite needs no network, no API key and no torch. That is
deliberate: CI must be able to prove the reasoning core is correct without
depending on a model provider being up.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Must be set BEFORE app.config is imported anywhere.
_TMP_DB = Path(tempfile.gettempdir()) / "biosage_test.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
os.environ["EMBEDDING_BACKEND"] = "hash"
os.environ["GROQ_API_KEY"] = ""

import pytest  # noqa: E402

from app.db import reset_db  # noqa: E402
from app.knowledge.causal_graph import get_causal_graph  # noqa: E402
from app.knowledge.ingest import ingest_all  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def seeded_database():
    """Build the knowledge base once for the whole test session."""
    reset_db()
    stats = ingest_all(verbose=False)
    get_causal_graph.cache_clear()
    yield stats
    if _TMP_DB.exists():
        _TMP_DB.unlink()


@pytest.fixture
def semi_arid_site() -> dict:
    """The worked example from the hackathon brief."""
    return {
        "slots": {
            "soil_organic_carbon": {"value": 0.3, "unit": "percent",
                                    "provenance": "user_stated", "confidence": 0.9},
            "rainfall_annual": {"value": 420, "unit": "mm_per_yr",
                                "provenance": "user_stated", "confidence": 0.8},
            "crop_diversity": {"value": 1, "unit": "effective_species",
                               "provenance": "user_stated", "confidence": 0.9},
        },
        "context": {"land_use_type": "cropland", "crop": "wheat", "area_hectares": 5},
        "goals": ["pollinator_abundance", "plant_species_richness", "yield_stability"],
    }
