#!/usr/bin/env python3
"""
Build the knowledge base from seed/ into the configured database.

Usage:
    python scripts/seed_kb.py            # create tables and load
    python scripts/seed_kb.py --reset    # drop everything first (usual choice)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.db import init_db, reset_db  # noqa: E402
from app.knowledge.ingest import ingest_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the BioSage knowledge base.")
    parser.add_argument("--reset", action="store_true", help="drop all tables first")
    args = parser.parse_args()

    backend = "PostgreSQL + pgvector" if settings.is_postgres else "SQLite"
    print(f"Database : {backend}")
    print(f"Embedder : {settings.embedding_backend} ({settings.embedding_model})")
    print()

    if args.reset:
        print("Resetting schema...")
        reset_db()
    else:
        init_db()

    print("Ingesting knowledge base...")
    stats = ingest_all()

    print()
    if stats.get("chunks", 0) == 0:
        print("WARNING: no chunks ingested — check seed/corpus/ contains .md files.")
        sys.exit(1)
    print("Knowledge base ready.")


if __name__ == "__main__":
    main()
