"""
Database engine, session factory and schema bootstrap.

Supports two backends transparently:
  * PostgreSQL + pgvector  (production / the stack named in the job spec)
  * SQLite                 (zero-setup fallback for Codespaces without Docker)
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session as OrmSession
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.models import Base

# `check_same_thread` is a SQLite-only argument; Streamlit runs callbacks on
# worker threads so it must be disabled.
_connect_args = {"check_same_thread": False} if not settings.is_postgres else {}

engine = create_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,
    connect_args=_connect_args,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    """Create the pgvector extension (if on Postgres) and all tables."""
    if settings.is_postgres:
        with engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
    Base.metadata.create_all(engine)

    # Full-text index for the sparse leg of hybrid retrieval (Postgres only).
    if settings.is_postgres:
        with engine.connect() as conn:
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS chunks_fts_idx ON chunks "
                    "USING gin (to_tsvector('english', content))"
                )
            )
            # HNSW index for fast approximate nearest-neighbour search.
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks "
                    "USING hnsw (embedding vector_cosine_ops)"
                )
            )
            conn.commit()


def reset_db() -> None:
    """Drop and recreate everything.  Used by `scripts/seed_kb.py --reset`."""
    Base.metadata.drop_all(engine)
    init_db()


@contextmanager
def session_scope() -> Iterator[OrmSession]:
    """Transactional scope around a series of operations."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session() -> Iterator[OrmSession]:
    """FastAPI dependency yielding a request-scoped session."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
