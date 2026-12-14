"""Database engine, session factory, and schema initialization."""

import logging
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import ROOT_DIR, get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

engine_kwargs = {
    "pool_pre_ping": True,
    "future": True,
}
if settings.DATABASE_URL.startswith("postgresql"):
    engine_kwargs.update(
        {
            "pool_size": 2,
            "max_overflow": 3,
            "connect_args": {"connect_timeout": 10},
        }
    )

engine = create_engine(settings.DATABASE_URL, **engine_kwargs)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


class Base(DeclarativeBase):
    """Declarative base for all SQLAlchemy ORM models."""


def get_db() -> Generator[Session, None, None]:
    """Yield a database session per request and close it afterward."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _ensure_pgvector_extension(conn) -> None:
    """Attempt to enable pgvector on PostgreSQL at startup without crashing if unavailable."""
    if conn.dialect.name != "postgresql":
        return
    try:
        with conn.begin_nested():
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        logger.info("[db] pgvector extension ensured")
    except Exception as exc:
        logger.warning("[db] pgvector extension unavailable on PostgreSQL host (continuing with Chroma): %s", exc)


def _ensure_paper_migrations(conn) -> None:
    """Safely add ingestion, extraction, full-text, and image blob columns/tables without deleting existing rows."""
    inspector = inspect(conn)
    is_pg = conn.dialect.name == "postgresql"
    json_type = "JSONB" if is_pg else "JSON"
    blob_type = "BYTEA" if is_pg else "BLOB"

    if inspector.has_table("papers"):
        cols = {c["name"] for c in inspector.get_columns("papers")}
        for col_name, col_def in (
            ("ingestion_status", "VARCHAR(32) NOT NULL DEFAULT 'uploaded'"),
            ("ingestion_error", "TEXT"),
            ("extraction_status", "VARCHAR(32) NOT NULL DEFAULT 'uploaded'"),
            ("extraction_error", "TEXT"),
            ("pages_json", json_type),
            ("full_text", "TEXT"),
        ):
            if col_name not in cols:
                conn.execute(text(f"ALTER TABLE papers ADD COLUMN {col_name} {col_def}"))

    if inspector.has_table("chunks"):
        chunk_cols = {c["name"] for c in inspector.get_columns("chunks")}
        for col_name, col_def in (
            ("image_mime_type", "VARCHAR(64)"),
            ("image_data", blob_type),
        ):
            if col_name not in chunk_cols:
                conn.execute(text(f"ALTER TABLE chunks ADD COLUMN {col_name} {col_def}"))

    if inspector.has_table("vision_uploads"):
        vu_cols = {c["name"] for c in inspector.get_columns("vision_uploads")}
        for col_name, col_def in (
            ("image_mime_type", "VARCHAR(64)"),
            ("image_data", blob_type),
        ):
            if col_name not in vu_cols:
                conn.execute(text(f"ALTER TABLE vision_uploads ADD COLUMN {col_name} {col_def}"))

    if not inspector.has_table("paper_images") and inspector.has_table("papers") and inspector.has_table("projects"):
        pk_def = "SERIAL PRIMARY KEY" if is_pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
        ts_def = "TIMESTAMPTZ NOT NULL DEFAULT NOW()" if is_pg else "DATETIME DEFAULT CURRENT_TIMESTAMP"
        conn.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS paper_images (
                    id {pk_def},
                    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    image_type VARCHAR(32) NOT NULL DEFAULT 'figure',
                    source_kind VARCHAR(32) NOT NULL DEFAULT 'page_render',
                    image_path TEXT,
                    mime_type VARCHAR(64) NOT NULL DEFAULT 'image/png',
                    image_data {blob_type} NOT NULL,
                    vision_status VARCHAR(32) NOT NULL DEFAULT 'pending',
                    vision_error TEXT,
                    created_at {ts_def}
                )
                """
            )
        )

    if inspector.has_table("papers") and inspector.has_table("chunks"):
        conn.execute(
            text(
                "UPDATE papers SET ingestion_status = 'ready' "
                "WHERE id IN (SELECT DISTINCT paper_id FROM chunks) AND ingestion_status = 'uploaded'"
            )
        )
        conn.execute(
            text(
                "UPDATE papers SET ingestion_status = 'failed', "
                "ingestion_error = COALESCE(ingestion_error, 'Chunks missing from incomplete upload or server restart. Click Re-process paper.') "
                "WHERE id NOT IN (SELECT DISTINCT paper_id FROM chunks) AND ingestion_status IN ('uploaded', 'parsing', 'chunking', 'embedding')"
            )
        )

    if inspector.has_table("papers") and inspector.has_table("extractions"):
        conn.execute(
            text(
                "UPDATE papers SET extraction_status = 'done' "
                "WHERE id IN (SELECT paper_id FROM extractions) AND extraction_status = 'uploaded'"
            )
        )


def init_schema() -> None:
    """Execute schema.sql idempotently, ensure pgvector, and run safe migrations preserving existing data."""
    schema_path = Path(ROOT_DIR) / "schema.sql"
    if not schema_path.exists():
        raise FileNotFoundError(f"schema.sql not found at {schema_path}")

    sql_text = schema_path.read_text(encoding="utf-8")
    with engine.begin() as conn:
        _ensure_pgvector_extension(conn)
        conn.execute(text(sql_text))
        _ensure_paper_migrations(conn)
