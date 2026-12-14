"""Database engine, session factory, and schema initialization."""

from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import ROOT_DIR, get_settings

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


def _ensure_paper_migrations(conn) -> None:
    """Safely add extraction_status and extraction_error columns if missing without touching existing rows."""
    inspector = inspect(conn)
    if not inspector.has_table("papers"):
        return
    cols = {c["name"] for c in inspector.get_columns("papers")}
    if "extraction_status" not in cols:
        conn.execute(text("ALTER TABLE papers ADD COLUMN extraction_status VARCHAR(32) NOT NULL DEFAULT 'uploaded'"))
    if "extraction_error" not in cols:
        conn.execute(text("ALTER TABLE papers ADD COLUMN extraction_error TEXT"))
    if inspector.has_table("extractions"):
        conn.execute(
            text(
                "UPDATE papers SET extraction_status = 'done' "
                "WHERE id IN (SELECT paper_id FROM extractions) AND extraction_status = 'uploaded'"
            )
        )


def init_schema() -> None:
    """Execute schema.sql idempotently and run safe column migrations so existing data is preserved."""
    schema_path = Path(ROOT_DIR) / "schema.sql"
    if not schema_path.exists():
        raise FileNotFoundError(f"schema.sql not found at {schema_path}")

    sql_text = schema_path.read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.execute(text(sql_text))
        _ensure_paper_migrations(conn)
