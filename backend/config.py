"""Application configuration loaded from environment variables and .env."""

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _normalize_db_url(raw_url: str) -> str:
    """Ensure SQLAlchemy uses psycopg v3 even when cloud hosts provide postgres:// URLs."""
    if raw_url.startswith("postgres://"):
        return "postgresql+psycopg://" + raw_url[len("postgres://") :]
    if raw_url.startswith("postgresql://") and "+psycopg" not in raw_url:
        return "postgresql+psycopg://" + raw_url[len("postgresql://") :]
    return raw_url


_DEFAULT_CORS_ORIGINS = (
    "https://research-pilot-zbd1.vercel.app",
    "https://research-pilot-zbd1-git-main-kavya2611.vercel.app",
    "https://research-pilot.vercel.app",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://localhost:5175",
    "http://127.0.0.1:5175",
)
_DEFAULT_CORS_ORIGIN_REGEX = r"^https://research-pilot-[a-zA-Z0-9-]+\.vercel\.app$"


class Settings(BaseModel):
    """Runtime settings for ResearchPilot backend."""

    DATABASE_URL: str = _normalize_db_url(
        os.getenv("DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/researchpilot")
    )
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    JWT_SECRET: str = os.getenv("JWT_SECRET", "dev-insecure-secret-change-in-production")
    JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
    JWT_EXPIRE_MINUTES: int = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))

    # Optional single shared access password/token (empty = open local workspace, no user accounts required)
    APP_ACCESS_TOKEN: str = os.getenv("APP_ACCESS_TOKEN", "").strip()
    RATE_LIMIT_REQUESTS: int = max(1, int(os.getenv("RATE_LIMIT_REQUESTS", "120")))
    RATE_LIMIT_WINDOW_SECONDS: int = max(1, int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")))

    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", str(ROOT_DIR / "data" / "chroma"))
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", str(ROOT_DIR / "data" / "uploads"))

    CHUNK_SIZE_TOKENS: int = int(os.getenv("CHUNK_SIZE_TOKENS", "500"))
    CHUNK_OVERLAP_TOKENS: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "80"))
    VISION_ENABLED: bool = os.getenv("VISION_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
    MAX_IMAGES_PER_PAPER: int = max(1, int(os.getenv("MAX_IMAGES_PER_PAPER", "15")))
    SCANNED_PAGE_MIN_CHARS: int = max(0, int(os.getenv("SCANNED_PAGE_MIN_CHARS", "50")))
    MAX_PDF_SIZE_MB: int = max(1, int(os.getenv("MAX_PDF_SIZE_MB", "25")))
    MAX_PDF_PAGES: int = max(1, int(os.getenv("MAX_PDF_PAGES", "80")))
    MAX_IMAGE_UPLOAD_MB: int = max(1, int(os.getenv("MAX_IMAGE_UPLOAD_MB", "10")))
    MAX_IMAGE_DIMENSION: int = max(256, int(os.getenv("MAX_IMAGE_DIMENSION", "1280")))

    CORS_ORIGINS: str = os.getenv("CORS_ORIGINS", ",".join(_DEFAULT_CORS_ORIGINS))
    # Allow legitimate Vercel preview deployments for ResearchPilot without using "*" with credentials
    CORS_ORIGIN_REGEX: str = os.getenv("CORS_ORIGIN_REGEX", _DEFAULT_CORS_ORIGIN_REGEX).strip()

    @property
    def cors_origins_list(self) -> List[str]:
        origins: List[str] = []
        for raw_origin in self.CORS_ORIGINS.split(","):
            cleaned = raw_origin.strip().rstrip("/")
            if cleaned and cleaned != "*" and cleaned not in origins:
                origins.append(cleaned)
        for default_origin in _DEFAULT_CORS_ORIGINS:
            if default_origin not in origins:
                origins.append(default_origin)
        return origins

    def ensure_directories(self) -> None:
        Path(self.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
