"""SQLAlchemy ORM models and Pydantic schemas for ResearchPilot."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


# ============================================================================
# SQLAlchemy ORM Models (matching schema.sql)
# ============================================================================


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    projects: Mapped[List["Project"]] = relationship(back_populates="owner", cascade="all, delete-orphan")


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    chroma_collection: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    owner: Mapped["User"] = relationship(back_populates="projects")
    papers: Mapped[List["Paper"]] = relationship(back_populates="project", cascade="all, delete-orphan")


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    paper_type: Mapped[str] = mapped_column(String(32), default="empirical", nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="uploaded", nullable=False, index=True)
    ingestion_status: Mapped[str] = mapped_column(String(32), default="uploaded", nullable=False, index=True)
    ingestion_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    extraction_status: Mapped[str] = mapped_column(String(32), default="uploaded", nullable=False, index=True)
    extraction_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    pages_json: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(JSONB, nullable=True)
    full_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    vision_status: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    images_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    scanned_pages_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    evidence_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    evidence_reasons: Mapped[Optional[Any]] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    project: Mapped["Project"] = relationship(back_populates="papers")
    chunks: Mapped[List["Chunk"]] = relationship(back_populates="paper", cascade="all, delete-orphan")
    paper_images: Mapped[List["PaperImage"]] = relationship(back_populates="paper", cascade="all, delete-orphan")
    extraction: Mapped[Optional["Extraction"]] = relationship(
        back_populates="paper", uselist=False, cascade="all, delete-orphan"
    )
    metrics: Mapped[List["Metric"]] = relationship(back_populates="paper", cascade="all, delete-orphan")
    claims: Mapped[List["Claim"]] = relationship(back_populates="paper", cascade="all, delete-orphan")
    limitations: Mapped[List["Limitation"]] = relationship(back_populates="paper", cascade="all, delete-orphan")


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    chroma_id: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    chunk_type: Mapped[str] = mapped_column(String(32), default="text", nullable=False)
    image_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    image_mime_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    image_data: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)
    vision_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    paper: Mapped["Paper"] = relationship(back_populates="chunks")


class Extraction(Base):
    __tablename__ = "extractions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    paper_type: Mapped[str] = mapped_column(String(32), default="empirical", nullable=False)
    task: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    method: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    dataset: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    dataset_size: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    dataset_size_num: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    real_world_tested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    code_available: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    raw_json: Mapped[Dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    paper: Mapped["Paper"] = relationship(back_populates="extraction")


class Metric(Base):
    __tablename__ = "metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    raw_value: Mapped[str] = mapped_column(String(255), nullable=False)
    unit: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    dataset: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), default="text", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    paper: Mapped["Paper"] = relationship(back_populates="metrics")


class Claim(Base):
    __tablename__ = "claims"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    claim_text: Mapped[str] = mapped_column(Text, nullable=False)
    task: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    dataset: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    method: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    metric_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    metric_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    unit: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), default="text", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    paper: Mapped["Paper"] = relationship(back_populates="claims")


class Gap(Base):
    __tablename__ = "gaps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    cluster_id: Mapped[int] = mapped_column(Integer, nullable=False)
    paper_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    gap_statement: Mapped[str] = mapped_column(Text, nullable=False)
    suggested_direction: Mapped[str] = mapped_column(Text, nullable=False)
    paper_ids: Mapped[List[int]] = mapped_column(JSONB, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class Limitation(Base):
    __tablename__ = "limitations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    limitation_text: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    cluster_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    gap_id: Mapped[Optional[int]] = mapped_column(ForeignKey("gaps.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    paper: Mapped["Paper"] = relationship(back_populates="limitations")


class Contradiction(Base):
    __tablename__ = "contradictions"
    __table_args__ = (CheckConstraint("label IN ('agree', 'disagree', 'unrelated')", name="ck_contradiction_label"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    claim_a_id: Mapped[int] = mapped_column(ForeignKey("claims.id", ondelete="CASCADE"), nullable=False, index=True)
    claim_b_id: Mapped[int] = mapped_column(ForeignKey("claims.id", ondelete="CASCADE"), nullable=False, index=True)
    task: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    dataset: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    metric_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    metric_diff: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    label: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    explanation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class LLMCache(Base):
    __tablename__ = "llm_cache"

    cache_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    purpose: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    prompt_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    response_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class VisionUpload(Base):
    __tablename__ = "vision_uploads"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    image_path: Mapped[str] = mapped_column(Text, nullable=False)
    image_mime_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    image_data: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)
    image_type: Mapped[str] = mapped_column(String(32), default="figure", nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    vision_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    question: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    answer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class PaperImage(Base):
    __tablename__ = "paper_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    image_type: Mapped[str] = mapped_column(String(32), default="figure", nullable=False)
    source_kind: Mapped[str] = mapped_column(String(32), default="page_render", nullable=False)
    image_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    mime_type: Mapped[str] = mapped_column(String(64), default="image/png", nullable=False)
    image_data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    vision_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    vision_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    paper: Mapped["Paper"] = relationship(back_populates="paper_images")


# ============================================================================
# Pydantic Schemas (Auth, Workspaces, Ingest, RAG, Structured Extraction, Matrix)
# ============================================================================


class UserRegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(..., min_length=1, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    full_name: str
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None


class ProjectResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    name: str
    description: Optional[str] = None
    chroma_collection: str
    created_at: datetime
    paper_count: int = 0


class PaperSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    title: str
    filename: str
    page_count: int
    paper_type: str = "empirical"
    status: str
    ingestion_status: str = "uploaded"
    ingestion_error: Optional[str] = None
    extraction_status: str = "uploaded"
    extraction_error: Optional[str] = None
    vision_status: Optional[str] = None
    images_count: int = 0
    scanned_pages_count: int = 0
    chunk_count: int = 0
    has_extraction: bool = False
    evidence_score: Optional[float] = None
    created_at: datetime


class ChunkResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    chunk_index: int
    page_number: int
    token_count: int
    chroma_id: str
    content: str
    chunk_type: str = "text"
    image_path: Optional[str] = None
    vision_json: Optional[Dict[str, Any]] = None


class PaperDetailResponse(PaperSummaryResponse):
    extraction: Optional["PaperExtractionPayload"] = None
    chunks: List[ChunkResponse] = Field(default_factory=list)


class PaperUploadItemResponse(BaseModel):
    paper: PaperSummaryResponse
    chunks_created: int
    message: str


class PaperReprocessItemResponse(BaseModel):
    paper_id: int
    paper_title: str
    ingestion_status: str
    ingestion_error: Optional[str] = None
    extraction_status: str = "uploaded"
    extraction_error: Optional[str] = None
    vision_status: Optional[str] = None
    chunks_created: int = 0
    message: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)


class CitationChunk(BaseModel):
    chunk_id: int
    chroma_id: str
    paper_id: int
    paper_title: str
    page_number: int
    snippet: str
    distance: Optional[float] = None
    chunk_type: str = "text"
    image_path: Optional[str] = None


class AskResponse(BaseModel):
    question: str
    answer: str
    found: bool
    citations: List[CitationChunk]
    cached: bool = False


class ExtractedMetricSchema(BaseModel):
    name: str = Field(..., min_length=1)
    raw_value: str = Field(..., min_length=1)
    value: Optional[float] = None
    unit: Optional[str] = None
    dataset: Optional[str] = None
    page_number: Optional[int] = Field(default=None, ge=1)
    source_type: Literal["text", "vision"] = "text"


class ExtractedLimitationSchema(BaseModel):
    limitation_text: str = Field(..., min_length=1)
    page_number: Optional[int] = Field(default=None, ge=1)


class ExtractedClaimSchema(BaseModel):
    claim_text: str = Field(..., min_length=1)
    task: Optional[str] = None
    dataset: Optional[str] = None
    method: Optional[str] = None
    metric_name: Optional[str] = None
    metric_value: Optional[float] = None
    unit: Optional[str] = None
    page_number: int = Field(..., ge=1)
    source_type: Literal["text", "vision"] = "text"


PaperTypeLiteral = Literal["empirical", "benchmark", "review", "theory"]


class PaperExtractionPayload(BaseModel):
    """Strict Pydantic schema validated against LLM JSON output for a paper."""

    paper_type: PaperTypeLiteral = "empirical"
    task: str = Field(..., min_length=1)
    method: str = Field(..., min_length=1)
    dataset: str = Field(..., min_length=1)
    dataset_size: str = Field(..., min_length=1)
    dataset_size_num: Optional[int] = Field(default=None, ge=0)
    metrics: List[ExtractedMetricSchema] = Field(default_factory=list)
    limitations: List[ExtractedLimitationSchema] = Field(default_factory=list)
    claims: List[ExtractedClaimSchema] = Field(default_factory=list)
    real_world_tested: bool = False
    code_available: bool = False


class ClaimDetailResponse(BaseModel):
    id: int
    paper_id: int
    paper_title: str
    paper_type: str
    claim_text: str
    task: Optional[str] = None
    dataset: Optional[str] = None
    method: Optional[str] = None
    metric_name: Optional[str] = None
    metric_value: Optional[float] = None
    unit: Optional[str] = None
    page_number: Optional[int] = None
    chunk_id: Optional[int] = None
    source_type: str = "text"


class SourceChunkDetailResponse(BaseModel):
    chunk_id: int
    chroma_id: str
    paper_id: int
    paper_title: str
    page_number: int
    chunk_index: int
    token_count: int
    content: str
    chunk_type: str = "text"
    image_path: Optional[str] = None
    vision_json: Optional[Dict[str, Any]] = None


class PaperExtractionResponse(BaseModel):
    paper_id: int
    paper_title: str
    extraction_status: str = "done"
    extraction_error: Optional[str] = None
    extraction: Optional[PaperExtractionPayload] = None
    cached: bool = False
    retried: bool = False


class MatrixMetricItem(BaseModel):
    name: str
    raw_value: str
    value: Optional[float] = None
    unit: Optional[str] = None
    dataset: Optional[str] = None
    page_number: Optional[int] = None
    source_type: str = "text"


class MatrixLimitationItem(BaseModel):
    id: int
    limitation_text: str
    page_number: Optional[int] = None
    cluster_id: Optional[int] = None


class MatrixRowResponse(BaseModel):
    paper_id: int
    title: str
    filename: str
    page_count: int
    paper_type: str = "empirical"
    status: str
    task: Optional[str] = None
    method: Optional[str] = None
    dataset: Optional[str] = None
    dataset_size: Optional[str] = None
    dataset_size_num: Optional[int] = None
    real_world_tested: bool = False
    code_available: bool = False
    metrics: List[MatrixMetricItem] = Field(default_factory=list)
    limitations: List[MatrixLimitationItem] = Field(default_factory=list)
    claims_count: int = 0
    evidence_score: Optional[float] = None


class MatrixResponse(BaseModel):
    project_id: int
    project_name: str
    rows: List[MatrixRowResponse]
    total_papers: int
    extracted_papers: int
