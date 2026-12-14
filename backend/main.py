"""FastAPI entrypoint for ResearchPilot (Features 1-5 core)."""

import hmac
import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Deque, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel
from sqlalchemy import func, text
from sqlalchemy.orm import Session, joinedload

from backend.auth import create_access_token, get_current_user, get_image_user, hash_password, verify_password
from backend.config import get_settings
from backend.contradictions import ContradictionRunResponse, detect_project_contradictions, list_project_contradictions
from backend.database import engine, get_db, init_schema
from backend.eval.evaluator import EvalTemplatesResponse, EvaluationRunResponse, get_eval_templates, run_project_evaluation
from backend.evidence import ProjectEvidenceResponse, compute_project_evidence_scores
from backend.extract import extract_paper_structured
from backend.gaps import GapDetectionResponse, detect_project_gaps, list_project_gaps
from backend.graph import PaperGraphResponse, build_paper_graph
from backend.ingest import (
    delete_paper_artifacts,
    delete_project_vectors,
    ingest_pdf_from_path,
    process_paper_vision_from_db,
    reprocess_paper,
)
from backend.llm import LLMConfigurationError, LLMQuotaExceededError, LLMValidationError, cached_understand_audio
from backend.memory import get_memory_mb, heavy_operation_guard, memory_trace, trim_memory
from backend.models import (
    AskRequest,
    AskResponse,
    Chunk,
    ChunkResponse,
    Claim,
    ClaimDetailResponse,
    Contradiction,
    Extraction,
    Gap,
    Limitation,
    MatrixLimitationItem,
    MatrixMetricItem,
    MatrixResponse,
    MatrixRowResponse,
    Paper,
    PaperDetailResponse,
    PaperExtractionPayload,
    PaperExtractionResponse,
    PaperReprocessItemResponse,
    PaperSummaryResponse,
    PaperUploadItemResponse,
    Project,
    ProjectCreateRequest,
    ProjectResponse,
    SourceChunkDetailResponse,
    TokenResponse,
    User,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
    VisionUpload,
)
from backend.rag import answer_question
from backend.review import LiteratureReviewResponse, generate_literature_review
from backend.vision import (
    AddToComparisonResponse,
    VisionAskResponse,
    VisionGalleryItem,
    VisionWorkspaceResponse,
    add_vision_item_to_comparison,
    ask_about_image,
    list_workspace_vision,
    rerun_vision_chunk,
    upload_workspace_vision_image,
)

settings = get_settings()
logger = logging.getLogger(__name__)
logging.getLogger("backend").setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.ensure_directories()
    # Retry schema init briefly on cold start, without blocking port binding if DB is still waking up
    for attempt in range(1, 4):
        try:
            init_schema()
            break
        except Exception as exc:
            logger.warning("Database schema init attempt %d/3 failed: %s", attempt, exc)
            if attempt < 3:
                time.sleep(1.5)
    yield


app = FastAPI(
    title="ResearchPilot API",
    description="AI Research & Document Intelligence Platform",
    version="0.1.0",
    lifespan=lifespan,
)

# Sliding-window in-memory rate limit buckets keyed by client IP
_RATE_LIMIT_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)
_PUBLIC_PATHS = {"/health", "/api/health", "/api/access/status", "/api/access/verify", "/docs", "/openapi.json", "/redoc"}


def _extract_request_access_token(request: Request) -> str:
    auth_header = request.headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    header_token = (request.headers.get("x-access-token") or "").strip()
    if header_token:
        return header_token
    return (request.query_params.get("token") or "").strip()


@app.middleware("http")
async def access_and_rate_limit_middleware(request: Request, call_next):
    """Enforce per-IP rate limiting and optional shared APP_ACCESS_TOKEN on API routes."""
    if request.method == "OPTIONS":
        return await call_next(request)

    path = request.url.path
    # 1. Rate limiting (exempt health probes)
    if path not in {"/health", "/api/health"}:
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        window = settings.RATE_LIMIT_WINDOW_SECONDS
        bucket = _RATE_LIMIT_BUCKETS[client_ip]
        while bucket and now - bucket[0] > window:
            bucket.popleft()
        if len(bucket) >= settings.RATE_LIMIT_REQUESTS:
            retry_after = max(1, int(window - (now - bucket[0])))
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Rate limit exceeded. Please wait a moment and try again."},
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)
        # Prevent _RATE_LIMIT_BUCKETS from retaining stale IP keys over long uptime
        if len(_RATE_LIMIT_BUCKETS) > 1000:
            stale_ips = [ip for ip, dq in list(_RATE_LIMIT_BUCKETS.items()) if not dq or now - dq[-1] > window]
            for ip in stale_ips:
                _RATE_LIMIT_BUCKETS.pop(ip, None)

    # 2. Optional shared access password/token gate (active only when APP_ACCESS_TOKEN is set)
    expected_token = settings.APP_ACCESS_TOKEN
    if expected_token and path.startswith("/api/") and path not in _PUBLIC_PATHS:
        provided = _extract_request_access_token(request)
        if not provided or not hmac.compare_digest(provided, expected_token):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Invalid or missing access token."},
            )

    try:
        return await call_next(request)
    except Exception as exc:
        # Return JSON inside CORSMiddleware so unexpected errors never strip CORS headers and trigger "Failed to fetch"
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": str(exc) or "Internal server error"},
        )


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_origin_regex=settings.CORS_ORIGIN_REGEX or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(LLMConfigurationError)
async def llm_config_exception_handler(_, exc: LLMConfigurationError):
    return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)})


@app.exception_handler(LLMValidationError)
async def llm_validation_exception_handler(_, exc: LLMValidationError):
    return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content={"detail": str(exc)})


@app.exception_handler(LLMQuotaExceededError)
async def llm_quota_exception_handler(_, exc: LLMQuotaExceededError):
    return JSONResponse(status_code=status.HTTP_429_TOO_MANY_REQUESTS, content={"detail": str(exc) or "API quota exceeded"})


# ============================================================================
# Helpers
# ============================================================================


def _get_owned_project(db: Session, project_id: int, user: User) -> Project:
    project = db.query(Project).filter(Project.id == project_id, Project.user_id == user.id).first()
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project workspace not found")
    return project


def _get_owned_paper(
    db: Session,
    project_id: int,
    paper_id: int,
    user: User,
    *,
    load_chunks: bool = True,
) -> Paper:
    _get_owned_project(db, project_id, user)
    options = [
        joinedload(Paper.extraction),
        joinedload(Paper.metrics),
        joinedload(Paper.limitations),
        joinedload(Paper.claims),
    ]
    if load_chunks:
        options.append(joinedload(Paper.chunks))
    paper = (
        db.query(Paper)
        .options(*options)
        .filter(Paper.id == paper_id, Paper.project_id == project_id)
        .first()
    )
    if paper is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Paper not found in project")
    return paper


def _paper_to_summary(db: Session, paper: Paper) -> PaperSummaryResponse:
    chunk_count = db.query(func.count(Chunk.id)).filter(Chunk.paper_id == paper.id).scalar() or 0
    return PaperSummaryResponse(
        id=paper.id,
        project_id=paper.project_id,
        title=paper.title,
        filename=paper.filename,
        page_count=paper.page_count,
        paper_type=paper.paper_type,
        status=paper.status,
        ingestion_status=paper.ingestion_status,
        ingestion_error=paper.ingestion_error,
        extraction_status=paper.extraction_status,
        extraction_error=paper.extraction_error,
        vision_status=paper.vision_status,
        images_count=paper.images_count,
        scanned_pages_count=paper.scanned_pages_count,
        chunk_count=chunk_count,
        has_extraction=paper.extraction is not None,
        evidence_score=paper.evidence_score,
        created_at=paper.created_at,
    )


# ============================================================================
# Health
# ============================================================================


@app.get("/health", tags=["Health"])
@app.get("/api/health", tags=["Health"])
def health_check():
    db_status = "ok"
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        db_status = "unavailable"
    return {
        "status": "ok",
        "service": "ResearchPilot",
        "database": db_status,
        "memory_mb": get_memory_mb(),
        "vision_enabled": settings.VISION_ENABLED,
        "access_protected": bool(settings.APP_ACCESS_TOKEN),
    }


class AccessVerifyRequest(BaseModel):
    token: str


@app.get("/api/access/status", tags=["Access"])
def get_access_status(request: Request):
    """Return whether APP_ACCESS_TOKEN is enabled and whether the caller is authorized."""
    expected = settings.APP_ACCESS_TOKEN
    if not expected:
        return {"protected": False, "authenticated": True}
    provided = _extract_request_access_token(request)
    ok = bool(provided) and hmac.compare_digest(provided, expected)
    return {"protected": True, "authenticated": ok}


@app.post("/api/access/verify", tags=["Access"])
def verify_access_token(payload: AccessVerifyRequest):
    """Verify the shared deployment access password/token (no user accounts required)."""
    expected = settings.APP_ACCESS_TOKEN
    if not expected:
        return {"protected": False, "authenticated": True, "access_token": ""}
    provided = (payload.token or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect access password/token")
    return {"protected": True, "authenticated": True, "access_token": expected}


# ============================================================================
# Feature 1: Auth & Project Workspaces
# ============================================================================


@app.post("/api/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED, tags=["Auth"])
def register(payload: UserRegisterRequest, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == payload.email.lower()).first()
    if existing is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email is already registered")

    user = User(
        email=payload.email.lower(),
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, user.email)
    return TokenResponse(access_token=token, user=UserResponse.model_validate(user))


@app.post("/api/auth/login", response_model=TokenResponse, tags=["Auth"])
def login(payload: UserLoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.lower()).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")

    token = create_access_token(user.id, user.email)
    return TokenResponse(access_token=token, user=UserResponse.model_validate(user))


@app.get("/api/auth/me", response_model=UserResponse, tags=["Auth"])
def get_me(current_user: User = Depends(get_current_user)):
    return UserResponse.model_validate(current_user)


@app.post("/api/projects", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED, tags=["Projects"])
def create_project(
    payload: ProjectCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    collection_name = f"rp_u{current_user.id}_{uuid.uuid4().hex[:12]}"
    project = Project(
        user_id=current_user.id,
        name=payload.name.strip(),
        description=payload.description.strip() if payload.description else None,
        chroma_collection=collection_name,
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return ProjectResponse(
        id=project.id,
        user_id=project.user_id,
        name=project.name,
        description=project.description,
        chroma_collection=project.chroma_collection,
        created_at=project.created_at,
        paper_count=0,
    )


@app.get("/api/projects", response_model=List[ProjectResponse], tags=["Projects"])
def list_projects(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    projects = (
        db.query(Project)
        .filter(Project.user_id == current_user.id)
        .order_by(Project.created_at.desc())
        .all()
    )
    counts = dict(
        db.query(Paper.project_id, func.count(Paper.id))
        .filter(Paper.project_id.in_([p.id for p in projects] or [-1]))
        .group_by(Paper.project_id)
        .all()
    )
    return [
        ProjectResponse(
            id=p.id,
            user_id=p.user_id,
            name=p.name,
            description=p.description,
            chroma_collection=p.chroma_collection,
            created_at=p.created_at,
            paper_count=counts.get(p.id, 0),
        )
        for p in projects
    ]


@app.get("/api/projects/{project_id}", response_model=ProjectResponse, tags=["Projects"])
def get_project(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _get_owned_project(db, project_id, current_user)
    paper_count = db.query(func.count(Paper.id)).filter(Paper.project_id == project.id).scalar() or 0
    return ProjectResponse(
        id=project.id,
        user_id=project.user_id,
        name=project.name,
        description=project.description,
        chroma_collection=project.chroma_collection,
        created_at=project.created_at,
        paper_count=paper_count,
    )


@app.delete("/api/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Projects"])
def delete_project(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _get_owned_project(db, project_id, current_user)
    delete_project_vectors(project, db=db)
    db.delete(project)
    db.commit()
    trim_memory()


# ============================================================================
# Feature 2: Multi-PDF Upload & Ingestion
# ============================================================================


@app.post(
    "/api/projects/{project_id}/papers/upload",
    response_model=List[PaperUploadItemResponse],
    status_code=status.HTTP_201_CREATED,
    tags=["Papers"],
)
async def upload_papers(
    project_id: int,
    files: List[UploadFile] = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _get_owned_project(db, project_id, current_user)
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No PDF files uploaded")

    results: List[PaperUploadItemResponse] = []
    project_upload_dir = Path(settings.UPLOAD_DIR) / f"project_{project.id}"
    project_upload_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = settings.MAX_PDF_SIZE_MB * 1024 * 1024

    for upload in files:
        filename = Path(upload.filename or "document.pdf").name or "document.pdf"
        if not filename.lower().endswith(".pdf"):
            await upload.close()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file '{filename}'. Only PDF files are allowed.",
            )

        saved_path = project_upload_dir / f"{uuid.uuid4().hex[:10]}_{filename}"
        total_bytes = 0
        try:
            # Stream PDF to disk in 1 MiB chunks instead of holding entire file bytes in RAM
            with saved_path.open("wb") as out_fh:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            detail=f"PDF '{filename}' exceeds the {settings.MAX_PDF_SIZE_MB} MB upload limit.",
                        )
                    out_fh.write(chunk)
        except HTTPException:
            saved_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Upload failed: {exc}") from exc
        finally:
            await upload.close()

        if total_bytes == 0:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file '{filename}' is empty.",
            )

        try:
            logger.info("[upload] saved filename=%s bytes=%d proj=%d", filename, total_bytes, project_id)
            with heavy_operation_guard(f"upload_paper:proj_{project_id}"):
                paper, chunk_count = ingest_pdf_from_path(db, project, filename, saved_path, run_vision=False)
        except TimeoutError as exc:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except ValueError as exc:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

        results.append(
            PaperUploadItemResponse(
                paper=_paper_to_summary(db, paper),
                chunks_created=chunk_count,
                message=f"Uploaded and parsed {chunk_count} text chunks across {paper.page_count} pages",
            )
        )
    return results


@app.get("/api/projects/{project_id}/papers", response_model=List[PaperSummaryResponse], tags=["Papers"])
def list_papers(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    papers = (
        db.query(Paper)
        .options(joinedload(Paper.extraction))
        .filter(Paper.project_id == project_id)
        .order_by(Paper.created_at.desc())
        .all()
    )
    return [_paper_to_summary(db, p) for p in papers]


@app.get("/api/projects/{project_id}/papers/{paper_id}", response_model=PaperDetailResponse, tags=["Papers"])
def get_paper_detail(
    project_id: int,
    paper_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    paper = _get_owned_paper(db, project_id, paper_id, current_user)
    summary = _paper_to_summary(db, paper)
    sorted_chunks = sorted(paper.chunks, key=lambda c: (c.page_number, c.chunk_index))
    return PaperDetailResponse(
        **summary.model_dump(),
        extraction=PaperExtractionPayload.model_validate(paper.extraction.raw_json)
        if paper.extraction is not None
        else None,
        chunks=[ChunkResponse.model_validate(c) for c in sorted_chunks],
    )


@app.delete("/api/projects/{project_id}/papers/{paper_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Papers"])
def delete_paper(
    project_id: int,
    paper_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _get_owned_project(db, project_id, current_user)
    paper = _get_owned_paper(db, project_id, paper_id, current_user, load_chunks=False)
    delete_paper_artifacts(project, paper, db=db)
    db.delete(paper)
    db.commit()
    trim_memory()


# ============================================================================
# Feature 3: Citation-Based RAG Q&A
# ============================================================================


@app.post("/api/projects/{project_id}/ask", response_model=AskResponse, tags=["RAG Q&A"])
def ask_project_papers(
    project_id: int,
    payload: AskRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _get_owned_project(db, project_id, current_user)
    try:
        with heavy_operation_guard(f"ask:proj_{project_id}"):
            return answer_question(db, project, payload.question, top_k=payload.top_k)
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.post("/api/projects/{project_id}/speech/transcribe", tags=["RAG Q&A"])
async def transcribe_speech_query(
    project_id: int,
    audio: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    max_bytes = settings.MAX_IMAGE_UPLOAD_MB * 1024 * 1024
    try:
        audio_bytes = await audio.read(max_bytes + 1)
    finally:
        await audio.close()
    if len(audio_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Audio upload exceeds the {settings.MAX_IMAGE_UPLOAD_MB} MB limit.",
        )
    if not audio_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Audio recording is empty.")
    try:
        with memory_trace(f"speech_transcribe:proj_{project_id}"):
            return cached_understand_audio(db, audio_bytes=audio_bytes, mime_type=audio.content_type or "audio/webm")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@app.post("/api/projects/{project_id}/ask-audio", tags=["RAG Q&A"])
async def ask_audio_question(
    project_id: int,
    audio: UploadFile = File(...),
    top_k: int = Form(default=6),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _get_owned_project(db, project_id, current_user)
    max_bytes = settings.MAX_IMAGE_UPLOAD_MB * 1024 * 1024
    try:
        audio_bytes = await audio.read(max_bytes + 1)
    finally:
        await audio.close()
    if len(audio_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Audio upload exceeds the {settings.MAX_IMAGE_UPLOAD_MB} MB limit.",
        )
    if not audio_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Audio recording is empty.")
    try:
        with heavy_operation_guard(f"ask_audio:proj_{project_id}"):
            speech = cached_understand_audio(db, audio_bytes=audio_bytes, mime_type=audio.content_type or "audio/webm")
            del audio_bytes
            ask_res = answer_question(db, project, speech["understood_problem"] or speech["transcript"], top_k=top_k)
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    return {
        "transcript": speech["transcript"],
        "understood_problem": speech["understood_problem"],
        "detected_language": speech["detected_language"],
        "ask_response": ask_res,
    }


# ============================================================================
# Feature 4: Structured Extraction per Paper
# ============================================================================


@app.get("/api/projects/{project_id}/papers/{paper_id}/status", response_model=PaperSummaryResponse, tags=["Papers"])
def get_paper_status(
    project_id: int,
    paper_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    paper = _get_owned_paper(db, project_id, paper_id, current_user, load_chunks=False)
    return _paper_to_summary(db, paper)


def _rebuild_project_derived_data(db: Session, project_id: int) -> PaperGraphResponse:
    """Recompute evidence scores, cluster limitations into research gaps, and rebuild graph nodes/edges."""
    compute_project_evidence_scores(db, project_id, persist=True)
    detect_project_gaps(db, project_id, allow_fallback=True)
    return build_paper_graph(db, project_id)


@app.post(
    "/api/projects/{project_id}/papers/{paper_id}/extract",
    response_model=PaperExtractionResponse,
    tags=["Extraction"],
)
def extract_single_paper(
    project_id: int,
    paper_id: int,
    force: bool = Query(default=False, description="Re-run extraction even if already extracted"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    paper = _get_owned_paper(db, project_id, paper_id, current_user, load_chunks=False)
    try:
        with heavy_operation_guard(f"extract_paper:{paper_id}"):
            result = extract_paper_structured(db, paper, force=force)
            _rebuild_project_derived_data(db, project_id)
            return result
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.post(
    "/api/projects/{project_id}/extract-all",
    response_model=List[PaperExtractionResponse],
    tags=["Extraction"],
)
def extract_all_papers(
    project_id: int,
    force: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    papers = (
        db.query(Paper)
        .options(joinedload(Paper.extraction))
        .filter(Paper.project_id == project_id)
        .order_by(Paper.id.asc())
        .all()
    )
    try:
        with heavy_operation_guard(f"extract_all:proj_{project_id}"):
            out: List[PaperExtractionResponse] = []
            for idx, paper in enumerate(papers):
                if idx > 0 and not (out and out[-1].cached):
                    time.sleep(1.5)
                try:
                    res = extract_paper_structured(db, paper, force=force)
                    out.append(res)
                except LLMQuotaExceededError:
                    out.append(
                        PaperExtractionResponse(
                            paper_id=paper.id,
                            paper_title=paper.title,
                            extraction_status="failed",
                            extraction_error="API quota exceeded",
                            extraction=None,
                            cached=False,
                            retried=False,
                        )
                    )
                except Exception as exc:
                    out.append(
                        PaperExtractionResponse(
                            paper_id=paper.id,
                            paper_title=paper.title,
                            extraction_status="failed",
                            extraction_error=str(exc)[:1000],
                            extraction=None,
                            cached=False,
                            retried=False,
                        )
                    )
                trim_memory()
            if any(item.extraction_status == "done" for item in out):
                _rebuild_project_derived_data(db, project_id)
            return out
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.post(
    "/api/projects/{project_id}/papers/{paper_id}/vision/process",
    response_model=PaperSummaryResponse,
    tags=["Vision"],
)
def process_single_paper_vision(
    project_id: int,
    paper_id: int,
    force: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Retry only the Gemini Vision stage using image bytes stored in PostgreSQL."""
    project = _get_owned_project(db, project_id, current_user)
    paper = _get_owned_paper(db, project_id, paper_id, current_user, load_chunks=False)
    try:
        with heavy_operation_guard(f"vision_process:{paper_id}"):
            process_paper_vision_from_db(db, project, paper, force=force)
            return _paper_to_summary(db, paper)
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


def _reprocess_one_paper(db: Session, project: Project, paper: Paper) -> PaperReprocessItemResponse:
    """Rebuild chunks from stored text/disk, run Vision if stored, extract structured fields, and update state."""
    try:
        chunks_created = reprocess_paper(db, project, paper)
    except ValueError as exc:
        return PaperReprocessItemResponse(
            paper_id=paper.id,
            paper_title=paper.title,
            ingestion_status=paper.ingestion_status,
            ingestion_error=paper.ingestion_error or str(exc),
            extraction_status=paper.extraction_status,
            extraction_error=paper.extraction_error,
            vision_status=paper.vision_status,
            chunks_created=0,
            message=str(exc),
        )

    if settings.VISION_ENABLED and (paper.images_count or 0) > 0:
        try:
            chunks_created += process_paper_vision_from_db(db, project, paper)
        except Exception:
            pass

    try:
        ext_res = extract_paper_structured(db, paper, force=True)
        return PaperReprocessItemResponse(
            paper_id=paper.id,
            paper_title=paper.title,
            ingestion_status=paper.ingestion_status,
            ingestion_error=paper.ingestion_error,
            extraction_status=ext_res.extraction_status,
            extraction_error=ext_res.extraction_error,
            vision_status=paper.vision_status,
            chunks_created=chunks_created,
            message=f"Re-processed {chunks_created} chunks and extracted metadata.",
        )
    except Exception as exc:
        return PaperReprocessItemResponse(
            paper_id=paper.id,
            paper_title=paper.title,
            ingestion_status=paper.ingestion_status,
            ingestion_error=paper.ingestion_error,
            extraction_status=paper.extraction_status,
            extraction_error=paper.extraction_error or str(exc),
            vision_status=paper.vision_status,
            chunks_created=chunks_created,
            message=f"Rebuilt {chunks_created} chunks; extraction failed: {paper.extraction_error or exc}",
        )


@app.post(
    "/api/projects/{project_id}/papers/{paper_id}/reprocess",
    response_model=PaperReprocessItemResponse,
    tags=["Papers"],
)
def reprocess_single_paper(
    project_id: int,
    paper_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Rebuild chunks from stored text (or disk PDF), run extraction, and rebuild graph/gaps."""
    project = _get_owned_project(db, project_id, current_user)
    paper = _get_owned_paper(db, project_id, paper_id, current_user, load_chunks=False)
    try:
        with heavy_operation_guard(f"reprocess_paper:{paper_id}"):
            res = _reprocess_one_paper(db, project, paper)
            if res.ingestion_status == "failed" and res.chunks_created == 0:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=res.ingestion_error or res.message,
                )
            if res.extraction_status == "done":
                _rebuild_project_derived_data(db, project_id)
            return res
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.post(
    "/api/projects/{project_id}/reprocess-all",
    response_model=List[PaperReprocessItemResponse],
    tags=["Papers"],
)
def reprocess_all_papers(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Sequentially re-process all papers in a workspace and rebuild graph/gaps."""
    project = _get_owned_project(db, project_id, current_user)
    papers = (
        db.query(Paper)
        .options(joinedload(Paper.extraction))
        .filter(Paper.project_id == project_id)
        .order_by(Paper.id.asc())
        .all()
    )
    try:
        with heavy_operation_guard(f"reprocess_all:proj_{project_id}"):
            results: List[PaperReprocessItemResponse] = []
            for idx, paper in enumerate(papers):
                if idx > 0:
                    time.sleep(1.5)
                results.append(_reprocess_one_paper(db, project, paper))
                trim_memory()
            if any(item.extraction_status == "done" for item in results):
                _rebuild_project_derived_data(db, project_id)
            return results
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


# ============================================================================
# Feature 5: Comparison Matrix
# ============================================================================


@app.get("/api/projects/{project_id}/matrix", response_model=MatrixResponse, tags=["Comparison Matrix"])
def get_comparison_matrix(
    project_id: int,
    sort_by: Literal[
        "title",
        "paper_type",
        "method",
        "dataset",
        "dataset_size_num",
        "real_world_tested",
        "code_available",
        "evidence_score",
    ] = Query(default="title"),
    order: Literal["asc", "desc"] = Query(default="asc"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _get_owned_project(db, project_id, current_user)
    papers = (
        db.query(Paper)
        .options(
            joinedload(Paper.extraction),
            joinedload(Paper.metrics),
            joinedload(Paper.limitations),
            joinedload(Paper.claims),
        )
        .filter(Paper.project_id == project_id)
        .all()
    )

    rows: List[MatrixRowResponse] = []
    extracted_count = 0
    for p in papers:
        ext = p.extraction
        if ext is not None:
            extracted_count += 1
        rows.append(
            MatrixRowResponse(
                paper_id=p.id,
                title=p.title,
                filename=p.filename,
                page_count=p.page_count,
                paper_type=p.paper_type,
                status=p.status,
                task=ext.task if ext else None,
                method=ext.method if ext else None,
                dataset=ext.dataset if ext else None,
                dataset_size=ext.dataset_size if ext else None,
                dataset_size_num=ext.dataset_size_num if ext else None,
                real_world_tested=ext.real_world_tested if ext else False,
                code_available=ext.code_available if ext else False,
                metrics=[
                    MatrixMetricItem(
                        name=m.name,
                        raw_value=m.raw_value,
                        value=m.value,
                        unit=m.unit,
                        dataset=m.dataset,
                        page_number=m.page_number,
                        source_type=m.source_type,
                    )
                    for m in p.metrics
                ],
                limitations=[
                    MatrixLimitationItem(
                        id=lim.id,
                        limitation_text=lim.limitation_text,
                        page_number=lim.page_number,
                        cluster_id=lim.cluster_id,
                    )
                    for lim in p.limitations
                ],
                claims_count=len(p.claims),
                evidence_score=p.evidence_score,
            )
        )

    def _sort_key(row: MatrixRowResponse):
        val = getattr(row, sort_by)
        if val is None:
            return (1, "")
        if isinstance(val, bool):
            return (0, int(val))
        if isinstance(val, (int, float)):
            return (0, val)
        return (0, str(val).lower())

    rows.sort(key=_sort_key, reverse=(order == "desc"))

    return MatrixResponse(
        project_id=project.id,
        project_name=project.name,
        rows=rows,
        total_papers=len(rows),
        extracted_papers=extracted_count,
    )


# ============================================================================
# Claims & Clickable Source Citations
# ============================================================================


@app.get("/api/projects/{project_id}/claims", response_model=List[ClaimDetailResponse], tags=["Claims"])
def list_project_claims(
    project_id: int,
    paper_id: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return extracted claims with paper metadata, unit, method, and clickable chunk_id."""
    _get_owned_project(db, project_id, current_user)
    query = (
        db.query(Claim, Paper)
        .join(Paper, Claim.paper_id == Paper.id)
        .filter(Claim.project_id == project_id)
    )
    if paper_id is not None:
        query = query.filter(Claim.paper_id == paper_id)

    records = query.order_by(Claim.paper_id.asc(), Claim.page_number.asc(), Claim.id.asc()).all()
    if not records:
        return []

    # Map (paper_id, page_number) -> first chunk id on that page for instant citation lookup
    chunks = (
        db.query(Chunk.id, Chunk.paper_id, Chunk.page_number)
        .filter(Chunk.project_id == project_id)
        .order_by(Chunk.chunk_index.asc())
        .all()
    )
    page_to_chunk: dict[tuple[int, int], int] = {}
    for cid, pid, pg in chunks:
        page_to_chunk.setdefault((pid, pg), cid)

    return [
        ClaimDetailResponse(
            id=claim.id,
            paper_id=paper.id,
            paper_title=paper.title,
            paper_type=paper.paper_type,
            claim_text=claim.claim_text,
            task=claim.task,
            dataset=claim.dataset,
            method=claim.method,
            metric_name=claim.metric_name,
            metric_value=claim.metric_value,
            unit=claim.unit,
            page_number=claim.page_number,
            chunk_id=page_to_chunk.get((paper.id, claim.page_number)) if claim.page_number else None,
            source_type=claim.source_type,
        )
        for claim, paper in records
    ]


@app.get(
    "/api/projects/{project_id}/chunks/{chunk_id}",
    response_model=SourceChunkDetailResponse,
    tags=["Citations"],
)
def get_source_chunk(
    project_id: int,
    chunk_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Fetch a single source chunk for clickable [Paper, page] citations."""
    _get_owned_project(db, project_id, current_user)
    row = (
        db.query(Chunk, Paper)
        .join(Paper, Chunk.paper_id == Paper.id)
        .filter(Chunk.id == chunk_id, Chunk.project_id == project_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source chunk not found")
    chunk, paper = row
    return SourceChunkDetailResponse(
        chunk_id=chunk.id,
        chroma_id=chunk.chroma_id,
        paper_id=paper.id,
        paper_title=paper.title,
        page_number=chunk.page_number,
        chunk_index=chunk.chunk_index,
        token_count=chunk.token_count,
        content=chunk.content,
        chunk_type=chunk.chunk_type,
        image_path=chunk.image_path,
        vision_json=chunk.vision_json,
    )


@app.get(
    "/api/projects/{project_id}/papers/{paper_id}/pages/{page_number}/chunks",
    response_model=List[SourceChunkDetailResponse],
    tags=["Citations"],
)
def get_page_source_chunks(
    project_id: int,
    paper_id: int,
    page_number: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Fetch all chunks on a specific paper page when clicking a [Paper, page] citation."""
    paper = _get_owned_paper(db, project_id, paper_id, current_user)
    chunks = (
        db.query(Chunk)
        .filter(Chunk.project_id == project_id, Chunk.paper_id == paper.id, Chunk.page_number == page_number)
        .order_by(Chunk.chunk_index.asc())
        .all()
    )
    if not chunks:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No chunks found for that paper page")
    return [
        SourceChunkDetailResponse(
            chunk_id=c.id,
            chroma_id=c.chroma_id,
            paper_id=paper.id,
            paper_title=paper.title,
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            token_count=c.token_count,
            content=c.content,
            chunk_type=c.chunk_type,
            image_path=c.image_path,
            vision_json=c.vision_json,
        )
        for c in chunks
    ]


# ============================================================================
# Vision Workspace & Image Q&A
# ============================================================================


@app.get("/api/projects/{project_id}/chunks/{chunk_id}/image", tags=["Vision"])
def get_chunk_image(
    project_id: int,
    chunk_id: int,
    current_user: User = Depends(get_image_user),
    db: Session = Depends(get_db),
):
    """Serve the saved figure/table/scanned image from PostgreSQL bytes or disk fallback."""
    _get_owned_project(db, project_id, current_user)
    chunk = db.query(Chunk).filter(Chunk.id == chunk_id, Chunk.project_id == project_id).first()
    if chunk is None or (not chunk.image_data and not chunk.image_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chunk image not found")
    if chunk.image_data:
        return Response(content=chunk.image_data, media_type=chunk.image_mime_type or "image/png")
    img_path = Path(chunk.image_path)
    if not img_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image missing from storage")
    return FileResponse(path=str(img_path))


@app.get("/api/projects/{project_id}/vision/uploads/{upload_id}/image", tags=["Vision"])
def get_vision_upload_image(
    project_id: int,
    upload_id: int,
    current_user: User = Depends(get_image_user),
    db: Session = Depends(get_db),
):
    """Serve a user-uploaded workspace image from PostgreSQL bytes or disk fallback."""
    _get_owned_project(db, project_id, current_user)
    upload_row = (
        db.query(VisionUpload)
        .filter(VisionUpload.id == upload_id, VisionUpload.project_id == project_id)
        .first()
    )
    if upload_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Uploaded image not found")
    if upload_row.image_data:
        return Response(content=upload_row.image_data, media_type=upload_row.image_mime_type or "image/png")
    img_path = Path(upload_row.image_path)
    if not img_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Uploaded image missing from storage")
    return FileResponse(path=str(img_path))


@app.get(
    "/api/projects/{project_id}/vision/items",
    response_model=VisionWorkspaceResponse,
    tags=["Vision"],
)
def get_vision_workspace_items(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List all extracted figure/table/chart images, custom uploads, and per-paper vision status."""
    project = _get_owned_project(db, project_id, current_user)
    return list_workspace_vision(db, project)


@app.post(
    "/api/projects/{project_id}/vision/chunks/{chunk_id}/rerun",
    response_model=VisionGalleryItem,
    tags=["Vision"],
)
def rerun_single_vision_item(
    project_id: int,
    chunk_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Re-run Gemini Vision on one extracted figure/table image and refresh its chunk."""
    project = _get_owned_project(db, project_id, current_user)
    try:
        with heavy_operation_guard(f"vision_rerun:chunk_{chunk_id}"):
            return rerun_vision_chunk(db, project, chunk_id)
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@app.post(
    "/api/projects/{project_id}/vision/chunks/{chunk_id}/add-to-comparison",
    response_model=AddToComparisonResponse,
    tags=["Vision"],
)
def add_vision_chunk_to_comparison(
    project_id: int,
    chunk_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Send extracted table rows or numbers from a vision item into the Comparison Matrix."""
    project = _get_owned_project(db, project_id, current_user)
    try:
        return add_vision_item_to_comparison(db, project, chunk_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@app.post(
    "/api/projects/{project_id}/vision/upload",
    response_model=VisionGalleryItem,
    status_code=status.HTTP_201_CREATED,
    tags=["Vision"],
)
async def upload_custom_vision_image(
    project_id: int,
    image: UploadFile = File(...),
    question: Optional[str] = Form(default=None),
    title: Optional[str] = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Upload a custom image (e.g. table screenshot), extract vision metadata + answer question, and save to gallery."""
    project = _get_owned_project(db, project_id, current_user)
    filename = image.filename or "upload.png"
    if not any(filename.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp", ".gif")):
        await image.close()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported image format. Use PNG, JPG, or WEBP.")
    max_bytes = settings.MAX_IMAGE_UPLOAD_MB * 1024 * 1024
    try:
        image_bytes = await image.read(max_bytes + 1)
    finally:
        await image.close()
    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Image exceeds the {settings.MAX_IMAGE_UPLOAD_MB} MB upload limit.",
        )
    if not image_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded image file is empty.")
    try:
        with heavy_operation_guard(f"vision_upload:proj_{project_id}"):
            return upload_workspace_vision_image(db, project, filename, image_bytes, question=question, title=title)
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.post(
    "/api/projects/{project_id}/vision/ask",
    response_model=VisionAskResponse,
    tags=["Vision"],
)
async def ask_image_question(
    project_id: int,
    question: str = Form(...),
    image: Optional[UploadFile] = File(default=None),
    chunk_id: Optional[int] = Form(default=None),
    upload_id: Optional[int] = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Answer a question about an uploaded image or an existing workspace gallery image."""
    project = _get_owned_project(db, project_id, current_user)
    clean_q = (question or "").strip()
    if len(clean_q) < 2:
        if image is not None:
            await image.close()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Please enter a question (at least 2 characters).")

    image_bytes = None
    mime_type = None
    max_bytes = settings.MAX_IMAGE_UPLOAD_MB * 1024 * 1024
    if image is not None:
        try:
            image_bytes = await image.read(max_bytes + 1)
            mime_type = image.content_type or "image/png"
        finally:
            await image.close()
        if len(image_bytes) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Image exceeds the {settings.MAX_IMAGE_UPLOAD_MB} MB upload limit.",
            )

    try:
        with heavy_operation_guard(f"vision_ask:proj_{project_id}"):
            return ask_about_image(
                db,
                project,
                clean_q,
                image_bytes=image_bytes,
                mime_type=mime_type,
                chunk_id=chunk_id,
                upload_id=upload_id,
            )
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


# ============================================================================
# Group D: Contradictions, Evidence Scores, Research Gaps, Paper Graph
# ============================================================================


@app.post(
    "/api/projects/{project_id}/contradictions/detect",
    response_model=ContradictionRunResponse,
    tags=["Contradictions"],
)
def run_contradiction_detection(
    project_id: int,
    threshold: float = Query(default=5.0, ge=0.0, description="Minimum numeric metric difference to flag"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    return detect_project_contradictions(db, project_id, threshold=threshold)


@app.get(
    "/api/projects/{project_id}/contradictions",
    response_model=ContradictionRunResponse,
    tags=["Contradictions"],
)
def get_contradictions(
    project_id: int,
    threshold: float = Query(default=5.0, ge=0.0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    return list_project_contradictions(db, project_id, threshold=threshold)


@app.post(
    "/api/projects/{project_id}/evidence/compute",
    response_model=ProjectEvidenceResponse,
    tags=["Evidence Score"],
)
def compute_evidence(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    return compute_project_evidence_scores(db, project_id, persist=True)


@app.get(
    "/api/projects/{project_id}/evidence",
    response_model=ProjectEvidenceResponse,
    tags=["Evidence Score"],
)
def get_evidence(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    return compute_project_evidence_scores(db, project_id, persist=True)


@app.post(
    "/api/projects/{project_id}/gaps/detect",
    response_model=GapDetectionResponse,
    tags=["Research Gaps"],
)
def run_gap_detection(
    project_id: int,
    max_clusters: int = Query(default=5, ge=1, le=10),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    try:
        with heavy_operation_guard(f"gaps_detect:proj_{project_id}"):
            return detect_project_gaps(db, project_id, max_clusters=max_clusters)
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.get(
    "/api/projects/{project_id}/gaps",
    response_model=GapDetectionResponse,
    tags=["Research Gaps"],
)
def get_gaps(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    return list_project_gaps(db, project_id)


@app.get(
    "/api/projects/{project_id}/graph",
    response_model=PaperGraphResponse,
    tags=["Paper Graph"],
)
def get_paper_graph(
    project_id: int,
    rebuild: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    if rebuild:
        try:
            with heavy_operation_guard(f"graph_rebuild:proj_{project_id}"):
                return _rebuild_project_derived_data(db, project_id)
        except TimeoutError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return build_paper_graph(db, project_id)


@app.post(
    "/api/projects/{project_id}/graph/refresh",
    response_model=PaperGraphResponse,
    tags=["Paper Graph"],
)
def refresh_paper_graph(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Re-query extracted fields, recompute evidence & research gap clusters, and rebuild graph edges."""
    _get_owned_project(db, project_id, current_user)
    try:
        with heavy_operation_guard(f"graph_refresh:proj_{project_id}"):
            return _rebuild_project_derived_data(db, project_id)
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


# ============================================================================
# Step 3: Dashboard Summary, Literature Review, Evaluation
# ============================================================================


class DashboardSummaryResponse(BaseModel):
    project_id: int
    project_name: str
    paper_count: int
    extracted_count: int
    claims_count: int
    limitations_count: int
    contradictions_count: int
    disagreements_count: int
    gaps_count: int
    average_evidence_score: float
    paper_types: dict[str, int]
    recent_papers: List[PaperSummaryResponse]


class EvalRunRequest(BaseModel):
    labels_csv: Optional[str] = None
    questions_csv: Optional[str] = None
    vision_labels_csv: Optional[str] = None


@app.get(
    "/api/projects/{project_id}/dashboard",
    response_model=DashboardSummaryResponse,
    tags=["Dashboard"],
)
def get_project_dashboard(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _get_owned_project(db, project_id, current_user)
    papers = (
        db.query(Paper)
        .options(joinedload(Paper.extraction))
        .filter(Paper.project_id == project_id)
        .order_by(Paper.created_at.desc())
        .all()
    )
    claims_count = db.query(func.count(Claim.id)).filter(Claim.project_id == project_id).scalar() or 0
    limitations_count = db.query(func.count(Limitation.id)).filter(Limitation.project_id == project_id).scalar() or 0
    contradictions_count = db.query(func.count(Contradiction.id)).filter(Contradiction.project_id == project_id).scalar() or 0
    disagreements_count = (
        db.query(func.count(Contradiction.id))
        .filter(Contradiction.project_id == project_id, Contradiction.label == "disagree")
        .scalar()
        or 0
    )
    gaps_count = db.query(func.count(Gap.id)).filter(Gap.project_id == project_id).scalar() or 0
    extracted_count = sum(1 for p in papers if p.extraction is not None)
    scores = [p.evidence_score for p in papers if p.evidence_score is not None]
    avg_score = round(sum(scores) / len(scores), 1) if scores else 0.0

    type_counts: dict[str, int] = {}
    for p in papers:
        type_counts[p.paper_type] = type_counts.get(p.paper_type, 0) + 1

    return DashboardSummaryResponse(
        project_id=project.id,
        project_name=project.name,
        paper_count=len(papers),
        extracted_count=extracted_count,
        claims_count=claims_count,
        limitations_count=limitations_count,
        contradictions_count=contradictions_count,
        disagreements_count=disagreements_count,
        gaps_count=gaps_count,
        average_evidence_score=avg_score,
        paper_types=type_counts,
        recent_papers=[_paper_to_summary(db, p) for p in papers[:6]],
    )


@app.post(
    "/api/projects/{project_id}/literature-review",
    response_model=LiteratureReviewResponse,
    tags=["Literature Review"],
)
def build_literature_review(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _get_owned_project(db, project_id, current_user)
    return generate_literature_review(db, project)


@app.get(
    "/api/projects/{project_id}/literature-review/export",
    response_class=PlainTextResponse,
    tags=["Literature Review"],
)
def export_literature_review_markdown(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _get_owned_project(db, project_id, current_user)
    res = generate_literature_review(db, project)
    headers = {"Content-Disposition": f'attachment; filename="literature_review_project_{project_id}.md"'}
    return PlainTextResponse(content=res.markdown, media_type="text/markdown", headers=headers)


@app.get(
    "/api/projects/{project_id}/eval/templates",
    response_model=EvalTemplatesResponse,
    tags=["Evaluation"],
)
def fetch_eval_templates(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    return get_eval_templates()


@app.post(
    "/api/projects/{project_id}/eval/run",
    response_model=EvaluationRunResponse,
    tags=["Evaluation"],
)
def execute_evaluation(
    project_id: int,
    payload: Optional[EvalRunRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_project(db, project_id, current_user)
    try:
        with heavy_operation_guard(f"eval_run:proj_{project_id}"):
            return run_project_evaluation(
                db,
                project_id,
                labels_csv_text=payload.labels_csv if payload else None,
                questions_csv_text=payload.questions_csv if payload else None,
                vision_labels_csv_text=payload.vision_labels_csv if payload else None,
            )
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
