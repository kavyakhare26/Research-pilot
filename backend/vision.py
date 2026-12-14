"""Vision Workspace service: gallery listing, single-image re-run, comparison export, image upload, and image Q&A."""

import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.ingest import (
    _estimate_or_encode_tokens,
    _format_vision_chunk_content,
    get_embedding_model,
    get_project_collection,
)
from backend.llm import _guess_image_mime_type, cached_analyze_image, cached_ask_image
from backend.models import Chunk, Extraction, Metric, Paper, Project, VisionUpload


class VisionGalleryItem(BaseModel):
    item_id: str
    source_kind: str  # "paper_chunk" | "custom_upload"
    chunk_id: Optional[int] = None
    upload_id: Optional[int] = None
    paper_id: Optional[int] = None
    paper_title: str
    page_number: int = 1
    type: str  # "figure" | "table" | "chart"
    image_url: str
    description: str = ""
    axis_labels: Any = Field(default_factory=list)
    legend: List[str] = Field(default_factory=list)
    visible_numbers: List[Any] = Field(default_factory=list)
    table_rows: List[Any] = Field(default_factory=list)
    question: Optional[str] = None
    answer: Optional[str] = None
    source_type: str = "vision"


class VisionPaperStatusItem(BaseModel):
    paper_id: int
    title: str
    filename: str
    images_count: int = 0
    extracted_items_count: int = 0
    tables_count: int = 0
    figures_count: int = 0
    scanned_pages_count: int = 0
    vision_status: str = "pending"


class VisionWorkspaceSummary(BaseModel):
    total_images: int = 0
    tables_found: int = 0
    charts_found: int = 0
    figures_found: int = 0
    scanned_pages: int = 0
    custom_uploads: int = 0


class VisionWorkspaceResponse(BaseModel):
    project_id: int
    vision_enabled: bool
    summary: VisionWorkspaceSummary
    papers: List[VisionPaperStatusItem]
    items: List[VisionGalleryItem]


class AddToComparisonResponse(BaseModel):
    added_count: int
    skipped_duplicates: int
    message: str


class VisionAskResponse(BaseModel):
    question: str
    answer: str
    cached: bool = False
    source_label: str = "Uploaded image"


def _infer_display_type(raw_type: str, vision_json: Optional[Dict[str, Any]]) -> str:
    """Classify a visual item as 'table', 'chart', or 'figure' for gallery filters."""
    vj = vision_json or {}
    if raw_type == "table" or (isinstance(vj.get("table_rows"), list) and len(vj["table_rows"]) > 0):
        return "table"
    desc = str(vj.get("description") or "").lower()
    axis_labels = vj.get("axis_labels")
    has_axes = bool(axis_labels) and (
        (isinstance(axis_labels, dict) and any(axis_labels.values()))
        or (isinstance(axis_labels, list) and len(axis_labels) > 0)
    )
    if has_axes or any(word in desc for word in ("chart", "plot", "graph", "histogram", "curve", "bar ")):
        return "chart"
    return "figure"


def _chunk_to_gallery_item(project_id: int, chunk: Chunk, paper: Paper) -> VisionGalleryItem:
    vj = chunk.vision_json or {}
    display_type = _infer_display_type(chunk.chunk_type, vj)
    return VisionGalleryItem(
        item_id=f"chunk_{chunk.id}",
        source_kind="paper_chunk",
        chunk_id=chunk.id,
        paper_id=paper.id,
        paper_title=paper.title,
        page_number=chunk.page_number,
        type=display_type,
        image_url=f"/api/projects/{project_id}/chunks/{chunk.id}/image",
        description=str(vj.get("description") or chunk.content[:300]),
        axis_labels=vj.get("axis_labels") or [],
        legend=[str(x) for x in (vj.get("legend") or [])],
        visible_numbers=list(vj.get("visible_numbers") or []),
        table_rows=list(vj.get("table_rows") or []),
        source_type="vision",
    )


def _upload_to_gallery_item(project_id: int, up: VisionUpload) -> VisionGalleryItem:
    vj = up.vision_json or {}
    display_type = _infer_display_type(up.image_type, vj)
    return VisionGalleryItem(
        item_id=f"upload_{up.id}",
        source_kind="custom_upload",
        upload_id=up.id,
        paper_id=None,
        paper_title=up.title,
        page_number=1,
        type=display_type,
        image_url=f"/api/projects/{project_id}/vision/uploads/{up.id}/image",
        description=str(vj.get("description") or up.description or ""),
        axis_labels=vj.get("axis_labels") or [],
        legend=[str(x) for x in (vj.get("legend") or [])],
        visible_numbers=list(vj.get("visible_numbers") or []),
        table_rows=list(vj.get("table_rows") or []),
        question=up.question,
        answer=up.answer,
        source_type="vision",
    )


def list_workspace_vision(db: Session, project: Project) -> VisionWorkspaceResponse:
    """Return every vision figure/table/chart and custom upload plus per-paper status counts."""
    settings = get_settings()
    papers = db.query(Paper).filter(Paper.project_id == project.id).order_by(Paper.created_at.desc()).all()
    paper_by_id = {p.id: p for p in papers}

    vision_chunks = (
        db.query(Chunk)
        .filter(
            Chunk.project_id == project.id,
            Chunk.chunk_type.in_(["figure", "table"]),
            (Chunk.image_data.isnot(None)) | (Chunk.image_path.isnot(None)),
        )
        .order_by(Chunk.paper_id.asc(), Chunk.page_number.asc(), Chunk.chunk_index.asc())
        .all()
    )

    uploads = (
        db.query(VisionUpload)
        .filter(VisionUpload.project_id == project.id)
        .order_by(VisionUpload.created_at.desc())
        .all()
    )

    items: List[VisionGalleryItem] = []
    per_paper_tables: Dict[int, int] = {}
    per_paper_figures: Dict[int, int] = {}

    for ch in vision_chunks:
        paper = paper_by_id.get(ch.paper_id)
        if not paper:
            continue
        item = _chunk_to_gallery_item(project.id, ch, paper)
        items.append(item)
        if item.type == "table":
            per_paper_tables[paper.id] = per_paper_tables.get(paper.id, 0) + 1
        else:
            per_paper_figures[paper.id] = per_paper_figures.get(paper.id, 0) + 1

    for up in uploads:
        items.append(_upload_to_gallery_item(project.id, up))

    paper_summaries = [
        VisionPaperStatusItem(
            paper_id=p.id,
            title=p.title,
            filename=p.filename,
            images_count=p.images_count or 0,
            extracted_items_count=per_paper_tables.get(p.id, 0) + per_paper_figures.get(p.id, 0),
            tables_count=per_paper_tables.get(p.id, 0),
            figures_count=per_paper_figures.get(p.id, 0),
            scanned_pages_count=p.scanned_pages_count or 0,
            vision_status=p.vision_status or ("disabled" if not settings.VISION_ENABLED else "unknown"),
        )
        for p in papers
    ]

    summary = VisionWorkspaceSummary(
        total_images=len(items),
        tables_found=sum(1 for it in items if it.type == "table"),
        charts_found=sum(1 for it in items if it.type == "chart"),
        figures_found=sum(1 for it in items if it.type == "figure"),
        scanned_pages=sum(p.scanned_pages_count or 0 for p in papers),
        custom_uploads=len(uploads),
    )

    return VisionWorkspaceResponse(
        project_id=project.id,
        vision_enabled=settings.VISION_ENABLED,
        summary=summary,
        papers=paper_summaries,
        items=items,
    )


def rerun_vision_chunk(db: Session, project: Project, chunk_id: int) -> VisionGalleryItem:
    """Re-run Gemini Vision on a single chunk's image (DB bytes or disk path) and update PostgreSQL + Chroma."""
    chunk = (
        db.query(Chunk)
        .filter(Chunk.id == chunk_id, Chunk.project_id == project.id)
        .first()
    )
    if chunk is None or (not chunk.image_data and not chunk.image_path):
        raise ValueError("Vision chunk or image data not found.")

    img_path = Path(chunk.image_path) if chunk.image_path else None
    if not chunk.image_data and (img_path is None or not img_path.exists()):
        raise ValueError("Image data missing from both PostgreSQL and disk.")

    paper = db.get(Paper, chunk.paper_id)
    if paper is None:
        raise ValueError("Parent paper not found.")

    analysis, _ = cached_analyze_image(
        db,
        image_path=img_path,
        image_bytes=chunk.image_data,
        mime_type=chunk.image_mime_type,
        image_type=chunk.chunk_type if chunk.chunk_type in {"figure", "table"} else "figure",
        force=True,
    )
    new_type = analysis.get("type") if analysis.get("type") in {"figure", "table"} else chunk.chunk_type
    if new_type not in {"figure", "table"}:
        new_type = "figure"

    content_text = _format_vision_chunk_content(paper.title, chunk.page_number, new_type, analysis)
    model = get_embedding_model()
    tokenizer = getattr(model, "tokenizer", None)
    embedding = model.encode([content_text], normalize_embeddings=True, show_progress_bar=False)[0].tolist()

    chunk.chunk_type = new_type
    chunk.vision_json = analysis
    chunk.content = content_text
    chunk.token_count = max(1, len(_estimate_or_encode_tokens(content_text, tokenizer=tokenizer)))
    db.commit()
    db.refresh(chunk)

    collection = get_project_collection(project.chroma_collection)
    collection.upsert(
        ids=[chunk.chroma_id],
        embeddings=[embedding],
        documents=[content_text],
        metadatas=[
            {
                "project_id": project.id,
                "paper_id": paper.id,
                "paper_title": paper.title,
                "page": chunk.page_number,
                "page_number": chunk.page_number,
                "type": new_type,
                "image_path": str(img_path),
                "chunk_index": chunk.chunk_index,
            }
        ],
    )

    return _chunk_to_gallery_item(project.id, chunk, paper)


def _extract_numeric_and_unit(raw_text: str) -> tuple[Optional[float], Optional[str]]:
    s = str(raw_text).strip()
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    num = float(m.group(0)) if m else None
    unit = "%" if "%" in s else None
    return num, unit


def add_vision_item_to_comparison(db: Session, project: Project, chunk_id: int) -> AddToComparisonResponse:
    """Convert extracted table rows or visible numbers from a vision item into Comparison Matrix metrics."""
    chunk = db.query(Chunk).filter(Chunk.id == chunk_id, Chunk.project_id == project.id).first()
    if chunk is None:
        raise ValueError("Vision chunk not found.")
    paper = db.get(Paper, chunk.paper_id)
    if paper is None:
        raise ValueError("Parent paper not found.")

    vj = chunk.vision_json or {}
    candidates: List[tuple[str, str, Optional[float], Optional[str]]] = []

    # 1. Parse structured table rows
    for row_idx, row in enumerate(vj.get("table_rows") or [], start=1):
        if isinstance(row, dict):
            row_label = str(
                row.get("model") or row.get("method") or row.get("metric") or row.get("name") or f"Row {row_idx}"
            ).strip()
            for col_key, col_val in row.items():
                if col_val is None or str(col_key).lower() in {"model", "method", "name", "dataset"}:
                    continue
                val_str = str(col_val).strip()
                num, unit = _extract_numeric_and_unit(val_str)
                if num is not None:
                    metric_name = f"{row_label} ({col_key})"[:255]
                    candidates.append((metric_name, val_str[:255], num, unit))
        elif isinstance(row, list) and len(row) >= 2:
            row_label = str(row[0]).strip() or f"Row {row_idx}"
            for col_idx, cell in enumerate(row[1:], start=1):
                val_str = str(cell).strip()
                num, unit = _extract_numeric_and_unit(val_str)
                if num is not None:
                    candidates.append((f"{row_label} [col {col_idx}]"[:255], val_str[:255], num, unit))

    # 2. Fall back / supplement with visible_numbers if no table metrics were extracted
    if not candidates:
        for idx, item in enumerate(vj.get("visible_numbers") or [], start=1):
            if isinstance(item, dict):
                label = str(item.get("label") or item.get("name") or f"Figure value {idx}").strip()
                val_str = str(item.get("value") or "").strip()
            else:
                label = f"Figure value {idx}"
                val_str = str(item).strip()
            num, unit = _extract_numeric_and_unit(val_str)
            if val_str and num is not None:
                candidates.append((label[:255], val_str[:255], num, unit))

    if not candidates:
        return AddToComparisonResponse(
            added_count=0,
            skipped_duplicates=0,
            message="No numeric values or table rows found in this item to add.",
        )

    existing_metrics = {
        (m.name, m.raw_value, m.page_number)
        for m in db.query(Metric).filter(Metric.paper_id == paper.id).all()
    }
    ext = db.query(Extraction).filter(Extraction.paper_id == paper.id).first()
    dataset_name = ext.dataset if ext and ext.dataset else None

    added = 0
    skipped = 0
    for name, raw_val, num, unit in candidates[:25]:
        if (name, raw_val, chunk.page_number) in existing_metrics:
            skipped += 1
            continue
        db.add(
            Metric(
                paper_id=paper.id,
                project_id=project.id,
                name=name,
                value=num,
                raw_value=raw_val,
                unit=unit,
                dataset=dataset_name[:255] if dataset_name else None,
                page_number=chunk.page_number,
                source_type="vision",
            )
        )
        existing_metrics.add((name, raw_val, chunk.page_number))
        added += 1

    db.commit()
    return AddToComparisonResponse(
        added_count=added,
        skipped_duplicates=skipped,
        message=f"Added {added} vision metric(s) to Comparison Matrix ({skipped} duplicate(s) skipped).",
    )


def upload_workspace_vision_image(
    db: Session,
    project: Project,
    filename: str,
    image_bytes: bytes,
    question: Optional[str] = None,
    title: Optional[str] = None,
) -> VisionGalleryItem:
    """Save a user-uploaded image, run Gemini Vision extraction (+ optional Q&A), and store in gallery."""
    settings = get_settings()
    upload_dir = Path(settings.UPLOAD_DIR) / f"project_{project.id}" / "vision_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(filename or "image.png").name
    dest_path = upload_dir / f"{uuid.uuid4().hex[:10]}_{safe_name}"
    dest_path.write_bytes(image_bytes)
    mime = _guess_image_mime_type(dest_path)

    analysis, _ = cached_analyze_image(db, image_path=dest_path, image_bytes=image_bytes, mime_type=mime, image_type="figure")
    img_type = _infer_display_type(analysis.get("type", "figure"), analysis)

    answer_text = None
    clean_q = (question or "").strip()
    if clean_q:
        answer_text, _ = cached_ask_image(
            db,
            image_bytes=image_bytes,
            mime_type=mime,
            question=clean_q,
        )

    item_title = (title or "").strip() or Path(safe_name).stem.replace("_", " ").replace("-", " ").strip() or "Uploaded Image"
    upload_row = VisionUpload(
        project_id=project.id,
        title=item_title[:500],
        filename=safe_name[:500],
        image_path=str(dest_path),
        image_mime_type=mime,
        image_data=image_bytes,
        image_type=img_type,
        description=str(analysis.get("description") or ""),
        vision_json=analysis,
        question=clean_q or None,
        answer=answer_text,
    )
    db.add(upload_row)
    db.commit()
    db.refresh(upload_row)
    return _upload_to_gallery_item(project.id, upload_row)


def ask_about_image(
    db: Session,
    project: Project,
    question: str,
    *,
    image_bytes: Optional[bytes] = None,
    mime_type: Optional[str] = None,
    chunk_id: Optional[int] = None,
    upload_id: Optional[int] = None,
) -> VisionAskResponse:
    """Answer a question about an uploaded image or an existing workspace gallery image."""
    context_text = ""
    source_label = "Uploaded image"
    resolved_bytes = image_bytes
    resolved_mime = mime_type or "image/png"

    if chunk_id is not None:
        chunk = db.query(Chunk).filter(Chunk.id == chunk_id, Chunk.project_id == project.id).first()
        if chunk is None or (not chunk.image_data and not chunk.image_path):
            raise ValueError("Selected figure/table chunk image not found.")
        if chunk.image_data:
            resolved_bytes = chunk.image_data
            resolved_mime = chunk.image_mime_type or "image/png"
        else:
            img_path = Path(chunk.image_path)
            if not img_path.exists():
                raise ValueError("Image data missing from storage.")
            resolved_bytes = img_path.read_bytes()
            resolved_mime = _guess_image_mime_type(img_path)
        paper = db.get(Paper, chunk.paper_id)
        paper_title = paper.title if paper else "Paper"
        source_label = f"{paper_title}, p. {chunk.page_number}"
        same_page_chunks = (
            db.query(Chunk)
            .filter(Chunk.paper_id == chunk.paper_id, Chunk.page_number == chunk.page_number)
            .order_by(Chunk.chunk_index.asc())
            .all()
        )
        context_text = "\n\n".join(c.content for c in same_page_chunks)
    elif upload_id is not None:
        up = db.query(VisionUpload).filter(VisionUpload.id == upload_id, VisionUpload.project_id == project.id).first()
        if up is None:
            raise ValueError("Uploaded workspace image not found.")
        if up.image_data:
            resolved_bytes = up.image_data
            resolved_mime = up.image_mime_type or "image/png"
        else:
            img_path = Path(up.image_path)
            if not img_path.exists():
                raise ValueError("Uploaded image missing from storage.")
            resolved_bytes = img_path.read_bytes()
            resolved_mime = _guess_image_mime_type(img_path)
        source_label = up.title
        context_text = up.description or ""
    else:
        # Optionally pull top-3 workspace chunks so image questions can also reference paper context
        try:
            col = get_project_collection(project.chroma_collection)
            if col.count() > 0:
                q_emb = get_embedding_model().encode([question], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
                res = col.query(query_embeddings=[q_emb], n_results=min(3, col.count()), include=["documents", "metadatas"])
                docs = (res.get("documents") or [[]])[0]
                metas = (res.get("metadatas") or [[]])[0]
                ctx_lines = []
                for d, m in zip(docs, metas):
                    m = m or {}
                    ctx_lines.append(f"[{m.get('paper_title', 'Paper')}, p. {m.get('page_number', '?')}]: {d}")
                context_text = "\n\n".join(ctx_lines)
        except Exception:
            context_text = ""

    if not resolved_bytes:
        raise ValueError("Please provide an image file or select an existing gallery image.")

    answer, cached = cached_ask_image(
        db,
        image_bytes=resolved_bytes,
        mime_type=resolved_mime,
        question=question,
        context_text=context_text,
    )
    return VisionAskResponse(
        question=question,
        answer=answer,
        cached=cached,
        source_label=source_label,
    )
