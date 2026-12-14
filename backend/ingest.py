"""PDF parsing (PyMuPDF), token-aware chunking, SentenceTransformer embeddings, and Chroma storage."""

import gc
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.llm import LLMConfigurationError, cached_analyze_image, cached_ocr_scanned_page
from backend.memory import memory_trace, trim_memory
from backend.models import Chunk, Paper, Project

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Thresholds used to skip tiny icons, logos, and thin decorative strips during image extraction
MIN_IMAGE_WIDTH = 150
MIN_IMAGE_HEIGHT = 120
MIN_IMAGE_AREA = 25_000
MAX_IMAGE_ASPECT_RATIO = 8.0
PAGE_RENDER_DPI = 110
EMBED_BATCH_SIZE = 8
CHROMA_ADD_BATCH_SIZE = 16

_FIGURE_CAPTION_RE = re.compile(r"(?im)(?:^|\n)\s*(?:figure|fig\.?)\s+\d+\b")
_TABLE_CAPTION_RE = re.compile(r"(?im)(?:^|\n)\s*table\s+\d+\b")


@dataclass
class ExtractedImage:
    """Metadata for a figure/table image saved during PDF ingestion."""

    page_number: int
    image_type: str  # "figure" or "table"
    source_kind: str  # "embedded" or "page_render"
    image_path: Path
    width: int
    height: int


@dataclass
class PageText:
    page_number: int
    text: str


@dataclass
class TextChunk:
    chunk_index: int
    page_number: int
    token_count: int
    content: str


_MODEL_LOCK = threading.Lock()
_EMBEDDING_MODEL: Optional["SentenceTransformer"] = None


def _get_pymupdf():
    """Import PyMuPDF lazily so startup does not load PDF C++ libraries until needed."""
    import pymupdf

    return pymupdf


def get_embedding_model() -> "SentenceTransformer":
    """Lazily load and cache a single CPU SentenceTransformer instance (avoids OOM at startup)."""
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is not None:
        return _EMBEDDING_MODEL

    with _MODEL_LOCK:
        if _EMBEDDING_MODEL is None:
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            from sentence_transformers import SentenceTransformer

            settings = get_settings()
            try:
                _EMBEDDING_MODEL = SentenceTransformer(
                    settings.EMBEDDING_MODEL, device="cpu", local_files_only=True
                )
            except Exception:
                _EMBEDDING_MODEL = SentenceTransformer(settings.EMBEDDING_MODEL, device="cpu")
    return _EMBEDDING_MODEL


def release_embedding_model() -> None:
    """Unload the cached embedding model and trim RAM (e.g. before loading a comparison eval model)."""
    global _EMBEDDING_MODEL
    with _MODEL_LOCK:
        if _EMBEDDING_MODEL is not None:
            _EMBEDDING_MODEL = None
    trim_memory()


@lru_cache(maxsize=1)
def get_chroma_client():
    """Lazily initialize a singleton persistent ChromaDB client with telemetry disabled."""
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    settings = get_settings()
    return chromadb.PersistentClient(
        path=settings.CHROMA_PERSIST_DIR,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_project_collection(collection_name: str):
    """Get or create a Chroma collection dedicated to a single project workspace."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_tiny_or_decorative(width: int, height: int) -> bool:
    """Return True if an embedded image is too small or too narrow (likely an icon, logo, or rule)."""
    if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
        return True
    if width * height < MIN_IMAGE_AREA:
        return True
    aspect = max(width / height, height / width)
    return aspect > MAX_IMAGE_ASPECT_RATIO


def _detect_page_visual_type(page_text: str) -> Optional[str]:
    """Infer whether a page contains a table or figure from its captions, or None if neither."""
    fig_match = _FIGURE_CAPTION_RE.search(page_text or "")
    tbl_match = _TABLE_CAPTION_RE.search(page_text or "")
    if fig_match and tbl_match:
        # Pick whichever caption appears first when a page includes both
        return "table" if tbl_match.start() < fig_match.start() else "figure"
    if tbl_match:
        return "table"
    if fig_match:
        return "figure"
    return None


def _save_pixmap_as_png(pix: Any, dest_path: Path, max_dim: Optional[int] = None) -> Tuple[int, int]:
    """Convert non-RGB PyMuPDF Pixmap to RGB, downscale above max_dim, and save PNG."""
    pymupdf = _get_pymupdf()
    limit = max_dim or get_settings().MAX_IMAGE_DIMENSION
    work_pix = pix
    created_rgb = False
    if pix.n - pix.alpha > 3 or pix.colorspace is None:
        work_pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        created_rgb = True
    while max(work_pix.width, work_pix.height) > limit:
        work_pix.shrink(1)
    work_pix.save(str(dest_path))
    dims = (work_pix.width, work_pix.height)
    if created_rgb:
        work_pix = None
    return dims


def _render_page_bounded_pixmap(page: Any, max_dim: Optional[int] = None) -> Any:
    """Render a PDF page to an RGB Pixmap clamped to max_dim pixels and PAGE_RENDER_DPI."""
    pymupdf = _get_pymupdf()
    limit = max_dim or get_settings().MAX_IMAGE_DIMENSION
    rect = page.rect
    max_pts = max(float(rect.width), float(rect.height), 1.0)
    scale = min(PAGE_RENDER_DPI / 72.0, limit / max_pts)
    scale = max(scale, 0.5)
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)


def compress_image_bytes(
    image_bytes: bytes,
    mime_type: str = "image/png",
    max_dim: Optional[int] = None,
) -> Tuple[bytes, str]:
    """Downscale oversized images and compress large payloads to JPEG before Vision API calls."""
    if not image_bytes:
        return image_bytes, mime_type
    limit = max_dim or get_settings().MAX_IMAGE_DIMENSION
    if len(image_bytes) <= 450_000 and mime_type in {"image/jpeg", "image/webp"}:
        return image_bytes, mime_type
    try:
        pymupdf = _get_pymupdf()
        pix = pymupdf.Pixmap(image_bytes)
        if pix.n - pix.alpha > 3 or pix.colorspace is None or pix.alpha:
            rgb_pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            pix = None
            pix = rgb_pix
        while max(pix.width, pix.height) > limit:
            pix.shrink(1)
        # Compact JPEG saves ~4x-8x memory/bandwidth for dense charts & page renders
        if len(image_bytes) > 450_000 or max(pix.width, pix.height) >= 800:
            out_bytes = pix.tobytes("jpeg", jpg_quality=85)
            pix = None
            return out_bytes, "image/jpeg"
        out_bytes = pix.tobytes("png")
        pix = None
        return out_bytes, "image/png"
    except Exception:
        return image_bytes, mime_type


def extract_images_from_pdf(
    pdf_path: Path,
    paper_id: int,
    output_dir: Optional[Path] = None,
) -> List[ExtractedImage]:
    """Find non-tiny embedded images and render figure/table pages to PNG under data/uploads/<paper_id>/images/."""
    pymupdf = _get_pymupdf()
    settings = get_settings()
    images_dir = output_dir or (Path(settings.UPLOAD_DIR) / str(paper_id) / "images")
    images_dir.mkdir(parents=True, exist_ok=True)

    extracted: List[ExtractedImage] = []
    seen_hashes: set[str] = set()
    page_renders_count = 0
    embedded_cap = max(settings.MAX_IMAGES_PER_PAPER * 2, 20)

    doc = pymupdf.open(str(pdf_path))
    try:
        max_pages = min(len(doc), settings.MAX_PDF_PAGES)
        for idx in range(max_pages):
            if page_renders_count >= settings.MAX_IMAGES_PER_PAPER and len(extracted) >= embedded_cap:
                break
            page = doc[idx]
            page_number = idx + 1
            page_text = page.get_text("text") or ""
            visual_type = _detect_page_visual_type(page_text)

            # 1. Extract non-tiny embedded raster images on this page (capped to avoid disk/RAM bloat)
            seen_xrefs: set[int] = set()
            page_embedded_count = 0
            if len(extracted) < embedded_cap:
                for img_info in page.get_images(full=True):
                    if len(extracted) >= embedded_cap:
                        break
                    xref = img_info[0]
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)

                    try:
                        base_img = doc.extract_image(xref)
                    except Exception:
                        continue
                    if not base_img or not base_img.get("image"):
                        continue

                    width = int(base_img.get("width") or 0)
                    height = int(base_img.get("height") or 0)
                    if _is_tiny_or_decorative(width, height):
                        base_img = None
                        continue

                    raw_bytes = base_img["image"]
                    img_ext = base_img.get("ext", "png")
                    base_img = None
                    img_hash = hashlib.sha256(raw_bytes).hexdigest()
                    if img_hash in seen_hashes:
                        raw_bytes = None
                        continue
                    seen_hashes.add(img_hash)

                    page_embedded_count += 1
                    embed_filename = f"page_{page_number:03d}_embed_{page_embedded_count}.png"
                    embed_path = images_dir / embed_filename

                    try:
                        pix = pymupdf.Pixmap(raw_bytes)
                        raw_bytes = None
                        saved_w, saved_h = _save_pixmap_as_png(pix, embed_path, max_dim=settings.MAX_IMAGE_DIMENSION)
                        pix = None
                    except Exception:
                        embed_path = images_dir / f"page_{page_number:03d}_embed_{page_embedded_count}.{img_ext}"
                        if raw_bytes is not None:
                            embed_path.write_bytes(raw_bytes)
                            raw_bytes = None
                        saved_w, saved_h = width, height

                    extracted.append(
                        ExtractedImage(
                            page_number=page_number,
                            image_type=visual_type or "figure",
                            source_kind="embedded",
                            image_path=embed_path,
                            width=saved_w,
                            height=saved_h,
                        )
                    )

            # 2. Render full page to bounded PNG when the page contains a figure/table caption or embedded visual
            if (visual_type is not None or page_embedded_count > 0) and page_renders_count < settings.MAX_IMAGES_PER_PAPER:
                render_type = visual_type or "figure"
                render_path = images_dir / f"page_{page_number:03d}_{render_type}.png"
                page_pix = _render_page_bounded_pixmap(page, max_dim=settings.MAX_IMAGE_DIMENSION)
                saved_w, saved_h = page_pix.width, page_pix.height
                page_pix.save(str(render_path))
                page_pix = None
                page_renders_count += 1

                extracted.append(
                    ExtractedImage(
                        page_number=page_number,
                        image_type=render_type,
                        source_kind="page_render",
                        image_path=render_path,
                        width=saved_w,
                        height=saved_h,
                    )
                )

            page = None
            if (idx + 1) % 5 == 0:
                pymupdf.TOOLS.store_shrink(100)
    finally:
        doc.close()
        pymupdf.TOOLS.store_shrink(100)
        gc.collect()

    return extracted


def extract_pdf_pages(pdf_path: Path, fallback_filename: str) -> Tuple[str, List[PageText]]:
    """Extract per-page text and best-effort paper title from a PDF via PyMuPDF."""
    title, pages, _, _ = _scan_pdf_pages(pdf_path, fallback_filename, min_chars=1)
    return title, pages


def _scan_pdf_pages(
    pdf_path: Path,
    fallback_filename: str,
    min_chars: int = 50,
    enforce_page_limit: bool = False,
) -> Tuple[str, List[PageText], List[int], int]:
    """Scan PDF pages and separate text pages from nearly-empty (scanned) pages."""
    pymupdf = _get_pymupdf()
    settings = get_settings()
    doc = pymupdf.open(str(pdf_path))
    try:
        total_pages = len(doc)
        if enforce_page_limit and total_pages > settings.MAX_PDF_PAGES:
            raise ValueError(
                f"PDF '{fallback_filename}' has {total_pages} pages, exceeding the {settings.MAX_PDF_PAGES}-page limit."
            )

        meta_title = (doc.metadata or {}).get("title") or ""
        meta_title = _clean_text(meta_title)

        pages: List[PageText] = []
        scanned_pages: List[int] = []

        for idx in range(total_pages):
            page = doc[idx]
            raw_text = page.get_text("text") or ""
            page = None
            cleaned = _clean_text(raw_text)
            if len(cleaned) >= min_chars:
                pages.append(PageText(page_number=idx + 1, text=cleaned))
            else:
                scanned_pages.append(idx + 1)
            if (idx + 1) % 10 == 0:
                pymupdf.TOOLS.store_shrink(100)

        title = meta_title
        if not title or title.lower() in {"untitled", "document"} or len(title) < 4:
            if pages:
                first_lines = [ln.strip() for ln in pages[0].text.splitlines() if ln.strip()]
                if first_lines and 6 <= len(first_lines[0]) <= 180:
                    title = first_lines[0]
            if not title:
                title = Path(fallback_filename).stem.replace("_", " ").replace("-", " ").strip()

        return title[:500], pages, scanned_pages, total_pages
    finally:
        doc.close()
        pymupdf.TOOLS.store_shrink(100)


def _format_vision_chunk_content(
    paper_title: str,
    page_number: int,
    chunk_type: str,
    analysis: Dict[str, Any],
) -> str:
    """Format Gemini Vision JSON output into compact, readable text for Chroma embeddings and PostgreSQL."""
    label = "Table" if chunk_type == "table" else "Figure"
    lines = [f"[{label} | {paper_title} | Page {page_number}]"]
    if analysis.get("description"):
        lines.append(f"Description: {analysis['description']}")
    if analysis.get("axis_labels"):
        lines.append(f"Axis Labels: {json.dumps(analysis['axis_labels'], ensure_ascii=False)}")
    if analysis.get("legend"):
        lines.append(f"Legend: {', '.join(str(x) for x in analysis['legend'])}")
    if analysis.get("visible_numbers"):
        num_parts = []
        for item in analysis["visible_numbers"]:
            if isinstance(item, dict):
                lbl = item.get("label") or item.get("name") or ""
                val = item.get("value")
                num_parts.append(f"{lbl}: {val}" if lbl else str(val))
            else:
                num_parts.append(str(item))
        lines.append("Numbers: " + "; ".join(num_parts))
    if analysis.get("table_rows"):
        row_lines = []
        for r in analysis["table_rows"]:
            if isinstance(r, dict):
                row_lines.append(" | ".join(f"{k}={v}" for k, v in r.items() if v is not None))
            elif isinstance(r, list):
                row_lines.append(" | ".join(str(x) for x in r))
            else:
                row_lines.append(str(r))
        lines.append("Table Rows:\n" + "\n".join(row_lines))
    return "\n".join(lines).strip()


def _render_scanned_pages(
    pdf_path: Path,
    paper_id: int,
    page_numbers: List[int],
) -> List[Tuple[int, Path]]:
    """Render scanned/low-text PDF pages to bounded PNG under data/uploads/<paper_id>/images/."""
    pymupdf = _get_pymupdf()
    settings = get_settings()
    images_dir = Path(settings.UPLOAD_DIR) / str(paper_id) / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rendered: List[Tuple[int, Path]] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        for pg in page_numbers:
            if 1 <= pg <= len(doc):
                out_path = images_dir / f"page_{pg:03d}_scanned.png"
                page = doc[pg - 1]
                pix = _render_page_bounded_pixmap(page, max_dim=settings.MAX_IMAGE_DIMENSION)
                pix.save(str(out_path))
                pix = None
                page = None
                rendered.append((pg, out_path))
    finally:
        doc.close()
        pymupdf.TOOLS.store_shrink(100)
        gc.collect()
    return rendered


def _estimate_or_encode_tokens(text: str, tokenizer=None) -> List[int]:
    """Tokenize text using the embedding model's tokenizer when available."""
    if tokenizer is not None:
        return tokenizer.encode(text, add_special_tokens=False)
    # Fallback deterministic word-to-token approximation if tokenizer is unavailable
    return list(range(len(text.split())))


def chunk_pages(
    pages: List[PageText],
    chunk_size_tokens: int = 500,
    overlap_tokens: int = 80,
    use_model_tokenizer: bool = True,
) -> List[TextChunk]:
    """Split page texts into ~500-token chunks with overlap while preserving page numbers."""
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= chunk_size_tokens:
        raise ValueError("overlap_tokens must be >= 0 and < chunk_size_tokens")

    tokenizer = None
    if use_model_tokenizer:
        try:
            tokenizer = get_embedding_model().tokenizer
        except Exception:
            tokenizer = None

    chunks: List[TextChunk] = []
    chunk_index = 0

    for page in pages:
        words = page.text.split()
        if not words:
            continue

        if tokenizer is not None:
            # Build chunks by accumulating words until token count reaches chunk_size_tokens.
            start_word = 0
            while start_word < len(words):
                end_word = start_word
                last_valid_end = start_word + 1
                last_token_count = 0

                # Fast coarse jump then exact boundary trim
                while end_word < len(words):
                    step = max(1, min(32, len(words) - end_word))
                    candidate = " ".join(words[start_word : end_word + step])
                    tok_len = len(tokenizer.encode(candidate, add_special_tokens=False))
                    if tok_len <= chunk_size_tokens:
                        end_word += step
                        last_valid_end = end_word
                        last_token_count = tok_len
                    else:
                        # Fine-grain word-by-word within the last step
                        while end_word < len(words):
                            candidate_one = " ".join(words[start_word : end_word + 1])
                            tok_one = len(tokenizer.encode(candidate_one, add_special_tokens=False))
                            if tok_one <= chunk_size_tokens or end_word == start_word:
                                end_word += 1
                                last_valid_end = end_word
                                last_token_count = tok_one
                            else:
                                break
                        break

                chunk_text = " ".join(words[start_word:last_valid_end]).strip()
                if last_token_count == 0:
                    last_token_count = len(tokenizer.encode(chunk_text, add_special_tokens=False))

                chunks.append(
                    TextChunk(
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        token_count=last_token_count,
                        content=chunk_text,
                    )
                )
                chunk_index += 1

                if last_valid_end >= len(words):
                    break

                # Backtrack enough words to achieve ~overlap_tokens overlap
                overlap_start = last_valid_end
                if overlap_tokens > 0:
                    while overlap_start > start_word + 1:
                        overlap_candidate = " ".join(words[overlap_start - 1 : last_valid_end])
                        if len(tokenizer.encode(overlap_candidate, add_special_tokens=False)) <= overlap_tokens:
                            overlap_start -= 1
                        else:
                            break
                    if overlap_start == last_valid_end:
                        overlap_start = max(start_word + 1, last_valid_end - 1)
                start_word = overlap_start
        else:
            # Approximate ~0.75 words per token
            approx_words = max(20, int(chunk_size_tokens * 0.75))
            approx_overlap = max(0, int(overlap_tokens * 0.75))
            step = max(1, approx_words - approx_overlap)
            for start in range(0, len(words), step):
                slice_words = words[start : start + approx_words]
                if not slice_words:
                    break
                content = " ".join(slice_words)
                chunks.append(
                    TextChunk(
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        token_count=int(len(slice_words) / 0.75),
                        content=content,
                    )
                )
                chunk_index += 1
                if start + approx_words >= len(words):
                    break

    return chunks


def ingest_pdf_from_path(
    db: Session,
    project: Project,
    filename: str,
    saved_path: Path,
    chunk_size_tokens: Optional[int] = None,
    overlap_tokens: Optional[int] = None,
    run_vision: bool = False,
) -> Tuple[Paper, int]:
    """Save and parse PDF text into Chroma + PostgreSQL immediately with extraction_status='uploaded'."""
    settings = get_settings()
    c_size = chunk_size_tokens or settings.CHUNK_SIZE_TOKENS
    c_overlap = overlap_tokens if overlap_tokens is not None else settings.CHUNK_OVERLAP_TOKENS
    safe_name = Path(filename).name or "paper.pdf"

    # Prevent duplicate papers/chunks/vectors when re-ingesting the same filename into a workspace
    existing_paper = (
        db.query(Paper)
        .filter(Paper.project_id == project.id, Paper.filename == safe_name)
        .first()
    )
    if existing_paper is not None:
        delete_paper_artifacts(project, existing_paper, db=db)
        db.delete(existing_paper)
        db.flush()

    with memory_trace(f"ingest_pdf:{safe_name}"):
        try:
            title, text_pages, scanned_pages, total_pages = _scan_pdf_pages(
                saved_path,
                safe_name,
                min_chars=settings.SCANNED_PAGE_MIN_CHARS,
                enforce_page_limit=True,
            )
        except Exception as exc:
            saved_path.unlink(missing_ok=True)
            raise ValueError(f"Failed to parse PDF '{safe_name}': {exc}") from exc

        paper = Paper(
            project_id=project.id,
            title=title,
            filename=safe_name,
            file_path=str(saved_path),
            page_count=max(total_pages, 1),
            status="uploaded",
            extraction_status="uploaded",
            extraction_error=None,
            vision_status="disabled" if not settings.VISION_ENABLED else ("queued" if run_vision else "deferred"),
            scanned_pages_count=len(scanned_pages),
        )
        db.add(paper)
        db.flush()  # Assign paper.id
        logger.info("[upload] text parsed paper_id=%d pages=%d scanned=%d", paper.id, paper.page_count, len(scanned_pages))

        # Phase 1: Scanned-page OCR only when explicitly requested (upload stays decoupled from LLM calls)
        scanned_image_by_page: Dict[int, Path] = {}
        scanned_ocr_pages: List[PageText] = []
        if run_vision and scanned_pages and settings.VISION_ENABLED:
            try:
                rendered_scans = _render_scanned_pages(
                    saved_path, paper.id, scanned_pages[: settings.MAX_IMAGES_PER_PAPER]
                )
                for idx, (pg_num, scan_img_path) in enumerate(rendered_scans, start=1):
                    paper.vision_status = f"processing scanned page {idx}/{len(rendered_scans)}"
                    db.commit()
                    ocr_text, was_cached = cached_ocr_scanned_page(db, image_path=scan_img_path)
                    if ocr_text:
                        scanned_ocr_pages.append(PageText(page_number=pg_num, text=ocr_text))
                        scanned_image_by_page[pg_num] = scan_img_path
                    else:
                        # Remove temporary PNG for blank/unreadable scanned pages immediately
                        scan_img_path.unlink(missing_ok=True)
                    if not was_cached and idx < len(rendered_scans):
                        time.sleep(0.4)
            except LLMConfigurationError:
                paper.vision_status = "vision skipped (API key missing)"
            except Exception as exc:
                logger.warning("Scanned-page Vision OCR failed for %s: %s", safe_name, exc)

        all_pages = sorted(text_pages + scanned_ocr_pages, key=lambda p: p.page_number)
        del text_pages, scanned_ocr_pages
        if not all_pages:
            saved_path.unlink(missing_ok=True)
            shutil.rmtree(Path(settings.UPLOAD_DIR) / str(paper.id), ignore_errors=True)
            db.delete(paper)
            db.commit()
            raise ValueError(f"PDF '{safe_name}' has no readable text.")

        # Phase 2: Extract bounded images / run Gemini Vision only when run_vision=True (upload skips LLM calls)
        vision_records: List[Dict[str, Any]] = []
        if run_vision:
            extracted_images = extract_images_from_pdf(saved_path, paper.id)
            paper.images_count = len(extracted_images)
        else:
            extracted_images = []
            paper.images_count = 0

        if not run_vision:
            paper.vision_status = "disabled" if not settings.VISION_ENABLED else "deferred"
        elif not settings.VISION_ENABLED:
            paper.vision_status = "disabled"
            for img in extracted_images:
                img.image_path.unlink(missing_ok=True)
            del extracted_images
        elif extracted_images:
            prioritized = sorted(
                extracted_images,
                key=lambda img: (0 if img.source_kind == "page_render" else 1, img.page_number),
            )
            selected_images = prioritized[: settings.MAX_IMAGES_PER_PAPER]
            # Delete unreferenced extracted temporary PNGs beyond MAX_IMAGES_PER_PAPER immediately
            for dropped in prioritized[settings.MAX_IMAGES_PER_PAPER :]:
                dropped.image_path.unlink(missing_ok=True)
            del extracted_images, prioritized

            total_imgs = len(selected_images)
            try:
                for idx, img in enumerate(selected_images, start=1):
                    paper.vision_status = f"processing images {idx}/{total_imgs}"
                    db.commit()
                    analysis, was_cached = cached_analyze_image(
                        db,
                        image_path=img.image_path,
                        image_type=img.image_type,
                    )
                    if not analysis.get("empty"):
                        v_type = analysis.get("type") if analysis.get("type") in {"figure", "table"} else img.image_type
                        content_text = _format_vision_chunk_content(paper.title, img.page_number, v_type, analysis)
                        vision_records.append(
                            {
                                "page_number": img.page_number,
                                "chunk_type": v_type,
                                "image_path": str(img.image_path),
                                "vision_json": analysis,
                                "content": content_text,
                                "token_count": max(1, len(content_text.split())),
                            }
                        )
                    else:
                        # Remove temporary PNG if Vision found no readable figure/table content
                        img.image_path.unlink(missing_ok=True)
                    if not was_cached and idx < total_imgs:
                        time.sleep(0.4)

                paper.vision_status = (
                    f"completed ({len(vision_records)}/{total_imgs} images)"
                    if vision_records
                    else "no readable text"
                )
            except LLMConfigurationError:
                paper.vision_status = "vision skipped (API key missing)"
                for img in selected_images:
                    if str(img.image_path) not in {v["image_path"] for v in vision_records}:
                        img.image_path.unlink(missing_ok=True)
            except Exception as exc:
                logger.warning("Vision processing failed for %s: %s", safe_name, exc)
                paper.vision_status = "vision failed"
                for img in selected_images:
                    if str(img.image_path) not in {v["image_path"] for v in vision_records}:
                        img.image_path.unlink(missing_ok=True)
        elif scanned_image_by_page:
            paper.vision_status = f"completed ({len(scanned_image_by_page)} scanned page(s))"
        else:
            paper.vision_status = "no images found"

        trim_memory()

        # Phase 3: Load embedding model, chunk pages, and stream embed + Chroma insertion in small batches
        try:
            model = get_embedding_model()
            tokenizer = getattr(model, "tokenizer", None)

            text_chunks = chunk_pages(all_pages, chunk_size_tokens=c_size, overlap_tokens=c_overlap)
            del all_pages
            if not text_chunks:
                raise ValueError(f"PDF '{safe_name}' produced zero text chunks.")
        except Exception:
            saved_path.unlink(missing_ok=True)
            shutil.rmtree(Path(settings.UPLOAD_DIR) / str(paper.id), ignore_errors=True)
            db.delete(paper)
            db.commit()
            raise

        for v in vision_records:
            v["token_count"] = max(1, len(_estimate_or_encode_tokens(v["content"], tokenizer=tokenizer)))

        chroma_ids: List[str] = []
        all_contents: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        db_chunks: List[Chunk] = []

        for c in text_chunks:
            scan_img = scanned_image_by_page.get(c.page_number)
            c_type = "scanned_page" if scan_img is not None else "text"
            cid = f"proj{project.id}_paper{paper.id}_chunk{c.chunk_index}"
            chroma_ids.append(cid)
            all_contents.append(c.content)
            meta: Dict[str, Any] = {
                "project_id": project.id,
                "paper_id": paper.id,
                "paper_title": paper.title,
                "page": c.page_number,
                "page_number": c.page_number,
                "type": c_type,
                "chunk_index": c.chunk_index,
            }
            if scan_img is not None:
                meta["image_path"] = str(scan_img)
            metadatas.append(meta)
            db_chunks.append(
                Chunk(
                    paper_id=paper.id,
                    project_id=project.id,
                    chunk_index=c.chunk_index,
                    page_number=c.page_number,
                    token_count=c.token_count,
                    content=c.content,
                    chroma_id=cid,
                    chunk_type=c_type,
                    image_path=str(scan_img) if scan_img is not None else None,
                )
            )

        next_chunk_index = (max(c.chunk_index for c in text_chunks) + 1) if text_chunks else 0
        del text_chunks
        for v_idx, v in enumerate(vision_records):
            c_idx = next_chunk_index + v_idx
            cid = f"proj{project.id}_paper{paper.id}_vision_{v_idx}"
            chroma_ids.append(cid)
            all_contents.append(v["content"])
            metadatas.append(
                {
                    "project_id": project.id,
                    "paper_id": paper.id,
                    "paper_title": paper.title,
                    "page": v["page_number"],
                    "page_number": v["page_number"],
                    "type": v["chunk_type"],
                    "image_path": v["image_path"],
                    "chunk_index": c_idx,
                }
            )
            db_chunks.append(
                Chunk(
                    paper_id=paper.id,
                    project_id=project.id,
                    chunk_index=c_idx,
                    page_number=v["page_number"],
                    token_count=v["token_count"],
                    content=v["content"],
                    chroma_id=cid,
                    chunk_type=v["chunk_type"],
                    image_path=v["image_path"],
                    vision_json=v["vision_json"],
                )
            )
        del vision_records

        # Stream embeddings and Chroma writes per small batch so full embedding matrix is never held in RAM
        collection = get_project_collection(project.chroma_collection)
        for start in range(0, len(chroma_ids), CHROMA_ADD_BATCH_SIZE):
            end = start + CHROMA_ADD_BATCH_SIZE
            batch_texts = all_contents[start:end]
            batch_embeddings = model.encode(
                batch_texts,
                batch_size=EMBED_BATCH_SIZE,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()
            collection.add(
                ids=chroma_ids[start:end],
                embeddings=batch_embeddings,
                documents=batch_texts,
                metadatas=metadatas[start:end],
            )
            del batch_embeddings
        del all_contents, metadatas
        trim_memory()

        try:
            db.add_all(db_chunks)
            chunk_total = len(db_chunks)
            paper.status = "uploaded"
            paper.extraction_status = "uploaded"
            paper.extraction_error = None
            db.commit()
            db.refresh(paper)
            logger.info("[upload] DB write complete paper_id=%d chunks=%d", paper.id, chunk_total)
        except Exception:
            try:
                collection.delete(ids=chroma_ids)
            except Exception:
                pass
            db.rollback()
            saved_path.unlink(missing_ok=True)
            shutil.rmtree(Path(settings.UPLOAD_DIR) / str(paper.id), ignore_errors=True)
            raise

        return paper, chunk_total


def ingest_pdf_file(
    db: Session,
    project: Project,
    filename: str,
    file_bytes: bytes,
    chunk_size_tokens: Optional[int] = None,
    overlap_tokens: Optional[int] = None,
    run_vision: bool = False,
) -> Tuple[Paper, int]:
    """Save PDF bytes to disk, release buffer, and run memory-bounded ingestion."""
    settings = get_settings()
    max_bytes = settings.MAX_PDF_SIZE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise ValueError(
            f"PDF '{filename}' ({len(file_bytes) / (1024 * 1024):.1f} MB) exceeds the {settings.MAX_PDF_SIZE_MB} MB upload limit."
        )

    project_upload_dir = Path(settings.UPLOAD_DIR) / f"project_{project.id}"
    project_upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name or "paper.pdf"
    saved_path = project_upload_dir / f"{uuid.uuid4().hex[:10]}_{safe_name}"
    saved_path.write_bytes(file_bytes)
    del file_bytes

    return ingest_pdf_from_path(
        db=db,
        project=project,
        filename=safe_name,
        saved_path=saved_path,
        chunk_size_tokens=chunk_size_tokens,
        overlap_tokens=overlap_tokens,
        run_vision=run_vision,
    )


def delete_paper_artifacts(project: Project, paper: Paper, db: Optional[Session] = None) -> None:
    """Remove paper vectors from Chroma and delete the stored PDF file without hydrating full chunk blobs."""
    if db is not None:
        chroma_ids = [
            row[0]
            for row in db.query(Chunk.chroma_id).filter(Chunk.paper_id == paper.id).all()
            if row[0]
        ]
    else:
        chroma_ids = [c.chroma_id for c in paper.chunks]
    if chroma_ids:
        try:
            collection = get_project_collection(project.chroma_collection)
            collection.delete(ids=chroma_ids)
        except Exception:
            pass
    try:
        Path(paper.file_path).unlink(missing_ok=True)
    except Exception:
        pass
    try:
        settings = get_settings()
        shutil.rmtree(Path(settings.UPLOAD_DIR) / str(paper.id), ignore_errors=True)
    except Exception:
        pass


def delete_project_vectors(project: Project, db: Optional[Session] = None) -> None:
    """Delete a project's Chroma collection and all uploaded PDFs/images from disk/tmpfs."""
    try:
        client = get_chroma_client()
        client.delete_collection(name=project.chroma_collection)
    except Exception:
        pass
    settings = get_settings()
    upload_root = Path(settings.UPLOAD_DIR)
    if db is not None:
        paper_rows = db.query(Paper.id, Paper.file_path).filter(Paper.project_id == project.id).all()
        for pid, fpath in paper_rows:
            if fpath:
                try:
                    Path(fpath).unlink(missing_ok=True)
                except Exception:
                    pass
            shutil.rmtree(upload_root / str(pid), ignore_errors=True)
    shutil.rmtree(upload_root / f"project_{project.id}", ignore_errors=True)
