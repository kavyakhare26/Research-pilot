"""Structured per-paper extraction via Gemini -> Pydantic validation (with 1 retry & caching)."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session

from backend.ingest import extract_pdf_pages
from backend.llm import cached_generate_json
from backend.models import (
    Chunk,
    Claim,
    Extraction,
    Limitation,
    Metric,
    Paper,
    PaperExtractionPayload,
    PaperExtractionResponse,
)

EXTRACTION_SYSTEM_INSTRUCTION = (
    "You are an expert scientific literature extraction engine. "
    "Extract structured metadata strictly from the provided research paper text. "
    "Do not invent metrics, datasets, claims, or page numbers. "
    "Return ONLY valid JSON matching the requested schema."
)


def _build_page_annotated_text(db: Session, paper: Paper, max_chars: int = 85000) -> str:
    """Build [Page X] annotated text combining PDF body text with figure/table vision chunks."""
    by_page_text: dict[int, list[str]] = defaultdict(list)

    pdf_path = Path(paper.file_path)
    if pdf_path.exists():
        try:
            _, pages = extract_pdf_pages(pdf_path, paper.filename)
            for p in pages:
                by_page_text[p.page_number].append(p.text)
        except Exception:
            pass

    chunks = (
        db.query(Chunk.page_number, Chunk.chunk_type, Chunk.content)
        .filter(Chunk.paper_id == paper.id)
        .order_by(Chunk.page_number.asc(), Chunk.chunk_index.asc())
        .all()
    )
    if not by_page_text:
        for pg_num, c_type, content in chunks:
            if c_type in {"text", "scanned_page"}:
                by_page_text[pg_num].append(content)

    # Append figure/table vision extractions per page so structured extraction captures chart & table numbers
    vision_by_page: dict[int, list[str]] = defaultdict(list)
    for pg_num, c_type, content in chunks:
        if c_type in {"figure", "table"}:
            label = "Table" if c_type == "table" else "Figure"
            vision_by_page[pg_num].append(f"[Page {pg_num} - {label} (Vision)]\n{content}")
        elif c_type == "scanned_page" and not by_page_text.get(pg_num):
            by_page_text[pg_num].append(content)

    all_pages = sorted(set(by_page_text.keys()) | set(vision_by_page.keys()))
    sections: list[str] = []
    acc_chars = 0
    for pg in all_pages:
        parts: list[str] = []
        if by_page_text.get(pg):
            parts.append(f"[Page {pg}]\n" + "\n".join(by_page_text[pg]))
        if vision_by_page.get(pg):
            parts.extend(vision_by_page[pg])
        if parts:
            block = "\n\n".join(parts)
            sections.append(block)
            acc_chars += len(block) + 2
            if acc_chars >= max_chars:
                break

    return "\n\n".join(sections)[:max_chars]


def _apply_vision_source_tags(db: Session, paper: Paper, payload: PaperExtractionPayload) -> None:
    """Ensure metrics/claims coming solely from vision chunks are marked source_type='vision'."""
    vision_chunks = (
        db.query(Chunk)
        .filter(Chunk.paper_id == paper.id, Chunk.chunk_type.in_(["figure", "table"]))
        .all()
    )
    if not vision_chunks:
        return

    text_chunks = (
        db.query(Chunk)
        .filter(Chunk.paper_id == paper.id, Chunk.chunk_type.in_(["text", "scanned_page"]))
        .all()
    )
    vision_text_by_page: dict[int, str] = defaultdict(str)
    for ch in vision_chunks:
        vision_text_by_page[ch.page_number] += "\n" + ch.content.lower()

    body_text_by_page: dict[int, str] = defaultdict(str)
    for ch in text_chunks:
        body_text_by_page[ch.page_number] += "\n" + ch.content.lower()

    def _from_vision(page_num: Optional[int], num_val: Optional[float], raw_val: Optional[str]) -> bool:
        if page_num is None or page_num not in vision_text_by_page:
            return False
        v_txt = vision_text_by_page[page_num]
        b_txt = body_text_by_page.get(page_num, "")
        candidates = []
        if raw_val:
            candidates.append(str(raw_val).strip().lower())
        if num_val is not None:
            candidates.append(f"{num_val:g}".lower())
        for token in candidates:
            if token and token in v_txt and token not in b_txt:
                return True
        return False

    for m in payload.metrics:
        if m.source_type != "vision" and _from_vision(m.page_number, m.value, m.raw_value):
            m.source_type = "vision"

    for c in payload.claims:
        if c.source_type != "vision" and _from_vision(c.page_number, c.metric_value, str(c.metric_value) if c.metric_value is not None else None):
            c.source_type = "vision"


def extract_paper_structured(
    db: Session,
    paper: Paper,
    force: bool = False,
) -> PaperExtractionResponse:
    """Run (or load cached) structured extraction for a single paper and persist normalized rows."""
    if not force and paper.extraction is not None:
        payload = PaperExtractionPayload.model_validate(paper.extraction.raw_json)
        return PaperExtractionResponse(
            paper_id=paper.id,
            paper_title=paper.title,
            extraction=payload,
            cached=True,
            retried=False,
        )

    paper_text = _build_page_annotated_text(db, paper)
    if not paper_text.strip():
        raise ValueError(f"No text available to extract for paper '{paper.title}'")

    schema_json = json.dumps(PaperExtractionPayload.model_json_schema(), indent=2)
    prompt = (
        f"Paper Title: {paper.title}\n"
        f"Total Pages: {paper.page_count}\n\n"
        "Extract the following fields from the paper text below:\n"
        "- paper_type: classify strictly as one of 'empirical' (proposes/evaluates a method with experiments), 'benchmark' (introduces a dataset/benchmark), 'review' (survey/literature review/position paper), or 'theory' (theoretical/formal analysis)\n"
        "- task: primary research task or problem addressed\n"
        "- method: proposed model, algorithm, or approach (for review papers, summarize the scope e.g. 'Survey of detection methods')\n"
        "- dataset: dataset(s) used for evaluation (comma-separated if multiple; for review/theory papers without a primary dataset, write 'N/A (review)' or 'N/A')\n"
        "- dataset_size: human-readable dataset size (e.g. '50,000 images', or 'unknown' / 'N/A')\n"
        "- dataset_size_num: integer count of samples/records if stated, else null\n"
        "- metrics: list of reported quantitative metrics with {name, raw_value, value (float or null), unit (e.g. '%', 'F1', 'AUROC', 'ms'), dataset, page_number, source_type ('vision' if read from a [Page X - Figure/Table (Vision)] section, else 'text')}. IMPORTANT: For 'review' papers, treat as context papers—do NOT force metric extraction (leave metrics as [] unless the paper reports its own primary benchmark comparison).\n"
        "- limitations: list of stated limitations, open challenges, or weaknesses with {limitation_text, page_number}. For 'review' papers, capture all stated research challenges here.\n"
        "- claims: list of key empirical or methodological claims (e.g. 'Model X achieves 96% accuracy on dataset Y') with {claim_text, task, dataset, method, metric_name, metric_value (float or null), unit, page_number (required int >= 1), source_type ('vision' if from a Figure/Table (Vision) section, else 'text')}\n"
        "- real_world_tested: true if evaluated on real-world/clinical/production/field deployment data outside synthetic benchmarks, else false\n"
        "- code_available: true if source code/GitHub/repo URL or open-source release is mentioned, else false\n\n"
        f"JSON Schema:\n{schema_json}\n\n"
        f"Paper Text:\n{paper_text}"
    )

    payload, cached, retried = cached_generate_json(
        db,
        purpose="extract_paper_v3_vision",
        prompt=prompt,
        schema_cls=PaperExtractionPayload,
        system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
        temperature=0.0,
    )

    _apply_vision_source_tags(db, paper, payload)

    # Treat review papers as context papers: do not force metric extraction if empty/placeholder
    if payload.paper_type == "review" and payload.metrics:
        # Keep only metrics that have concrete numeric values; drop vague placeholders
        payload.metrics = [m for m in payload.metrics if m.value is not None]

    # Replace any prior extraction rows for idempotency
    if paper.extraction is not None:
        db.delete(paper.extraction)
    db.query(Metric).filter(Metric.paper_id == paper.id).delete()
    db.query(Claim).filter(Claim.paper_id == paper.id).delete()
    db.query(Limitation).filter(Limitation.paper_id == paper.id).delete()
    db.flush()

    extraction_row = Extraction(
        paper_id=paper.id,
        project_id=paper.project_id,
        paper_type=payload.paper_type,
        task=payload.task,
        method=payload.method,
        dataset=payload.dataset,
        dataset_size=payload.dataset_size,
        dataset_size_num=payload.dataset_size_num,
        real_world_tested=payload.real_world_tested,
        code_available=payload.code_available,
        raw_json=payload.model_dump(),
    )
    db.add(extraction_row)

    for m in payload.metrics:
        db.add(
            Metric(
                paper_id=paper.id,
                project_id=paper.project_id,
                name=m.name[:255],
                value=m.value,
                raw_value=m.raw_value[:255],
                unit=m.unit[:64] if m.unit else None,
                dataset=(m.dataset or payload.dataset)[:255] if (m.dataset or payload.dataset) else None,
                page_number=m.page_number,
                source_type=m.source_type,
            )
        )

    for c in payload.claims:
        db.add(
            Claim(
                paper_id=paper.id,
                project_id=paper.project_id,
                claim_text=c.claim_text,
                task=(c.task or payload.task)[:500] if (c.task or payload.task) else None,
                dataset=(c.dataset or payload.dataset)[:500] if (c.dataset or payload.dataset) else None,
                method=(c.method or payload.method)[:500] if (c.method or payload.method) else None,
                metric_name=c.metric_name[:255] if c.metric_name else None,
                metric_value=c.metric_value,
                unit=c.unit[:64] if c.unit else None,
                page_number=c.page_number,
                source_type=c.source_type,
            )
        )

    for lim in payload.limitations:
        db.add(
            Limitation(
                paper_id=paper.id,
                project_id=paper.project_id,
                limitation_text=lim.limitation_text,
                page_number=lim.page_number,
            )
        )

    paper.paper_type = payload.paper_type
    paper.status = "extracted"
    db.commit()

    return PaperExtractionResponse(
        paper_id=paper.id,
        paper_title=paper.title,
        extraction=payload,
        cached=cached,
        retried=retried,
    )
