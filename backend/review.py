"""Structured Literature Review draft generator (cached via Gemini) with Markdown export."""

from typing import List

from pydantic import BaseModel
from sqlalchemy.orm import Session, joinedload

from backend.contradictions import list_project_contradictions
from backend.gaps import list_project_gaps
from backend.llm import cached_generate_text
from backend.models import Paper, Project

REVIEW_SYSTEM_INSTRUCTION = (
    "You are an academic research synthesizer writing a rigorous, structured literature review draft "
    "strictly from extracted paper metadata, claims, evidence scores, contradictions, and research gaps. "
    "Cite every paper inline as [Paper Title, p. X] when referencing specific claims or limitations. "
    "Output clean, well-structured Markdown."
)


class LiteratureReviewResponse(BaseModel):
    project_id: int
    project_name: str
    paper_count: int
    gap_count: int
    contradiction_count: int
    markdown: str
    cached: bool = False


def generate_literature_review(db: Session, project: Project) -> LiteratureReviewResponse:
    """Synthesize an exportable Markdown literature review from extracted project data."""
    papers: List[Paper] = (
        db.query(Paper)
        .options(
            joinedload(Paper.extraction),
            joinedload(Paper.metrics),
            joinedload(Paper.claims),
            joinedload(Paper.limitations),
        )
        .filter(Paper.project_id == project.id)
        .order_by(Paper.id.asc())
        .all()
    )

    if not papers:
        return LiteratureReviewResponse(
            project_id=project.id,
            project_name=project.name,
            paper_count=0,
            gap_count=0,
            contradiction_count=0,
            markdown="# Literature Review\n\nNo papers have been uploaded to this workspace yet.",
            cached=False,
        )

    gaps_data = list_project_gaps(db, project.id)
    contradictions_data = list_project_contradictions(db, project.id)

    paper_sections: List[str] = []
    for p in papers:
        ext = p.extraction
        metrics_str = ", ".join(
            f"{m.name}={m.raw_value}{(' ' + m.unit) if m.unit else ''} (p.{m.page_number or '?'})"
            for m in p.metrics[:6]
        ) or "None"
        claims_str = "\n  ".join(
            f"- [{p.title}, p. {c.page_number or '?'}]: {c.claim_text}"
            for c in p.claims[:5]
        ) or "- None extracted"
        lims_str = "\n  ".join(
            f"- [{p.title}, p. {lim.page_number or '?'}]: {lim.limitation_text}"
            for lim in p.limitations[:5]
        ) or "- None extracted"

        paper_sections.append(
            f"### {p.title}\n"
            f"- Type: {p.paper_type} | Evidence Score: {p.evidence_score if p.evidence_score is not None else 'N/A'}/100\n"
            f"- Task: {ext.task if ext else 'Not extracted'}\n"
            f"- Method: {ext.method if ext else 'Not extracted'}\n"
            f"- Dataset: {ext.dataset if ext else 'N/A'} (Size: {ext.dataset_size if ext else 'unknown'})\n"
            f"- Real-World Tested: {ext.real_world_tested if ext else False} | Code Available: {ext.code_available if ext else False}\n"
            f"- Metrics: {metrics_str}\n"
            f"- Key Claims:\n  {claims_str}\n"
            f"- Limitations:\n  {lims_str}"
        )

    gaps_str = "\n".join(
        f"- Gap #{g.cluster_id} ({g.paper_count} papers): {g.gap_statement} -> Direction: {g.suggested_direction}"
        for g in gaps_data.gaps
    ) or "None detected yet."

    contradictions_str = "\n".join(
        f"- [{c.label.upper()}] {c.claim_a.paper_title} (p.{c.claim_a.page_number or '?'}) vs "
        f"{c.claim_b.paper_title} (p.{c.claim_b.page_number or '?'}): {c.explanation}"
        for c in contradictions_data.contradictions
    ) or "No cross-paper contradictions detected."

    prompt = (
        f"Project Workspace: {project.name}\n"
        f"Description: {project.description or 'Research literature audit'}\n"
        f"Total Papers: {len(papers)}\n\n"
        "Extracted Paper Evidence:\n"
        + "\n\n".join(paper_sections)
        + "\n\nDetected Cross-Paper Contradictions:\n"
        + contradictions_str
        + "\n\nDetected Research Gaps:\n"
        + gaps_str
        + "\n\nWrite a cohesive, publication-style Markdown Literature Review Draft with these exact sections:\n"
        f"# Literature Review: {project.name}\n"
        "## 1. Executive Summary & Scope\n"
        "## 2. Taxonomy of Methods & Study Types\n"
        "## 3. Datasets, Benchmarks & Key Empirical Findings\n"
        "## 4. Evidence Strength & Cross-Paper Consistency\n"
        "## 5. Synthesized Research Gaps & Future Directions\n"
        "Cite papers inline as [Paper Title, p. X]. Do not invent numbers not present above."
    )

    markdown_text, cached = cached_generate_text(
        db,
        purpose=f"literature_review_v1_proj_{project.id}",
        prompt=prompt,
        system_instruction=REVIEW_SYSTEM_INSTRUCTION,
        temperature=0.2,
    )

    return LiteratureReviewResponse(
        project_id=project.id,
        project_name=project.name,
        paper_count=len(papers),
        gap_count=len(gaps_data.gaps),
        contradiction_count=contradictions_data.disagreements_count,
        markdown=markdown_text,
        cached=cached,
    )
