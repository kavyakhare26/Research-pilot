"""Transparent Evidence Strength Score (0-100) for papers and claims."""

import re
from typing import List, Optional, Set

from pydantic import BaseModel
from sqlalchemy.orm import Session, joinedload

from backend.models import Paper


class EvidenceReason(BaseModel):
    criterion: str
    points: int
    max_points: int
    reason: str


class ClaimEvidenceItem(BaseModel):
    claim_id: int
    claim_text: str
    page_number: Optional[int] = None
    score: int
    tier: str


class PaperEvidenceScoreResponse(BaseModel):
    paper_id: int
    paper_title: str
    paper_type: str
    score: int
    tier: str
    dataset_count: int
    dataset_size: Optional[str] = None
    real_world_tested: bool = False
    code_available: bool = False
    reasons: List[EvidenceReason]
    claims: List[ClaimEvidenceItem] = []


class ProjectEvidenceResponse(BaseModel):
    project_id: int
    average_score: float
    formula_description: str
    papers: List[PaperEvidenceScoreResponse]


FORMULA_DESCRIPTION = (
    "Evidence Score (0-100) = Dataset Size (max 35) + Real-World Tested (25) "
    "+ Code Available (20) + Multiple Datasets (max 20)."
)


def _split_datasets(raw: Optional[str]) -> Set[str]:
    if not raw:
        return set()
    tokens = re.split(r"[,;/]|\band\b", raw, flags=re.IGNORECASE)
    ignored = {"", "n/a", "n/a (review)", "none", "unknown", "na"}
    cleaned = {t.strip().lower() for t in tokens if t.strip() and t.strip().lower() not in ignored}
    return cleaned


def _score_tier(score: int) -> str:
    if score >= 75:
        return "Strong"
    if score >= 45:
        return "Moderate"
    return "Weak"


def score_single_paper(paper: Paper) -> PaperEvidenceScoreResponse:
    """Compute a deterministic, transparent 0-100 evidence score for an extracted paper."""
    ext = paper.extraction
    if ext is None:
        reasons = [
            EvidenceReason(
                criterion="Extraction Status",
                points=0,
                max_points=100,
                reason="Paper has not been structured-extracted yet.",
            )
        ]
        return PaperEvidenceScoreResponse(
            paper_id=paper.id,
            paper_title=paper.title,
            paper_type=paper.paper_type,
            score=0,
            tier="Weak",
            dataset_count=0,
            reasons=reasons,
            claims=[],
        )

    reasons: List[EvidenceReason] = []

    # 1. Dataset size (max 35 pts)
    ds_num = ext.dataset_size_num
    ds_label = ext.dataset_size or (f"{ds_num:,}" if ds_num is not None else "unknown")
    if ds_num is not None and ds_num >= 100_000:
        ds_pts = 35
        ds_reason = f"Large dataset ({ds_label} samples >= 100k)"
    elif ds_num is not None and ds_num >= 10_000:
        ds_pts = 25
        ds_reason = f"Medium-large dataset ({ds_label} samples >= 10k)"
    elif ds_num is not None and ds_num >= 1_000:
        ds_pts = 15
        ds_reason = f"Moderate dataset ({ds_label} samples >= 1k)"
    elif ds_num is not None and ds_num > 0:
        ds_pts = 8
        ds_reason = f"Small dataset ({ds_label} samples < 1k)"
    else:
        ds_pts = 0
        ds_reason = f"Dataset size not numerically quantified ({ds_label})"
    reasons.append(EvidenceReason(criterion="Dataset Size", points=ds_pts, max_points=35, reason=ds_reason))

    # 2. Real-world tested (max 25 pts)
    rw_pts = 25 if ext.real_world_tested else 0
    rw_reason = (
        "Evaluated on real-world / field deployment data"
        if ext.real_world_tested
        else "No real-world or production evaluation reported"
    )
    reasons.append(EvidenceReason(criterion="Real-World Tested", points=rw_pts, max_points=25, reason=rw_reason))

    # 3. Code available (max 20 pts)
    code_pts = 20 if ext.code_available else 0
    code_reason = (
        "Public code / repository URL provided"
        if ext.code_available
        else "No public source code link reported"
    )
    reasons.append(EvidenceReason(criterion="Code Available", points=code_pts, max_points=20, reason=code_reason))

    # 4. Multiple datasets (max 20 pts)
    datasets = _split_datasets(ext.dataset)
    for m in paper.metrics:
        datasets |= _split_datasets(m.dataset)
    for c in paper.claims:
        datasets |= _split_datasets(c.dataset)
    ds_count = len(datasets)

    if ds_count >= 3:
        multi_pts = 20
        multi_reason = f"Evaluated across {ds_count} distinct datasets"
    elif ds_count == 2:
        multi_pts = 12
        multi_reason = "Evaluated across 2 distinct datasets"
    elif ds_count == 1:
        multi_pts = 5
        multi_reason = "Evaluated on a single dataset"
    else:
        multi_pts = 0
        multi_reason = (
            "Context/review paper without primary benchmark datasets"
            if paper.paper_type == "review"
            else "No benchmark datasets identified"
        )
    reasons.append(EvidenceReason(criterion="Multiple Datasets", points=multi_pts, max_points=20, reason=multi_reason))

    total_score = ds_pts + rw_pts + code_pts + multi_pts
    tier = _score_tier(total_score)

    claim_items = [
        ClaimEvidenceItem(
            claim_id=c.id,
            claim_text=c.claim_text,
            page_number=c.page_number,
            score=total_score,
            tier=tier,
        )
        for c in paper.claims
    ]

    return PaperEvidenceScoreResponse(
        paper_id=paper.id,
        paper_title=paper.title,
        paper_type=paper.paper_type,
        score=total_score,
        tier=tier,
        dataset_count=ds_count,
        dataset_size=ext.dataset_size,
        real_world_tested=ext.real_world_tested,
        code_available=ext.code_available,
        reasons=reasons,
        claims=claim_items,
    )


def compute_project_evidence_scores(db: Session, project_id: int, persist: bool = True) -> ProjectEvidenceResponse:
    """Compute (and optionally save) evidence strength scores for every paper in a project."""
    papers = (
        db.query(Paper)
        .options(
            joinedload(Paper.extraction),
            joinedload(Paper.metrics),
            joinedload(Paper.claims),
        )
        .filter(Paper.project_id == project_id)
        .order_by(Paper.id.asc())
        .all()
    )

    scored: List[PaperEvidenceScoreResponse] = []
    for paper in papers:
        res = score_single_paper(paper)
        if persist and paper.extraction is not None:
            paper.evidence_score = float(res.score)
            paper.evidence_reasons = [r.model_dump() for r in res.reasons]
        scored.append(res)

    if persist:
        db.commit()

    extracted_scores = [p.score for p in scored if p.reasons and p.reasons[0].criterion != "Extraction Status"]
    avg_score = round(sum(extracted_scores) / len(extracted_scores), 1) if extracted_scores else 0.0

    return ProjectEvidenceResponse(
        project_id=project_id,
        average_score=avg_score,
        formula_description=FORMULA_DESCRIPTION,
        papers=scored,
    )
