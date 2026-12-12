"""Contradiction detection: groups claims by task+dataset, flags numeric diffs, labels via Gemini."""

import json
import re
from collections import defaultdict
from itertools import combinations
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.llm import cached_generate_json
from backend.models import Chunk, Claim, Contradiction, Paper

CONTRADICTION_SYSTEM_INSTRUCTION = (
    "You are a scientific claim verification assistant. "
    "Given two claims from different research papers addressing the same task and dataset, "
    "classify their relationship strictly as 'agree', 'disagree', or 'unrelated', "
    "and provide a concise one-line explanation. Return ONLY valid JSON."
)


class ContradictionLabelPayload(BaseModel):
    label: Literal["agree", "disagree", "unrelated"]
    explanation: str = Field(..., min_length=3, max_length=400)


class ContradictionClaimSide(BaseModel):
    claim_id: int
    paper_id: int
    paper_title: str
    page_number: Optional[int] = None
    chunk_id: Optional[int] = None
    claim_text: str
    method: Optional[str] = None
    metric_name: Optional[str] = None
    metric_value: Optional[float] = None
    unit: Optional[str] = None


class ContradictionItemResponse(BaseModel):
    id: int
    task: Optional[str] = None
    dataset: Optional[str] = None
    metric_name: Optional[str] = None
    metric_diff: Optional[float] = None
    numeric_conflict_flagged: bool = False
    label: Literal["agree", "disagree", "unrelated"]
    explanation: str
    claim_a: ContradictionClaimSide
    claim_b: ContradictionClaimSide


class ContradictionRunResponse(BaseModel):
    project_id: int
    threshold: float
    pairs_evaluated: int
    disagreements_count: int
    contradictions: List[ContradictionItemResponse]


def _norm_key(value: Optional[str]) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value.strip().lower())


def _build_page_chunk_map(db: Session, project_id: int) -> Dict[Tuple[int, int], int]:
    chunks = (
        db.query(Chunk.id, Chunk.paper_id, Chunk.page_number)
        .filter(Chunk.project_id == project_id)
        .order_by(Chunk.chunk_index.asc())
        .all()
    )
    mapping: Dict[Tuple[int, int], int] = {}
    for cid, pid, pg in chunks:
        mapping.setdefault((pid, pg), cid)
    return mapping


def _format_contradiction_items(
    db: Session,
    project_id: int,
    rows: List[Contradiction],
    threshold: float = 5.0,
) -> List[ContradictionItemResponse]:
    if not rows:
        return []

    claim_ids = {r.claim_a_id for r in rows} | {r.claim_b_id for r in rows}
    claims_with_papers = (
        db.query(Claim, Paper)
        .join(Paper, Claim.paper_id == Paper.id)
        .filter(Claim.id.in_(claim_ids))
        .all()
    )
    claim_map = {c.id: (c, p) for c, p in claims_with_papers}
    page_chunk_map = _build_page_chunk_map(db, project_id)

    items: List[ContradictionItemResponse] = []
    for r in rows:
        pair_a = claim_map.get(r.claim_a_id)
        pair_b = claim_map.get(r.claim_b_id)
        if not pair_a or not pair_b:
            continue
        ca, pa = pair_a
        cb, pb = pair_b

        side_a = ContradictionClaimSide(
            claim_id=ca.id,
            paper_id=pa.id,
            paper_title=pa.title,
            page_number=ca.page_number,
            chunk_id=page_chunk_map.get((pa.id, ca.page_number)) if ca.page_number else None,
            claim_text=ca.claim_text,
            method=ca.method,
            metric_name=ca.metric_name,
            metric_value=ca.metric_value,
            unit=ca.unit,
        )
        side_b = ContradictionClaimSide(
            claim_id=cb.id,
            paper_id=pb.id,
            paper_title=pb.title,
            page_number=cb.page_number,
            chunk_id=page_chunk_map.get((pb.id, cb.page_number)) if cb.page_number else None,
            claim_text=cb.claim_text,
            method=cb.method,
            metric_name=cb.metric_name,
            metric_value=cb.metric_value,
            unit=cb.unit,
        )

        items.append(
            ContradictionItemResponse(
                id=r.id,
                task=r.task,
                dataset=r.dataset,
                metric_name=r.metric_name,
                metric_diff=r.metric_diff,
                numeric_conflict_flagged=(r.metric_diff is not None and r.metric_diff >= threshold),
                label=r.label,
                explanation=r.explanation or "",
                claim_a=side_a,
                claim_b=side_b,
            )
        )
    return items


def list_project_contradictions(
    db: Session, project_id: int, threshold: float = 5.0
) -> ContradictionRunResponse:
    """Return previously detected contradictions for a project."""
    rows = (
        db.query(Contradiction)
        .filter(Contradiction.project_id == project_id)
        .order_by(Contradiction.id.asc())
        .all()
    )
    items = _format_contradiction_items(db, project_id, rows, threshold=threshold)
    return ContradictionRunResponse(
        project_id=project_id,
        threshold=threshold,
        pairs_evaluated=len(items),
        disagreements_count=sum(1 for item in items if item.label == "disagree"),
        contradictions=items,
    )


def detect_project_contradictions(
    db: Session,
    project_id: int,
    threshold: float = 5.0,
) -> ContradictionRunResponse:
    """Group claims by task+dataset, flag numeric diffs >= threshold, and label pairs via Gemini."""
    claims_with_papers = (
        db.query(Claim, Paper)
        .join(Paper, Claim.paper_id == Paper.id)
        .filter(Claim.project_id == project_id)
        .order_by(Claim.id.asc())
        .all()
    )

    # Group claims by normalized (task, dataset); ignore generic N/A dataset groups
    groups: Dict[Tuple[str, str], List[Tuple[Claim, Paper]]] = defaultdict(list)
    for claim, paper in claims_with_papers:
        t_key = _norm_key(claim.task)
        d_key = _norm_key(claim.dataset)
        if not t_key or not d_key or d_key in {"n/a", "n/a (review)", "none", "unknown"}:
            continue
        groups[(t_key, d_key)].append((claim, paper))

    # Clear previous contradiction rows for clean re-computation
    db.query(Contradiction).filter(Contradiction.project_id == project_id).delete()
    db.flush()

    created_rows: List[Contradiction] = []
    schema_json = json.dumps(ContradictionLabelPayload.model_json_schema(), indent=2)

    for (_, _), members in groups.items():
        # Only compare claims from distinct papers
        for (ca, pa), (cb, pb) in combinations(members, 2):
            if pa.id == pb.id:
                continue

            metric_name: Optional[str] = None
            metric_diff: Optional[float] = None
            if (
                ca.metric_name
                and cb.metric_name
                and _norm_key(ca.metric_name) == _norm_key(cb.metric_name)
                and ca.metric_value is not None
                and cb.metric_value is not None
            ):
                metric_name = ca.metric_name
                metric_diff = round(abs(float(ca.metric_value) - float(cb.metric_value)), 4)

            numeric_flag = metric_diff is not None and metric_diff >= threshold
            prompt = (
                f"Task: {ca.task or cb.task}\n"
                f"Dataset: {ca.dataset or cb.dataset}\n"
                f"Numeric threshold: {threshold}\n"
                f"Metric difference: {metric_diff if metric_diff is not None else 'N/A'} "
                f"(flagged_above_threshold={numeric_flag})\n\n"
                f"Claim A [{pa.title}, p. {ca.page_number or '?'}]:\n"
                f"Method: {ca.method or 'N/A'} | Metric: {ca.metric_name or 'N/A'} = {ca.metric_value} {ca.unit or ''}\n"
                f"Text: {ca.claim_text}\n\n"
                f"Claim B [{pb.title}, p. {cb.page_number or '?'}]:\n"
                f"Method: {cb.method or 'N/A'} | Metric: {cb.metric_name or 'N/A'} = {cb.metric_value} {cb.unit or ''}\n"
                f"Text: {cb.claim_text}\n\n"
                "Label this pair as:\n"
                "- 'disagree' if they report conflicting findings or substantially divergent metrics on the same setup\n"
                "- 'agree' if they support compatible or consistent findings\n"
                "- 'unrelated' if they evaluate incompatible aspects or different settings despite shared labels\n"
                "Provide a single concise one-line explanation.\n\n"
                f"JSON Schema:\n{schema_json}"
            )

            verdict, _, _ = cached_generate_json(
                db,
                purpose="contradiction_pair_v1",
                prompt=prompt,
                schema_cls=ContradictionLabelPayload,
                system_instruction=CONTRADICTION_SYSTEM_INSTRUCTION,
                temperature=0.0,
            )

            row = Contradiction(
                project_id=project_id,
                claim_a_id=ca.id,
                claim_b_id=cb.id,
                task=(ca.task or cb.task)[:500] if (ca.task or cb.task) else None,
                dataset=(ca.dataset or cb.dataset)[:500] if (ca.dataset or cb.dataset) else None,
                metric_name=metric_name[:255] if metric_name else None,
                metric_diff=metric_diff,
                label=verdict.label,
                explanation=verdict.explanation.strip(),
            )
            db.add(row)
            created_rows.append(row)

    db.commit()
    for row in created_rows:
        db.refresh(row)

    items = _format_contradiction_items(db, project_id, created_rows, threshold=threshold)
    return ContradictionRunResponse(
        project_id=project_id,
        threshold=threshold,
        pairs_evaluated=len(items),
        disagreements_count=sum(1 for item in items if item.label == "disagree"),
        contradictions=items,
    )
