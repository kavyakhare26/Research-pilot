"""Research gap detection: embed limitations, cluster with scikit-learn, synthesize via Gemini."""

import json
import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.ingest import get_embedding_model
from backend.llm import cached_generate_json
from backend.memory import trim_memory
from backend.models import Chunk, Gap, Limitation, Paper

logger = logging.getLogger(__name__)

GAP_SYSTEM_INSTRUCTION = (
    "You are a senior research strategist synthesizing open gaps across scientific literature. "
    "Given a cluster of stated paper limitations and review-paper challenges, write one clear, "
    "specific research gap statement and one actionable suggested research direction. "
    "Return ONLY valid JSON."
)


class GapSynthesisPayload(BaseModel):
    gap_statement: str = Field(..., min_length=10, max_length=600)
    suggested_direction: str = Field(..., min_length=10, max_length=800)


class GapSourceCitation(BaseModel):
    limitation_id: int
    paper_id: int
    paper_title: str
    paper_type: str
    page_number: Optional[int] = None
    chunk_id: Optional[int] = None
    limitation_text: str


class GapItemResponse(BaseModel):
    id: int
    cluster_id: int
    paper_count: int
    gap_statement: str
    suggested_direction: str
    linked_sources: List[GapSourceCitation]


class GapDetectionResponse(BaseModel):
    project_id: int
    total_limitations: int
    clusters_found: int
    gaps: List[GapItemResponse]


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


def list_project_gaps(db: Session, project_id: int) -> GapDetectionResponse:
    """Return previously clustered and synthesized research gaps with linked paper+page citations."""
    gaps = (
        db.query(Gap)
        .filter(Gap.project_id == project_id)
        .order_by(Gap.paper_count.desc(), Gap.id.asc())
        .all()
    )
    lims_with_papers = (
        db.query(Limitation, Paper)
        .join(Paper, Limitation.paper_id == Paper.id)
        .filter(Limitation.project_id == project_id)
        .order_by(Limitation.id.asc())
        .all()
    )
    page_chunk_map = _build_page_chunk_map(db, project_id)

    by_gap_id: Dict[int, List[GapSourceCitation]] = defaultdict(list)
    for lim, paper in lims_with_papers:
        if lim.gap_id is not None:
            by_gap_id[lim.gap_id].append(
                GapSourceCitation(
                    limitation_id=lim.id,
                    paper_id=paper.id,
                    paper_title=paper.title,
                    paper_type=paper.paper_type,
                    page_number=lim.page_number,
                    chunk_id=page_chunk_map.get((paper.id, lim.page_number)) if lim.page_number else None,
                    limitation_text=lim.limitation_text,
                )
            )

    gap_items = [
        GapItemResponse(
            id=g.id,
            cluster_id=g.cluster_id,
            paper_count=g.paper_count,
            gap_statement=g.gap_statement,
            suggested_direction=g.suggested_direction,
            linked_sources=by_gap_id.get(g.id, []),
        )
        for g in gaps
    ]

    return GapDetectionResponse(
        project_id=project_id,
        total_limitations=len(lims_with_papers),
        clusters_found=len(gap_items),
        gaps=gap_items,
    )


def detect_project_gaps(
    db: Session,
    project_id: int,
    max_clusters: int = 5,
    allow_fallback: bool = False,
) -> GapDetectionResponse:
    """Embed all paper limitations & review challenges, cluster via KMeans, and synthesize gaps."""
    lims_with_papers = (
        db.query(Limitation, Paper)
        .join(Paper, Limitation.paper_id == Paper.id)
        .filter(Limitation.project_id == project_id)
        .order_by(Limitation.id.asc())
        .all()
    )

    if not lims_with_papers:
        db.query(Gap).filter(Gap.project_id == project_id).delete()
        db.commit()
        return GapDetectionResponse(project_id=project_id, total_limitations=0, clusters_found=0, gaps=[])

    # Clear old gaps and unlink prior cluster assignments
    db.query(Limitation).filter(Limitation.project_id == project_id).update(
        {Limitation.cluster_id: None, Limitation.gap_id: None}
    )
    db.query(Gap).filter(Gap.project_id == project_id).delete()
    db.flush()

    texts = [lim.limitation_text for lim, _ in lims_with_papers]
    model = get_embedding_model()
    embeddings = model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False)

    n_items = len(texts)
    if n_items < 2:
        labels = [0] * n_items
    else:
        import numpy as np
        from sklearn.cluster import KMeans

        n_clusters = min(max_clusters, max(2, n_items // 2), n_items)
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        labels = km.fit_predict(np.asarray(embeddings, dtype=np.float32)).tolist()
    del embeddings, texts
    trim_memory()

    clusters: Dict[int, List[Tuple[Limitation, Paper]]] = defaultdict(list)
    for (lim, paper), cluster_idx in zip(lims_with_papers, labels):
        lim.cluster_id = int(cluster_idx)
        clusters[int(cluster_idx)].append((lim, paper))

    # Rank clusters by number of unique papers (then total limitations)
    ranked_clusters = sorted(
        clusters.items(),
        key=lambda kv: (len({p.id for _, p in kv[1]}), len(kv[1])),
        reverse=True,
    )[:max_clusters]

    schema_json = json.dumps(GapSynthesisPayload.model_json_schema(), indent=2)

    for cluster_idx, members in ranked_clusters:
        unique_paper_ids = sorted({p.id for _, p in members})
        bullets = "\n".join(
            f"- [{p.title} ({p.paper_type}), p. {lim.page_number or '?'}]: {lim.limitation_text}"
            for lim, p in members
        )
        prompt = (
            f"Cluster #{cluster_idx} (mentioned across {len(unique_paper_ids)} paper(s)):\n"
            f"{bullets}\n\n"
            "Synthesize:\n"
            "1) gap_statement: a concise statement of the shared research gap across these limitations/challenges\n"
            "2) suggested_direction: a concrete, testable future research direction addressing this gap\n\n"
            f"JSON Schema:\n{schema_json}"
        )

        try:
            synthesis, _, _ = cached_generate_json(
                db,
                purpose="gap_synthesis_v1",
                prompt=prompt,
                schema_cls=GapSynthesisPayload,
                system_instruction=GAP_SYSTEM_INSTRUCTION,
                temperature=0.1,
            )
            gap_statement = synthesis.gap_statement.strip()
            suggested_direction = synthesis.suggested_direction.strip()
        except Exception as exc:
            if not allow_fallback:
                raise
            logger.warning("[gaps] synthesis fell back for cluster=%d proj=%d: %s", cluster_idx, project_id, exc)
            preview = "; ".join(lim.limitation_text[:120] for lim, _ in members[:2])
            gap_statement = f"Recurring limitation across {len(unique_paper_ids)} paper(s): {preview}"
            suggested_direction = f"Evaluate and benchmark solutions addressing: {members[0][0].limitation_text[:160]}"

        gap_row = Gap(
            project_id=project_id,
            cluster_id=cluster_idx,
            paper_count=len(unique_paper_ids),
            gap_statement=gap_statement,
            suggested_direction=suggested_direction,
            paper_ids=unique_paper_ids,
        )
        db.add(gap_row)
        db.flush()

        for lim, _ in members:
            lim.gap_id = gap_row.id

    db.commit()
    return list_project_gaps(db, project_id)
