"""Paper relationship graph builder for React Flow (shared method/dataset/limitation -> gap nodes)."""

import logging
import re
from itertools import combinations
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel
from sqlalchemy.orm import Session, joinedload

from backend.models import Gap, Paper

logger = logging.getLogger(__name__)


class GraphNode(BaseModel):
    id: str
    type: str
    position: Dict[str, float]
    data: Dict[str, Any]


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    label: str
    animated: bool = False
    data: Dict[str, Any] = {}


class PaperGraphResponse(BaseModel):
    project_id: int
    nodes: List[GraphNode]
    edges: List[GraphEdge]


def _tokenize_field(raw: Optional[str]) -> Set[str]:
    if not raw:
        return set()
    parts = re.split(r"[,;/]|\band\b", raw, flags=re.IGNORECASE)
    ignored = {"", "n/a", "n/a (review)", "none", "unknown", "na"}
    tokens: Set[str] = set()
    for part in parts:
        cleaned = re.sub(r"\s+", " ", part.strip().lower())
        if len(cleaned) >= 2 and cleaned not in ignored:
            tokens.add(cleaned)
        no_parens = re.sub(r"\s*\([^)]*\)", "", cleaned).strip()
        if len(no_parens) >= 2 and no_parens not in ignored:
            tokens.add(no_parens)
    return tokens


def build_paper_graph(db: Session, project_id: int) -> PaperGraphResponse:
    """Construct React Flow nodes and edges connecting papers by method, dataset, or limitation to gaps."""
    papers = (
        db.query(Paper)
        .options(joinedload(Paper.extraction), joinedload(Paper.limitations))
        .filter(Paper.project_id == project_id)
        .order_by(Paper.id.asc())
        .all()
    )
    gaps = (
        db.query(Gap)
        .filter(Gap.project_id == project_id)
        .order_by(Gap.paper_count.desc(), Gap.id.asc())
        .all()
    )

    nodes: List[GraphNode] = []
    edges: List[GraphEdge] = []

    # Lay out paper nodes in a 2-column grid on the left, gap nodes on the right
    paper_meta: Dict[int, Dict[str, Any]] = {}
    for idx, p in enumerate(papers):
        ext = p.extraction
        col = idx % 2
        row = idx // 2
        x = 60.0 + col * 320.0
        y = 60.0 + row * 190.0

        methods = _tokenize_field(ext.method if ext else None)
        datasets = _tokenize_field(ext.dataset if ext else None)
        clusters = {lim.cluster_id for lim in p.limitations if lim.cluster_id is not None}

        paper_meta[p.id] = {
            "methods": methods,
            "datasets": datasets,
            "clusters": clusters,
        }

        nodes.append(
            GraphNode(
                id=f"paper-{p.id}",
                type="paperNode",
                position={"x": x, "y": y},
                data={
                    "kind": "paper",
                    "paper_id": p.id,
                    "title": p.title,
                    "paper_type": p.paper_type,
                    "method": ext.method if ext else None,
                    "dataset": ext.dataset if ext else None,
                    "evidence_score": p.evidence_score,
                },
            )
        )

    # Paper <-> Paper edges on shared method, dataset, or limitation cluster
    for pa, pb in combinations(papers, 2):
        ma = paper_meta[pa.id]
        mb = paper_meta[pb.id]

        shared_datasets = sorted(ma["datasets"] & mb["datasets"])
        shared_methods = sorted(ma["methods"] & mb["methods"])
        shared_clusters = sorted(ma["clusters"] & mb["clusters"])

        reasons: List[str] = []
        relation_types: List[str] = []
        if shared_datasets:
            reasons.append(f"dataset: {', '.join(shared_datasets[:2])}")
            relation_types.append("dataset")
        if shared_methods:
            reasons.append(f"method: {', '.join(shared_methods[:2])}")
            relation_types.append("method")
        if shared_clusters:
            reasons.append(f"limitation cluster #{shared_clusters[0]}")
            relation_types.append("limitation")

        if reasons:
            edges.append(
                GraphEdge(
                    id=f"e-p{pa.id}-p{pb.id}",
                    source=f"paper-{pa.id}",
                    target=f"paper-{pb.id}",
                    label=" | ".join(reasons),
                    animated=False,
                    data={"relation_types": relation_types},
                )
            )

    # Gap nodes on the right column + Paper -> Gap edges
    gap_x = 760.0
    for g_idx, g in enumerate(gaps):
        gap_node_id = f"gap-{g.id}"
        nodes.append(
            GraphNode(
                id=gap_node_id,
                type="gapNode",
                position={"x": gap_x, "y": 80.0 + g_idx * 200.0},
                data={
                    "kind": "gap",
                    "gap_id": g.id,
                    "cluster_id": g.cluster_id,
                    "paper_count": g.paper_count,
                    "gap_statement": g.gap_statement,
                    "suggested_direction": g.suggested_direction,
                },
            )
        )

        for pid in (g.paper_ids or []):
            if pid in paper_meta:
                edges.append(
                    GraphEdge(
                        id=f"e-p{pid}-g{g.id}",
                        source=f"paper-{pid}",
                        target=gap_node_id,
                        label="feeds gap",
                        animated=True,
                        data={"relation_types": ["gap"]},
                    )
                )

    logger.info("[graph] rebuilt project_id=%d nodes=%d edges=%d", project_id, len(nodes), len(edges))
    return PaperGraphResponse(project_id=project_id, nodes=nodes, edges=edges)
