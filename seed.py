"""One-command seed script to load PDFs from data/ into PostgreSQL & Chroma and run full audit."""

import time
import uuid
from pathlib import Path

from backend.auth import get_or_create_default_user
from backend.config import ROOT_DIR
from backend.contradictions import detect_project_contradictions
from backend.database import SessionLocal, init_schema
from backend.evidence import compute_project_evidence_scores
from backend.extract import extract_paper_structured
from backend.gaps import detect_project_gaps
from backend.ingest import ingest_pdf_file
from backend.models import Paper, Project


def seed_workspace(project_name: str = "AI Content & Authorship Detection") -> None:
    """Ensure schema, create/reuse workspace, ingest data/*.pdf, extract, score, and detect gaps."""
    init_schema()
    data_dir = ROOT_DIR / "data"
    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {data_dir}")
        return

    db = SessionLocal()
    try:
        user = get_or_create_default_user(db)
        project = (
            db.query(Project)
            .filter(Project.user_id == user.id, Project.name == project_name)
            .first()
        )
        if project is None:
            project = Project(
                user_id=user.id,
                name=project_name,
                description="Auto-seeded workspace from data/ sample PDFs.",
                chroma_collection=f"rp_u{user.id}_{uuid.uuid4().hex[:12]}",
            )
            db.add(project)
            db.commit()
            db.refresh(project)
            print(f"Created workspace '{project.name}' (id={project.id})")
        else:
            print(f"Using existing workspace '{project.name}' (id={project.id})")

        existing_names = {
            p.filename for p in db.query(Paper).filter(Paper.project_id == project.id).all()
        }

        for pdf_path in pdf_files:
            if pdf_path.name in existing_names:
                print(f"  [skip ingest] {pdf_path.name} already in workspace")
                continue
            paper, n_chunks = ingest_pdf_file(db, project, pdf_path.name, pdf_path.read_bytes())
            print(f"  [ingested] {pdf_path.name} -> paper_id={paper.id}, {n_chunks} chunks, {paper.page_count} pages")

        papers = db.query(Paper).filter(Paper.project_id == project.id).order_by(Paper.id.asc()).all()
        for paper in papers:
            res = extract_paper_structured(db, paper, force=False)
            print(
                f"  [extracted] {paper.filename} -> type={res.extraction.paper_type}, "
                f"claims={len(res.extraction.claims)}, cached={res.cached}"
            )
            if not res.cached:
                time.sleep(1.5)

        ev = compute_project_evidence_scores(db, project.id, persist=True)
        print(f"  [evidence] average_score={ev.average_score}/100")

        con = detect_project_contradictions(db, project.id, threshold=5.0)
        print(f"  [contradictions] pairs={con.pairs_evaluated}, disagreements={con.disagreements_count}")

        gaps = detect_project_gaps(db, project.id, max_clusters=4)
        print(f"  [gaps] clusters={gaps.clusters_found} across {gaps.total_limitations} limitations")
        print(f"\nSeed complete! Open http://localhost:5173/projects/{project.id}/dashboard")
    finally:
        db.close()


if __name__ == "__main__":
    seed_workspace()
