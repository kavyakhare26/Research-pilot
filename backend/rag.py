"""Citation-based RAG Q&A over a project's Chroma vector collection."""

import re
from typing import List

from sqlalchemy.orm import Session

from backend.ingest import get_embedding_model, get_project_collection
from backend.llm import cached_generate_text
from backend.models import AskResponse, Chunk, CitationChunk, Paper, Project

RAG_SYSTEM_INSTRUCTION = (
    "You are ResearchPilot, a strict scientific research assistant. "
    "Answer the user's question using ONLY the provided context excerpts. "
    "Every factual claim MUST include an inline citation matching the excerpt header: "
    "[Paper Title, p. X] for text excerpts, or [Paper Title, p. X, Figure] / [Paper Title, p. X, Table] "
    "when citing a figure or table excerpt. "
    "Do NOT use outside knowledge or extrapolate beyond the excerpts. "
    "If the provided excerpts do not contain enough information to answer the question, "
    "respond with exactly: I don't know"
)


def answer_question(
    db: Session,
    project: Project,
    question: str,
    top_k: int = 6,
) -> AskResponse:
    """Retrieve top-k chunks from Chroma and answer strictly with [Paper, page] citations."""
    collection = get_project_collection(project.chroma_collection)
    count = collection.count()
    if count == 0:
        return AskResponse(
            question=question,
            answer="I don't know",
            found=False,
            citations=[],
            cached=False,
        )

    model = get_embedding_model()
    query_embedding = model.encode([question], normalize_embeddings=True, show_progress_bar=False)[0].tolist()

    n_results = min(top_k, count)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    ids = list((results.get("ids") or [[]])[0])
    docs = list((results.get("documents") or [[]])[0])
    metas = list((results.get("metadatas") or [[]])[0])
    distances = list((results.get("distances") or [[]])[0])

    # Also pull up to 2 top-matching figure/table chunks so visual evidence isn't drowned out by dense text
    try:
        vis_results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(2, count),
            where={"type": {"$in": ["figure", "table"]}},
            include=["documents", "metadatas", "distances"],
        )
        v_ids = (vis_results.get("ids") or [[]])[0]
        v_docs = (vis_results.get("documents") or [[]])[0]
        v_metas = (vis_results.get("metadatas") or [[]])[0]
        v_dists = (vis_results.get("distances") or [[]])[0]
        seen_ids = set(ids)
        for vid, vdoc, vmeta, vdist in zip(v_ids, v_docs, v_metas, v_dists):
            if vid not in seen_ids:
                ids.append(vid)
                docs.append(vdoc)
                metas.append(vmeta)
                distances.append(vdist)
                seen_ids.add(vid)
    except Exception:
        pass

    # Hybrid keyword check over project chunks (especially long table/figure chunks beyond 256-token embedding limits)
    q_tokens = [
        t
        for t in re.findall(r"[a-z0-9]{3,}", question.lower())
        if t not in {"what", "which", "where", "when", "that", "this", "with", "from", "have", "does", "about", "into"}
    ]
    if q_tokens:
        seen_ids = set(ids)
        paper_titles = {
            p.id: p.title
            for p in db.query(Paper.id, Paper.title).filter(Paper.project_id == project.id).all()
        }
        # Project only needed columns (skip vision_json JSONB blobs) and stream in small batches
        chunk_rows = (
            db.query(
                Chunk.chroma_id,
                Chunk.paper_id,
                Chunk.page_number,
                Chunk.chunk_type,
                Chunk.image_path,
                Chunk.content,
            )
            .filter(Chunk.project_id == project.id)
            .yield_per(100)
        )
        scored_kw = []
        for chroma_id, p_id, pg_num, c_type, img_path, content in chunk_rows:
            if chroma_id in seen_ids:
                continue
            low = (content or "").lower()
            hits = sum(1 for tok in q_tokens if tok in low)
            if hits >= min(2, len(q_tokens)):
                # Prefer visual figure/table chunks when ties occur
                scored_kw.append(
                    (hits, 1 if c_type in {"figure", "table"} else 0, chroma_id, p_id, pg_num, c_type, img_path, content)
                )
        scored_kw.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, chroma_id, p_id, pg_num, c_type, img_path, content in scored_kw[:2]:
            ids.append(chroma_id)
            docs.append(content)
            metas.append(
                {
                    "project_id": project.id,
                    "paper_id": p_id,
                    "paper_title": paper_titles.get(p_id, "Unknown Paper"),
                    "page": pg_num,
                    "page_number": pg_num,
                    "type": c_type,
                    "image_path": img_path,
                }
            )
            distances.append(None)
            seen_ids.add(chroma_id)

    if not ids:
        return AskResponse(
            question=question,
            answer="I don't know",
            found=False,
            citations=[],
            cached=False,
        )

    db_chunks = db.query(Chunk).filter(Chunk.chroma_id.in_(ids)).all()
    chunk_by_chroma = {c.chroma_id: c for c in db_chunks}

    citations: List[CitationChunk] = []
    context_blocks: List[str] = []

    for cid, doc_text, meta, dist in zip(ids, docs, metas, distances):
        meta = meta or {}
        chunk_row = chunk_by_chroma.get(cid)
        paper_title = str(meta.get("paper_title") or "Unknown Paper")
        page_num = int(meta.get("page") or meta.get("page_number") or (chunk_row.page_number if chunk_row else 1))
        paper_id = int(meta.get("paper_id") or (chunk_row.paper_id if chunk_row else 0))
        chunk_type = str(meta.get("type") or (chunk_row.chunk_type if chunk_row else "text"))
        image_path = meta.get("image_path") or (chunk_row.image_path if chunk_row else None)
        chunk_id = chunk_row.id if chunk_row else 0

        if chunk_type in {"figure", "table"}:
            type_label = "Table" if chunk_type == "table" else "Figure"
            header = f"[{paper_title}, p. {page_num}, {type_label}]"
        else:
            header = f"[{paper_title}, p. {page_num}]"

        context_blocks.append(f"--- Excerpt {header} ---\n{doc_text}")
        citations.append(
            CitationChunk(
                chunk_id=chunk_id,
                chroma_id=cid,
                paper_id=paper_id,
                paper_title=paper_title,
                page_number=page_num,
                snippet=doc_text[:320] + ("..." if len(doc_text) > 320 else ""),
                distance=round(float(dist), 4) if dist is not None else None,
                chunk_type=chunk_type,
                image_path=image_path,
            )
        )

    prompt = (
        "Context excerpts:\n\n"
        + "\n\n".join(context_blocks)
        + f"\n\nQuestion: {question}\n\n"
        "Remember: Answer ONLY from the excerpts above, cite as [Paper Title, p. X] "
        "(or [Paper Title, p. X, Figure] / [Paper Title, p. X, Table] for visual excerpts), "
        "or reply with exactly \"I don't know\" if the excerpts do not answer the question."
    )

    answer_text, cached = cached_generate_text(
        db,
        purpose=f"rag_ask_v2_proj_{project.id}",
        prompt=prompt,
        system_instruction=RAG_SYSTEM_INSTRUCTION,
        temperature=0.0,
    )

    normalized = answer_text.strip().lower().rstrip(".")
    is_not_found = normalized in {"i don't know", "not found"} or normalized.startswith("i don't know")
    if is_not_found:
        return AskResponse(
            question=question,
            answer="I don't know",
            found=False,
            citations=citations,
            cached=cached,
        )

    return AskResponse(
        question=question,
        answer=answer_text,
        found=True,
        citations=citations,
        cached=cached,
    )
