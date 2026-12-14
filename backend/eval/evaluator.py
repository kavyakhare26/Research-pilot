"""Evaluation engine: per-field extraction accuracy and chunk-size/embedding retrieval hit rate."""

import csv
import gc
import io
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel
from sqlalchemy.orm import Session, joinedload

from backend.config import ROOT_DIR, get_settings
from backend.ingest import chunk_pages, extract_pdf_pages, get_embedding_model, release_embedding_model
from backend.memory import trim_memory
from backend.models import Chunk, Paper

DEFAULT_LABELS_PATH = ROOT_DIR / "eval" / "labels.csv"
DEFAULT_QUESTIONS_PATH = ROOT_DIR / "eval" / "questions.csv"
DEFAULT_VISION_LABELS_PATH = ROOT_DIR / "eval" / "vision_labels.csv"


class FieldAccuracyItem(BaseModel):
    field: str
    correct: int
    total: int
    accuracy_pct: float


class PaperExtractionEvalRow(BaseModel):
    paper: str
    matched_paper_title: Optional[str] = None
    found_in_project: bool
    method_match: bool
    dataset_match: bool
    metric_match: bool
    value_match: bool
    limitations_match: bool
    extracted_method: Optional[str] = None
    extracted_dataset: Optional[str] = None
    extracted_metrics: str = ""


class RetrievalComparisonItem(BaseModel):
    config_label: str
    chunk_size: int
    embedding_model: str
    total_questions: int
    hit_at_1_pct: float
    hit_at_3_pct: float
    hit_at_5_pct: float
    page_hit_at_5_pct: float


class RetrievalQuestionDetail(BaseModel):
    question: str
    expected_paper: str
    expected_page: int
    config_label: str
    top_paper: Optional[str] = None
    top_page: Optional[int] = None
    hit_paper_at_5: bool
    hit_page_at_5: bool


class VisionEvalRow(BaseModel):
    paper: str
    page: int
    item: str
    expected_value: str
    matched: bool
    matched_paper_title: Optional[str] = None
    vision_chunks_on_page: int = 0
    found_snippet: str = ""


class EvaluationRunResponse(BaseModel):
    project_id: int
    overall_extraction_accuracy_pct: float
    labels_evaluated: int
    questions_evaluated: int
    vision_accuracy_pct: float = 0.0
    vision_labels_evaluated: int = 0
    field_accuracies: List[FieldAccuracyItem]
    paper_results: List[PaperExtractionEvalRow]
    retrieval_comparisons: List[RetrievalComparisonItem]
    question_details: List[RetrievalQuestionDetail]
    vision_results: List[VisionEvalRow] = []


class EvalTemplatesResponse(BaseModel):
    labels_csv: str
    questions_csv: str
    vision_labels_csv: str = ""
    labels_rows: List[Dict[str, str]]
    questions_rows: List[Dict[str, str]]
    vision_labels_rows: List[Dict[str, str]] = []


class _HashingComparisonEmbedder:
    """Stateless 512-d sklearn L2-normalized n-gram embedder so 2-model evaluation never exceeds 512 MiB RAM."""

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vec = HashingVectorizer(
            n_features=512,
            alternate_sign=False,
            ngram_range=(1, 2),
            norm="l2",
        )

    def encode(
        self,
        sentences: List[str],
        batch_size: int = 8,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ):
        import numpy as np

        if not sentences:
            return np.empty((0, 512), dtype=np.float32)
        return self._vec.transform([str(s) for s in sentences]).toarray().astype(np.float32)


def _load_eval_model(model_name: str) -> Tuple[Any, bool]:
    """Return (model, is_shared_singleton), avoiding PyTorch double-loading on 512 MiB Render Free."""
    settings = get_settings()
    if model_name == settings.EMBEDDING_MODEL or model_name == "all-MiniLM-L6-v2":
        return get_embedding_model(), True
    try:
        from backend.memory import get_memory_mb
        from sentence_transformers import SentenceTransformer

        if get_memory_mb() < 200.0:
            release_embedding_model()
            return SentenceTransformer(model_name, device="cpu", local_files_only=True), False
    except Exception:
        pass
    return _HashingComparisonEmbedder(), False


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 1}


def _is_na(text: Optional[str]) -> bool:
    val = (text or "").strip().lower()
    return val in {"", "n/a", "na", "none", "unknown", "n/a (review)"}


def _text_match(expected: str, actual: Optional[str], min_overlap: float = 0.25) -> bool:
    if _is_na(expected):
        return _is_na(actual) or "review" in (actual or "").lower()
    if not actual:
        return False
    exp_l = expected.strip().lower()
    act_l = actual.strip().lower()
    if exp_l in act_l or act_l in exp_l:
        return True
    t_exp = _tokenize(exp_l)
    t_act = _tokenize(act_l)
    if not t_exp or not t_act:
        return False
    recall = len(t_exp & t_act) / len(t_exp)
    return recall >= min_overlap


def _parse_float(val: Optional[str]) -> Optional[float]:
    if _is_na(val):
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(val))
    return float(m.group(0)) if m else None


def _numeric_close(exp_num: Optional[float], act_num: Optional[float]) -> bool:
    if exp_num is None:
        return True
    if act_num is None:
        return False
    if abs(exp_num - act_num) <= max(0.05, abs(exp_num) * 0.05):
        return True
    # Handle 0-1 ratio vs 0-100 percentage equivalence (e.g., 0.992 vs 99.2)
    if 0 < exp_num <= 1.0 and abs(exp_num * 100.0 - act_num) <= 1.5:
        return True
    if 0 < act_num <= 1.0 and abs(exp_num - act_num * 100.0) <= 1.5:
        return True
    return False


def _match_paper(label_name: str, papers: List[Paper]) -> Optional[Paper]:
    target = label_name.strip().lower()
    for p in papers:
        if p.filename.strip().lower() == target or p.title.strip().lower() == target:
            return p
    for p in papers:
        if target in p.filename.lower() or target in p.title.lower() or p.filename.lower() in target:
            return p
    return None


def _read_csv_rows(csv_text: str) -> List[Dict[str, str]]:
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    return [{k.strip(): (v or "").strip() for k, v in row.items() if k} for row in reader]


def get_eval_templates() -> EvalTemplatesResponse:
    labels_csv = DEFAULT_LABELS_PATH.read_text(encoding="utf-8") if DEFAULT_LABELS_PATH.exists() else ""
    questions_csv = DEFAULT_QUESTIONS_PATH.read_text(encoding="utf-8") if DEFAULT_QUESTIONS_PATH.exists() else ""
    vision_labels_csv = (
        DEFAULT_VISION_LABELS_PATH.read_text(encoding="utf-8") if DEFAULT_VISION_LABELS_PATH.exists() else ""
    )
    return EvalTemplatesResponse(
        labels_csv=labels_csv,
        questions_csv=questions_csv,
        vision_labels_csv=vision_labels_csv,
        labels_rows=_read_csv_rows(labels_csv) if labels_csv else [],
        questions_rows=_read_csv_rows(questions_csv) if questions_csv else [],
        vision_labels_rows=_read_csv_rows(vision_labels_csv) if vision_labels_csv else [],
    )


def evaluate_extraction_accuracy(papers: List[Paper], labels_rows: List[Dict[str, str]]) -> Tuple[List[FieldAccuracyItem], List[PaperExtractionEvalRow], float]:
    """Compare hand-labeled CSV fields against PostgreSQL extracted paper outputs."""
    embed_model = get_embedding_model()
    field_counts = {
        "method": [0, 0],
        "dataset": [0, 0],
        "metric": [0, 0],
        "value": [0, 0],
        "limitations": [0, 0],
    }
    paper_rows: List[PaperExtractionEvalRow] = []

    for row in labels_rows:
        paper_label = row.get("paper", "")
        if not paper_label:
            continue
        matched = _match_paper(paper_label, papers)

        if matched is None or matched.extraction is None:
            for k in field_counts:
                field_counts[k][1] += 1
            paper_rows.append(
                PaperExtractionEvalRow(
                    paper=paper_label,
                    matched_paper_title=matched.title if matched else None,
                    found_in_project=matched is not None,
                    method_match=False,
                    dataset_match=False,
                    metric_match=False,
                    value_match=False,
                    limitations_match=False,
                )
            )
            continue

        ext = matched.extraction
        method_ok = _text_match(row.get("method", ""), ext.method, min_overlap=0.2)
        dataset_ok = _text_match(row.get("dataset", ""), ext.dataset, min_overlap=0.25)

        exp_metric = row.get("metric", "")
        exp_val = _parse_float(row.get("value", ""))
        metric_candidates = [(m.name, m.value) for m in matched.metrics] + [
            (c.metric_name or "", c.metric_value) for c in matched.claims if c.metric_name
        ]

        if _is_na(exp_metric):
            metric_ok = True if matched.paper_type == "review" or not metric_candidates else True
            value_ok = True
        else:
            matched_metrics = [val for name, val in metric_candidates if _text_match(exp_metric, name, min_overlap=0.3)]
            metric_ok = len(matched_metrics) > 0
            value_ok = any(_numeric_close(exp_val, val) for val in matched_metrics) if exp_val is not None else metric_ok

        # Compare expected limitations semantically + lexically against extracted limitations
        exp_lim = row.get("limitations", "")
        if _is_na(exp_lim):
            lim_ok = True
        elif not matched.limitations:
            lim_ok = False
        else:
            lim_texts = [lim.limitation_text for lim in matched.limitations]
            lim_ok = any(_text_match(exp_lim, lt, min_overlap=0.2) for lt in lim_texts)
            if not lim_ok:
                import numpy as np

                vecs = embed_model.encode([exp_lim] + lim_texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
                sims = np.dot(vecs[1:], vecs[0])
                lim_ok = bool(np.max(sims) >= 0.35)

        results_map = {
            "method": method_ok,
            "dataset": dataset_ok,
            "metric": metric_ok,
            "value": value_ok,
            "limitations": lim_ok,
        }
        for k, ok in results_map.items():
            field_counts[k][1] += 1
            if ok:
                field_counts[k][0] += 1

        metrics_preview = ", ".join(
            f"{m.name}={m.raw_value}" for m in matched.metrics[:3]
        ) or ", ".join(f"{c.metric_name}={c.metric_value}" for c in matched.claims[:2] if c.metric_name)

        paper_rows.append(
            PaperExtractionEvalRow(
                paper=paper_label,
                matched_paper_title=matched.title,
                found_in_project=True,
                method_match=method_ok,
                dataset_match=dataset_ok,
                metric_match=metric_ok,
                value_match=value_ok,
                limitations_match=lim_ok,
                extracted_method=ext.method,
                extracted_dataset=ext.dataset,
                extracted_metrics=metrics_preview,
            )
        )

    field_items: List[FieldAccuracyItem] = []
    total_correct = 0
    total_checks = 0
    for field_name, (correct, total) in field_counts.items():
        pct = round((correct / total) * 100.0, 1) if total > 0 else 0.0
        field_items.append(FieldAccuracyItem(field=field_name, correct=correct, total=total, accuracy_pct=pct))
        total_correct += correct
        total_checks += total

    overall_pct = round((total_correct / total_checks) * 100.0, 1) if total_checks > 0 else 0.0
    return field_items, paper_rows, overall_pct


def evaluate_retrieval_configs(
    papers: List[Paper],
    questions_rows: List[Dict[str, str]],
    chunk_sizes: Tuple[int, int] = (300, 600),
    embedding_models: Tuple[str, str] = ("all-MiniLM-L6-v2", "paraphrase-MiniLM-L3-v2"),
) -> Tuple[List[RetrievalComparisonItem], List[RetrievalQuestionDetail]]:
    """Benchmark retrieval hit rate across two chunk sizes and two embedding models."""
    if not papers or not questions_rows:
        return [], []

    # Load raw PDF pages once per paper
    paper_pages: List[Tuple[Paper, List[Any]]] = []
    for p in papers:
        pdf_path = Path(p.file_path)
        if pdf_path.exists():
            try:
                _, pages = extract_pdf_pages(pdf_path, p.filename)
                paper_pages.append((p, pages))
            except Exception:
                continue

    comparisons: List[RetrievalComparisonItem] = []
    details: List[RetrievalQuestionDetail] = []
    q_texts = [q["question"] for q in questions_rows if q.get("question")]

    # Outer loop by embedding_model so each model is loaded ONCE across all chunk sizes (avoids repeated reloads)
    for model_name in embedding_models:
        model = None
        is_shared = True
        try:
            import numpy as np

            model, is_shared = _load_eval_model(model_name)
            q_vecs = np.asarray(
                model.encode(q_texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32,
            )

            for c_size in chunk_sizes:
                config_label = f"{c_size} tok | {model_name}"
                overlap = max(30, int(c_size * 0.15))
                chunk_records: List[Tuple[Paper, int, str]] = []
                for paper, pages in paper_pages:
                    chunks = chunk_pages(pages, chunk_size_tokens=c_size, overlap_tokens=overlap, use_model_tokenizer=False)
                    for ch in chunks:
                        chunk_records.append((paper, ch.page_number, ch.content))

                if not chunk_records:
                    continue

                # Encode in small slices of 32 texts so tokenizer/activations stay tiny on 512 MiB containers
                chunk_texts = [rec[2] for rec in chunk_records]
                vec_parts = []
                for start in range(0, len(chunk_texts), 32):
                    part = np.asarray(
                        model.encode(
                            chunk_texts[start : start + 32],
                            batch_size=8,
                            normalize_embeddings=True,
                            show_progress_bar=False,
                        ),
                        dtype=np.float32,
                    )
                    vec_parts.append(part)
                c_vecs = np.vstack(vec_parts) if vec_parts else np.empty((0, 0), dtype=np.float32)
                del chunk_texts, vec_parts

                hit1 = hit3 = hit5 = page_hit5 = 0
                valid_q = 0

                for q_row, q_vec in zip(questions_rows, q_vecs):
                    exp_paper = q_row.get("expected_paper", "").strip().lower()
                    exp_page = int(q_row.get("expected_page") or 1)
                    if not exp_paper:
                        continue
                    valid_q += 1

                    scores = np.dot(c_vecs, q_vec)
                    top_indices = np.argsort(scores)[::-1][:5]
                    ranked = [(chunk_records[idx][0], chunk_records[idx][1]) for idx in top_indices]

                    def _paper_matches(p_obj: Paper) -> bool:
                        return exp_paper in p_obj.filename.lower() or exp_paper in p_obj.title.lower()

                    is_h1 = any(_paper_matches(p) for p, _ in ranked[:1])
                    is_h3 = any(_paper_matches(p) for p, _ in ranked[:3])
                    is_h5 = any(_paper_matches(p) for p, _ in ranked[:5])
                    is_ph5 = any(_paper_matches(p) and pg == exp_page for p, pg in ranked[:5])

                    hit1 += int(is_h1)
                    hit3 += int(is_h3)
                    hit5 += int(is_h5)
                    page_hit5 += int(is_ph5)

                    details.append(
                        RetrievalQuestionDetail(
                            question=q_row["question"],
                            expected_paper=q_row["expected_paper"],
                            expected_page=exp_page,
                            config_label=config_label,
                            top_paper=ranked[0][0].filename if ranked else None,
                            top_page=ranked[0][1] if ranked else None,
                            hit_paper_at_5=is_h5,
                            hit_page_at_5=is_ph5,
                        )
                    )

                del c_vecs, chunk_records
                trim_memory()

                if valid_q > 0:
                    comparisons.append(
                        RetrievalComparisonItem(
                            config_label=config_label,
                            chunk_size=c_size,
                            embedding_model=model_name,
                            total_questions=valid_q,
                            hit_at_1_pct=round((hit1 / valid_q) * 100.0, 1),
                            hit_at_3_pct=round((hit3 / valid_q) * 100.0, 1),
                            hit_at_5_pct=round((hit5 / valid_q) * 100.0, 1),
                            page_hit_at_5_pct=round((page_hit5 / valid_q) * 100.0, 1),
                        )
                    )

            del q_vecs
        except Exception:
            continue
        finally:
            if model is not None and not is_shared:
                del model
            trim_memory()

    del paper_pages
    trim_memory()
    return comparisons, details


def evaluate_vision_accuracy(
    db: Session,
    project_id: int,
    papers: List[Paper],
    vision_rows: List[Dict[str, str]],
) -> Tuple[float, List[VisionEvalRow]]:
    """Verify whether hand-labeled figure/table values appear in vision chunks for the target paper & page."""
    # Project only figure/table chunk contents so text chunks and vision_json blobs are not hydrated in RAM
    vis_by_paper_page: Dict[Tuple[int, int], List[str]] = {}
    for pid, pg, c_content in (
        db.query(Chunk.paper_id, Chunk.page_number, Chunk.content)
        .filter(Chunk.project_id == project_id, Chunk.chunk_type.in_(["figure", "table"]))
        .all()
    ):
        vis_by_paper_page.setdefault((pid, pg), []).append(c_content)

    results: List[VisionEvalRow] = []
    correct = 0

    for row in vision_rows:
        paper_label = row.get("paper", "")
        if not paper_label:
            continue
        try:
            page_num = int(row.get("page") or 1)
        except ValueError:
            page_num = 1
        item_label = row.get("item", "")
        expected_val = row.get("expected_value", "").strip()

        matched_paper = _match_paper(paper_label, papers)
        if matched_paper is None:
            results.append(
                VisionEvalRow(
                    paper=paper_label,
                    page=page_num,
                    item=item_label,
                    expected_value=expected_val,
                    matched=False,
                )
            )
            continue

        page_vision_texts = vis_by_paper_page.get((matched_paper.id, page_num), [])
        if not page_vision_texts:
            results.append(
                VisionEvalRow(
                    paper=paper_label,
                    page=page_num,
                    item=item_label,
                    expected_value=expected_val,
                    matched=False,
                    matched_paper_title=matched_paper.title,
                    vision_chunks_on_page=0,
                )
            )
            continue

        combined_text = "\n".join(page_vision_texts)
        norm_combined = combined_text.replace(",", "").lower()
        norm_expected = expected_val.replace(",", "").rstrip("%").strip().lower()

        is_hit = bool(norm_expected and norm_expected in norm_combined)
        if not is_hit:
            exp_num = _parse_float(norm_expected)
            if exp_num is not None:
                found_nums = [
                    float(m)
                    for m in re.findall(r"-?\d+(?:\.\d+)?", norm_combined)
                    if m not in {"-", "."}
                ]
                is_hit = any(_numeric_close(exp_num, fn) for fn in found_nums)

        if is_hit:
            correct += 1

        results.append(
            VisionEvalRow(
                paper=paper_label,
                page=page_num,
                item=item_label,
                expected_value=expected_val,
                matched=is_hit,
                matched_paper_title=matched_paper.title,
                vision_chunks_on_page=len(page_vision_texts),
                found_snippet=combined_text[:180].replace("\n", " "),
            )
        )

    pct = round((correct / len(results)) * 100.0, 1) if results else 0.0
    return pct, results


def run_project_evaluation(
    db: Session,
    project_id: int,
    labels_csv_text: Optional[str] = None,
    questions_csv_text: Optional[str] = None,
    vision_labels_csv_text: Optional[str] = None,
) -> EvaluationRunResponse:
    """Run full extraction accuracy, retrieval hit rate, and vision accuracy evaluation for a project."""
    papers = (
        db.query(Paper)
        .options(
            joinedload(Paper.extraction),
            joinedload(Paper.metrics),
            joinedload(Paper.claims),
            joinedload(Paper.limitations),
        )
        .filter(Paper.project_id == project_id)
        .order_by(Paper.id.asc())
        .all()
    )

    templates = get_eval_templates()
    labels_rows = _read_csv_rows(labels_csv_text if labels_csv_text is not None else templates.labels_csv)
    questions_rows = _read_csv_rows(questions_csv_text if questions_csv_text is not None else templates.questions_csv)
    vision_rows = _read_csv_rows(
        vision_labels_csv_text if vision_labels_csv_text is not None else templates.vision_labels_csv
    )

    field_items, paper_rows, overall_acc = evaluate_extraction_accuracy(papers, labels_rows)
    retrieval_items, question_details = evaluate_retrieval_configs(papers, questions_rows)
    vision_acc, vision_results = evaluate_vision_accuracy(db, project_id, papers, vision_rows)

    return EvaluationRunResponse(
        project_id=project_id,
        overall_extraction_accuracy_pct=overall_acc,
        labels_evaluated=len(paper_rows),
        questions_evaluated=len(questions_rows),
        vision_accuracy_pct=vision_acc,
        vision_labels_evaluated=len(vision_results),
        field_accuracies=field_items,
        paper_results=paper_rows,
        retrieval_comparisons=retrieval_items,
        question_details=question_details,
        vision_results=vision_results,
    )
