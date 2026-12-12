# ResearchPilot — AI Research & Document Intelligence Platform

ResearchPilot is a full-stack AI research auditing platform with a **Gemini Vision** multimodal layer. Instead of stopping at "retrieve and summarize", it **reasons and verifies** across scientific PDFs—reading both body text and figures, charts, tables, and scanned pages—extracting typed metadata and claims with page/figure citations, detecting cross-paper contradictions, computing transparent 0–100 evidence strength scores, clustering open limitations into research gaps, visualizing paper relationships, drafting exportable literature reviews, and benchmarking text, retrieval, and vision accuracy.

---

## Key Features

- **Multi-PDF Ingestion + Image Extraction**: Parses PDFs page-by-page with PyMuPDF (`~500`-token chunks), skips tiny icons/logos, saves non-tiny embedded images and rendered figure/table pages under `data/uploads/<paper_id>/images/`, and avoids duplicates when re-ingesting a paper.
- **Gemini Vision Layer & Scanned-Page OCR**:
  - Analyzes figure/chart/table images for short descriptions, axis labels, legends, visible numbers, and JSON table rows—cached by SHA-256 image hash in PostgreSQL `llm_cache`, rate-limit retried, and capped per paper via `MAX_IMAGES_PER_PAPER`.
  - Automatically renders low-text scanned PDF pages and reads them with Gemini Vision when `VISION_ENABLED=true`, reporting clear per-paper progress (`processing images 3/9`, `completed`, `no readable text`).
- **Vision Workspace**: Dedicated gallery of all extracted figures, charts, diagrams, and tables across the project with filters (paper, type, page, description search), detail panel with clean rendered table rows, `"from figure/table"` confidence badges, source page links, single-image `"Re-run vision"`, `"Add to comparison"`, `"Ask about this image"`, and custom screenshot upload + Q&A.
- **Grounded RAG Q&A (Text, Voice & Image)**: Answers strictly from Chroma text and visual chunks with clickable `[Paper, p. X]` and `[Paper, p. X, Figure/Table]` citations (showing thumbnails that open the full rendered page in a side drawer), an **"Ask about an image"** box, and `"I don't know"` when unsupported.
- **Structured Auditing & Synthesis**: Comparison Table and Claims (with `"from figure/table"` badges for vision-derived values), Contradictions, Evidence Scores (`0–100`), Research Gaps (KMeans), interactive React Flow Paper Graph, Literature Review with Markdown export, How It Works guide, and Evaluation suite (`eval/labels.csv`, `eval/questions.csv`, `eval/vision_labels.csv`).
- **Deployment Ready**: Shared `APP_ACCESS_TOKEN` gate (no user accounts), per-IP rate limiting, `/health` probe, `Dockerfile`, `render.yaml`, and `DEPLOY.md`.

---

## Architecture

```mermaid
flowchart LR
    UI["React + Vite + Tailwind\nVision Workspace • Ask • Recharts • React Flow"] -->|REST / Multipart + Access Token| API["FastAPI Backend (:8000)\nRate Limiter + /health"]

    API --> Ingest["ingest.py\nPyMuPDF Text + Figure/Table PNGs + Scanned OCR"]
    Ingest --> Embed["all-MiniLM-L6-v2"]
    Embed --> Chroma[("ChromaDB\nText + Figure/Table Chunks")]

    API --> LLM["llm.py\nGemini Text & Vision + Backoff + Retry"]
    LLM <--> Cache[("PostgreSQL llm_cache\nSHA-256 Text & Image Hash")]

    API --> Vision["vision.py\nGallery • Re-run • Add to Comparison • Image Q&A"]
    API --> Extract["extract.py\nText + Vision Chunks (source_type='vision')"]
    API --> Audit["contradictions.py • evidence.py • gaps.py • graph.py • review.py"]
    API --> Eval["eval/evaluator.py\nExtraction, Retrieval & Vision Accuracy"]

    Extract --> PG[("PostgreSQL\nschema.sql")]
    Vision --> PG
    Audit --> PG
    Audit --> SK["scikit-learn KMeans"]
```

---

## Tech Stack

- **Frontend**: React 18, Vite, Tailwind CSS, React Router, Recharts, React Flow (`@xyflow/react`), Lucide Icons
- **Backend**: Python, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2, `psycopg[binary]`
- **Database & Vector Store**: PostgreSQL (`schema.sql` with idempotent `ALTER TABLE` upgrades) + ChromaDB
- **AI / ML**: PyMuPDF (`pymupdf`), `sentence-transformers` (`all-MiniLM-L6-v2`, `paraphrase-MiniLM-L3-v2`), `scikit-learn` (`KMeans`), Google Gemini (`google-genai`)

---

## Setup & Environment Variables

1. **Prerequisites**: Python 3.11+, Node.js 20+ & npm, PostgreSQL 14+ (`researchpilot` database), and a Google Gemini API key.
2. **Copy environment templates** (never commit `.env`):
   ```powershell
   copy .env.example .env
   copy frontend\.env.example frontend\.env
   ```
3. **Key environment variable names**:
   - Backend `.env`: `DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `VISION_ENABLED`, `MAX_IMAGES_PER_PAPER`, `APP_ACCESS_TOKEN` (leave blank for open local dev), `RATE_LIMIT_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS`, `CHROMA_PERSIST_DIR`, `UPLOAD_DIR`, `CORS_ORIGINS`.
   - Frontend `frontend/.env`: `VITE_API_URL`.
4. **Install dependencies**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   cd frontend
   npm install
   ```

---

## How to Run

Start the **FastAPI backend** (from project root):
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --reload-dir backend --host 0.0.0.0 --port 8000
```
- Health check: `http://localhost:8000/health`
- Swagger UI: `http://localhost:8000/docs`

Start the **React Vite frontend** (in a second terminal):
```powershell
cd frontend
npm run dev
```
- Web App: `http://localhost:5173`

Optional one-command sample loader for PDFs in `data/`:
```powershell
.\.venv\Scripts\python.exe seed.py
```

---

## Screenshots

- **Workspaces & Dashboard**: Project overview cards, paper-type distribution, and quick workflow navigation.
- **Vision Workspace**: Filterable thumbnail gallery of figures, charts, and tables, table-row JSON viewer, custom screenshot upload, and `"from figure/table"` badges.
- **Ask & Citation Drawer**: Inline `[Paper, p. X]` and `[Paper, p. X, Figure/Table]` pills with image thumbnails opening the full rendered page image in the side drawer, plus `"Ask about an image"`.
- **Evaluation Charts**: Extraction accuracy, 4-config retrieval hit rates, and `eval/vision_labels.csv` verification.

*(Add captured demo screenshots under `docs/screenshots/` as needed.)*

---

## Evaluation Results

Run via `POST /api/projects/{id}/eval/run` or the **Evaluation** page using `eval/labels.csv`, `eval/questions.csv`, and `eval/vision_labels.csv`:

### Per-Field Extraction Accuracy
| Field | Correct / Total | Accuracy |
| :--- | :---: | :---: |
| `method` | — / — | —% |
| `dataset` | — / — | —% |
| `metric` | — / — | —% |
| `value` | — / — | —% |
| `limitations` | — / — | —% |

### Retrieval Hit Rate (2 Chunk Sizes × 2 Embedding Models)
| Configuration | Hit@1 | Hit@3 | Hit@5 | PageHit@5 |
| :--- | :---: | :---: | :---: | :---: |
| `300 tok \| all-MiniLM-L6-v2` | —% | —% | —% | —% |
| `300 tok \| paraphrase-MiniLM-L3-v2` | —% | —% | —% | —% |
| `600 tok \| all-MiniLM-L6-v2` | —% | —% | —% | —% |
| `600 tok \| paraphrase-MiniLM-L3-v2` | —% | —% | —% | —% |

### Vision Extraction Accuracy (`eval/vision_labels.csv`)
| Dataset | Matched / Total | Accuracy |
| :--- | :---: | :---: |
| `eval/vision_labels.csv` | — / 10 | —% |

---

## Cost & Rate-Limit Notes

- Gemini Vision is only called for qualifying figure/table images (capped by `MAX_IMAGES_PER_PAPER`, default `15`) and low-text scanned pages when `VISION_ENABLED=true`.
- Every Gemini text, vision, and audio response is cached in PostgreSQL `llm_cache` by SHA-256 content/image hash, so re-running or re-ingesting identical images incurs zero repeat API cost.
- Uncached vision calls run sequentially (one paper at a time) with a short delay and exponential backoff (`2s`, `4s`, `8s`) on `429` rate limits.

---

## Limitations & Future Work

### Limitations
- **Dense Charts & Small Text**: Small numbers, overlapping labels, or low-contrast values in dense charts may be misread by vision models (values sourced from images are tagged `source_type="vision"` with a `"from figure/table"` badge).
- **Supported Formats**: Supports **text-based and scanned PDFs only** (plus PNG/JPG/WEBP images in Vision Workspace and Ask-about-an-Image); non-PDF document formats (e.g. DOCX/HTML) are not supported.
- **Long Papers (>85k chars)**: Structured extraction currently truncates page-annotated input at 85,000 characters.
- **Exact Task+Dataset Contradiction Grouping**: Claims on completely different datasets are not forced into conflict pairs.

### Future Work
- Bounding-box figure/table cropping (e.g. layout detection) before Gemini Vision calls to improve accuracy on multi-figure pages.
- Map-reduce structured extraction for 100+ page monographs.
- Semantic canonicalization of dataset/task names for broader contradiction detection.

For cloud deployment steps (Render + PostgreSQL + Vercel/Netlify), see [DEPLOY.md](DEPLOY.md).
