"""Regression tests for DB-stored text/image persistence, 0-chunk repair/reprocess, and Vision byte fallback."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.database import Base, _ensure_paper_migrations, get_db
from backend.ingest import release_embedding_model
from backend.main import app
from backend.models import Paper, PaperImage


def _make_pdf_with_figure() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Contrastive Code Detection\nAbstract\nFigure 1 shows 95.1% F1 on CodeBench.\n"
        "1. Method\nWe propose InfoNCE contrastive pretraining.\n"
        "2. Limitations\nLimited to Python repositories.",
    )
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 220, 180), False)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(72, 220, 292, 400), pixmap=pix)
    pix = None
    data = doc.tobytes()
    doc.close()
    return data


class TestReprocessAndDbPersistence(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="rp_reproc_test_"))
        cls.settings = get_settings()
        cls.orig_upload = cls.settings.UPLOAD_DIR
        cls.orig_chroma = cls.settings.CHROMA_PERSIST_DIR
        cls.orig_key = cls.settings.GEMINI_API_KEY
        cls.orig_vision = cls.settings.VISION_ENABLED

        cls.settings.UPLOAD_DIR = str(cls.tmp_dir / "uploads")
        cls.settings.CHROMA_PERSIST_DIR = str(cls.tmp_dir / "chroma")
        cls.settings.GEMINI_API_KEY = "test-key-reprocess"
        cls.settings.VISION_ENABLED = True
        cls.settings.ensure_directories()

        cls.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        for tbl in Base.metadata.sorted_tables:
            tbl.create(bind=cls.engine)
        cls.SessionLocal = sessionmaker(bind=cls.engine, autocommit=False, autoflush=False)

        def _override_get_db():
            s = cls.SessionLocal()
            try:
                yield s
            finally:
                s.close()

        app.dependency_overrides[get_db] = _override_get_db
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls) -> None:
        app.dependency_overrides.clear()
        release_embedding_model()
        cls.settings.UPLOAD_DIR = cls.orig_upload
        cls.settings.CHROMA_PERSIST_DIR = cls.orig_chroma
        cls.settings.GEMINI_API_KEY = cls.orig_key
        cls.settings.VISION_ENABLED = cls.orig_vision
        cls.engine.dispose()
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_migration_flags_zero_chunk_papers_and_reprocess_missing_file(self) -> None:
        mig_engine = create_engine("sqlite:///:memory:")
        with mig_engine.begin() as conn:
            conn.execute(text("CREATE TABLE projects (id INTEGER PRIMARY KEY, name TEXT)"))
            conn.execute(
                text(
                    "CREATE TABLE papers (id INTEGER PRIMARY KEY, project_id INTEGER, title TEXT, "
                    "filename TEXT, file_path TEXT, page_count INTEGER, paper_type TEXT, status TEXT)"
                )
            )
            conn.execute(text("CREATE TABLE chunks (id INTEGER PRIMARY KEY, paper_id INTEGER)"))
            conn.execute(text("CREATE TABLE vision_uploads (id INTEGER PRIMARY KEY, project_id INTEGER)"))
            conn.execute(text("CREATE TABLE extractions (id INTEGER PRIMARY KEY, paper_id INTEGER)"))
            conn.execute(text("INSERT INTO projects VALUES (1, 'Proj')"))
            conn.execute(
                text(
                    "INSERT INTO papers VALUES (10, 1, 'Broken Zero', 'z.pdf', '/nonexistent/z.pdf', 31, 'empirical', 'uploaded'), "
                    "(11, 1, 'Healthy', 'h.pdf', '/nonexistent/h.pdf', 10, 'empirical', 'uploaded')"
                )
            )
            conn.execute(text("INSERT INTO chunks VALUES (1, 11)"))
            _ensure_paper_migrations(conn)
            r10 = conn.execute(text("SELECT ingestion_status, ingestion_error FROM papers WHERE id = 10")).fetchone()
            r11 = conn.execute(text("SELECT ingestion_status FROM papers WHERE id = 11")).fetchone()
            self.assertEqual(r10[0], "failed")
            self.assertIn("chunks missing", r10[1].lower())
            self.assertEqual(r11[0], "ready")
        mig_engine.dispose()

        # Verify reprocess on a 0-chunk paper with neither DB text nor file on disk returns exact message
        proj = self.client.post("/api/projects", json={"name": "Missing File Proj"})
        pid = proj.json()["id"]
        with self.SessionLocal() as db:
            orphan = Paper(
                project_id=pid,
                title="Orphan Zero",
                filename="orphan.pdf",
                file_path="/nonexistent/orphan.pdf",
                page_count=31,
                status="uploaded",
                ingestion_status="failed",
                extraction_status="uploaded",
            )
            db.add(orphan)
            db.commit()
            db.refresh(orphan)
            orphan_id = orphan.id

        r_miss = self.client.post(f"/api/projects/{pid}/papers/{orphan_id}/reprocess")
        self.assertEqual(r_miss.status_code, 422, r_miss.text)
        self.assertEqual(r_miss.json()["detail"], "File missing, please re-upload this paper")

    def test_reprocess_from_db_text_and_vision_from_db_bytes_after_tmp_wipe(self) -> None:
        proj = self.client.post("/api/projects", json={"name": "DB Persistence Proj"})
        pid = proj.json()["id"]

        up = self.client.post(
            f"/api/projects/{pid}/papers/upload",
            files={"files": ("contrastive.pdf", _make_pdf_with_figure(), "application/pdf")},
        )
        self.assertEqual(up.status_code, 201, up.text)
        paper_info = up.json()[0]["paper"]
        paper_id = paper_info["id"]
        self.assertEqual(paper_info["ingestion_status"], "ready")
        self.assertGreaterEqual(paper_info["chunk_count"], 1)
        self.assertGreaterEqual(paper_info["images_count"], 1)

        # Simulate Render ephemeral /tmp wipe: delete PDF & image files from disk!
        with self.SessionLocal() as db:
            p_row = db.get(Paper, paper_id)
            self.assertIsNotNone(p_row.pages_json)
            self.assertTrue(p_row.full_text)
            Path(p_row.file_path).unlink(missing_ok=True)
            img_rows = db.query(PaperImage).filter(PaperImage.paper_id == paper_id).all()
            self.assertGreaterEqual(len(img_rows), 1)
            self.assertTrue(all(bool(ir.image_data) for ir in img_rows))
            # Clear text chunks to prove Re-process rebuilds them cleanly from DB without PDF on disk
            db.execute(text("DELETE FROM chunks WHERE paper_id = :pid"), {"pid": paper_id})
            db.commit()

        shutil.rmtree(Path(self.settings.UPLOAD_DIR), ignore_errors=True)

        # Verify Vision quota failure sets clear vision error without breaking chunk rebuild
        class QuotaErr(Exception):
            pass

        quota_client = MagicMock()
        quota_client.models.generate_content.side_effect = QuotaErr("429 quota exceeded")
        with patch("backend.llm._get_genai_client", return_value=quota_client), patch("backend.llm.time.sleep"):
            r_vis_fail = self.client.post(f"/api/projects/{pid}/papers/{paper_id}/vision/process")
            self.assertEqual(r_vis_fail.status_code, 429, r_vis_fail.text)
            st_vis = self.client.get(f"/api/projects/{pid}/papers/{paper_id}/status")
            self.assertIn("api quota exceeded", st_vis.json()["vision_status"].lower())

        # Now mock working Gemini responses for Vision + Extraction + Gap synthesis during Re-process!
        vis_json = {
            "type": "figure",
            "description": "Contrastive F1 chart showing 95.1% on CodeBench.",
            "axis_labels": {"x": "Method", "y": "F1"},
            "legend": ["InfoNCE"],
            "visible_numbers": [{"label": "CodeBench F1", "value": "95.1%"}],
            "table_rows": [],
        }
        ext_json = {
            "paper_type": "empirical",
            "task": "LLM code detection",
            "method": "InfoNCE contrastive pretraining",
            "dataset": "CodeBench",
            "dataset_size": "5,000 samples",
            "dataset_size_num": 5000,
            "metrics": [{"name": "F1", "raw_value": "95.1%", "value": 95.1, "unit": "%", "dataset": "CodeBench", "page_number": 1, "source_type": "vision"}],
            "limitations": [{"limitation_text": "Limited to Python repositories", "page_number": 1}],
            "claims": [{"claim_text": "InfoNCE reaches 95.1% F1 on CodeBench", "task": "LLM code detection", "dataset": "CodeBench", "method": "InfoNCE", "metric_name": "F1", "metric_value": 95.1, "unit": "%", "page_number": 1, "source_type": "vision"}],
            "real_world_tested": False,
            "code_available": True,
        }
        gap_json = {"gap_statement": "Needs multi-language evaluation.", "suggested_direction": "Test beyond Python."}
        ok_client = MagicMock()
        ok_client.models.generate_content.side_effect = [
            SimpleNamespace(text=json.dumps(vis_json)),
            SimpleNamespace(text=json.dumps(vis_json)),
            SimpleNamespace(text=json.dumps(ext_json)),
            SimpleNamespace(text=json.dumps(gap_json)),
        ]
        with patch("backend.llm._get_genai_client", return_value=ok_client), patch("backend.ingest.time.sleep"):
            reproc = self.client.post(f"/api/projects/{pid}/papers/{paper_id}/reprocess")
            self.assertEqual(reproc.status_code, 200, reproc.text)
            data = reproc.json()
            self.assertEqual(data["ingestion_status"], "ready")
            self.assertEqual(data["extraction_status"], "done")
            self.assertGreaterEqual(data["chunks_created"], 2)

            # Verify stored chunk image endpoint serves DB image bytes even with /tmp wiped!
            items = self.client.get(f"/api/projects/{pid}/vision/items").json()["items"]
            self.assertGreaterEqual(len(items), 1)
            img_res = self.client.get(items[0]["image_url"])
            self.assertEqual(img_res.status_code, 200)
            self.assertGreater(len(img_res.content), 100)


if __name__ == "__main__":
    unittest.main()
