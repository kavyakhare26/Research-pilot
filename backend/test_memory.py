"""Memory optimization, concurrency guard, upload limits, and feature regression tests."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.database import Base, get_db
from backend.ingest import compress_image_bytes, release_embedding_model
from backend.main import app
from backend.memory import get_memory_mb, heavy_operation_guard, trim_memory


def _make_pdf_bytes(num_pages: int = 2, text: str = "Sample scientific abstract about transformer accuracy 94.5%.") -> bytes:
    doc = pymupdf.open()
    for i in range(num_pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1}: {text}")
    data = doc.tobytes()
    doc.close()
    return data


class TestMemoryOptimizations(unittest.TestCase):
    """Verify RAM safeguards, streaming upload limits, image compression, and core endpoints."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="rp_mem_test_"))
        cls.settings = get_settings()
        cls.orig_upload_dir = cls.settings.UPLOAD_DIR
        cls.orig_chroma_dir = cls.settings.CHROMA_PERSIST_DIR
        cls.orig_vision = cls.settings.VISION_ENABLED
        cls.orig_max_mb = cls.settings.MAX_PDF_SIZE_MB
        cls.orig_max_pages = cls.settings.MAX_PDF_PAGES

        cls.settings.UPLOAD_DIR = str(cls.tmp_dir / "uploads")
        cls.settings.CHROMA_PERSIST_DIR = str(cls.tmp_dir / "chroma")
        cls.settings.VISION_ENABLED = False
        cls.settings.ensure_directories()

        cls.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        # Filter PostgreSQL-only JSONB/ARRAY tables cleanly if needed
        for tbl in Base.metadata.sorted_tables:
            try:
                tbl.create(bind=cls.engine)
            except Exception:
                pass
        cls.SessionLocal = sessionmaker(bind=cls.engine, autocommit=False, autoflush=False)

        def _override_get_db():
            session = cls.SessionLocal()
            try:
                yield session
            finally:
                session.close()

        app.dependency_overrides[get_db] = _override_get_db
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls) -> None:
        app.dependency_overrides.clear()
        release_embedding_model()
        cls.settings.UPLOAD_DIR = cls.orig_upload_dir
        cls.settings.CHROMA_PERSIST_DIR = cls.orig_chroma_dir
        cls.settings.VISION_ENABLED = cls.orig_vision
        cls.settings.MAX_PDF_SIZE_MB = cls.orig_max_mb
        cls.settings.MAX_PDF_PAGES = cls.orig_max_pages
        cls.engine.dispose()
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_memory_diagnostics_and_guard(self) -> None:
        rss = get_memory_mb()
        self.assertIsInstance(rss, float)
        self.assertGreaterEqual(rss, 0.0)
        with heavy_operation_guard("unit_test_op"):
            trimmed = trim_memory()
            self.assertGreaterEqual(trimmed, 0.0)

    def test_compress_image_bytes_downscales_large_png(self) -> None:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2400, 1600), False)
        raw_png = pix.tobytes("png")
        pix = None

        out_bytes, out_mime = compress_image_bytes(raw_png, mime_type="image/png", max_dim=1280)
        self.assertEqual(out_mime, "image/jpeg")
        out_pix = pymupdf.Pixmap(out_bytes)
        self.assertLessEqual(max(out_pix.width, out_pix.height), 1280)
        out_pix = None

    def test_health_auth_upload_limits_and_cleanup(self) -> None:
        # 1. Health includes memory_mb
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertIn("memory_mb", h.json())

        # 2. Register + create project
        reg = self.client.post(
            "/api/auth/register",
            json={"email": "memtest@example.com", "full_name": "Mem Tester", "password": "password123"},
        )
        self.assertEqual(reg.status_code, 201, reg.text)
        token = reg.json()["access_token"]
        auth_headers = {"Authorization": f"Bearer {token}"}

        proj = self.client.post("/api/projects", json={"name": "Memory Audit"}, headers=auth_headers)
        self.assertEqual(proj.status_code, 201, proj.text)
        proj_id = proj.json()["id"]

        # 3. Enforce MAX_PDF_SIZE_MB cleanly via streaming (413)
        with patch.object(self.settings, "MAX_PDF_SIZE_MB", 1):
            oversized = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 512))
            r_413 = self.client.post(
                f"/api/projects/{proj_id}/papers/upload",
                files={"files": ("big.pdf", oversized, "application/pdf")},
                headers=auth_headers,
            )
            self.assertEqual(r_413.status_code, 413, r_413.text)

        # 4. Enforce MAX_PDF_PAGES cleanly (422)
        with patch.object(self.settings, "MAX_PDF_PAGES", 2):
            three_page_pdf = _make_pdf_bytes(num_pages=3)
            r_422 = self.client.post(
                f"/api/projects/{proj_id}/papers/upload",
                files={"files": ("long.pdf", three_page_pdf, "application/pdf")},
                headers=auth_headers,
            )
            self.assertEqual(r_422.status_code, 422, r_422.text)
            self.assertIn("page limit", r_422.json()["detail"].lower())

        # 5. Valid small PDF upload -> ingestion + release_embedding_model
        valid_pdf = _make_pdf_bytes(num_pages=1)
        r_ok = self.client.post(
            f"/api/projects/{proj_id}/papers/upload",
            files={"files": ("valid.pdf", valid_pdf, "application/pdf")},
            headers=auth_headers,
        )
        self.assertEqual(r_ok.status_code, 201, r_ok.text)
        self.assertEqual(len(r_ok.json()), 1)
        self.assertGreaterEqual(r_ok.json()[0]["chunks_created"], 1)
        proj_upload_dir = Path(self.settings.UPLOAD_DIR) / f"project_{proj_id}"
        self.assertTrue(proj_upload_dir.exists())

        # 6. Deleting the project cleans up uploaded PDFs and image folders from disk/tmpfs
        r_del = self.client.delete(f"/api/projects/{proj_id}", headers=auth_headers)
        self.assertEqual(r_del.status_code, 204, r_del.text)
        self.assertFalse(proj_upload_dir.exists())
        release_embedding_model()

    def test_genai_client_singleton_and_eval_single_load_per_model(self) -> None:
        from unittest.mock import MagicMock
        import numpy as np

        from backend import llm
        from backend.eval import evaluator
        from backend.ingest import PageText
        from backend.models import Paper

        with patch.object(self.settings, "GEMINI_API_KEY", "test-key-123"):
            with patch("backend.llm.genai.Client", side_effect=[MagicMock(), MagicMock()]) as mock_cls:
                llm._GENAI_CLIENT = None
                llm._GENAI_API_KEY = ""
                c1 = llm._get_genai_client()
                c2 = llm._get_genai_client()
                self.assertIs(c1, c2)
                self.assertEqual(mock_cls.call_count, 1)
                llm._GENAI_CLIENT = None
                llm._GENAI_API_KEY = ""

        fake_paper = Paper(id=1, project_id=1, title="Test Paper", filename="test.pdf", file_path="missing.pdf")
        fake_model = MagicMock()
        fake_model.encode.side_effect = lambda texts, **kw: np.ones((len(texts), 4), dtype=np.float32)

        with patch("backend.eval.evaluator.extract_pdf_pages", return_value=("Test Paper", [PageText(1, "word " * 80)])), \
             patch("pathlib.Path.exists", return_value=True), \
             patch("backend.eval.evaluator._load_eval_model", return_value=(fake_model, True)) as mock_load:
            comps, _ = evaluator.evaluate_retrieval_configs(
                [fake_paper],
                [{"question": "What accuracy?", "expected_paper": "test", "expected_page": "1"}],
                chunk_sizes=(300, 600),
                embedding_models=("all-MiniLM-L6-v2", "paraphrase-MiniLM-L3-v2"),
            )
            self.assertEqual(mock_load.call_count, 2)
            self.assertEqual(len(comps), 4)


if __name__ == "__main__":
    unittest.main()
