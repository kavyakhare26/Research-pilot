"""Phase 2 regression tests: DB migration, decoupled upload, section filtering, 429 retry/quota, JSON validation."""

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
from backend.extract import _build_page_annotated_text
from backend.ingest import release_embedding_model
from backend.main import app
from backend.models import Claim, Extraction, Limitation, Metric, Paper


def _make_academic_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Paper Title\nAbstract\nWe propose ResNet-X on CIFAR-100 achieving 92.4% accuracy.\n"
        "1. Method\nOur dual-attention residual encoder uses 10,000 samples.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "2. Experiments and Results\nOn CIFAR-100, ResNet-X reaches 92.4% F1.\n"
        "3. Limitations and Conclusion\nLimited by synthetic lighting only.\nReferences\n[1] Doe 2020.",
    )
    out = doc.tobytes()
    doc.close()
    return out


class TestPhase2Extraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="rp_p2_test_"))
        cls.settings = get_settings()
        cls.orig_upload = cls.settings.UPLOAD_DIR
        cls.orig_chroma = cls.settings.CHROMA_PERSIST_DIR
        cls.orig_key = cls.settings.GEMINI_API_KEY

        cls.settings.UPLOAD_DIR = str(cls.tmp_dir / "uploads")
        cls.settings.CHROMA_PERSIST_DIR = str(cls.tmp_dir / "chroma")
        cls.settings.GEMINI_API_KEY = "test-key-phase2"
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
        cls.engine.dispose()
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_safe_migration_preserves_existing_papers(self) -> None:
        mig_engine = create_engine("sqlite:///:memory:")
        with mig_engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE papers (id INTEGER PRIMARY KEY, project_id INTEGER, title TEXT, "
                    "filename TEXT, file_path TEXT, page_count INTEGER, paper_type TEXT, status TEXT)"
                )
            )
            conn.execute(text("CREATE TABLE extractions (id INTEGER PRIMARY KEY, paper_id INTEGER)"))
            conn.execute(
                text(
                    "INSERT INTO papers (id, project_id, title, filename, file_path, page_count, paper_type, status) "
                    "VALUES (1, 1, 'Paper A', 'a.pdf', '/tmp/a.pdf', 31, 'empirical', 'uploaded'), "
                    "(2, 1, 'Paper B', 'b.pdf', '/tmp/b.pdf', 20, 'empirical', 'extracted')"
                )
            )
            conn.execute(text("INSERT INTO extractions (id, paper_id) VALUES (1, 2)"))
            _ensure_paper_migrations(conn)
            rows = conn.execute(text("SELECT id, extraction_status, extraction_error FROM papers ORDER BY id")).fetchall()
            self.assertEqual(rows, [(1, "uploaded", None), (2, "done", None)])
        mig_engine.dispose()

    def test_decoupled_upload_section_filter_429_quota_and_rerun(self) -> None:
        proj = self.client.post("/api/projects", json={"name": "Phase2 Project"})
        self.assertEqual(proj.status_code, 201)
        pid = proj.json()["id"]

        # 1. Decoupled upload must succeed immediately without calling Gemini
        with patch("backend.llm.genai.Client") as mock_client_cls:
            up = self.client.post(
                f"/api/projects/{pid}/papers/upload",
                files={"files": ("paper1.pdf", _make_academic_pdf(), "application/pdf")},
            )
            self.assertEqual(up.status_code, 201, up.text)
            paper_info = up.json()[0]["paper"]
            self.assertEqual(paper_info["extraction_status"], "uploaded")
            self.assertIsNone(paper_info["extraction_error"])
            self.assertEqual(mock_client_cls.call_count, 0)
            paper_id = paper_info["id"]

        # 2. Verify relevant-section filtering strips References
        with self.SessionLocal() as db:
            paper_row = db.get(Paper, paper_id)
            filtered = _build_page_annotated_text(db, paper_row, max_chars=24000)
            self.assertIn("Abstract", filtered)
            self.assertIn("Method", filtered)
            self.assertIn("Limitations", filtered)
            self.assertNotIn("[1] Doe 2020", filtered)

        # 3. 429 quota error honors Retry-After (max 3 retries) and saves API quota exceeded
        class QuotaErr(Exception):
            headers = {"Retry-After": "1"}

        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = QuotaErr("429 RESOURCE_EXHAUSTED quota exceeded")
        with patch("backend.llm._get_genai_client", return_value=fake_client), patch("backend.llm.time.sleep") as mock_sleep:
            r_429 = self.client.post(f"/api/projects/{pid}/papers/{paper_id}/extract")
            self.assertEqual(r_429.status_code, 429, r_429.text)
            self.assertEqual(r_429.json()["detail"], "API quota exceeded")
            # 1 initial + 3 retries = 4 calls, sleeping 1s each time per Retry-After
            self.assertEqual(fake_client.models.generate_content.call_count, 4)
            self.assertEqual(mock_sleep.call_count, 3)

        st = self.client.get(f"/api/projects/{pid}/papers/{paper_id}/status")
        self.assertEqual(st.status_code, 200)
        self.assertEqual(st.json()["extraction_status"], "failed")
        self.assertEqual(st.json()["extraction_error"], "API quota exceeded")

        # 4. Retry / Re-run with invalid JSON once then valid JSON -> succeeds & marks done
        valid_payload = {
            "paper_type": "empirical",
            "task": "Image classification",
            "method": "ResNet-X",
            "dataset": "CIFAR-100",
            "dataset_size": "10,000 samples",
            "dataset_size_num": 10000,
            "metrics": [{"name": "F1", "raw_value": "92.4%", "value": 92.4, "unit": "%", "dataset": "CIFAR-100", "page_number": 2, "source_type": "text"}],
            "limitations": [{"limitation_text": "Limited by synthetic lighting", "page_number": 2}],
            "claims": [{"claim_text": "ResNet-X achieves 92.4% on CIFAR-100", "task": "Image classification", "dataset": "CIFAR-100", "method": "ResNet-X", "metric_name": "F1", "metric_value": 92.4, "unit": "%", "page_number": 2, "source_type": "text"}],
            "real_world_tested": False,
            "code_available": False,
        }
        fake_client.models.generate_content.side_effect = [
            SimpleNamespace(text="not valid json {{{"),
            SimpleNamespace(text="```json\n" + json.dumps(valid_payload) + "\n```"),
        ]
        with patch("backend.llm._get_genai_client", return_value=fake_client):
            r_ok = self.client.post(f"/api/projects/{pid}/papers/{paper_id}/extract?force=true")
            self.assertEqual(r_ok.status_code, 200, r_ok.text)
            body = r_ok.json()
            self.assertEqual(body["extraction_status"], "done")
            self.assertTrue(body["retried"])
            self.assertEqual(body["extraction"]["method"], "ResNet-X")

        st2 = self.client.get(f"/api/projects/{pid}/papers/{paper_id}/status")
        self.assertEqual(st2.json()["extraction_status"], "done")
        self.assertIsNone(st2.json()["extraction_error"])


if __name__ == "__main__":
    unittest.main()
