"""Phase 3 tests: auto-rebuilding Paper Graph, Research Gaps, Evidence, Matrix, Claims, Contradictions."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.database import Base, get_db
from backend.ingest import release_embedding_model
from backend.main import app


def _make_pdf(title: str, body: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), f"{title}\nAbstract\n{body}")
    data = doc.tobytes()
    doc.close()
    return data


class TestPhase3DataFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="rp_p3_test_"))
        cls.settings = get_settings()
        cls.orig_upload = cls.settings.UPLOAD_DIR
        cls.orig_chroma = cls.settings.CHROMA_PERSIST_DIR
        cls.orig_key = cls.settings.GEMINI_API_KEY

        cls.settings.UPLOAD_DIR = str(cls.tmp_dir / "uploads")
        cls.settings.CHROMA_PERSIST_DIR = str(cls.tmp_dir / "chroma")
        cls.settings.GEMINI_API_KEY = "test-key-phase3"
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

    def test_extraction_rebuilds_matrix_claims_evidence_gaps_graph_contradictions(self) -> None:
        proj = self.client.post("/api/projects", json={"name": "Phase3 Flow"})
        self.assertEqual(proj.status_code, 201)
        pid = proj.json()["id"]

        pdf1 = _make_pdf("Paper One", "We use ResNet-50 on CIFAR-100 achieving 91.0% accuracy. Limited by small dataset size.")
        pdf2 = _make_pdf("Paper Two", "We evaluate ResNet-50 (PyTorch) on CIFAR-100 achieving 78.0% accuracy. Limited by dataset noise.")

        up = self.client.post(
            f"/api/projects/{pid}/papers/upload",
            files=[
                ("files", ("p1.pdf", pdf1, "application/pdf")),
                ("files", ("p2.pdf", pdf2, "application/pdf")),
            ],
        )
        self.assertEqual(up.status_code, 201, up.text)

        ext1 = {
            "paper_type": "empirical",
            "task": "Classification",
            "method": "ResNet-50",
            "dataset": "CIFAR-100",
            "dataset_size": "50,000 images",
            "dataset_size_num": 50000,
            "metrics": [{"name": "Accuracy", "raw_value": "91.0%", "value": 91.0, "unit": "%", "dataset": "CIFAR-100", "page_number": 1, "source_type": "text"}],
            "limitations": [{"limitation_text": "Limited by small curated dataset size", "page_number": 1}],
            "claims": [{"claim_text": "ResNet-50 gets 91.0% on CIFAR-100", "task": "Classification", "dataset": "CIFAR-100", "method": "ResNet-50", "metric_name": "Accuracy", "metric_value": 91.0, "unit": "%", "page_number": 1, "source_type": "text"}],
            "real_world_tested": True,
            "code_available": True,
        }
        ext2 = {
            "paper_type": "empirical",
            "task": "Classification",
            "method": "ResNet-50 (PyTorch)",
            "dataset": "CIFAR-100",
            "dataset_size": "50,000 images",
            "dataset_size_num": 50000,
            "metrics": [{"name": "Accuracy", "raw_value": "78.0%", "value": 78.0, "unit": "%", "dataset": "CIFAR-100", "page_number": 1, "source_type": "text"}],
            "limitations": [{"limitation_text": "Limited by dataset label noise", "page_number": 1}],
            "claims": [{"claim_text": "ResNet-50 gets 78.0% on CIFAR-100", "task": "Classification", "dataset": "CIFAR-100", "method": "ResNet-50", "metric_name": "Accuracy", "metric_value": 78.0, "unit": "%", "page_number": 1, "source_type": "text"}],
            "real_world_tested": False,
            "code_available": True,
        }
        gap_json = {
            "gap_statement": "Both papers are constrained by dataset quality and size.",
            "suggested_direction": "Benchmark on larger real-world noisy datasets.",
        }
        contradiction_json = {
            "label": "disagree",
            "explanation": "Paper One reports 91% while Paper Two reports 78% on CIFAR-100.",
        }

        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = [
            SimpleNamespace(text=json.dumps(ext1)),
            SimpleNamespace(text=json.dumps(ext2)),
            SimpleNamespace(text=json.dumps(gap_json)),
            SimpleNamespace(text=json.dumps(gap_json)),
            SimpleNamespace(text=json.dumps(contradiction_json)),
        ]
        with patch("backend.llm._get_genai_client", return_value=fake_client):
            r_all = self.client.post(f"/api/projects/{pid}/extract-all")
            self.assertEqual(r_all.status_code, 200, r_all.text)
            self.assertTrue(all(x["extraction_status"] == "done" for x in r_all.json()))

            # Matrix populated
            matrix = self.client.get(f"/api/projects/{pid}/matrix").json()
            self.assertEqual(matrix["extracted_papers"], 2)
            self.assertEqual(matrix["total_papers"], 2)
            self.assertTrue(all(row["method"] and row["dataset"] for row in matrix["rows"]))

            # Claims populated
            claims = self.client.get(f"/api/projects/{pid}/claims").json()
            self.assertEqual(len(claims), 2)

            # Evidence scores populated automatically
            ev = self.client.get(f"/api/projects/{pid}/evidence").json()
            self.assertGreater(ev["average_score"], 0)

            # Research gaps populated automatically
            gaps = self.client.get(f"/api/projects/{pid}/gaps").json()
            self.assertGreaterEqual(gaps["clusters_found"], 1)

            # Graph has paper nodes, gap nodes, and edges linking them
            graph = self.client.get(f"/api/projects/{pid}/graph").json()
            node_types = {n["type"] for n in graph["nodes"]}
            self.assertIn("paperNode", node_types)
            self.assertIn("gapNode", node_types)
            self.assertGreaterEqual(len(graph["edges"]), 2)

            # Refresh Graph endpoint rebuilds and returns edges + gap nodes
            refreshed = self.client.post(f"/api/projects/{pid}/graph/refresh")
            self.assertEqual(refreshed.status_code, 200, refreshed.text)
            self.assertGreaterEqual(len(refreshed.json()["edges"]), 2)

            # Contradictions reads newly extracted claims
            contra = self.client.post(f"/api/projects/{pid}/contradictions/detect")
            self.assertEqual(contra.status_code, 200, contra.text)
            self.assertEqual(contra.json()["disagreements_count"], 1)


if __name__ == "__main__":
    unittest.main()
