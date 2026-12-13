"""CORS and health endpoint regression tests for ResearchPilot."""

import unittest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import Settings
from backend.database import get_db
from backend.main import app
from backend.models import Paper, Project, User


class TestCorsAndHealth(unittest.TestCase):
    """Verify production/preview Vercel CORS handling, credentials safety, and /health."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        for table in (User.__table__, Project.__table__, Paper.__table__):
            table.indexes = {idx for idx in table.indexes if "gin" not in idx.name.lower()}
            table.create(bind=cls.engine)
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
        cls.engine.dispose()

    def test_cors_origins_normalization_and_defaults(self) -> None:
        custom = Settings(CORS_ORIGINS="https://research-pilot-zbd1.vercel.app/, *, http://localhost:5173/")
        self.assertNotIn("*", custom.cors_origins_list)
        self.assertIn("https://research-pilot-zbd1.vercel.app", custom.cors_origins_list)
        self.assertIn("https://research-pilot.vercel.app", custom.cors_origins_list)
        self.assertIn("http://localhost:5173", custom.cors_origins_list)

    def test_health_endpoint_with_production_origin(self) -> None:
        resp = self.client.get("/health", headers={"Origin": "https://research-pilot-zbd1.vercel.app"})
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(payload.get("status"), "ok")
        self.assertIn("database", payload)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "https://research-pilot-zbd1.vercel.app")
        self.assertEqual(resp.headers.get("access-control-allow-credentials"), "true")

    def test_options_preflight_projects_and_access_for_allowed_origins(self) -> None:
        allowed_origins = [
            "https://research-pilot-zbd1.vercel.app",
            "https://research-pilot-zbd1-git-main-kavya2611.vercel.app",
            "https://research-pilot.vercel.app",
            "https://research-pilot-git-main-kavya.vercel.app",
            "http://localhost:5173",
            "http://localhost:5174",
        ]
        for origin in allowed_origins:
            with self.subTest(origin=origin):
                opt_projects = self.client.options(
                    "/api/projects",
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "GET",
                        "Access-Control-Request-Headers": "authorization,content-type",
                    },
                )
                self.assertEqual(opt_projects.status_code, 200, opt_projects.text)
                self.assertEqual(opt_projects.headers.get("access-control-allow-origin"), origin)
                self.assertEqual(opt_projects.headers.get("access-control-allow-credentials"), "true")

                opt_access = self.client.options(
                    "/api/access/status",
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "GET",
                        "Access-Control-Request-Headers": "authorization,content-type",
                    },
                )
                self.assertEqual(opt_access.status_code, 200, opt_access.text)
                self.assertEqual(opt_access.headers.get("access-control-allow-origin"), origin)

                get_projects = self.client.get("/api/projects", headers={"Origin": origin})
                self.assertEqual(get_projects.status_code, 200)
                self.assertEqual(get_projects.headers.get("access-control-allow-origin"), origin)

    def test_disallowed_origins_rejected(self) -> None:
        for origin in ("https://evil.example.com", "https://other-project.vercel.app"):
            with self.subTest(origin=origin):
                resp = self.client.options(
                    "/api/projects",
                    headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
                )
                self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
