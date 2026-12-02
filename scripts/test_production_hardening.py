"""
Phase 12C Production Hardening & Security Verification Suite.

Verifies:
1. Unauthenticated local dev compatibility when API_AUTH_TOKEN is unset and REQUIRE_API_AUTH=false.
2. Token enforcement (401 on missing/wrong token, 200/valid pass on X-API-Key and Bearer) on protected write endpoints.
3. Fail-closed 503 when REQUIRE_API_AUTH=true and API_AUTH_TOKEN is unset.
4. GET /api/health exposes auth_required accurately while staying publicly readable.
5. Production CORS excludes wildcard '*' fallback.
6. Retention cleanup utility preserves recent files and deletes only files older than retention threshold.
"""

import importlib
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))

from backend.app.main import app  # noqa: E402
from backend.app import security  # noqa: E402
from scripts import cleanup_storage  # noqa: E402

client = TestClient(app)


class TestProductionHardening(unittest.TestCase):
    def test_health_stays_public_and_reports_auth_flag(self):
        with patch.dict(os.environ, {"API_AUTH_TOKEN": "", "REQUIRE_API_AUTH": "false"}, clear=False):
            res = client.get("/api/health")
            self.assertEqual(res.status_code, 200)
            self.assertIn("auth_required", res.json())
            self.assertFalse(res.json()["auth_required"])

        with patch.dict(os.environ, {"API_AUTH_TOKEN": "super-secret-test-key", "REQUIRE_API_AUTH": "true"}, clear=False):
            res = client.get("/api/health")
            self.assertEqual(res.status_code, 200)
            self.assertTrue(res.json()["auth_required"])

    def test_write_endpoints_reject_missing_or_wrong_token(self):
        protected_calls = [
            ("POST", "/api/analyze", {}),
            ("POST", "/api/detect-particles", {}),
            ("POST", "/api/calibration/profiles", {"json": {"name": "unauth-test", "scale_um_per_pixel": 1.0}}),
            ("POST", "/api/detections/nonexistent-session/review", {"json": {"particle_index": 0, "decision": "confirmed"}}),
            ("POST", "/api/detections/nonexistent-session/manual-particle", {"json": {"bbox": [1, 2, 10, 12], "label": "fiber"}}),
        ]
        with patch.dict(os.environ, {"API_AUTH_TOKEN": "phase12c-secret-token", "REQUIRE_API_AUTH": "true"}, clear=False):
            for method, path, kwargs in protected_calls:
                res_missing = client.request(method, path, **kwargs)
                self.assertEqual(res_missing.status_code, 401, f"{path} without token returned {res_missing.status_code}")

                res_wrong = client.request(method, path, headers={"X-API-Key": "wrong-token"}, **kwargs)
                self.assertEqual(res_wrong.status_code, 401, f"{path} with wrong token returned {res_wrong.status_code}")

    def test_valid_tokens_pass_auth_dependency(self):
        with patch.dict(os.environ, {"API_AUTH_TOKEN": "phase12c-secret-token", "REQUIRE_API_AUTH": "true"}, clear=False):
            # Missing upload file should reach FastAPI validation (422) rather than 401 when token matches
            res_key = client.post("/api/analyze", headers={"X-API-Key": "phase12c-secret-token"})
            self.assertEqual(res_key.status_code, 422)

            res_bearer = client.post(
                "/api/detect-particles",
                headers={"Authorization": "Bearer phase12c-secret-token"},
            )
            self.assertEqual(res_bearer.status_code, 422)

    def test_fail_closed_when_require_auth_set_without_token(self):
        with patch.dict(os.environ, {"API_AUTH_TOKEN": "", "REQUIRE_API_AUTH": "true"}, clear=False):
            self.assertTrue(security.is_auth_enabled())
            res = client.post("/api/calibration/profiles", json={"name": "test", "scale_um_per_pixel": 1.0})
            self.assertEqual(res.status_code, 503)

    def test_production_cors_never_falls_back_to_wildcard(self):
        saved_env = os.environ.get("APP_ENV")
        saved_origins = os.environ.get("ALLOWED_ORIGINS")
        try:
            os.environ["APP_ENV"] = "production"
            os.environ["ALLOWED_ORIGINS"] = "*"
            reloaded = importlib.reload(sys.modules["backend.app.main"])
            self.assertNotIn("*", reloaded.allowed_origins)
            self.assertEqual(reloaded.allowed_origins, ["http://localhost", "http://127.0.0.1"])
        finally:
            if saved_env is None:
                os.environ.pop("APP_ENV", None)
            else:
                os.environ["APP_ENV"] = saved_env
            if saved_origins is None:
                os.environ.pop("ALLOWED_ORIGINS", None)
            else:
                os.environ["ALLOWED_ORIGINS"] = saved_origins
            importlib.reload(sys.modules["backend.app.main"])

    def test_storage_retention_prunes_only_expired_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            old_file = root / "old_heatmap.png"
            fresh_file = root / "fresh_heatmap.png"
            dot_file = root / ".gitkeep"

            old_file.write_bytes(b"old-data")
            fresh_file.write_bytes(b"new-data")
            dot_file.write_bytes(b"")

            old_time = time.time() - (45 * 86400)
            os.utime(old_file, (old_time, old_time))

            cutoff = time.time() - (30 * 86400)

            dry_count, dry_bytes = cleanup_storage.prune_directory(root, cutoff, dry_run=True)
            self.assertEqual(dry_count, 1)
            self.assertEqual(dry_bytes, len(b"old-data"))
            self.assertTrue(old_file.exists())

            count, size_bytes = cleanup_storage.prune_directory(root, cutoff, dry_run=False)
            self.assertEqual(count, 1)
            self.assertEqual(size_bytes, len(b"old-data"))
            self.assertFalse(old_file.exists())
            self.assertTrue(fresh_file.exists())
            self.assertTrue(dot_file.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
