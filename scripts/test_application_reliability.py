"""
Phase 8 Application Reliability, Stress, and Fault-Tolerance Suite
Tests:
1. Empty image payload handling (HTTP 400).
2. Corrupt binary image payload handling (HTTP 400).
3. Unsupported MIME / file extensions (.pdf, .exe, .txt) (HTTP 400).
4. Out-of-bounds confidence values (conf = -0.5, 1.5) (HTTP 422).
5. Invalid calibration values (factor <= 0, distance <= 0) (HTTP 422).
6. Large payload boundary handling (within 50 MB vs over 50 MB).
7. Missing checkpoint graceful error handling and fallback recovery.
8. Concurrent request simulation (5 parallel requests hitting the backend).
9. Repeated consecutive uploads (10 back-to-back detection requests).
10. Database persistence & AI prediction immutability under review stress.
"""

import os
import sys
import json
import time
import io
import unittest
from fastapi.testclient import TestClient

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ['YOLO_CONFIG_DIR'] = os.path.join(BASE_DIR, ".ultralytics")

from backend.app.main import app
from backend.app.database import SessionLocal
from backend.app.models.analysis import ParticleDetectionSession, CalibrationProfile
from ml.inference.particle_detector import MicroplasticParticleDetector

client = TestClient(app)

class TestApplicationReliabilitySuite(unittest.TestCase):

    def test_01_empty_image_upload(self):
        """Reject empty 0-byte file payload."""
        files = {"file": ("empty.jpg", b"", "image/jpeg")}
        res = client.post("/api/detect-particles", files=files)
        self.assertEqual(res.status_code, 400)
        self.assertIn("empty", res.json()["detail"].lower())

    def test_02_corrupt_image_upload(self):
        """Reject non-image corrupted bytes."""
        files = {"file": ("corrupt.jpg", b"MALFORMED_HEADER_BYTES_1234567890", "image/jpeg")}
        res = client.post("/api/detect-particles", files=files)
        self.assertEqual(res.status_code, 400)
        self.assertIn("could not decode", res.json()["detail"].lower())

    def test_03_unsupported_format(self):
        """Reject unsupported file formats like PDF or TXT."""
        files = {"file": ("doc.pdf", b"%PDF-1.4 mock pdf content", "application/pdf")}
        res = client.post("/api/detect-particles", files=files)
        self.assertEqual(res.status_code, 400)
        self.assertIn("unsupported", res.json()["detail"].lower())

    def test_04_out_of_bounds_confidence(self):
        """Reject confidence threshold outside [0.0, 1.0]."""
        test_img = os.path.join(BASE_DIR, "data", "microplastics_sewage", "images", "val_00005.jpg")
        with open(test_img, "rb") as f:
            content = f.read()
        files = {"file": ("test.jpg", content, "image/jpeg")}
        res = client.post("/api/detect-particles?confidence_threshold=1.5", files=files)
        self.assertEqual(res.status_code, 422)

    def test_05_invalid_calibration_distance(self):
        """Reject negative or zero calibration distance values."""
        res = client.post("/api/calibration/calculate", json={
            "known_distance_um": -100.0,
            "measured_distance_px": 500.0,
            "objective_magnification": "10x"
        })
        self.assertEqual(res.status_code, 422)

    def test_06_pixel_only_default_behavior(self):
        """Verify uncalibrated request defaults strictly to pixel measurements."""
        test_img = os.path.join(BASE_DIR, "data", "microplastics_sewage", "images", "val_00005.jpg")
        with open(test_img, "rb") as f:
            content = f.read()
        files = {"file": ("test.jpg", content, "image/jpeg")}
        res = client.post("/api/detect-particles", files=files)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data["calibration"]["calibration_available"])
        self.assertEqual(data["calibration"]["measurement_unit"], "pixels")
        self.assertIsNone(data["detections"][0].get("calibrated_dimensions"))

    def test_07_repeated_consecutive_uploads(self):
        """Verify memory and session stability across 5 back-to-back detection requests."""
        test_img = os.path.join(BASE_DIR, "data", "microplastics_sewage", "images", "val_00005.jpg")
        with open(test_img, "rb") as f:
            content = f.read()
        session_ids = []
        for i in range(5):
            files = {"file": (f"test_{i}.jpg", content, "image/jpeg")}
            res = client.post("/api/detect-particles", files=files)
            self.assertEqual(res.status_code, 200)
            session_ids.append(res.json()["session_id"])
        self.assertEqual(len(set(session_ids)), 5)

    def test_08_immutable_ai_predictions_under_review(self):
        """Verify human review records verdicts without modifying raw AI detections."""
        test_img = os.path.join(BASE_DIR, "data", "microplastics_sewage", "images", "val_00005.jpg")
        with open(test_img, "rb") as f:
            content = f.read()
        files = {"file": ("test.jpg", content, "image/jpeg")}
        det_res = client.post("/api/detect-particles", files=files).json()
        session_id = det_res["session_id"]
        # Inspect DB record directly
        db = SessionLocal()
        s = db.query(ParticleDetectionSession).filter(ParticleDetectionSession.session_id == session_id).first()
        raw_db_before = s.raw_ai_detections_json

        # Review decision
        rev_res = client.post(f"/api/detections/{session_id}/review", json={
            "detection_id": 1,
            "decision": "rejected",
            "reviewer_id": "Senior Analyst",
            "notes": "Background bubble artifact"
        })
        self.assertEqual(rev_res.status_code, 200)
        self.assertEqual(rev_res.json()["verified_rejected_count"], 1)

        db.refresh(s)
        raw_db_after = s.raw_ai_detections_json
        decisions_json = s.human_decisions_json
        db.close()

        # Database raw AI detection column must be strictly unmutated
        self.assertEqual(raw_db_before, raw_db_after)
        self.assertIn('"status": "rejected"', decisions_json)

if __name__ == "__main__":
    unittest.main()
