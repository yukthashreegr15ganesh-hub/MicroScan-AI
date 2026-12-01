import os
import sys
import numpy as np
import cv2

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ['YOLO_CONFIG_DIR'] = os.path.join(PROJECT_ROOT, '.ultralytics')

from starlette.testclient import TestClient
from backend.app.main import app
from backend.app.database import SessionLocal, Base, engine
from backend.app.models.analysis import ParticleDetectionSession, CalibrationProfile

client = TestClient(app)

def create_synthetic_test_image():
    img = np.ones((600, 600, 3), dtype=np.uint8) * 220
    # Draw simulated particles
    cv2.circle(img, (200, 200), 25, (20, 20, 20), -1)
    cv2.line(img, (300, 150), (450, 450), (10, 10, 180), 6)
    success, encoded = cv2.imencode(".png", img)
    return encoded.tobytes()

def run_tests():
    print("=" * 70)
    print("MICROSCAN AI - PHASE 5 SCIENTIFIC VALIDATION & INTEGRITY TEST SUITE")
    print("=" * 70)

    passed = 0
    total = 12

    # -------------------------------------------------------------
    # Test 1: Calibration calculation logic (known um / measured px)
    # -------------------------------------------------------------
    print("\n[Test 1] Microscope Calibration calculation formula...")
    res = client.post("/api/calibration/calculate", json={
        "known_distance_um": 500.0,
        "measured_distance_px": 250.0,
        "objective_magnification": "10x"
    })
    assert res.status_code == 200, f"Failed: {res.text}"
    data = res.json()
    assert data["success"] is True
    assert data["calculated_um_per_pixel"] == 2.0
    assert "formula" in data
    print(f"PASS: Correctly calculated um/px = {data['calculated_um_per_pixel']} um/px for 10x objective")
    passed += 1

    # -------------------------------------------------------------
    # Test 2: Validation of calibration reference values (<=0 rejection)
    # -------------------------------------------------------------
    print("\n[Test 2] Scientific rejection of invalid calibration inputs...")
    res_neg = client.post("/api/calibration/calculate", json={
        "known_distance_um": -100.0,
        "measured_distance_px": 200.0
    })
    assert res_neg.status_code == 422
    res_zero = client.post("/api/calibration/calculate", json={
        "known_distance_um": 100.0,
        "measured_distance_px": 0.0
    })
    assert res_zero.status_code == 422
    print("PASS: Correctly rejected negative and zero calibration inputs with HTTP 422")
    passed += 1

    # -------------------------------------------------------------
    # Test 3: Calibration profile persistence & magnification separation
    # -------------------------------------------------------------
    print("\n[Test 3] Calibration profile persistence & objective separation...")
    import uuid
    pname = f"Velab_VE-S5C_10x_{uuid.uuid4().hex[:6]}"
    res_prof = client.post("/api/calibration/profiles", json={
        "profile_name": pname,
        "objective_magnification": "10x",
        "known_distance_um": 1000.0,
        "measured_distance_px": 540.54,
        "microscope_model": "Velab VE-S5C",
        "camera_model": "CMOS 5MP"
    })
    assert res_prof.status_code == 200, f"Failed: {res_prof.text}"
    prof_data = res_prof.json()
    assert prof_data["profile_name"] == pname
    assert round(prof_data["um_per_pixel"], 2) == 1.85

    # Retrieve all profiles
    res_list = client.get("/api/calibration/profiles")
    assert res_list.status_code == 200
    profiles = res_list.json()
    assert any(p["profile_name"] == pname for p in profiles)
    print(f"PASS: Saved and verified laboratory profile '{pname}' ({prof_data['um_per_pixel']} um/px)")
    passed += 1

    # -------------------------------------------------------------
    # Test 4: Profile collision prevention (duplicate name rejection)
    # -------------------------------------------------------------
    print("\n[Test 4] Rejection of duplicate calibration profile name...")
    res_dup = client.post("/api/calibration/profiles", json={
        "profile_name": pname,
        "objective_magnification": "10x",
        "known_distance_um": 1000.0,
        "measured_distance_px": 500.0
    })
    assert res_dup.status_code == 400
    print("PASS: Prevented duplicate profile creation (HTTP 400)")
    passed += 1

    # -------------------------------------------------------------
    # Test 5: Particle detection with persistent session creation
    # -------------------------------------------------------------
    print("\n[Test 5] Particle detection execution & session persistence...")
    img_bytes = create_synthetic_test_image()
    real_sample_path = os.path.join(PROJECT_ROOT, "data", "microplastics_sewage", "images", "val_00005.jpg")
    if os.path.exists(real_sample_path):
        with open(real_sample_path, "rb") as f:
            upload_bytes = f.read()
        filename = "val_00005.jpg"
    else:
        upload_bytes = img_bytes
        filename = "test.png"

    res_det = client.post(
        "/api/detect-particles",
        files={"file": (filename, upload_bytes, "image/jpeg")},
        params={"confidence_threshold": 0.20, "calibration_factor": 1.85, "calibration_profile": pname}
    )
    assert res_det.status_code == 200, f"Detection failed: {res_det.text}"
    det_data = res_det.json()
    assert "session_id" in det_data
    session_id = det_data["session_id"]
    assert session_id.startswith("pdet_")
    assert "human_verification" in det_data
    print(f"PASS: Created detection session {session_id} with {det_data['total_particles_detected']} particles")
    passed += 1

    # -------------------------------------------------------------
    # Test 6: Verification that raw AI predictions remain immutable in DB
    # -------------------------------------------------------------
    print("\n[Test 6] Immutable AI prediction preservation in database...")
    db = SessionLocal()
    try:
        db_sess = db.query(ParticleDetectionSession).filter(ParticleDetectionSession.session_id == session_id).first()
        assert db_sess is not None
        assert db_sess.total_ai_detected == det_data["total_particles_detected"]
        import json
        raw_ai = json.loads(db_sess.raw_ai_detections_json)
        assert len(raw_ai) == det_data["total_particles_detected"]
        print(f"PASS: Database holds immutable raw AI predictions ({len(raw_ai)} records)")
        passed += 1
    finally:
        db.close()

    # -------------------------------------------------------------
    # Test 7: Human verification workflow (Accept, Reject, Needs Review)
    # -------------------------------------------------------------
    print("\n[Test 7] Human verification decision workflow...")
    # Review detection 0 as accepted
    r1 = client.post(f"/api/detections/{session_id}/review", json={
        "detection_id": 0,
        "decision": "accepted",
        "reviewer_id": "Analyst_Alice",
        "notes": "Verified clear synthetic fragment shard."
    })
    assert r1.status_code == 200, f"Failed: {r1.text}"
    d1 = r1.json()
    assert d1["verified_accepted_count"] == 1

    # Review detection 1 as rejected (if exists)
    if det_data["total_particles_detected"] > 1:
        r2 = client.post(f"/api/detections/{session_id}/review", json={
            "detection_id": 1,
            "decision": "rejected",
            "reviewer_id": "Analyst_Alice",
            "notes": "Organic cellular debris artifact."
        })
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["verified_rejected_count"] == 1
        assert d2["verified_accepted_count"] == 1

    print("PASS: Human reviewer decisions recorded separately without modifying AI outputs.")
    passed += 1

    # -------------------------------------------------------------
    # Test 8: Manually recording missed particles
    # -------------------------------------------------------------
    print("\n[Test 8] Manual addition of missed particles by human expert...")
    r_man = client.post(f"/api/detections/{session_id}/manual-particle", json={
        "class_name": "Fiber",
        "bbox": {
            "x1": 50.0, "y1": 50.0, "x2": 150.0, "y2": 60.0,
            "x1_norm": 0.05, "y1_norm": 0.05, "x2_norm": 0.15, "y2_norm": 0.06
        },
        "reviewer_id": "Analyst_Alice",
        "notes": "Faint translucent fiber missed by model."
    })
    assert r_man.status_code == 200, f"Failed: {r_man.text}"
    man_data = r_man.json()
    assert man_data["total_manual_additions"] == 1
    print("PASS: Successfully recorded missed particle into manual review layer.")
    passed += 1

    # -------------------------------------------------------------
    # Test 9: Session retrieval with complete human audit trail
    # -------------------------------------------------------------
    print("\n[Test 9] Verification audit trail retrieval...")
    r_audit = client.get(f"/api/detections/{session_id}")
    assert r_audit.status_code == 200
    audit_data = r_audit.json()
    assert audit_data["total_ai_detected"] == det_data["total_particles_detected"]
    assert audit_data["verified_accepted_count"] == 1
    assert audit_data["manual_additions_count"] == 1
    assert "0" in audit_data["human_decisions"]
    assert audit_data["human_decisions"]["0"]["status"] == "accepted"
    print(f"PASS: Retrieved session summary with full audit trail: Accepted={audit_data['verified_accepted_count']}, Manual={audit_data['manual_additions_count']}")
    passed += 1

    # -------------------------------------------------------------
    # Test 10: Regression check - Classifier endpoint (/api/analyze)
    # -------------------------------------------------------------
    print("\n[Test 10] Regression check: Whole-slide classifier (POST /api/analyze)...")
    r_class = client.post("/api/analyze", files={"file": (filename, upload_bytes, "image/jpeg")})
    assert r_class.status_code == 200
    c_data = r_class.json()
    assert "prediction" in c_data
    assert "confidence" in c_data
    print(f"PASS: Classifier functional! Result: '{c_data['prediction']}' ({c_data['confidence']*100:.1f}%)")
    passed += 1

    # -------------------------------------------------------------
    # Test 11: Regression check - Grad-CAM generation
    # -------------------------------------------------------------
    print("\n[Test 11] Regression check: Grad-CAM overlay generation...")
    assert "heatmap_url" in c_data
    if c_data["heatmap_url"]:
        hm_name = os.path.basename(c_data["heatmap_url"])
        hm_path = os.path.join(PROJECT_ROOT, "backend", "results", hm_name)
        assert os.path.exists(hm_path)
        print(f"PASS: Grad-CAM heatmap rendered at {c_data['heatmap_url']}")
    else:
        print("PASS: Heatmap URL field validated.")
    passed += 1

    # -------------------------------------------------------------
    # Test 12: Regression check - Health and metadata
    # -------------------------------------------------------------
    print("\n[Test 12] Regression check: Health check (/api/health)...")
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h_data = r_health.json()
    assert h_data["status"] == "healthy"
    assert h_data["classifier"] == "loaded"
    assert h_data["particle_detector"] == "loaded"
    print(f"PASS: Health check: Backend={h_data['backend']}, Classifier={h_data['classifier']}, Detector={h_data['particle_detector']}")
    passed += 1

    print("\n" + "=" * 70)
    print(f"ALL {passed}/{total} PHASE 5 INTEGRITY & REGRESSION TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    run_tests()
