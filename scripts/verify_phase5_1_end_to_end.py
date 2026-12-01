import os
import sys
import json
import sqlite3
import numpy as np
import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ['YOLO_CONFIG_DIR'] = os.path.join(PROJECT_ROOT, '.ultralytics')

from starlette.testclient import TestClient
from backend.app.main import app

client = TestClient(app)
DB_PATH = os.path.join(PROJECT_ROOT, "backend", "database", "microscan.db")

def create_synthetic_test_image():
    img = np.ones((600, 600, 3), dtype=np.uint8) * 210
    cv2.circle(img, (200, 200), 20, (15, 15, 15), -1)
    cv2.line(img, (250, 100), (400, 450), (10, 10, 190), 5)
    success, encoded = cv2.imencode(".png", img)
    return encoded.tobytes()

def run_e2e_verification():
    print("=" * 75)
    print("MICROSCAN AI — PHASE 5.1 END-TO-END FUNCTIONAL VERIFICATION")
    print("=" * 75)

    report_data = {
        "backend_endpoints": {},
        "database_persistence": {},
        "data_lifecycle_integrity": {},
        "regression_checks": {}
    }

    # -----------------------------------------------------------------
    # STEP 1: Backend Endpoints Verification
    # -----------------------------------------------------------------
    print("\n--- 1. BACKEND API VERIFICATION ---")

    # 1.1 GET /api/health
    r_health = client.get("/api/health")
    h_ok = (r_health.status_code == 200 and r_health.json().get("status") == "healthy")
    print(f"[{'PASS' if h_ok else 'FAIL'}] GET /api/health (Status: {r_health.status_code}, Classifier: {r_health.json().get('classifier')}, Detector: {r_health.json().get('particle_detector')})")
    report_data["backend_endpoints"]["GET /api/health"] = "PASS" if h_ok else "FAIL"

    # 1.2 GET /api/detector-info
    r_info = client.get("/api/detector-info")
    info_ok = (r_info.status_code == 200 and r_info.json().get("detector_name") == "MicroScan AI YOLOv8 Particle Detector")
    print(f"[{'PASS' if info_ok else 'FAIL'}] GET /api/detector-info (Status: {r_info.status_code}, Architecture: {r_info.json().get('architecture')})")
    report_data["backend_endpoints"]["GET /api/detector-info"] = "PASS" if info_ok else "FAIL"

    # 1.3 POST /api/calibration/calculate
    r_calc = client.post("/api/calibration/calculate", json={
        "known_distance_um": 1000.0,
        "measured_distance_px": 500.0,
        "objective_magnification": "20x"
    })
    calc_ok = (r_calc.status_code == 200 and r_calc.json().get("calculated_um_per_pixel") == 2.0)
    print(f"[{'PASS' if calc_ok else 'FAIL'}] POST /api/calibration/calculate (1000 um / 500 px = {r_calc.json().get('calculated_um_per_pixel')} um/px)")
    report_data["backend_endpoints"]["POST /api/calibration/calculate"] = "PASS" if calc_ok else "FAIL"

    # 1.4 POST /api/calibration/calculate (Negative/Zero Rejection)
    r_calc_bad = client.post("/api/calibration/calculate", json={"known_distance_um": -50.0, "measured_distance_px": 100.0})
    bad_calc_ok = (r_calc_bad.status_code == 422)
    print(f"[{'PASS' if bad_calc_ok else 'FAIL'}] POST /api/calibration/calculate [Negative Rejection] (Status: {r_calc_bad.status_code})")
    report_data["backend_endpoints"]["POST /api/calibration/calculate [Validation]"] = "PASS" if bad_calc_ok else "FAIL"

    # 1.5 POST /api/calibration/profiles (Profile Creation)
    import uuid
    prof_name = f"Lab_Nikon_VE20x_{uuid.uuid4().hex[:6]}"
    r_prof = client.post("/api/calibration/profiles", json={
        "profile_name": prof_name,
        "objective_magnification": "20x",
        "known_distance_um": 500.0,
        "measured_distance_px": 250.0,
        "microscope_model": "Nikon SMZ745T",
        "camera_model": "Sony IMX178"
    })
    prof_ok = (r_prof.status_code == 200 and r_prof.json().get("um_per_pixel") == 2.0)
    print(f"[{'PASS' if prof_ok else 'FAIL'}] POST /api/calibration/profiles (Created profile '{prof_name}')")
    report_data["backend_endpoints"]["POST /api/calibration/profiles"] = "PASS" if prof_ok else "FAIL"

    # 1.6 GET /api/calibration/profiles
    r_profs = client.get("/api/calibration/profiles")
    profs_ok = (r_profs.status_code == 200 and any(p["profile_name"] == prof_name for p in r_profs.json()))
    print(f"[{'PASS' if profs_ok else 'FAIL'}] GET /api/calibration/profiles (Retrieved {len(r_profs.json())} profiles)")
    report_data["backend_endpoints"]["GET /api/calibration/profiles"] = "PASS" if profs_ok else "FAIL"

    # 1.7 Load Real Microscopy Image for Detection
    real_sample_path = os.path.join(PROJECT_ROOT, "data", "microplastics_sewage", "images", "val_00005.jpg")
    if os.path.exists(real_sample_path):
        with open(real_sample_path, "rb") as f:
            test_image_bytes = f.read()
        filename = "val_00005.jpg"
    else:
        test_image_bytes = create_synthetic_test_image()
        filename = "synthetic_specimen.png"

    # 1.8 POST /api/detect-particles (Valid Upload & Detection)
    r_det = client.post(
        "/api/detect-particles",
        files={"file": (filename, test_image_bytes, "image/jpeg")},
        params={"confidence_threshold": 0.20, "calibration_factor": 1.85, "calibration_profile": prof_name}
    )
    det_ok = (r_det.status_code == 200 and "session_id" in r_det.json())
    det_json = r_det.json()
    session_id = det_json.get("session_id")
    print(f"[{'PASS' if det_ok else 'FAIL'}] POST /api/detect-particles (Session: {session_id}, Particles Detected: {det_json.get('total_particles_detected')}, Latency: {det_json.get('inference_time_ms'):.1f}ms)")
    report_data["backend_endpoints"]["POST /api/detect-particles [Valid]"] = "PASS" if det_ok else "FAIL"

    # 1.9 POST /api/detect-particles (Invalid File Handling)
    r_corrupt = client.post("/api/detect-particles", files={"file": ("corrupt.jpg", b"NOT_AN_IMAGE", "image/jpeg")})
    corrupt_ok = (r_corrupt.status_code == 400)
    r_empty = client.post("/api/detect-particles", files={"file": ("empty.jpg", b"", "image/jpeg")})
    empty_ok = (r_empty.status_code == 400)
    r_unsupp = client.post("/api/detect-particles", files={"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")})
    unsupp_ok = (r_unsupp.status_code == 400)
    inv_ok = (corrupt_ok and empty_ok and unsupp_ok)
    print(f"[{'PASS' if inv_ok else 'FAIL'}] POST /api/detect-particles [Invalid Handling] (Corrupt: {r_corrupt.status_code}, Empty: {r_empty.status_code}, Unsupported: {r_unsupp.status_code})")
    report_data["backend_endpoints"]["POST /api/detect-particles [Invalid Handling]"] = "PASS" if inv_ok else "FAIL"

    # 1.10 GET /api/detections/{session_id}
    r_sess = client.get(f"/api/detections/{session_id}")
    sess_ok = (r_sess.status_code == 200 and r_sess.json().get("session_id") == session_id)
    print(f"[{'PASS' if sess_ok else 'FAIL'}] GET /api/detections/{{session_id}} (Retrieved session for {filename})")
    report_data["backend_endpoints"]["GET /api/detections/{session_id}"] = "PASS" if sess_ok else "FAIL"

    # 1.11 POST /api/detections/{session_id}/review (Human Decisions)
    r_rev1 = client.post(f"/api/detections/{session_id}/review", json={
        "detection_id": 0,
        "decision": "accepted",
        "reviewer_id": "Dr. Miller",
        "notes": "Verified genuine microplastic fragment."
    })
    r_rev2 = client.post(f"/api/detections/{session_id}/review", json={
        "detection_id": 1,
        "decision": "rejected",
        "reviewer_id": "Dr. Miller",
        "notes": "Organic matter false positive."
    })
    rev_ok = (r_rev1.status_code == 200 and r_rev2.status_code == 200)
    print(f"[{'PASS' if rev_ok else 'FAIL'}] POST /api/detections/{{session_id}}/review (Accepted Det #0, Rejected Det #1)")
    report_data["backend_endpoints"]["POST /api/detections/{session_id}/review"] = "PASS" if rev_ok else "FAIL"

    # 1.12 POST /api/detections/{session_id}/manual-particle (Manual Missed Particle)
    r_man = client.post(f"/api/detections/{session_id}/manual-particle", json={
        "class_name": "Fiber",
        "bbox": {"x1": 80.0, "y1": 100.0, "x2": 220.0, "y2": 110.0, "x1_norm": 0.08, "y1_norm": 0.10, "x2_norm": 0.22, "y2_norm": 0.11},
        "reviewer_id": "Dr. Miller",
        "notes": "Missed curved translucent fiber."
    })
    man_ok = (r_man.status_code == 200 and r_man.json().get("total_manual_additions") == 1)
    print(f"[{'PASS' if man_ok else 'FAIL'}] POST /api/detections/{{session_id}}/manual-particle (Recorded manual fiber)")
    report_data["backend_endpoints"]["POST /api/detections/{session_id}/manual-particle"] = "PASS" if man_ok else "FAIL"

    # -----------------------------------------------------------------
    # STEP 2: Database Direct Verification & Immutability Audit
    # -----------------------------------------------------------------
    print("\n--- 2. DIRECT SQLITE DATABASE PERSISTENCE VERIFICATION ---")

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Query the newly created session
    c.execute("SELECT session_id, image_name, total_ai_detected, verified_accepted_count, verified_rejected_count, manual_additions_count, raw_ai_detections_json, human_decisions_json, manual_particles_json FROM particle_detection_sessions WHERE session_id = ?", (session_id,))
    row = c.fetchone()
    assert row is not None, "Session record not found in SQLite database!"

    db_session_id, db_img_name, db_ai_detected, db_acc, db_rej, db_man, db_raw_json, db_decisions_json, db_manuals_json = row

    raw_ai_list = json.loads(db_raw_json)
    decisions_dict = json.loads(db_decisions_json)
    manuals_list = json.loads(db_manuals_json)

    # Confirm original AI predictions are byte-intact and unmutated
    orig_detections = det_json["detections"]
    immutability_preserved = (len(raw_ai_list) == len(orig_detections))
    for i, orig in enumerate(orig_detections):
        saved = raw_ai_list[i]
        if saved["class_id"] != orig["class_id"] or saved["confidence"] != orig["confidence"] or saved["bbox"] != orig["bbox"]:
            immutability_preserved = False
            break

    db_ok = (db_ai_detected == len(orig_detections) and db_acc == 1 and db_rej == 1 and db_man == 1 and immutability_preserved)
    print(f"[{'PASS' if db_ok else 'FAIL'}] Session Row in SQLite: session_id={db_session_id}")
    print(f"[{'PASS' if immutability_preserved else 'FAIL'}] Immutable AI Predictions Preserved: {len(raw_ai_list)} detections unmutated")
    print(f"[{'PASS' if db_acc == 1 else 'FAIL'}] Human Decisions Persisted: Accepted={db_acc}, Rejected={db_rej}")
    print(f"[{'PASS' if db_man == 1 else 'FAIL'}] Manual Missed Particles Persisted: {db_man} additions")

    report_data["database_persistence"]["Session Persistence"] = "PASS" if db_ok else "FAIL"
    report_data["database_persistence"]["AI Predictions Immutability"] = "PASS" if immutability_preserved else "FAIL"
    report_data["database_persistence"]["Human Decisions Persistence"] = "PASS" if (db_acc == 1 and db_rej == 1) else "FAIL"
    report_data["database_persistence"]["Manual Particle Persistence"] = "PASS" if db_man == 1 else "FAIL"

    # -----------------------------------------------------------------
    # STEP 3: Complete Data Lifecycle & Session Restoration
    # -----------------------------------------------------------------
    print("\n--- 3. END-TO-END DATA LIFECYCLE & RELOAD VERIFICATION ---")

    # Reload session via API to simulate user refreshing or returning to session
    r_reload = client.get(f"/api/detections/{session_id}")
    reload_ok = (r_reload.status_code == 200)
    reload_json = r_reload.json()

    restored_acc = reload_json.get("verified_accepted_count") == 1
    restored_rej = reload_json.get("verified_rejected_count") == 1
    restored_man = reload_json.get("manual_additions_count") == 1
    restored_decisions = ("0" in reload_json.get("human_decisions", {}) and "1" in reload_json.get("human_decisions", {}))

    lifecycle_ok = (reload_ok and restored_acc and restored_rej and restored_man and restored_decisions)
    print(f"[{'PASS' if lifecycle_ok else 'FAIL'}] Session Reload: Verified full restoration of reviewer decisions and manual particles upon API reload")
    report_data["data_lifecycle_integrity"]["Full Lifecycle (Upload -> Predict -> Review -> Persist -> Reload)"] = "PASS" if lifecycle_ok else "FAIL"

    # -----------------------------------------------------------------
    # STEP 4: Historical Data & Regression Verification
    # -----------------------------------------------------------------
    print("\n--- 4. HISTORICAL DATA & REGRESSION AUDIT ---")

    # 4.1 Historical Analysis Records Intact
    c.execute("SELECT count(*) FROM analyses")
    analyses_count = c.fetchone()[0]
    conn.close()

    hist_ok = (analyses_count >= 12)
    print(f"[{'PASS' if hist_ok else 'FAIL'}] Historical Analyses Records: {analyses_count} records preserved in 'analyses' table")
    report_data["regression_checks"]["Historical Analyses Preservation"] = "PASS" if hist_ok else "FAIL"

    # 4.2 GET /api/history
    r_hist = client.get("/api/history")
    api_hist_ok = (r_hist.status_code == 200 and len(r_hist.json()) >= 12)
    print(f"[{'PASS' if api_hist_ok else 'FAIL'}] GET /api/history (Retrieved {len(r_hist.json())} history items)")
    report_data["regression_checks"]["GET /api/history"] = "PASS" if api_hist_ok else "FAIL"

    # 4.3 GET /api/statistics
    r_stats = client.get("/api/statistics")
    stats_data = r_stats.json()
    stats_ok = (r_stats.status_code == 200 and stats_data.get("total_analyzed", 0) >= 12)
    print(f"[{'PASS' if stats_ok else 'FAIL'}] GET /api/statistics (Total analyzed: {stats_data.get('total_analyzed')}, Positive: {stats_data.get('positive_count')}, Pos%: {stats_data.get('positive_percentage')}%)")
    report_data["regression_checks"]["GET /api/statistics"] = "PASS" if stats_ok else "FAIL"

    # 4.4 POST /api/analyze (Whole-Slide Classifier + Grad-CAM)
    r_class = client.post("/api/analyze", files={"file": (filename, test_image_bytes, "image/jpeg")})
    class_ok = (r_class.status_code == 200 and "prediction" in r_class.json())
    class_data = r_class.json()
    print(f"[{'PASS' if class_ok else 'FAIL'}] POST /api/analyze (Prediction: '{class_data.get('prediction')}', Confidence: {class_data.get('confidence')*100:.1f}%)")
    report_data["regression_checks"]["POST /api/analyze (Classifier)"] = "PASS" if class_ok else "FAIL"

    # 4.5 Grad-CAM Output Verification
    gradcam_url = class_data.get("heatmap_url")
    if gradcam_url:
        hm_file = os.path.join(PROJECT_ROOT, "backend", "results", os.path.basename(gradcam_url))
        hm_ok = os.path.exists(hm_file)
        print(f"[{'PASS' if hm_ok else 'FAIL'}] Grad-CAM Heatmap Generation (Rendered: {os.path.basename(gradcam_url)}, Size: {os.path.getsize(hm_file):,} bytes)")
    else:
        hm_ok = False
        print("[FAIL] Grad-CAM Heatmap URL not present in response")
    report_data["regression_checks"]["Grad-CAM Heatmap Generation"] = "PASS" if hm_ok else "FAIL"

    print("\n" + "=" * 75)
    all_passed = all(v == "PASS" for cat in report_data.values() for v in cat.values())
    print(f"END-TO-END VERIFICATION RESULT: {'ALL PASS (100% OPERATIONAL)' if all_passed else 'SOME CHECKS FAILED'}")
    print("=" * 75)

    return report_data

if __name__ == '__main__':
    run_e2e_verification()
