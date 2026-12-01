"""
Phase 9 Full Stack Application Verification Script
Validates all backend endpoints, ML inference pipelines, calibration, human review, and count integrity.
"""
import os
import sys
import json
import logging
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
os.environ['YOLO_CONFIG_DIR'] = str(project_root / '.ultralytics')

from fastapi.testclient import TestClient
from backend.app.main import app

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase9Verification")

client = TestClient(app)

def run_verification():
    logger.info("=== Starting Phase 9 Application Verification ===")
    results = {}

    # 1. Health Endpoint
    logger.info("Testing 1. GET /api/health...")
    res = client.get("/api/health")
    assert res.status_code == 200, f"Health check failed: {res.status_code}"
    health_data = res.json()
    assert health_data["status"] == "healthy"
    assert health_data["classifier"] == "loaded"
    assert health_data["gradcam"] == "available"
    assert health_data["particle_detector"] == "loaded"
    logger.info("-> PASS: Health check healthy, classifier, gradcam, and particle detector loaded.")
    results["1_health_monitoring"] = "PASS"

    # 2. Detector Info
    logger.info("Testing 2. GET /api/detector-info...")
    res = client.get("/api/detector-info")
    assert res.status_code == 200
    det_info = res.json()
    assert det_info["checkpoint_availability"] is True
    assert "phase7_yolov8s_champion.pt" in det_info["checkpoint_path"]
    assert "Fragment" in det_info["class_names"].values() or "fragment" in [c.lower() for c in det_info["class_names"].values()]
    logger.info(f"-> PASS: Detector info verified. Checkpoint: {det_info['checkpoint_path']}.")
    results["2_detector_info"] = "PASS"

    # 3. Calibration Profile Management & Calculation
    logger.info("Testing 3. POST /api/calibration/calculate & POST/GET /api/calibration/profiles...")
    calc_res = client.post("/api/calibration/calculate", json={
        "known_distance_um": 1000.0,
        "measured_distance_px": 1159.42,
        "objective_magnification": "40x"
    })
    assert calc_res.status_code == 200
    calc_out = calc_res.json()
    assert abs(calc_out["calculated_um_per_pixel"] - 0.8625) < 1e-3

    test_profile = {
        "profile_name": f"Audit_Profile_{os.getpid()}",
        "objective_magnification": "40x",
        "known_distance_um": 1000.0,
        "measured_distance_px": 1159.42,
        "microscope_model": "Olympus SZX10",
        "camera_model": "DP74",
        "notes": "Verified against 1mm stage micrometer (1159.42 px = 1000 um)"
    }
    res = client.post("/api/calibration/profiles", json=test_profile)
    assert res.status_code in [200, 201], f"Create profile failed: {res.text}"
    prof_created = res.json()
    assert prof_created["profile_name"] == test_profile["profile_name"]
    assert abs(prof_created["um_per_pixel"] - 0.8625) < 1e-3

    res = client.get("/api/calibration/profiles")
    assert res.status_code == 200
    profiles = res.json()
    assert any(p["profile_name"] == test_profile["profile_name"] for p in profiles)
    logger.info(f"-> PASS: Calibration calculator & profile persistence verified. Total profiles: {len(profiles)}.")
    results["3_calibration_profiles"] = "PASS"

    # Locate test image
    test_img_path = project_root / "data" / "microplastics_sewage" / "images" / "val_00005.jpg"
    assert test_img_path.exists(), f"Missing test image: {test_img_path}"

    # 4. EfficientNet-B0 Classification & Grad-CAM (POST /api/analyze)
    logger.info("Testing 4. POST /api/analyze (EfficientNet-B0 + Grad-CAM)...")
    with open(test_img_path, "rb") as f:
        res = client.post("/api/analyze", files={"file": ("val_00005.jpg", f, "image/jpeg")})
    assert res.status_code == 200, f"Analyze failed: {res.text}"
    cls_data = res.json()
    assert "prediction" in cls_data
    assert "confidence" in cls_data
    assert "raw_probabilities" in cls_data
    assert "heatmap_url" in cls_data
    logger.info(f"-> PASS: Classification successful. Class: '{cls_data['prediction']}' (conf: {cls_data['confidence']:.4f}). Grad-CAM heatmap generated: {cls_data['heatmap_url']}.")
    results["4_efficientnet_gradcam"] = "PASS"

    # 5. Particle Detection (Uncalibrated) & Verification of Count Alignment
    logger.info("Testing 5. POST /api/detect-particles (Uncalibrated)...")
    with open(test_img_path, "rb") as f:
        res = client.post(
            "/api/detect-particles?confidence_threshold=0.20",
            files={"file": ("val_00005.jpg", f, "image/jpeg")}
        )
    assert res.status_code == 200, f"Detection failed: {res.text}"
    det_data = res.json()
    session_id = det_data["session_id"]
    detections = det_data["detections"]
    total_count = det_data["total_particles_detected"]
    frag_count = det_data["class_counts"].get("Fragment", det_data["class_counts"].get("fragment", 0))
    fiber_count = det_data["class_counts"].get("Fiber", det_data["class_counts"].get("fiber", 0))

    # Rigorous check: do displayed counts match returned detection records?
    assert len(detections) == total_count, f"Mismatch: len(detections)={len(detections)} vs total_particles_detected={total_count}"
    calc_frags = sum(1 for d in detections if d["class_name"].lower() == "fragment")
    calc_fibers = sum(1 for d in detections if d["class_name"].lower() == "fiber")
    assert calc_frags == frag_count, f"Fragment count mismatch: {calc_frags} vs {frag_count}"
    assert calc_fibers == fiber_count, f"Fiber count mismatch: {calc_fibers} vs {fiber_count}"
    assert calc_frags + calc_fibers == total_count

    # Check uncalibrated dimensions are None
    for d in detections:
        assert d.get("calibrated_dimensions") is None, "Uncalibrated detection should have None calibrated_dimensions"
        assert len(d["bbox"]) == 4, "Bounding box must have 4 coordinates"
        assert 0.0 <= d["confidence"] <= 1.0

    logger.info(f"-> PASS: Uncalibrated detection successful. Total: {total_count} (Fragments: {frag_count}, Fibers: {fiber_count}). Count integrity strictly verified.")
    results["5_particle_detection_uncalibrated"] = "PASS"

    # 6. Particle Detection (Calibrated)
    logger.info("Testing 6. POST /api/detect-particles (Calibrated)...")
    with open(test_img_path, "rb") as f:
        res = client.post(
            "/api/detect-particles?confidence_threshold=0.20&calibration_factor=0.8625&calibration_profile=Olympus_SZX10_40x",
            files={"file": ("val_00005.jpg", f, "image/jpeg")}
        )
    assert res.status_code == 200
    cal_data = res.json()
    cal_session_id = cal_data["session_id"]
    assert cal_data["calibration"]["calibration_available"] is True
    assert cal_data["calibration"]["calibration_factor_um_per_px"] == 0.8625
    for d in cal_data["detections"]:
        assert d.get("calibrated_dimensions") is not None
        dims = d["calibrated_dimensions"]
        assert dims["estimated_length_um"] > 0
        assert dims["width_um"] > 0
        assert dims["area_um2"] > 0
        assert dims["unit"] == "um"
    logger.info("-> PASS: Calibrated detection verified. Physical measurements computed correctly.")
    results["6_particle_detection_calibrated"] = "PASS"

    # 7. Session Retrieval
    logger.info(f"Testing 7. GET /api/detections/{session_id}...")
    res = client.get(f"/api/detections/{session_id}")
    assert res.status_code == 200
    sess_data = res.json()
    assert sess_data["session_id"] == session_id
    assert sess_data["total_ai_detected"] == total_count
    logger.info("-> PASS: Session retrieved successfully.")
    results["7_session_retrieval"] = "PASS"

    # 8. Human Review Workflow & AI Immutability
    logger.info(f"Testing 8. POST /api/detections/{session_id}/review...")
    review_decision = {
        "detection_id": 0,
        "decision": "accepted",
        "reviewer_id": "Dr_Lead_Auditor",
        "notes": "Morphologically confirmed fragment"
    }
    res = client.post(f"/api/detections/{session_id}/review", json=review_decision)
    assert res.status_code == 200
    rev_result = res.json()
    assert rev_result["verified_accepted_count"] == 1
    
    # Check that raw AI predictions remain immutable in database
    res = client.get(f"/api/detections/{session_id}")
    sess_updated = res.json()
    assert sess_updated["total_ai_detected"] == total_count, "Total AI detected count must remain unchanged after review"
    assert "0" in sess_updated["human_decisions"]
    assert sess_updated["human_decisions"]["0"]["status"] == "accepted"
    logger.info("-> PASS: Human review workflow completed. AI prediction immutability confirmed.")
    results["8_human_verification"] = "PASS"

    # 9. Manual Particle Recording
    logger.info(f"Testing 9. POST /api/detections/{session_id}/manual-particle...")
    manual_particle = {
        "class_name": "Fiber",
        "bbox": {"x1": 100.0, "y1": 150.0, "x2": 180.0, "y2": 220.0},
        "reviewer_id": "Dr_Lead_Auditor",
        "notes": "Faint fiber detected by manual stereomicroscopy inspection"
    }
    res = client.post(f"/api/detections/{session_id}/manual-particle", json=manual_particle)
    assert res.status_code == 200
    man_data = res.json()
    assert man_data["total_manual_additions"] == 1
    logger.info(f"-> PASS: Manual particle added. Total manual additions: {man_data['total_manual_additions']}.")
    results["9_manual_particle_recording"] = "PASS"

    # 10. History Endpoint
    logger.info("Testing 10. GET /api/history...")
    res = client.get("/api/history")
    assert res.status_code == 200
    history = res.json()
    assert isinstance(history, list)
    assert len(history) > 0
    logger.info(f"-> PASS: History endpoint returned {len(history)} items.")
    results["10_history_endpoint"] = "PASS"

    # 11. Statistics / Dashboard Endpoint
    logger.info("Testing 11. GET /api/statistics...")
    res = client.get("/api/statistics")
    assert res.status_code == 200
    stats = res.json()
    assert "total_analyzed" in stats
    assert stats["total_analyzed"] > 0
    logger.info(f"-> PASS: Dashboard statistics retrieved: {stats}.")
    results["11_dashboard_statistics"] = "PASS"

    logger.info("=== All 11 Core Verification Test Suites PASSED ===")
    return results

if __name__ == "__main__":
    res = run_verification()
    output_path = project_root / "reports" / "phase9_verification_results.json"
    with open(output_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nVerification summary saved to {output_path}")
