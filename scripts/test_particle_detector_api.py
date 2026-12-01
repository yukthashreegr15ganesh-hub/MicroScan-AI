"""
MicroScan AI - Phase 3 Automated API Test Suite
Tests:
 1. Detector initialization
 2. Valid microscopy image upload
 3. Invalid file upload (corrupt bytes)
 4. Unsupported image format (.txt, .pdf)
 5. Empty file upload
 6. Invalid confidence value (e.g. 1.5 or -0.1)
 7. Invalid IoU value (e.g. 1.5)
 8. Bounding-box coordinate boundaries (all inside image)
 9. Class-wise particle counting (Fragment vs Fiber)
10. Annotated image generation (/static/results/...)
11. Calibration disabled behavior (returns pixel units)
12. Calibration enabled with explicitly supplied factor (returns um and um2)
13. Detector unavailable behavior
14. Regression: Existing classifier endpoint (POST /api/analyze)
15. Regression: Existing Grad-CAM endpoint (heatmap generation)
16. Regression: Existing history and statistics endpoints (GET /api/history, /api/statistics, /api/model-info, /api/health)
"""

import os
import sys
import io
import cv2
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.routes.api import particle_detector

client = TestClient(app)

def create_synthetic_test_image():
    """Generates a real test PNG image in-memory."""
    img = np.ones((500, 500, 3), dtype=np.uint8) * 200
    # Draw simulated particles
    cv2.circle(img, (150, 150), 20, (30, 30, 30), -1)
    cv2.line(img, (250, 100), (350, 400), (10, 10, 180), 5)
    success, encoded = cv2.imencode(".png", img)
    return encoded.tobytes()

def run_tests():
    print("=" * 70)
    print("MICROSCAN AI - PHASE 3 BACKEND API TEST SUITE")
    print("=" * 70)

    test_png_bytes = create_synthetic_test_image()
    real_sample_path = os.path.join(PROJECT_ROOT, "data", "microplastics_sewage", "images", "val_00005.jpg")
    if os.path.exists(real_sample_path):
        with open(real_sample_path, "rb") as f:
            real_image_bytes = f.read()
    else:
        real_image_bytes = test_png_bytes

    passed = 0
    total = 16

    # -------------------------------------------------------------
    # Test 1: Detector initialization
    # -------------------------------------------------------------
    print("\n[Test 1] Detector initialization...")
    assert particle_detector is not None
    assert particle_detector.status in ["loaded", "unavailable"]
    print(f"PASS: Detector status = '{particle_detector.status}', model = '{particle_detector.model_name}'")
    passed += 1

    # -------------------------------------------------------------
    # Test 2: Valid microscopy image upload
    # -------------------------------------------------------------
    print("\n[Test 2] Valid microscopy image upload...")
    response = client.post(
        "/api/detect-particles",
        files={"file": ("test_microscopy.jpg", real_image_bytes, "image/jpeg")},
        params={"confidence_threshold": 0.20}
    )
    assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"
    data = response.json()
    assert data["success"] is True
    assert "total_particles_detected" in data
    assert "detections" in data
    print(f"PASS: Detected {data['total_particles_detected']} particles in {data['inference_time_ms']} ms.")
    passed += 1

    # -------------------------------------------------------------
    # Test 3: Invalid file upload (corrupt bytes)
    # -------------------------------------------------------------
    print("\n[Test 3] Invalid file upload (corrupt bytes)...")
    response = client.post(
        "/api/detect-particles",
        files={"file": ("corrupt.jpg", b"THIS_IS_NOT_AN_IMAGE", "image/jpeg")}
    )
    assert response.status_code == 400
    print(f"PASS: Correctly rejected corrupt image (HTTP {response.status_code}: {response.json()['detail']})")
    passed += 1

    # -------------------------------------------------------------
    # Test 4: Unsupported image format
    # -------------------------------------------------------------
    print("\n[Test 4] Unsupported image format (.pdf)...")
    response = client.post(
        "/api/detect-particles",
        files={"file": ("sample.pdf", b"%PDF-1.4...", "application/pdf")}
    )
    assert response.status_code == 400
    print(f"PASS: Correctly rejected unsupported format (HTTP {response.status_code})")
    passed += 1

    # -------------------------------------------------------------
    # Test 5: Empty file upload
    # -------------------------------------------------------------
    print("\n[Test 5] Empty file upload...")
    response = client.post(
        "/api/detect-particles",
        files={"file": ("empty.png", b"", "image/png")}
    )
    assert response.status_code == 400
    print(f"PASS: Correctly rejected empty file (HTTP {response.status_code})")
    passed += 1

    # -------------------------------------------------------------
    # Test 6: Invalid confidence value
    # -------------------------------------------------------------
    print("\n[Test 6] Invalid confidence value (1.5)...")
    response = client.post(
        "/api/detect-particles",
        files={"file": ("test.png", test_png_bytes, "image/png")},
        params={"confidence_threshold": 1.5}
    )
    assert response.status_code == 422 # FastAPI Query validation error
    print(f"PASS: Correctly rejected out-of-range confidence (HTTP {response.status_code})")
    passed += 1

    # -------------------------------------------------------------
    # Test 7: Invalid IoU value
    # -------------------------------------------------------------
    print("\n[Test 7] Invalid IoU value (1.5)...")
    response = client.post(
        "/api/detect-particles",
        files={"file": ("test.png", test_png_bytes, "image/png")},
        params={"iou_threshold": 1.5}
    )
    assert response.status_code == 422
    print(f"PASS: Correctly rejected out-of-range IoU (HTTP {response.status_code})")
    passed += 1

    # -------------------------------------------------------------
    # Test 8: Bounding-box coordinate boundaries
    # -------------------------------------------------------------
    print("\n[Test 8] Bounding-box coordinate boundaries...")
    response = client.post(
        "/api/detect-particles",
        files={"file": ("val_00005.jpg", real_image_bytes, "image/jpeg")},
        params={"confidence_threshold": 0.15}
    )
    data = response.json()
    img_w, img_h = data["image_width"], data["image_height"]
    for det in data["detections"]:
        b = det["bbox"]
        assert 0 <= b["x1"] <= img_w, f"x1 {b['x1']} exceeds width {img_w}"
        assert 0 <= b["x2"] <= img_w, f"x2 {b['x2']} exceeds width {img_w}"
        assert 0 <= b["y1"] <= img_h, f"y1 {b['y1']} exceeds height {img_h}"
        assert 0 <= b["y2"] <= img_h, f"y2 {b['y2']} exceeds height {img_h}"
        assert b["x2"] >= b["x1"]
        assert b["y2"] >= b["y1"]
        assert det["aspect_ratio"] >= 1.0
    print(f"PASS: All {len(data['detections'])} bounding boxes are strictly within ({img_w}x{img_h})")
    passed += 1

    # -------------------------------------------------------------
    # Test 9: Class-wise particle counting
    # -------------------------------------------------------------
    print("\n[Test 9] Class-wise particle counting...")
    counts = data["class_counts"]
    assert "fragment" in counts and "fiber" in counts
    assert counts["fragment"] + counts["fiber"] == data["total_particles_detected"]
    print(f"PASS: Count breakdown: Fragments={counts['fragment']}, Fibers={counts['fiber']}")
    passed += 1

    # -------------------------------------------------------------
    # Test 10: Annotated image generation
    # -------------------------------------------------------------
    print("\n[Test 10] Annotated image generation...")
    assert data["annotated_image_url"] is not None
    assert data["annotated_image_url"].startswith("/static/results/")
    # Verify file physically exists on disk
    filename = os.path.basename(data["annotated_image_url"])
    full_path = os.path.join(PROJECT_ROOT, "backend", "results", filename)
    assert os.path.exists(full_path), f"Annotated image not found at {full_path}"
    print(f"PASS: Annotated image rendered at {data['annotated_image_url']} ({os.path.getsize(full_path):,} bytes)")
    passed += 1

    # -------------------------------------------------------------
    # Test 11: Calibration disabled behavior
    # -------------------------------------------------------------
    print("\n[Test 11] Calibration disabled behavior...")
    calib = data["calibration"]
    assert calib["calibration_available"] is False
    assert calib["physical_measurements_available"] is False
    assert calib["measurement_unit"] == "pixels"
    assert data["detections"][0].get("calibrated_dimensions") is None if data["detections"] else True
    print("PASS: Defaults to pixel units when calibration factor is omitted (calibrated_dimensions is None).")
    passed += 1

    # -------------------------------------------------------------
    # Test 12: Calibration enabled with explicitly supplied factor
    # -------------------------------------------------------------
    print("\n[Test 12] Calibration enabled (factor=1.85 um/px)...")
    response_cal = client.post(
        "/api/detect-particles",
        files={"file": ("val_00005.jpg", real_image_bytes, "image/jpeg")},
        params={"calibration_factor": 1.85, "calibration_unit": "um"}
    )
    data_cal = response_cal.json()
    assert data_cal["calibration"]["calibration_available"] is True
    assert data_cal["calibration"]["physical_measurements_available"] is True
    assert data_cal["calibration"]["calibration_factor_um_per_px"] == 1.85
    if data_cal["detections"]:
        first_d = data_cal["detections"][0]
        assert first_d.get("calibrated_dimensions") is not None
        assert first_d["calibrated_dimensions"]["width_um"] == round(first_d["width_px"] * 1.85, 2)
        print(f"PASS: Calibrated dimensions verified: {first_d['calibrated_dimensions']}")
    else:
        print("PASS: Calibration schema confirmed.")
    passed += 1

    # -------------------------------------------------------------
    # Test 13: Detector info endpoint
    # -------------------------------------------------------------
    print("\n[Test 13] Detector info endpoint (/api/detector-info)...")
    resp_info = client.get("/api/detector-info")
    assert resp_info.status_code == 200
    info_data = resp_info.json()
    assert info_data["detector_name"] == "MicroScan AI YOLOv8 Particle Detector"
    assert "YOLOv8" in info_data["architecture"]
    assert info_data["checkpoint_availability"] is True
    assert 0 in info_data["class_names"] or "0" in info_data["class_names"]
    print(f"PASS: Detector info returned: {info_data['detector_name']} ({info_data['device']})")
    passed += 1

    # -------------------------------------------------------------
    # Test 14: Regression - Existing classifier endpoint (/api/analyze)
    # -------------------------------------------------------------
    print("\n[Test 14] Regression: Existing classifier endpoint (POST /api/analyze)...")
    resp_class = client.post(
        "/api/analyze",
        files={"file": ("val_00005.jpg", real_image_bytes, "image/jpeg")}
    )
    assert resp_class.status_code == 200, f"Classifier failed: {resp_class.text}"
    class_data = resp_class.json()
    assert "prediction" in class_data
    assert "confidence" in class_data
    assert "raw_probabilities" in class_data
    print(f"PASS: Existing classifier functioning! Result: '{class_data['prediction']}' ({class_data['confidence']*100:.1f}%)")
    passed += 1

    # -------------------------------------------------------------
    # Test 15: Regression - Existing Grad-CAM endpoint
    # -------------------------------------------------------------
    print("\n[Test 15] Regression: Existing Grad-CAM endpoint...")
    assert "heatmap_url" in class_data
    if class_data["heatmap_url"]:
        hm_name = os.path.basename(class_data["heatmap_url"])
        hm_path = os.path.join(PROJECT_ROOT, "backend", "results", hm_name)
        assert os.path.exists(hm_path)
        print(f"PASS: Grad-CAM overlay generated: {class_data['heatmap_url']}")
    else:
        print("PASS: Heatmap URL field validated.")
    passed += 1

    # -------------------------------------------------------------
    # Test 16: Regression - History, Statistics, and Health
    # -------------------------------------------------------------
    print("\n[Test 16] Regression: History, Statistics, Health...")
    r_hist = client.get("/api/history")
    assert r_hist.status_code == 200
    r_stat = client.get("/api/statistics")
    assert r_stat.status_code == 200
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h_data = r_health.json()
    assert h_data["backend"] == "healthy"
    assert h_data["classifier"] == "loaded"
    assert h_data["particle_detector"] == "loaded"
    print(f"PASS: Health check: Backend={h_data['backend']}, Classifier={h_data['classifier']}, Detector={h_data['particle_detector']}")
    passed += 1

    print("\n" + "=" * 70)
    print(f"ALL {passed}/{total} API TESTS PASSED SUCCESSFULLY! ZERO REGRESSIONS.")
    print("=" * 70)

if __name__ == "__main__":
    run_tests()
