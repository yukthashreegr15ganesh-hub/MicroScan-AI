"""
ARM64 Container Verification Suite for MicroScan AI.

Intended to run inside the production backend container on linux/arm64 (aarch64):
    docker run --rm --platform linux/arm64 \\
        -v ./models/particle_detector:/app/models/detector:ro \\
        -v ./ml/saved_models:/app/models/classifier:ro \\
        -v ./data/microplastics_sewage/images/val_00008.jpg:/tmp/val_00008.jpg:ro \\
        -v ./scripts/verify_arm64_container.py:/tmp/verify_arm64_container.py:ro \\
        microscan-ai-backend:latest python /tmp/verify_arm64_container.py
"""

import os
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, "/app")

import cv2
import numpy as np
import torch
import torchvision
import ultralytics
from PIL import Image


def main() -> int:
    print("=== 1. SYSTEM & NON-ROOT USER CHECK ===")
    print(f"arch: {platform.machine()}")
    print(f"uid: {os.geteuid()}, gid: {os.getegid()}")
    print(f"YOLO_CONFIG_DIR: {os.environ.get('YOLO_CONFIG_DIR')}")
    print(f"MPLCONFIGDIR: {os.environ.get('MPLCONFIGDIR')}")
    assert platform.machine() == "aarch64", f"Expected aarch64, got {platform.machine()}"
    assert os.geteuid() == 10001, f"Expected uid 10001, got {os.geteuid()}"

    print("\n=== 2. DEPENDENCY VERSIONS & TORCH TENSOR OPS ===")
    print(f"torch: {torch.__version__}, cuda_available: {torch.cuda.is_available()}")
    print(f"torchvision: {torchvision.__version__}")
    print(f"numpy: {np.__version__}")
    print(f"cv2: {cv2.__version__}")
    print(f"ultralytics: {ultralytics.__version__}")

    a = torch.randn(4, 16)
    b = torch.randn(16, 8)
    c = torch.relu(a @ b)
    assert c.shape == (4, 8), f"Unexpected tensor output shape {c.shape}"
    print("tensor_ops: PASS")

    print("\n=== 3. LOAD ALL THREE FROZEN MODELS & GRAD-CAM ===")
    from ml.inference.predictor import MicroplasticPredictor
    from ml.inference.particle_detector import MicroplasticParticleDetector
    from ml.inference.gradcam import GradCAMExplainer

    t0 = time.perf_counter()
    predictor = MicroplasticPredictor(
        checkpoint_path="/app/models/classifier/best_model.pt",
        device=torch.device("cpu"),
    )
    print(f"EfficientNet-B0 loaded in {time.perf_counter() - t0:.2f}s (model={predictor.model_name})")

    gradcam = GradCAMExplainer(predictor.model, model_name=predictor.model_name, device=predictor.device)
    print("GradCAMExplainer initialized: PASS")

    t1 = time.perf_counter()
    MicroplasticParticleDetector._instance = None
    yolo_champion = MicroplasticParticleDetector(
        model_path="/app/models/detector/phase7_yolov8s_champion.pt"
    )
    print(f"YOLOv8s champion loaded in {time.perf_counter() - t1:.2f}s (status={yolo_champion.status})")
    assert yolo_champion.status == "loaded"

    t2 = time.perf_counter()
    MicroplasticParticleDetector._instance = None
    yolo_fallback = MicroplasticParticleDetector(
        model_path="/app/models/detector/phase2_5_best.pt"
    )
    print(f"YOLOv8n fallback loaded in {time.perf_counter() - t2:.2f}s (status={yolo_fallback.status})")
    assert yolo_fallback.status == "loaded"

    print("\n=== 4. LIVE INFERENCE ON SAMPLE IMAGE ===")
    sample_path = os.getenv("VERIFY_SAMPLE_IMAGE", "/tmp/val_00008.jpg")
    assert Path(sample_path).exists(), f"Sample image missing at {sample_path}"

    cls_res = predictor.predict(sample_path)
    print(
        f"Classifier prediction: {cls_res['prediction']} "
        f"(conf={cls_res['confidence']}, time={cls_res['processing_time']}s)"
    )

    with Image.open(sample_path) as img:
        pil_img = img.convert("RGB")
    tensor = predictor.transform(pil_img).unsqueeze(0).to(predictor.device)
    cam, cls_idx, _ = gradcam.generate_heatmap(tensor)
    overlay_pil, _ = gradcam.create_overlay(pil_img, cam)
    overlay_pil.save("/tmp/arm64_gradcam.png")
    print(f"Grad-CAM overlay saved: {Path('/tmp/arm64_gradcam.png').stat().st_size} bytes (class={cls_idx})")

    det_s = yolo_champion.detect(sample_path)
    print(
        f"YOLOv8s detection: total={det_s['total_particles_detected']}, "
        f"counts={det_s['class_counts']}, ms={det_s['inference_time_ms']}"
    )
    assert det_s["success"] is True

    det_n = yolo_fallback.detect(sample_path)
    print(
        f"YOLOv8n fallback detection: total={det_n['total_particles_detected']}, "
        f"counts={det_n['class_counts']}, ms={det_n['inference_time_ms']}"
    )
    assert det_n["success"] is True

    print("\n=== 5. REAL UVICORN & SECURITY CHECK INSIDE ARM64 CONTAINER ===")
    env = os.environ.copy()
    env["APP_ENV"] = "production"
    env["REQUIRE_API_AUTH"] = "true"
    env["API_AUTH_TOKEN"] = os.getenv("TEST_API_AUTH_TOKEN", "ephemeral-arm64-verification-key")
    env["DISABLE_PUBLIC_DOCS"] = "true"
    env["DATABASE_URL"] = "sqlite:////tmp/arm64_test.db"
    env["RESULTS_STORAGE_DIR"] = "/tmp/arm64_results"
    env["UPLOAD_STORAGE_DIR"] = "/tmp/arm64_uploads"
    env["DETECTOR_CHAMPION_PATH"] = "/app/models/detector/phase7_yolov8s_champion.pt"
    env["DETECTOR_FALLBACK_PATH"] = "/app/models/detector/phase2_5_best.pt"
    env["CLASSIFIER_CHECKPOINT_PATH"] = "/app/models/classifier/best_model.pt"
    os.makedirs("/tmp/arm64_results", exist_ok=True)
    os.makedirs("/tmp/arm64_uploads", exist_ok=True)

    proc = subprocess.Popen(
        ["uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "8011", "--workers", "1"],
        env=env,
        cwd="/app",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        healthy = False
        for _ in range(45):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8011/api/health", timeout=2) as resp:
                    body = resp.read().decode("utf-8")
                    if resp.status == 200:
                        print(f"ARM64 Uvicorn GET /api/health -> 200: {body}")
                        healthy = True
                        break
            except Exception:
                time.sleep(1.0)
        assert healthy, "Uvicorn failed to become healthy inside ARM64 container"

        try:
            urllib.request.urlopen("http://127.0.0.1:8011/docs", timeout=2)
            raise AssertionError("/docs should return 404 when DISABLE_PUBLIC_DOCS=true")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404, f"Expected 404 for /docs, got {exc.code}"
            print("ARM64 Uvicorn /docs disabled -> 404: PASS")

        req = urllib.request.Request("http://127.0.0.1:8011/api/analyze", method="POST")
        try:
            urllib.request.urlopen(req, timeout=2)
            raise AssertionError("Unauthenticated POST /api/analyze should return 401")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401, f"Expected 401, got {exc.code}"
            print("ARM64 Uvicorn unauthenticated POST /api/analyze -> 401: PASS")

        res = subprocess.run(
            [sys.executable, "/app/scripts/cleanup_storage.py", "--dry-run"],
            cwd="/app",
            check=True,
            capture_output=True,
            text=True,
        )
        print(f"cleanup_storage.py --dry-run -> PASS: {res.stdout.strip().splitlines()[-1]}")
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    print("\n=== ALL ARM64 VERIFICATION CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
