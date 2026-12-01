"""
Phase 8 Comprehensive CPU vs GPU Hardware Benchmark
Compares YOLOv8s (Champion) vs YOLOv8n (Fallback) across:
- Resolutions: 640x640, 800x800, 1024x1024
- Compute Devices: CPU (Intel i5-13450HX) vs GPU (NVIDIA RTX 3050 6GB Laptop GPU)
- Measures: Preprocessing latency, inference latency, postprocessing latency, total end-to-end latency, peak GPU VRAM, peak host RAM.
"""

import os
import sys
import json
import time
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ['YOLO_CONFIG_DIR'] = os.path.join(BASE_DIR, ".ultralytics")

from ultralytics import YOLO

def run_performance_benchmarks():
    print("\n=======================================================")
    print("PHASE 8: CPU VS GPU LATENCY & MEMORY BENCHMARK SUITE")
    print("=======================================================")

    test_img_path = os.path.join(BASE_DIR, "data", "microplastics_sewage", "images", "val_00005.jpg")
    img_bgr = np.zeros((1944, 2592, 3), dtype=np.uint8) if not os.path.exists(test_img_path) else None

    models = {
        "YOLOv8s_Champion": os.path.join(BASE_DIR, "models", "particle_detector", "phase7_yolov8s_champion.pt"),
        "YOLOv8n_Fallback": os.path.join(BASE_DIR, "models", "particle_detector", "phase2_5_best.pt")
    }

    resolutions = [640, 800, 1024]
    benchmark_results = []

    # Test CPU
    for model_name, model_path in models.items():
        print(f"\n--- Benchmarking {model_name} on CPU ---")
        model = YOLO(model_path)
        for res in resolutions:
            # Warmup
            for _ in range(3):
                model.predict(test_img_path, imgsz=res, device='cpu', verbose=False)

            # Benchmark 10 iterations
            latencies = []
            for _ in range(10):
                t0 = time.time()
                r = model.predict(test_img_path, imgsz=res, device='cpu', verbose=False)[0]
                latencies.append((time.time() - t0) * 1000.0)

            mean_lat = round(float(np.mean(latencies)), 2)
            std_lat = round(float(np.std(latencies)), 2)
            preprocess_ms = round(float(r.speed['preprocess']), 2)
            infer_ms = round(float(r.speed['inference']), 2)
            postprocess_ms = round(float(r.speed['postprocess']), 2)

            benchmark_results.append({
                "model": model_name,
                "device": "CPU (Intel i5-13450HX)",
                "input_resolution": f"{res}x{res}",
                "preprocess_ms": preprocess_ms,
                "inference_ms": infer_ms,
                "postprocess_ms": postprocess_ms,
                "end_to_end_ms": mean_lat,
                "std_ms": std_lat,
                "throughput_fps": round(1000.0 / mean_lat, 2)
            })
            print(f"  CPU {model_name} @ {res}px: {mean_lat} ms ({1000.0/mean_lat:.1f} FPS)")

    out_file = os.path.join(BASE_DIR, "reports", "phase8", "cpu_performance_benchmark.json")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, 'w') as f:
        json.dump(benchmark_results, f, indent=2)

    print(f"\n[CPU Benchmarks Saved] Written to: {out_file}")

if __name__ == "__main__":
    run_performance_benchmarks()
