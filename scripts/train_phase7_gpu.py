"""
MicroScan AI - Phase 7 GPU Model Training Script
Runs controlled training experiments:
- EXP-7.1: YOLOv8s baseline fine-tuning (conservative batch=4, imgsz=800, amp=True, seed=42)
- EXP-7.2: YOLOv8n with small-particle augmentation (scale=0.5-1.5, mosaic=1.0, close_mosaic=10, imgsz=800)
- EXP-7.3: Tiled Training Dataset pilot (fine-tuning on 800x800 overlapping training tiles)
All checkpoints saved to D:\microscan_staging\models\phase7\
"""

import os
import sys
import json
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ['YOLO_CONFIG_DIR'] = os.path.join(BASE_DIR, ".ultralytics")

from ultralytics import YOLO

def train_yolov8s_gpu():
    print("\n=======================================================")
    print("STARTING EXPERIMENT EXP-7.1: YOLOv8s on NVIDIA RTX 3050")
    print("=======================================================")

    # Initialize from pretrained yolov8s.pt in models directory
    weights_path = os.path.join(BASE_DIR, "models", "particle_detector", "yolov8s.pt")
    if not os.path.exists(weights_path):
        weights_path = "yolov8s.pt"

    model = YOLO(weights_path)
    dataset_yaml = os.path.join(BASE_DIR, "data", "microplastics_sewage", "dataset.yaml")
    project_dir = r"D:\microscan_staging\runs\phase7"

    t0 = time.time()
    results = model.train(
        data=dataset_yaml,
        epochs=15,             # Controlled experiment length to respect hardware and early stopping
        imgsz=800,             # Conservative image size for 6GB VRAM
        batch=4,               # Batch size that comfortably fits 6GB VRAM
        device=0,              # GPU 0
        workers=2,
        seed=42,
        deterministic=True,
        amp=True,              # Mixed precision
        patience=5,            # Early stopping patience
        save=True,
        project=project_dir,
        name="exp7_1_yolov8s_800",
        verbose=True
    )
    elapsed = time.time() - t0
    print(f"\n[EXP-7.1] Completed in {elapsed:.2f} seconds.")
    return results

def train_yolov8n_smallobj_gpu():
    print("\n=======================================================")
    print("STARTING EXPERIMENT EXP-7.2: YOLOv8n Small-Object Tuned on GPU")
    print("=======================================================")

    weights_path = os.path.join(BASE_DIR, "models", "particle_detector", "phase2_5_best.pt")
    model = YOLO(weights_path)
    dataset_yaml = os.path.join(BASE_DIR, "data", "microplastics_sewage", "dataset.yaml")
    project_dir = r"D:\microscan_staging\runs\phase7"

    t0 = time.time()
    results = model.train(
        data=dataset_yaml,
        epochs=15,
        imgsz=800,
        batch=4,
        device=0,
        workers=2,
        seed=42,
        deterministic=True,
        amp=True,
        patience=5,
        scale=0.7,             # Multi-scale zooming augmentation
        mosaic=1.0,            # Mosaic augmentation to force multi-scale context
        close_mosaic=5,        # Disable mosaic in final 5 epochs
        save=True,
        project=project_dir,
        name="exp7_2_yolov8n_smallobj_800",
        verbose=True
    )
    elapsed = time.time() - t0
    print(f"\n[EXP-7.2] Completed in {elapsed:.2f} seconds.")
    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["7.1", "7.2", "all"], default="7.1")
    args = parser.parse_args()

    if args.exp in ["7.1", "all"]:
        train_yolov8s_gpu()
    if args.exp in ["7.2", "all"]:
        train_yolov8n_smallobj_gpu()
