"""
Phase 7 Final Comprehensive Model Comparison Script
Evaluates all candidates against the 202-image validation split:
1. Baseline Production: phase2_5_best.pt (YOLOv8n @ 1024)
2. EXP-7.1: exp7_1_yolov8s_800/weights/best.pt (YOLOv8s @ 800)
3. EXP-7.2: exp7_2_yolov8n_smallobj_800/weights/best.pt (YOLOv8n-tuned @ 800)
Produces CSV and JSON comparison tables.
"""

import os
import sys
import json
import csv

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ['YOLO_CONFIG_DIR'] = os.path.join(BASE_DIR, ".ultralytics")

from ultralytics import YOLO

def generate_comparison_table():
    dataset_yaml = os.path.join(BASE_DIR, "data", "microplastics_sewage", "dataset.yaml")

    models_to_evaluate = [
        {
            "name": "Production Baseline (Phase 2.5 Champion)",
            "arch": "YOLOv8n",
            "path": os.path.join(BASE_DIR, "models", "particle_detector", "phase2_5_best.pt"),
            "imgsz": 800,
            "params_m": 3.01,
            "trained_epochs": 100,
            "dataset_split": "val (202 images)",
            "hardware": "CPU (Baseline)"
        },
        {
            "name": "EXP-7.1: YOLOv8s Scale & Feature Enhanced",
            "arch": "YOLOv8s",
            "path": r"D:\microscan_staging\runs\phase7\exp7_1_yolov8s_800\weights\best.pt",
            "imgsz": 800,
            "params_m": 11.13,
            "trained_epochs": 15,
            "dataset_split": "val (202 images)",
            "hardware": "NVIDIA RTX 3050 6GB (CUDA:0)"
        },
        {
            "name": "EXP-7.2: YOLOv8n Multi-Scale Small-Object Tuned",
            "arch": "YOLOv8n",
            "path": r"D:\microscan_staging\runs\phase7\exp7_2_yolov8n_smallobj_800\weights\best.pt",
            "imgsz": 800,
            "params_m": 3.01,
            "trained_epochs": 15,
            "dataset_split": "val (202 images)",
            "hardware": "NVIDIA RTX 3050 6GB (CUDA:0)"
        }
    ]

    results_list = []

    for m_info in models_to_evaluate:
        print(f"\n[Evaluating Candidate] {m_info['name']}...")
        model = YOLO(m_info["path"])

        val_res = model.val(
            data=dataset_yaml,
            split='val',
            imgsz=m_info["imgsz"],
            conf=0.20,
            iou=0.40,
            device='cpu',
            plots=False,
            verbose=False
        )

        mp = float(val_res.box.mp)
        mr = float(val_res.box.mr)
        map50 = float(val_res.box.map50)
        map50_95 = float(val_res.box.map)
        f1 = (2 * mp * mr) / max(1e-6, (mp + mr))

        # Per-class recall
        r_frag = float(val_res.box.r[0]) if len(val_res.box.r) > 0 else 0.0
        r_fib = float(val_res.box.r[1]) if len(val_res.box.r) > 1 else 0.0

        p_frag = float(val_res.box.p[0]) if len(val_res.box.p) > 0 else 0.0
        p_fib = float(val_res.box.p[1]) if len(val_res.box.p) > 1 else 0.0

        infer_speed = float(val_res.speed['inference'])

        rec = {
            "model_name": m_info["name"],
            "architecture": m_info["arch"],
            "parameters_m": m_info["params_m"],
            "image_size": m_info["imgsz"],
            "epochs": m_info["trained_epochs"],
            "hardware": m_info["hardware"],
            "precision": round(mp, 4),
            "recall": round(mr, 4),
            "f1_score": round(f1, 4),
            "map50": round(map50, 4),
            "map50_95": round(map50_95, 4),
            "fragment_precision": round(p_frag, 4),
            "fragment_recall": round(r_frag, 4),
            "fiber_precision": round(p_fib, 4),
            "fiber_recall": round(r_fib, 4),
            "inference_latency_ms": round(infer_speed, 2),
            "checkpoint_path": m_info["path"]
        }
        results_list.append(rec)

    # Save to CSV
    csv_file = os.path.join(BASE_DIR, "reports", "phase7", "model_comparison_table.csv")
    os.makedirs(os.path.dirname(csv_file), exist_ok=True)
    with open(csv_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results_list[0].keys()))
        writer.writeheader()
        writer.writerows(results_list)

    # Save to JSON
    json_file = os.path.join(BASE_DIR, "reports", "phase7", "model_comparison_table.json")
    with open(json_file, 'w') as f:
        json.dump(results_list, f, indent=2)

    print(f"\n[Comparison Table Completed] Saved to:")
    print(f"  {csv_file}")
    print(f"  {json_file}")
    print(json.dumps(results_list, indent=2))

if __name__ == "__main__":
    generate_comparison_table()
