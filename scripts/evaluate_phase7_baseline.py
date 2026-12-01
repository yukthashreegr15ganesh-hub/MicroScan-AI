"""
Phase 7 Validation Baseline Evaluation Script
Runs the production checkpoint (models/particle_detector/phase2_5_best.pt)
over all 202 images of the validation split using official Ultralytics validation metrics
(mAP50, mAP50-95, Precision, Recall, per-class metrics).
"""

import os
import sys
import json

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ['YOLO_CONFIG_DIR'] = os.path.join(BASE_DIR, ".ultralytics")

from ultralytics import YOLO

def evaluate_baseline_val():
    model_path = os.path.join(BASE_DIR, "models", "particle_detector", "phase2_5_best.pt")
    dataset_yaml = os.path.join(BASE_DIR, "data", "microplastics_sewage", "dataset.yaml")
    
    print(f"[Phase 7 Baseline] Loading production model from: {model_path}")
    model = YOLO(model_path)
    
    # Run official Ultralytics validation on validation partition
    print(f"[Phase 7 Baseline] Running validation evaluation on {dataset_yaml} (split='val', imgsz=1024, conf=0.20, iou=0.40)...")
    val_results = model.val(
        data=dataset_yaml,
        split='val',
        imgsz=1024,
        conf=0.20,
        iou=0.40,
        device='cpu',
        plots=False,
        verbose=True
    )
    
    # Extract metrics
    metrics = {
        "model": "phase2_5_best.pt (YOLOv8n)",
        "split": "val (202 images)",
        "imgsz": 1024,
        "conf": 0.20,
        "iou": 0.40,
        "precision": round(float(val_results.box.p[0] if hasattr(val_results.box, 'p') and len(val_results.box.p) > 0 else val_results.box.mp), 4),
        "recall": round(float(val_results.box.r[0] if hasattr(val_results.box, 'r') and len(val_results.box.r) > 0 else val_results.box.mr), 4),
        "mean_precision": round(float(val_results.box.mp), 4),
        "mean_recall": round(float(val_results.box.mr), 4),
        "map50": round(float(val_results.box.map50), 4),
        "map50_95": round(float(val_results.box.map), 4),
        "f1_score": round(float(2 * val_results.box.mp * val_results.box.mr / max(1e-6, (val_results.box.mp + val_results.box.mr))), 4),
        "per_class": {
            "Fragment": {
                "precision": round(float(val_results.box.p[0]), 4) if len(val_results.box.p) > 0 else None,
                "recall": round(float(val_results.box.r[0]), 4) if len(val_results.box.r) > 0 else None,
                "map50": round(float(val_results.box.maps[0]), 4) if len(val_results.box.maps) > 0 else None
            },
            "Fiber": {
                "precision": round(float(val_results.box.p[1]), 4) if len(val_results.box.p) > 1 else None,
                "recall": round(float(val_results.box.r[1]), 4) if len(val_results.box.r) > 1 else None,
                "map50": round(float(val_results.box.maps[1]), 4) if len(val_results.box.maps) > 1 else None
            }
        },
        "speed_ms": {
            "preprocess": round(float(val_results.speed['preprocess']), 2),
            "inference": round(float(val_results.speed['inference']), 2),
            "loss": round(float(val_results.speed['loss']), 2),
            "postprocess": round(float(val_results.speed['postprocess']), 2)
        }
    }
    
    out_path = os.path.join(BASE_DIR, "reports", "phase7", "phase7_validation_baseline.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(metrics, f, indent=2)
        
    print(f"\n[Phase 7 Baseline] Saved baseline validation metrics to: {out_path}")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    evaluate_baseline_val()
