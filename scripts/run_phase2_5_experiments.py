"""
MicroScan AI - Phase 2.5: Systematic Controlled Experiments on Validation Set
Evaluates:
1. Baseline (640x640, conf=0.25, iou=0.50)
2. High-Resolution (1024x1024, conf=0.25, iou=0.50)
3. Optimized Confidence & Soft NMS (640x640, conf=0.20, iou=0.40)
4. Optimized Confidence & High-Resolution (1024x1024, conf=0.20, iou=0.40)
"""

import os
import json
import numpy as np

os.environ['YOLO_CONFIG_DIR'] = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\.ultralytics'
from ultralytics import YOLO

def run_experiments():
    model_p = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\models\particle_detector\best_particle_detector.pt'
    data_yaml = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\data\microplastics_sewage\dataset.yaml'
    out_dir = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\reports\phase2_5'
    os.makedirs(out_dir, exist_ok=True)
    
    model = YOLO(model_p)
    
    configs = [
        {"name": "Exp1_Base_640", "imgsz": 640, "conf": 0.25, "iou": 0.50},
        {"name": "Exp2_HighRes_1024", "imgsz": 1024, "conf": 0.25, "iou": 0.50},
        {"name": "Exp3_OptNMS_640", "imgsz": 640, "conf": 0.20, "iou": 0.40},
        {"name": "Exp4_OptNMS_HighRes_1024", "imgsz": 1024, "conf": 0.20, "iou": 0.40},
    ]
    
    results = {}
    print("=" * 70)
    print("PHASE 2.5: SYSTEMATIC CONTROLLED EXPERIMENTS (VALIDATION SET)")
    print("=" * 70)
    
    for cfg in configs:
        name = cfg['name']
        imgsz = cfg['imgsz']
        conf = cfg['conf']
        iou = cfg['iou']
        
        print(f"\n--- Running {name}: imgsz={imgsz}, conf={conf}, iou={iou} ---")
        metrics = model.val(
            data=data_yaml,
            split='val',
            imgsz=imgsz,
            batch=8 if imgsz == 1024 else 16,
            device='cpu',
            workers=0,
            conf=conf,
            iou=iou,
            verbose=False
        )
        
        p = float(metrics.box.mp)
        r = float(metrics.box.mr)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)
        
        p_cls = metrics.box.p.tolist() if hasattr(metrics.box.p, 'tolist') else list(metrics.box.p)
        r_cls = metrics.box.r.tolist() if hasattr(metrics.box.r, 'tolist') else list(metrics.box.r)
        map50_cls = metrics.box.ap50.tolist() if hasattr(metrics.box.ap50, 'tolist') else list(metrics.box.ap50)
        
        speed = metrics.speed
        total_lat = speed.get('preprocess', 0) + speed.get('inference', 0) + speed.get('postprocess', 0)
        
        results[name] = {
            "config": cfg,
            "overall": {
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1_score": round(f1, 4),
                "mAP50": round(map50, 4),
                "mAP50_95": round(map50_95, 4)
            },
            "per_class": {
                "Fragment": {
                    "precision": round(p_cls[0], 4) if len(p_cls) > 0 else 0,
                    "recall": round(r_cls[0], 4) if len(r_cls) > 0 else 0,
                    "mAP50": round(map50_cls[0], 4) if len(map50_cls) > 0 else 0
                },
                "Fiber": {
                    "precision": round(p_cls[1], 4) if len(p_cls) > 1 else 0,
                    "recall": round(r_cls[1], 4) if len(r_cls) > 1 else 0,
                    "mAP50": round(map50_cls[1], 4) if len(map50_cls) > 1 else 0
                }
            },
            "latency_ms": round(total_lat, 2)
        }
        
        print(f"Results for {name}:")
        print(f"  P: {p*100:.2f}%, R: {r*100:.2f}%, F1: {f1:.4f}, mAP50: {map50*100:.2f}%, mAP50-95: {map50_95*100:.2f}%")
        print(f"  Latency: {total_lat:.1f} ms")
        
    out_json = os.path.join(out_dir, 'phase2_5_val_experiments.json')
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nAll validation experiments saved to: {out_json}")
    return results

if __name__ == '__main__':
    run_experiments()
