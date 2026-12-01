"""
Phase 6 Fiber Morphology & Alternative Model Feasibility Analysis
Analyzes:
1. Aspect ratio distributions of Fibers vs Fragments across validation split annotations.
2. Geometric bounding box limitations (diagonal fibers, curved fibers, fragmentation).
3. Evaluates architectural suitability (YOLOv8s, YOLOv8-OBB, YOLOv8-Seg, RT-DETR)
   given the CPU-only execution environment and 6 GB VRAM hardware boundary.
"""

import os
import sys
import json
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

def analyze_fiber_morphology():
    val_txt = os.path.join(BASE_DIR, "data", "microplastics_sewage", "splits", "val.txt")
    with open(val_txt, 'r') as f:
        val_imgs = [line.strip() for line in f if line.strip()]

    fragment_ars = []
    fiber_ars = []
    fragment_areas = []
    fiber_areas = []

    img_w, img_h = 2592, 1944

    for img_p in val_imgs:
        label_p = img_p.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).replace(".jpg", ".txt")
        if not os.path.exists(label_p):
            continue
        with open(label_p, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cid = int(parts[0])
                    w = float(parts[3]) * img_w
                    h = float(parts[4]) * img_h
                    area = w * h
                    ar = max(w, h) / max(1e-3, min(w, h))

                    if cid == 0:
                        fragment_ars.append(ar)
                        fragment_areas.append(area)
                    elif cid == 1:
                        fiber_ars.append(ar)
                        fiber_areas.append(area)

    summary = {
        "dataset_validation_sample": {
            "total_images": len(val_imgs),
            "fragment_annotations": len(fragment_ars),
            "fiber_annotations": len(fiber_ars),
            "fiber_ratio_pct": round(len(fiber_ars) / max(1, len(fragment_ars) + len(fiber_ars)) * 100.0, 2)
        },
        "fragment_morphology": {
            "mean_aspect_ratio": round(float(np.mean(fragment_ars)), 2),
            "median_aspect_ratio": round(float(np.median(fragment_ars)), 2),
            "max_aspect_ratio": round(float(np.max(fragment_ars)), 2),
            "mean_area_px2": round(float(np.mean(fragment_areas)), 1),
            "median_area_px2": round(float(np.median(fragment_areas)), 1),
            "sub_1024px_pct": round(float(np.mean([a < 1024 for a in fragment_areas])) * 100.0, 2)
        },
        "fiber_morphology": {
            "mean_aspect_ratio": round(float(np.mean(fiber_ars)), 2),
            "median_aspect_ratio": round(float(np.median(fiber_ars)), 2),
            "max_aspect_ratio": round(float(np.max(fiber_ars)), 2),
            "mean_area_px2": round(float(np.mean(fiber_areas)), 1),
            "median_area_px2": round(float(np.median(fiber_areas)), 1),
            "sub_1024px_pct": round(float(np.mean([a < 1024 for a in fiber_areas])) * 100.0, 2)
        }
    }

    out_file = os.path.join(BASE_DIR, "reports", "phase6", "fiber_morphology_analysis.json")
    with open(out_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    analyze_fiber_morphology()
