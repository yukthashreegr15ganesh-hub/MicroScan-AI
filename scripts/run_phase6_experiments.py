"""
MicroScan AI - Phase 6 Controlled Experiment Runner
Executes:
- Experiment 1: Standard Resized Baseline (imgsz=1024, conf=0.20, iou=0.40)
- Experiment 2: Tiled Inference (tile_size=1024, overlap=0.20, conf=0.20, global_iou=0.45)
- Experiment 3: Tiled Inference (tile_size=768, overlap=0.20, conf=0.20, global_iou=0.45)
- Experiment 4: Tiled Inference (tile_size=512, overlap=0.20, conf=0.20, global_iou=0.45)

Runs on an audited subset of the VALIDATION partition (leaving test partition untouched).
Aggregates:
- Precision, Recall, F1
- Size stratification (very_small, small, medium, large)
- Morphology aspect-ratio stratification (compact, elongated, filament)
- Latency, tile counts, and duplicate rejection rates.
"""

import os
import sys
import time
import json
import cv2
import numpy as np

# Ensure root is on sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ['YOLO_CONFIG_DIR'] = os.path.join(BASE_DIR, ".ultralytics")

from scripts.tiled_research_engine import TiledInferenceEngine, load_ground_truth, evaluate_detections

def run_experiments(num_val_images=25):
    val_txt = os.path.join(BASE_DIR, "data", "microplastics_sewage", "splits", "val.txt")
    with open(val_txt, 'r') as f:
        val_rel_paths = [line.strip() for line in f if line.strip()]

    selected_rel_paths = val_rel_paths[:num_val_images]
    print(f"[Phase 6 Runner] Selected {len(selected_rel_paths)} images from Validation Partition (out of {len(val_rel_paths)}).")

    model_path = os.path.join(BASE_DIR, "models", "particle_detector", "phase2_5_best.pt")
    engine = TiledInferenceEngine(model_path, device='cpu')

    experiment_definitions = [
        {
            "id": "EXP-6.1-FULL-1024",
            "name": "Standard Resized Full-Image Baseline",
            "type": "full",
            "imgsz": 1024,
            "conf": 0.20,
            "iou": 0.40
        },
        {
            "id": "EXP-6.2-TILE-1024",
            "name": "Overlapping Tiled Inference (1024x1024, 20% overlap)",
            "type": "tiled",
            "tile_size": 1024,
            "overlap": 0.20,
            "conf": 0.20,
            "global_iou": 0.45
        },
        {
            "id": "EXP-6.3-TILE-768",
            "name": "Overlapping Tiled Inference (768x768, 20% overlap)",
            "type": "tiled",
            "tile_size": 768,
            "overlap": 0.20,
            "conf": 0.20,
            "global_iou": 0.45
        },
        {
            "id": "EXP-6.4-TILE-512",
            "name": "High-Density Tiled Inference (512x512, 20% overlap)",
            "type": "tiled",
            "tile_size": 512,
            "overlap": 0.20,
            "conf": 0.20,
            "global_iou": 0.45
        }
    ]

    all_results = {}

    for exp in experiment_definitions:
        exp_id = exp["id"]
        print(f"\n=======================================================")
        print(f"RUNNING EXPERIMENT: {exp_id} - {exp['name']}")
        print(f"=======================================================")

        agg_stats = {
            "overall": {"tp": 0, "fp": 0, "fn": 0},
            "by_class": {
                0: {"tp": 0, "fp": 0, "fn": 0},
                1: {"tp": 0, "fp": 0, "fn": 0}
            },
            "by_size": {
                "very_small": {"tp": 0, "fp": 0, "fn": 0},
                "small": {"tp": 0, "fp": 0, "fn": 0},
                "medium": {"tp": 0, "fp": 0, "fn": 0},
                "large": {"tp": 0, "fp": 0, "fn": 0}
            },
            "by_aspect_ratio": {
                "compact": {"tp": 0, "fp": 0, "fn": 0},
                "elongated": {"tp": 0, "fp": 0, "fn": 0},
                "filament": {"tp": 0, "fp": 0, "fn": 0}
            }
        }

        latencies = []
        tiles_processed_list = []
        duplicate_rates = []

        for idx, img_path in enumerate(selected_rel_paths):
            # Resolve image path and matching label path
            if not os.path.isabs(img_path):
                img_path = os.path.join(BASE_DIR, "data", "microplastics_sewage", img_path)

            label_path = img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).replace(".jpg", ".txt").replace(".png", ".txt")

            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                continue
            orig_h, orig_w = img_bgr.shape[:2]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            gt_boxes = load_ground_truth(label_path, orig_w, orig_h)

            if exp["type"] == "full":
                preds, lat = engine.run_full_image(
                    img_rgb, imgsz=exp["imgsz"], conf=exp["conf"], iou=exp["iou"]
                )
                tiles_processed_list.append(1)
                duplicate_rates.append(0.0)
            else:
                preds, lat, tile_info = engine.run_tiled(
                    img_rgb,
                    tile_size=exp["tile_size"],
                    overlap=exp["overlap"],
                    conf=exp["conf"],
                    global_iou=exp["global_iou"]
                )
                tiles_processed_list.append(tile_info["tiles_processed"])
                duplicate_rates.append(tile_info["duplicate_rate"])

            latencies.append(lat)

            # Evaluate predictions against GT
            eval_res = evaluate_detections(preds, gt_boxes, iou_threshold=0.50)

            # Aggregate
            for key in ["overall"]:
                for m in ["tp", "fp", "fn"]:
                    agg_stats[key][m] += eval_res[key][m]

            for cid in [0, 1]:
                for m in ["tp", "fp", "fn"]:
                    agg_stats["by_class"][cid][m] += eval_res["by_class"][cid][m]

            for s_bucket in ["very_small", "small", "medium", "large"]:
                for m in ["tp", "fp", "fn"]:
                    agg_stats["by_size"][s_bucket][m] += eval_res["by_size"][s_bucket][m]

            for ar_bucket in ["compact", "elongated", "filament"]:
                for m in ["tp", "fp", "fn"]:
                    agg_stats["by_aspect_ratio"][ar_bucket][m] += eval_res["by_aspect_ratio"][ar_bucket][m]

        # Compute precision, recall, F1
        def calc_prf(d):
            tp = d["tp"]
            fp = d["fp"]
            fn = d["fn"]
            prec = tp / max(1e-6, tp + fp)
            rec = tp / max(1e-6, tp + fn)
            f1 = (2 * prec * rec) / max(1e-6, prec + rec)
            return {
                "tp": tp, "fp": fp, "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4)
            }

        overall_metrics = calc_prf(agg_stats["overall"])
        frag_metrics = calc_prf(agg_stats["by_class"][0])
        fiber_metrics = calc_prf(agg_stats["by_class"][1])

        size_metrics = {b: calc_prf(agg_stats["by_size"][b]) for b in ["very_small", "small", "medium", "large"]}
        ar_metrics = {b: calc_prf(agg_stats["by_aspect_ratio"][b]) for b in ["compact", "elongated", "filament"]}

        mean_latency = round(float(np.mean(latencies)), 2)
        mean_tiles = round(float(np.mean(tiles_processed_list)), 1)
        mean_dup_rate = round(float(np.mean(duplicate_rates)) * 100.0, 2)

        exp_output = {
            "experiment_id": exp_id,
            "name": exp["name"],
            "config": exp,
            "overall": overall_metrics,
            "per_class": {
                "Fragment": frag_metrics,
                "Fiber": fiber_metrics
            },
            "by_size": size_metrics,
            "by_aspect_ratio": ar_metrics,
            "computational_cost": {
                "mean_latency_ms": mean_latency,
                "mean_tiles_per_image": mean_tiles,
                "mean_duplicate_rejection_pct": mean_dup_rate
            }
        }

        print(f"Results for {exp_id}:")
        print(f"  Overall Precision: {overall_metrics['precision'] * 100:.2f}%, Recall: {overall_metrics['recall'] * 100:.2f}%, F1: {overall_metrics['f1']:.4f}")
        print(f"  Fragment Recall: {frag_metrics['recall'] * 100:.2f}%, Fiber Recall: {fiber_metrics['recall'] * 100:.2f}%")
        print(f"  Small Particles Recall (<1024 px2): {size_metrics['very_small']['recall'] * 100:.2f}%")
        print(f"  Mean Latency: {mean_latency} ms | Mean Tiles: {mean_tiles} | Duplicate Rejection: {mean_dup_rate}%")

        all_results[exp_id] = exp_output

    out_file = os.path.join(BASE_DIR, "reports", "phase6", "phase6_tiled_experiment_results.json")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Phase 6 Runner] Complete experiment results written to: {out_file}")

if __name__ == "__main__":
    run_experiments(num_val_images=20)
