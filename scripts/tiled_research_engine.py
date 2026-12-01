"""
MicroScan AI - Phase 6: Advanced Tiled Inference & Small Particle Research Engine
Implements:
1. High-Resolution Tiled Inference Engine with Coordinate Reconstruction and Global NMS.
2. Particle Size Sensitivity Stratification (Area-based scale buckets: Very Small, Small, Medium, Large).
3. Fiber Morphological Geometry Evaluation (Aspect ratio, narrow envelopes, curvature).
4. Rigorous Evaluation against Ground Truth YOLO annotations on the Validation Partition.
"""

import os
import sys
import time
import json
import cv2
import numpy as np
from PIL import Image

# Ensure custom ultralytics configuration directory
os.environ['YOLO_CONFIG_DIR'] = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".ultralytics"))

from ultralytics import YOLO

def box_iou(box1, box2):
    """
    Computes Intersection over Union (IoU) of two boxes [x1, y1, x2, y2].
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(1e-6, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    area2 = max(1e-6, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

def nms_boxes(detections, iou_thresh=0.45):
    """
    Merges duplicate detections across tiles using Non-Maximum Suppression.
    detections: list of dicts with 'bbox' [x1, y1, x2, y2], 'confidence', 'class_id'
    """
    if not detections:
        return []

    # Sort descending by confidence
    dets = sorted(detections, key=lambda d: d['confidence'], reverse=True)
    keep = []

    while dets:
        best = dets.pop(0)
        keep.append(best)
        dets = [
            d for d in dets
            if d['class_id'] != best['class_id'] or box_iou(best['bbox'], d['bbox']) < iou_thresh
        ]

    return keep

class TiledInferenceEngine:
    def __init__(self, model_path, device='cpu'):
        self.model = YOLO(model_path)
        self.device = device
        self.class_names = {0: "Fragment", 1: "Fiber"}

    def run_full_image(self, img_rgb, imgsz=1024, conf=0.20, iou=0.40):
        """Standard full-image inference resized to imgsz."""
        t0 = time.time()
        orig_h, orig_w = img_rgb.shape[:2]
        res = self.model.predict(
            img_rgb, imgsz=imgsz, conf=conf, iou=iou, device=self.device, verbose=False
        )[0]
        latency = (time.time() - t0) * 1000.0

        detections = []
        for b in res.boxes:
            cid = int(b.cls[0].item())
            confidence = float(b.conf[0].item())
            xyxy = b.xyxy[0].cpu().numpy().tolist()
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            detections.append({
                "class_id": cid,
                "class_name": self.class_names.get(cid, "Unknown"),
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "area_px2": (x2 - x1) * (y2 - y1),
                "aspect_ratio": round(max(x2 - x1, y2 - y1) / max(1e-3, min(x2 - x1, y2 - y1)), 2)
            })

        return detections, latency

    def run_tiled(self, img_rgb, tile_size=1024, overlap=0.20, conf=0.20, tile_iou=0.40, global_iou=0.45):
        """
        Overlapping tiled inference with coordinate reconstruction and global NMS.
        tile_size: width and height of each tile in original image space.
        overlap: fractional overlap (e.g. 0.20 = 20% overlap).
        """
        t0 = time.time()
        orig_h, orig_w = img_rgb.shape[:2]
        step = int(tile_size * (1.0 - overlap))

        x_starts = list(range(0, orig_w - tile_size + 1, step))
        if not x_starts or x_starts[-1] + tile_size < orig_w:
            x_starts.append(max(0, orig_w - tile_size))
        x_starts = sorted(list(set(x_starts)))

        y_starts = list(range(0, orig_h - tile_size + 1, step))
        if not y_starts or y_starts[-1] + tile_size < orig_h:
            y_starts.append(max(0, orig_h - tile_size))
        y_starts = sorted(list(set(y_starts)))

        raw_tile_detections = []

        for y in y_starts:
            for x in x_starts:
                tile_crop = img_rgb[y:y+tile_size, x:x+tile_size]
                res = self.model.predict(
                    tile_crop, imgsz=tile_size, conf=conf, iou=tile_iou, device=self.device, verbose=False
                )[0]

                for b in res.boxes:
                    cid = int(b.cls[0].item())
                    confidence = float(b.conf[0].item())
                    bx1, by1, bx2, by2 = b.xyxy[0].cpu().numpy().tolist()

                    # Coordinate reconstruction to global image space
                    gx1 = int(round(x + bx1))
                    gy1 = int(round(y + by1))
                    gx2 = int(round(x + bx2))
                    gy2 = int(round(y + by2))

                    gx1 = max(0, min(orig_w, gx1))
                    gy1 = max(0, min(orig_h, gy1))
                    gx2 = max(0, min(orig_w, gx2))
                    gy2 = max(0, min(orig_h, gy2))

                    raw_tile_detections.append({
                        "class_id": cid,
                        "class_name": self.class_names.get(cid, "Unknown"),
                        "confidence": confidence,
                        "bbox": [gx1, gy1, gx2, gy2],
                        "area_px2": (gx2 - gx1) * (gy2 - gy1),
                        "aspect_ratio": round(max(gx2 - gx1, gy2 - gy1) / max(1e-3, min(gx2 - gx1, gy2 - gy1)), 2)
                    })

        # Global Non-Maximum Suppression across tile seams
        initial_count = len(raw_tile_detections)
        merged_detections = nms_boxes(raw_tile_detections, iou_thresh=global_iou)
        final_count = len(merged_detections)
        duplicate_rate = (initial_count - final_count) / max(1, initial_count)
        latency = (time.time() - t0) * 1000.0

        return merged_detections, latency, {
            "tiles_processed": len(x_starts) * len(y_starts),
            "raw_candidates": initial_count,
            "deduplicated_detections": final_count,
            "duplicate_rate": round(duplicate_rate, 4)
        }

def load_ground_truth(label_path, img_w=2592, img_h=1944):
    """Reads YOLO format ground truth labels into pixel [x1, y1, x2, y2]."""
    if not os.path.exists(label_path):
        return []
    gt_boxes = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cid = int(parts[0])
                cx = float(parts[1]) * img_w
                cy = float(parts[2]) * img_h
                w = float(parts[3]) * img_w
                h = float(parts[4]) * img_h
                x1 = int(round(cx - w / 2.0))
                y1 = int(round(cy - h / 2.0))
                x2 = int(round(cx + w / 2.0))
                y2 = int(round(cy + h / 2.0))
                area = max(1, (x2 - x1) * (y2 - y1))
                aspect_ratio = round(max(w, h) / max(1e-3, min(w, h)), 2)
                gt_boxes.append({
                    "class_id": cid,
                    "bbox": [x1, y1, x2, y2],
                    "area_px2": area,
                    "aspect_ratio": aspect_ratio
                })
    return gt_boxes

def evaluate_detections(predictions, ground_truths, iou_threshold=0.50):
    """
    Evaluates True Positives, False Positives, False Negatives.
    Matches highest confidence prediction to unassigned GT box of same class with IoU >= iou_threshold.
    """
    # Stratified size buckets
    # Very Small: area < 1024 px2 (e.g. 32x32)
    # Small: 1024 <= area < 4096 px2 (32x32 to 64x64)
    # Medium: 4096 <= area < 16384 px2 (64x64 to 128x128)
    # Large: area >= 16384 px2 (> 128x128)
    size_buckets = ["very_small", "small", "medium", "large"]

    def get_size_bucket(area):
        if area < 1024:
            return "very_small"
        elif area < 4096:
            return "small"
        elif area < 16384:
            return "medium"
        else:
            return "large"

    stats = {
        "overall": {"tp": 0, "fp": 0, "fn": 0},
        "by_class": {
            0: {"tp": 0, "fp": 0, "fn": 0},  # Fragment
            1: {"tp": 0, "fp": 0, "fn": 0}   # Fiber
        },
        "by_size": {b: {"tp": 0, "fp": 0, "fn": 0} for b in size_buckets},
        "by_aspect_ratio": {
            "compact": {"tp": 0, "fp": 0, "fn": 0},  # AR < 2.0
            "elongated": {"tp": 0, "fp": 0, "fn": 0},# 2.0 <= AR < 4.0
            "filament": {"tp": 0, "fp": 0, "fn": 0}  # AR >= 4.0
        }
    }

    def get_ar_bucket(ar):
        if ar < 2.0:
            return "compact"
        elif ar < 4.0:
            return "elongated"
        else:
            return "filament"

    gt_matched = [False] * len(ground_truths)
    preds_sorted = sorted(predictions, key=lambda p: p['confidence'], reverse=True)

    for p in preds_sorted:
        p_box = p['bbox']
        p_cid = p['class_id']
        p_bucket = get_size_bucket(p['area_px2'])
        p_ar_bucket = get_ar_bucket(p['aspect_ratio'])

        best_iou = 0.0
        best_gt_idx = -1

        for idx, gt in enumerate(ground_truths):
            if not gt_matched[idx] and gt['class_id'] == p_cid:
                iou = box_iou(p_box, gt['bbox'])
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx

        if best_gt_idx >= 0:
            gt_matched[best_gt_idx] = True
            stats["overall"]["tp"] += 1
            stats["by_class"][p_cid]["tp"] += 1
            stats["by_size"][p_bucket]["tp"] += 1
            stats["by_aspect_ratio"][p_ar_bucket]["tp"] += 1
        else:
            stats["overall"]["fp"] += 1
            stats["by_class"][p_cid]["fp"] += 1
            stats["by_size"][p_bucket]["fp"] += 1
            stats["by_aspect_ratio"][p_ar_bucket]["fp"] += 1

    for idx, gt in enumerate(ground_truths):
        if not gt_matched[idx]:
            gt_cid = gt['class_id']
            gt_bucket = get_size_bucket(gt['area_px2'])
            gt_ar_bucket = get_ar_bucket(gt['aspect_ratio'])
            stats["overall"]["fn"] += 1
            stats["by_class"][gt_cid]["fn"] += 1
            stats["by_size"][gt_bucket]["fn"] += 1
            stats["by_aspect_ratio"][gt_ar_bucket]["fn"] += 1

    return stats
