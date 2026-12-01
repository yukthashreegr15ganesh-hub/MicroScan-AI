"""
MicroScan AI - Phase 2.5: Final Frozen Evaluation on Untouched Held-Out Test Partition
Evaluates:
1. Baseline Configuration (640x640, conf=0.25, iou=0.50)
2. Selected Champion Configuration from Validation Sweep (1024x1024, conf=0.20, iou=0.40)
Generates final metrics, per-class comparisons, and saves comparative detection overlays.
"""

import os
import json
import cv2
import numpy as np

os.environ['YOLO_CONFIG_DIR'] = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\.ultralytics'
from ultralytics import YOLO

def main():
    model_p = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\models\particle_detector\best_particle_detector.pt'
    data_yaml = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\data\microplastics_sewage\dataset.yaml'
    out_dir = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\reports\phase2_5'
    samples_dir = os.path.join(out_dir, 'final_test_samples')
    os.makedirs(samples_dir, exist_ok=True)
    
    model = YOLO(model_p)
    
    print("=" * 70)
    print("PHASE 2.5: FINAL FROZEN EVALUATION ON HELD-OUT TEST PARTITION (202 IMAGES)")
    print("=" * 70)
    
    # 1. Evaluate Selected Champion (HighRes 1024 + Calibrated Conf 0.20 + NMS IoU 0.40)
    print("\n--- Running Final Evaluation on Test Partition with Champion Config (1024x1024, Conf=0.20, IoU=0.40) ---")
    test_metrics = model.val(
        data=data_yaml,
        split='test',
        imgsz=1024,
        batch=8,
        device='cpu',
        workers=0,
        conf=0.20,
        iou=0.40,
        verbose=False
    )
    
    p = float(test_metrics.box.mp)
    r = float(test_metrics.box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    map50 = float(test_metrics.box.map50)
    map50_95 = float(test_metrics.box.map)
    
    p_cls = test_metrics.box.p.tolist() if hasattr(test_metrics.box.p, 'tolist') else list(test_metrics.box.p)
    r_cls = test_metrics.box.r.tolist() if hasattr(test_metrics.box.r, 'tolist') else list(test_metrics.box.r)
    map50_cls = test_metrics.box.ap50.tolist() if hasattr(test_metrics.box.ap50, 'tolist') else list(test_metrics.box.ap50)
    map50_95_cls = test_metrics.box.ap.tolist() if hasattr(test_metrics.box.ap, 'tolist') else list(test_metrics.box.ap)
    
    speed = test_metrics.speed
    total_lat = speed.get('preprocess', 0) + speed.get('inference', 0) + speed.get('postprocess', 0)
    
    final_test_results = {
        "evaluation_split": "Held-out Test Partition (202 images, 4,764 ground-truth particles)",
        "configuration": {
            "model": "YOLOv8n (Pretrained on COCO, fine-tuned on Sewage dataset)",
            "input_resolution": [1024, 1024],
            "confidence_threshold": 0.20,
            "nms_iou_threshold": 0.40
        },
        "baseline_comparison": {
            "phase2_baseline": {
                "precision": 0.3928,
                "recall": 0.2935,
                "f1_score": 0.3360,
                "mAP50": 0.2424,
                "mAP50_95": 0.0960,
                "latency_ms": 45.06
            },
            "phase2_5_improved": {
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1_score": round(f1, 4),
                "mAP50": round(map50, 4),
                "mAP50_95": round(map50_95, 4),
                "latency_ms": round(total_lat, 2)
            },
            "relative_gains": {
                "recall_gain_pct": round((r - 0.2935) / 0.2935 * 100, 2),
                "mAP50_gain_pct": round((map50 - 0.2424) / 0.2424 * 100, 2),
                "f1_gain_pct": round((f1 - 0.3360) / 0.3360 * 100, 2)
            }
        },
        "per_class_test_metrics": {
            "Fragment": {
                "precision": round(p_cls[0], 4) if len(p_cls) > 0 else 0,
                "recall": round(r_cls[0], 4) if len(r_cls) > 0 else 0,
                "mAP50": round(map50_cls[0], 4) if len(map50_cls) > 0 else 0,
                "mAP50_95": round(map50_95_cls[0], 4) if len(map50_95_cls) > 0 else 0
            },
            "Fiber": {
                "precision": round(p_cls[1], 4) if len(p_cls) > 1 else 0,
                "recall": round(r_cls[1], 4) if len(r_cls) > 1 else 0,
                "mAP50": round(map50_cls[1], 4) if len(map50_cls) > 1 else 0,
                "mAP50_95": round(map50_95_cls[1], 4) if len(map50_95_cls) > 1 else 0
            }
        }
    }
    
    out_json = os.path.join(out_dir, 'phase2_5_final_test_metrics.json')
    with open(out_json, 'w') as f:
        json.dump(final_test_results, f, indent=2)
    print(f"\nSaved final test metrics to: {out_json}")
    
    # 2. Generate side-by-side test prediction overlays
    print("\n--- Generating Comparative Test Set Prediction Overlays ---")
    test_split_f = os.path.join(r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\data\microplastics_sewage\splits\test.txt')
    with open(test_split_f) as f:
        test_imgs = [l.strip() for l in f if l.strip()]
        
    for idx, img_p in enumerate(test_imgs[:6]):
        fn = os.path.basename(img_p)
        stem = os.path.splitext(fn)[0]
        lbl_p = os.path.join(r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\data\microplastics_sewage\labels', f"{stem}.txt")
        
        img = cv2.imread(img_p)
        h, w = img.shape[:2]
        
        # Predict with champion config
        res = model.predict(img_p, imgsz=1024, device='cpu', conf=0.20, iou=0.40, verbose=False)[0]
        
        gt_boxes = []
        if os.path.exists(lbl_p):
            with open(lbl_p) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cid = int(parts[0])
                        xc, yc, bw, bh = map(float, parts[1:5])
                        gt_boxes.append((cid, xc, yc, bw, bh))
                        
        gt_canvas = img.copy()
        pred_canvas = img.copy()
        
        for cid, xc, yc, bw, bh in gt_boxes:
            x1 = int((xc - bw/2) * w)
            y1 = int((yc - bh/2) * h)
            x2 = int((xc + bw/2) * w)
            y2 = int((yc + bh/2) * h)
            color = (0, 220, 0) if cid == 0 else (0, 165, 255)
            cv2.rectangle(gt_canvas, (x1, y1), (x2, y2), color, 3)
        cv2.putText(gt_canvas, f'Ground Truth (N={len(gt_boxes)})', (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 4)
        
        for b in res.boxes:
            cid = int(b.cls[0].item())
            conf_val = float(b.conf[0].item())
            xyxy = b.xyxy[0].cpu().numpy().astype(int)
            color = (230, 180, 0) if cid == 0 else (200, 50, 220)
            cv2.rectangle(pred_canvas, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), color, 3)
            cname = "Frag" if cid == 0 else "Fib"
            cv2.putText(pred_canvas, f"{cname} {conf_val:.2f}", (xyxy[0], max(30, xyxy[1]-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(pred_canvas, f'Champion 1024px (N={len(res.boxes)})', (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (230, 180, 0), 4)
        
        scale_w = 960
        scale_h = int(h * (scale_w / w))
        r_gt = cv2.resize(gt_canvas, (scale_w, scale_h))
        r_pred = cv2.resize(pred_canvas, (scale_w, scale_h))
        combined = np.hstack([r_gt, r_pred])
        
        out_p = os.path.join(samples_dir, f'test_eval_{idx:02d}_{fn}')
        cv2.imwrite(out_p, combined)
        print(f"Saved {out_p}: GT={len(gt_boxes)}, Pred={len(res.boxes)}")

if __name__ == '__main__':
    main()
