"""
MicroScan AI - Phase 2.5: Error Analysis & Validation Overlay Generator
Renders side-by-side comparisons of Ground Truth annotations vs YOLOv8n predictions
to diagnose small particle misses, crowd clustering, fiber geometry, and false alarms.
"""

import os
import cv2
import json
import numpy as np

os.environ['YOLO_CONFIG_DIR'] = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\.ultralytics'
from ultralytics import YOLO

def main():
    model_p = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\models\particle_detector\best_particle_detector.pt'
    model = YOLO(model_p)

    data_dir = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\data\microplastics_sewage'
    val_split_f = os.path.join(data_dir, 'splits', 'val.txt')
    with open(val_split_f) as f:
        val_imgs = [l.strip() for l in f if l.strip()]

    val_err_dir = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\reports\phase2_5\val_error_samples'
    os.makedirs(val_err_dir, exist_ok=True)

    selected_val = val_imgs[:6]
    for idx, img_p in enumerate(selected_val):
        fn = os.path.basename(img_p)
        stem = os.path.splitext(fn)[0]
        lbl_p = os.path.join(data_dir, 'labels', f'{stem}.txt')
        
        img = cv2.imread(img_p)
        h, w = img.shape[:2]
        
        res = model.predict(img_p, imgsz=640, device='cpu', conf=0.20, verbose=False)[0]
        pred_boxes = res.boxes
        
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
        
        for b in pred_boxes:
            cid = int(b.cls[0].item())
            conf = float(b.conf[0].item())
            xyxy = b.xyxy[0].cpu().numpy().astype(int)
            color = (230, 180, 0) if cid == 0 else (200, 50, 220)
            cv2.rectangle(pred_canvas, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), color, 3)
            cname = "Frag" if cid == 0 else "Fib"
            lbl_str = f"{cname} {conf:.2f}"
            cv2.putText(pred_canvas, lbl_str, (xyxy[0], max(30, xyxy[1]-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(pred_canvas, f'Predicted (N={len(pred_boxes)})', (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (230, 180, 0), 4)
        
        scale_w = 960
        scale_h = int(h * (scale_w / w))
        r_gt = cv2.resize(gt_canvas, (scale_w, scale_h))
        r_pred = cv2.resize(pred_canvas, (scale_w, scale_h))
        combined = np.hstack([r_gt, r_pred])
        
        out_p = os.path.join(val_err_dir, f'val_compare_{idx:02d}_{fn}')
        cv2.imwrite(out_p, combined)
        print(f'Saved {out_p}: GT={len(gt_boxes)} particles, Pred={len(pred_boxes)} particles')

if __name__ == '__main__':
    main()
