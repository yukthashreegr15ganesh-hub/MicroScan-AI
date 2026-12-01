"""
MicroScan AI - Tiled Inference Evaluation & SAHI-like Coordinate Mapper
Splits high-resolution microscopy images (2592 x 1944) into overlapping tiles (e.g. 640x640 with 20% overlap),
runs model inference on each tile to preserve native micrometer resolution,
maps predicted bounding boxes back to global coordinates,
and applies Non-Maximum Suppression (NMS) to eliminate duplicate boundary detections.
"""

import os
import cv2
import json
import time
import numpy as np
import torch
from torchvision.ops import nms

os.environ['YOLO_CONFIG_DIR'] = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\.ultralytics'
from ultralytics import YOLO

def get_tiles(img_w, img_h, tile_size=640, overlap=0.20):
    step = int(tile_size * (1.0 - overlap))
    x_starts = list(range(0, img_w - tile_size, step))
    if not x_starts or x_starts[-1] + tile_size < img_w:
        x_starts.append(img_w - tile_size)
        
    y_starts = list(range(0, img_h - tile_size, step))
    if not y_starts or y_starts[-1] + tile_size < img_h:
        y_starts.append(img_h - tile_size)
        
    tiles = []
    for ys in y_starts:
        for xs in x_starts:
            tiles.append((xs, ys, xs + tile_size, ys + tile_size))
    return tiles

def predict_tiled(model, img, tile_size=640, overlap=0.20, conf=0.25, iou=0.45, device='cpu'):
    h, w = img.shape[:2]
    tiles = get_tiles(w, h, tile_size=tile_size, overlap=overlap)
    
    all_boxes = []
    all_confs = []
    all_classes = []
    
    for (x1, y1, x2, y2) in tiles:
        tile_crop = img[y1:y2, x1:x2]
        res = model.predict(tile_crop, imgsz=tile_size, device=device, conf=conf, verbose=False)[0]
        
        for b in res.boxes:
            b_xyxy = b.xyxy[0].cpu().numpy()
            b_conf = float(b.conf[0].item())
            b_cls = int(b.cls[0].item())
            
            # Map back to global coordinates
            gx1 = b_xyxy[0] + x1
            gy1 = b_xyxy[1] + y1
            gx2 = b_xyxy[2] + x1
            gy2 = b_xyxy[3] + y1
            
            all_boxes.append([gx1, gy1, gx2, gy2])
            all_confs.append(b_conf)
            all_classes.append(b_cls)
            
    if not all_boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0)
        
    boxes_t = torch.tensor(all_boxes, dtype=torch.float32)
    confs_t = torch.tensor(all_confs, dtype=torch.float32)
    classes_t = torch.tensor(all_classes, dtype=torch.int64)
    
    # Class-aware NMS
    final_keep = []
    for c in torch.unique(classes_t):
        idx = (classes_t == c).nonzero(as_tuple=True)[0]
        keep = nms(boxes_t[idx], confs_t[idx], iou)
        final_keep.extend(idx[keep].tolist())
        
    final_boxes = boxes_t[final_keep].numpy()
    final_confs = confs_t[final_keep].numpy()
    final_classes = classes_t[final_keep].numpy()
    
    return final_boxes, final_confs, final_classes

def evaluate_tiled_vs_standard(model_path, data_dir, num_samples=30, conf=0.25):
    model = YOLO(model_path)
    val_file = os.path.join(data_dir, 'splits', 'val.txt')
    with open(val_file) as f:
        val_imgs = [l.strip() for l in f if l.strip()][:num_samples]
        
    print(f"Comparing standard 640x640 vs Tiled 640x640 on {len(val_imgs)} validation images...")
    
    std_counts = []
    tiled_counts = []
    gt_counts = []
    
    for idx, img_p in enumerate(val_imgs):
        stem = os.path.splitext(os.path.basename(img_p))[0]
        lbl_p = os.path.join(data_dir, 'labels', f"{stem}.txt")
        
        img = cv2.imread(img_p)
        h, w = img.shape[:2]
        
        # Ground truth count
        gt_n = 0
        if os.path.exists(lbl_p):
            with open(lbl_p) as f:
                gt_n = len([l for l in f if l.strip()])
        gt_counts.append(gt_n)
        
        # Standard inference
        res_std = model.predict(img_p, imgsz=640, device='cpu', conf=conf, verbose=False)[0]
        std_counts.append(len(res_std.boxes))
        
        # Tiled inference
        t_boxes, t_confs, t_cls = predict_tiled(model, img, tile_size=640, overlap=0.20, conf=conf, device='cpu')
        tiled_counts.append(len(t_boxes))
        
        if (idx + 1) % 5 == 0 or (idx + 1) == len(val_imgs):
            print(f"[{idx+1}/{len(val_imgs)}] Ground Truth={gt_n} | Standard 640={len(res_std.boxes)} | Tiled={len(t_boxes)}")
            
    gt_arr = np.array(gt_counts)
    std_arr = np.array(std_counts)
    tiled_arr = np.array(tiled_counts)
    
    print("\n=== SUMMARY OVER VALIDATION SUBSET ===")
    print(f"Total Ground Truth particles: {gt_arr.sum()}")
    print(f"Total Detected via Standard 640: {std_arr.sum()} ({std_arr.sum() / max(1, gt_arr.sum()) * 100:.1f}% ratio)")
    print(f"Total Detected via Tiled 640:    {tiled_arr.sum()} ({tiled_arr.sum() / max(1, gt_arr.sum()) * 100:.1f}% ratio)")
    
    return {
        "gt_sum": int(gt_arr.sum()),
        "standard_detected": int(std_arr.sum()),
        "tiled_detected": int(tiled_arr.sum())
    }

if __name__ == '__main__':
    model_p = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\models\particle_detector\best_particle_detector.pt'
    data_dir = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI\data\microplastics_sewage'
    evaluate_tiled_vs_standard(model_p, data_dir, num_samples=20, conf=0.30)
