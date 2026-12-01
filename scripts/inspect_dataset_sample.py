"""
MicroScan AI - Dataset Inspection & Verification Utility
Displays microscopy images overlaid with ground-truth bounding boxes,
class labels (Fragment vs Fiber), and annotation metadata.
"""

import os
import sys
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

def visualize_sample(image_path, label_path, output_path=None, class_names=None):
    if class_names is None:
        class_names = {0: "Fragment", 1: "Fiber"}
        
    if not os.path.exists(image_path):
        print(f"Error: image not found: {image_path}")
        return
        
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: failed to load image: {image_path}")
        return
        
    img_h, img_w = img.shape[:2]
    vis_img = img.copy()
    
    boxes = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cid = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:5])
                    boxes.append((cid, xc, yc, w, h))
                    
    # Colors for classes: Fragment -> Cyan, Fiber -> Magenta
    colors = {
        0: (230, 180, 0),   # Cyan / Blue
        1: (200, 50, 220)   # Magenta / Pink
    }
    
    for cid, xc, yc, w, h in boxes:
        x_min = int((xc - w / 2.0) * img_w)
        y_min = int((yc - h / 2.0) * img_h)
        x_max = int((xc + w / 2.0) * img_w)
        y_max = int((yc + h / 2.0) * img_h)
        
        color = colors.get(cid, (0, 255, 0))
        label_str = f"{class_names.get(cid, str(cid))}"
        
        # Draw bounding box
        cv2.rectangle(vis_img, (x_min, y_min), (x_max, y_max), color, 4)
        
        # Label badge
        font_scale = 1.0
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cv2.rectangle(vis_img, (x_min, max(0, y_min - th - 10)), (x_min + tw + 10, y_min), color, -1)
        cv2.putText(vis_img, label_str, (x_min + 5, y_min - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
        
    # Resize for visualization report
    scale_w = 1280
    scale_h = int(img_h * (scale_w / img_w))
    vis_resized = cv2.resize(vis_img, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
    
    # Save output if specified
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, vis_resized)
        print(f"Saved inspection visualization to: {output_path} (Total annotations: {len(boxes)})")
        
    return vis_resized, len(boxes)

def main():
    project_root = r"C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI"
    data_dir = os.path.join(project_root, "data", "microplastics_sewage")
    images_dir = os.path.join(data_dir, "images")
    labels_dir = os.path.join(data_dir, "labels")
    reports_dir = os.path.join(project_root, "reports", "verification_samples")
    os.makedirs(reports_dir, exist_ok=True)
    
    # Select representative samples from train, val, test
    sample_files = [
        "train_00000.jpg",
        "train_00001.jpg",
        "val_00005.jpg",
        "test_00003.jpg"
    ]
    
    for s in sample_files:
        stem = os.path.splitext(s)[0]
        img_p = os.path.join(images_dir, s)
        lbl_p = os.path.join(labels_dir, f"{stem}.txt")
        out_p = os.path.join(reports_dir, f"verified_{stem}.jpg")
        if os.path.exists(img_p) and os.path.exists(lbl_p):
            visualize_sample(img_p, lbl_p, out_p)
        else:
            print(f"Skipping {s}, files not found yet.")

if __name__ == "__main__":
    main()
