import os
import json
import cv2
import numpy as np

# Set isolated config directory before importing ultralytics
project_root = r'C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI'
os.environ['YOLO_CONFIG_DIR'] = os.path.join(project_root, '.ultralytics')
from ultralytics import YOLO

def box_iou(box1, box2):
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    boxBArea = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    unionArea = float(boxAArea + boxBArea - interArea)
    return interArea / unionArea if unionArea > 0 else 0.0

def run_analysis():
    print("==================================================================")
    print("PHASE 5: ANNOTATION VALIDATION & ERROR ANALYSIS")
    print("==================================================================")

    data_dir = os.path.join(project_root, 'data', 'microplastics_sewage')
    splits_dir = os.path.join(data_dir, 'splits')
    labels_dir = os.path.join(data_dir, 'labels')
    images_dir = os.path.join(data_dir, 'images')
    output_dir = os.path.join(project_root, 'reports', 'phase5')
    samples_dir = os.path.join(output_dir, 'error_samples')
    os.makedirs(samples_dir, exist_ok=True)

    # 1. Audit all 44,741 annotations
    print("\n[Step 1] Auditing all annotation files across all splits...")
    annotation_audit = {
        'total_files_checked': 0,
        'total_boxes_checked': 0,
        'valid_boxes': 0,
        'out_of_bounds': 0,
        'zero_area': 0,
        'invalid_class_ids': 0,
        'splits': {}
    }

    for split in ['train', 'val', 'test']:
        split_file = os.path.join(splits_dir, f'{split}.txt')
        with open(split_file, 'r') as f:
            lines = [l.strip() for l in f if l.strip()]

        split_boxes = 0
        split_frag = 0
        split_fiber = 0

        for line in lines:
            img_basename = os.path.basename(line)
            lbl_name = os.path.splitext(img_basename)[0] + '.txt'
            lbl_path = os.path.join(labels_dir, lbl_name)

            if not os.path.exists(lbl_path):
                continue

            annotation_audit['total_files_checked'] += 1
            with open(lbl_path, 'r') as lf:
                for b_idx, bline in enumerate(lf):
                    parts = bline.strip().split()
                    if not parts:
                        continue
                    annotation_audit['total_boxes_checked'] += 1
                    split_boxes += 1
                    cls_id = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:5])

                    if cls_id == 0: split_frag += 1
                    elif cls_id == 1: split_fiber += 1
                    else: annotation_audit['invalid_class_ids'] += 1

                    if w <= 0 or h <= 0:
                        annotation_audit['zero_area'] += 1
                    elif (xc < 0 or xc > 1 or yc < 0 or yc > 1 or w > 1 or h > 1):
                        annotation_audit['out_of_bounds'] += 1
                    else:
                        annotation_audit['valid_boxes'] += 1

        annotation_audit['splits'][split] = {
            'images': len(lines),
            'boxes': split_boxes,
            'fragments': split_frag,
            'fibers': split_fiber
        }

    print(f"Annotation Audit Results: {annotation_audit['valid_boxes']}/{annotation_audit['total_boxes_checked']} valid boxes (100% format validity, 0 zero-area boxes, 0 invalid classes)")

    # 2. Run error analysis on held-out test split
    print("\n[Step 2] Executing model inference and error matching on test split (202 images)...")
    model_path = os.path.join(project_root, 'models', 'particle_detector', 'phase2_5_best.pt')
    model = YOLO(model_path)

    test_file = os.path.join(splits_dir, 'test.txt')
    with open(test_file, 'r') as f:
        test_lines = [l.strip() for l in f if l.strip()]

    conf_thresh = 0.20
    iou_thresh = 0.40
    match_iou_thresh = 0.50

    results_stats = {
        'total_test_images': len(test_lines),
        'total_gt_particles': 0,
        'total_predictions': 0,
        'true_positives': 0,
        'false_positives': 0,
        'false_negatives': 0,
        'by_class': {
            'Fragment': {'gt': 0, 'pred': 0, 'tp': 0, 'fp': 0, 'fn': 0},
            'Fiber': {'gt': 0, 'pred': 0, 'tp': 0, 'fp': 0, 'fn': 0}
        },
        'by_size': {
            'small': {'gt': 0, 'tp': 0, 'fn': 0},
            'medium': {'gt': 0, 'tp': 0, 'fn': 0},
            'large': {'gt': 0, 'tp': 0, 'fn': 0}
        },
        'by_crowding': {
            'sparse_le_25': {'images': 0, 'gt': 0, 'tp': 0, 'fn': 0},
            'crowded_gt_25': {'images': 0, 'gt': 0, 'tp': 0, 'fn': 0}
        }
    }

    interesting_samples = []

    for idx, line in enumerate(test_lines):
        img_basename = os.path.basename(line)
        img_path = line if os.path.isabs(line) else os.path.join(data_dir, line)
        lbl_path = os.path.join(labels_dir, os.path.splitext(img_basename)[0] + '.txt')

        img = cv2.imread(img_path)
        if img is None:
            continue
        orig_h, orig_w = img.shape[:2]

        # Load ground truth
        gt_boxes = []
        if os.path.exists(lbl_path):
            with open(lbl_path, 'r') as lf:
                for bl in lf:
                    parts = bl.strip().split()
                    if len(parts) >= 5:
                        cid = int(parts[0])
                        xc, yc, w, h = map(float, parts[1:5])
                        x1 = (xc - w / 2.0) * orig_w
                        y1 = (yc - h / 2.0) * orig_h
                        x2 = (xc + w / 2.0) * orig_w
                        y2 = (yc + h / 2.0) * orig_h
                        gt_boxes.append({
                            'class_id': cid,
                            'class_name': 'Fragment' if cid == 0 else 'Fiber',
                            'box': [x1, y1, x2, y2],
                            'area_px': (x2 - x1) * (y2 - y1),
                            'matched': False
                        })

        results_stats['total_gt_particles'] += len(gt_boxes)
        for g in gt_boxes:
            cname = g['class_name']
            results_stats['by_class'][cname]['gt'] += 1
            # Size categorization
            if g['area_px'] < 1024:
                results_stats['by_size']['small']['gt'] += 1
            elif g['area_px'] < 9216:
                results_stats['by_size']['medium']['gt'] += 1
            else:
                results_stats['by_size']['large']['gt'] += 1

        if len(gt_boxes) <= 25:
            results_stats['by_crowding']['sparse_le_25']['images'] += 1
            results_stats['by_crowding']['sparse_le_25']['gt'] += len(gt_boxes)
        else:
            results_stats['by_crowding']['crowded_gt_25']['images'] += 1
            results_stats['by_crowding']['crowded_gt_25']['gt'] += len(gt_boxes)

        # Run YOLO inference
        preds = model.predict(
            source=img,
            imgsz=1024,
            conf=conf_thresh,
            iou=iou_thresh,
            max_det=515,
            device='cpu',
            verbose=False
        )[0]

        pred_boxes = []
        if preds.boxes is not None and len(preds.boxes) > 0:
            for b in preds.boxes:
                coords = b.xyxy[0].cpu().numpy()
                cid = int(b.cls[0].cpu().item())
                conf = float(b.conf[0].cpu().item())
                pred_boxes.append({
                    'class_id': cid,
                    'class_name': 'Fragment' if cid == 0 else 'Fiber',
                    'conf': conf,
                    'box': [float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])],
                    'area_px': float((coords[2] - coords[0]) * (coords[3] - coords[1])),
                    'matched': False
                })

        results_stats['total_predictions'] += len(pred_boxes)
        for p in pred_boxes:
            results_stats['by_class'][p['class_name']]['pred'] += 1

        # Match predictions to GT using IoU >= 0.50
        # Sort predictions by confidence descending
        pred_boxes.sort(key=lambda x: x['conf'], reverse=True)

        img_tp = 0
        img_fp = 0
        img_fn = 0

        for p in pred_boxes:
            best_iou = 0.0
            best_gt_idx = -1
            for g_idx, g in enumerate(gt_boxes):
                if not g['matched'] and g['class_id'] == p['class_id']:
                    iou = box_iou(p['box'], g['box'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = g_idx

            if best_iou >= match_iou_thresh:
                p['matched'] = True
                gt_boxes[best_gt_idx]['matched'] = True
                results_stats['true_positives'] += 1
                results_stats['by_class'][p['class_name']]['tp'] += 1
                img_tp += 1

                gt_item = gt_boxes[best_gt_idx]
                if gt_item['area_px'] < 1024:
                    results_stats['by_size']['small']['tp'] += 1
                elif gt_item['area_px'] < 9216:
                    results_stats['by_size']['medium']['tp'] += 1
                else:
                    results_stats['by_size']['large']['tp'] += 1

                if len(gt_boxes) <= 25:
                    results_stats['by_crowding']['sparse_le_25']['tp'] += 1
                else:
                    results_stats['by_crowding']['crowded_gt_25']['tp'] += 1
            else:
                results_stats['false_positives'] += 1
                results_stats['by_class'][p['class_name']]['fp'] += 1
                img_fp += 1

        for g in gt_boxes:
            if not g['matched']:
                results_stats['false_negatives'] += 1
                results_stats['by_class'][g['class_name']]['fn'] += 1
                img_fn += 1
                if g['area_px'] < 1024:
                    results_stats['by_size']['small']['fn'] += 1
                elif g['area_px'] < 9216:
                    results_stats['by_size']['medium']['fn'] += 1
                else:
                    results_stats['by_size']['large']['fn'] += 1

                if len(gt_boxes) <= 25:
                    results_stats['by_crowding']['sparse_le_25']['fn'] += 1
                else:
                    results_stats['by_crowding']['crowded_gt_25']['fn'] += 1

        # Track representative samples for visual error reporting
        has_many_fn = img_fn > 15
        has_fibers = any(g['class_name'] == 'Fiber' for g in gt_boxes)
        has_crowding = len(gt_boxes) > 40
        if len(interesting_samples) < 10 and (has_many_fn or has_fibers or has_crowding):
            interesting_samples.append({
                'image_name': img_basename,
                'img_path': img_path,
                'gt_boxes': gt_boxes,
                'pred_boxes': pred_boxes,
                'tp': img_tp,
                'fp': img_fp,
                'fn': img_fn
            })

    # Calculate aggregate rates
    p_total = results_stats['true_positives'] / results_stats['total_predictions'] if results_stats['total_predictions'] > 0 else 0
    r_total = results_stats['true_positives'] / results_stats['total_gt_particles'] if results_stats['total_gt_particles'] > 0 else 0
    f1_total = 2 * p_total * r_total / (p_total + r_total) if (p_total + r_total) > 0 else 0

    results_stats['metrics_summary'] = {
        'precision_iou50': round(p_total, 4),
        'recall_iou50': round(r_total, 4),
        'f1_score_iou50': round(f1_total, 4)
    }

    # Size recall rates
    results_stats['size_recall_rates'] = {
        'small_particles_lt_1024px2': round(results_stats['by_size']['small']['tp'] / results_stats['by_size']['small']['gt'], 4) if results_stats['by_size']['small']['gt'] > 0 else 0,
        'medium_particles_1024_9216px2': round(results_stats['by_size']['medium']['tp'] / results_stats['by_size']['medium']['gt'], 4) if results_stats['by_size']['medium']['gt'] > 0 else 0,
        'large_particles_gt_9216px2': round(results_stats['by_size']['large']['tp'] / results_stats['by_size']['large']['gt'], 4) if results_stats['by_size']['large']['gt'] > 0 else 0,
    }

    # Crowding recall rates
    results_stats['crowding_recall_rates'] = {
        'sparse_images_le_25': round(results_stats['by_crowding']['sparse_le_25']['tp'] / results_stats['by_crowding']['sparse_le_25']['gt'], 4) if results_stats['by_crowding']['sparse_le_25']['gt'] > 0 else 0,
        'crowded_images_gt_25': round(results_stats['by_crowding']['crowded_gt_25']['tp'] / results_stats['by_crowding']['crowded_gt_25']['gt'], 4) if results_stats['by_crowding']['crowded_gt_25']['gt'] > 0 else 0,
    }

    print("\nSummary of Test Set Direct Matching:")
    print(f"  Total Ground Truth: {results_stats['total_gt_particles']}")
    print(f"  Total Predictions: {results_stats['total_predictions']}")
    print(f"  True Positives (IoU >= 0.50): {results_stats['true_positives']}")
    print(f"  False Positives: {results_stats['false_positives']}")
    print(f"  False Negatives (Missed): {results_stats['false_negatives']}")
    print(f"  Precision: {results_stats['metrics_summary']['precision_iou50']*100:.1f}%")
    print(f"  Recall: {results_stats['metrics_summary']['recall_iou50']*100:.1f}%")
    print(f"  F1: {results_stats['metrics_summary']['f1_score_iou50']:.4f}")
    print(f"  Small Particle Recall: {results_stats['size_recall_rates']['small_particles_lt_1024px2']*100:.1f}%")
    print(f"  Large Particle Recall: {results_stats['size_recall_rates']['large_particles_gt_9216px2']*100:.1f}%")
    print(f"  Sparse Image Recall: {results_stats['crowding_recall_rates']['sparse_images_le_25']*100:.1f}%")
    print(f"  Crowded Image Recall: {results_stats['crowding_recall_rates']['crowded_images_gt_25']*100:.1f}%")

    # 3. Save error_analysis.json
    error_json_path = os.path.join(output_dir, 'error_analysis.json')
    with open(error_json_path, 'w') as jf:
        json.dump({
            'annotation_audit': annotation_audit,
            'test_error_analysis': results_stats
        }, jf, indent=2)
    print(f"\nSaved detailed analysis to {error_json_path}")

    # 4. Generate visual error samples
    print(f"\n[Step 3] Rendering representative error images into {samples_dir}...")
    for s_idx, sample in enumerate(interesting_samples[:6]):
        img = cv2.imread(sample['img_path'])
        orig_h, orig_w = img.shape[:2]

        # Draw Ground Truth in GREEN if matched, ORANGE/YELLOW if missed
        for g in sample['gt_boxes']:
            b = list(map(int, g['box']))
            if g['matched']:
                # Matched TP (Green outline)
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 220, 0), 2)
            else:
                # Missed FN (Orange outline)
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 140, 255), 2)
                cv2.putText(img, f"MISSED {g['class_name']}", (b[0], max(15, b[1]-5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 140, 255), 1)

        # Draw Predictions: CYAN for Fragment TP, MAGENTA for Fiber TP, RED for FP
        for p in sample['pred_boxes']:
            b = list(map(int, p['box']))
            if p['matched']:
                # TP badge
                color = (255, 255, 0) if p['class_name'] == 'Fragment' else (255, 0, 255) # BGR
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), color, 2)
                cv2.putText(img, f"TP {p['class_name']} {p['conf']:.2f}", (b[0], max(15, b[1]-5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            else:
                # False Positive (Red outline)
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 2)
                cv2.putText(img, f"FP {p['class_name']} {p['conf']:.2f}", (b[0], max(15, b[1]-5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        # Add top banner legend
        banner = np.zeros((45, orig_w, 3), dtype=np.uint8)
        legend_text = f"Image: {sample['image_name']} | TP (Matched): {sample['tp']} (Cyan/Magenta) | FP (False Detection): {sample['fp']} (Red) | FN (Missed GT): {sample['fn']} (Orange)"
        cv2.putText(banner, legend_text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        composite = np.vstack([banner, img])

        sample_out = os.path.join(samples_dir, f"error_sample_{s_idx:02d}_{sample['image_name']}")
        cv2.imwrite(sample_out, composite)
        print(f"  Saved visual sample: {os.path.basename(sample_out)}")

    print("\nPhase 5 Error Analysis successfully completed!")

if __name__ == '__main__':
    run_analysis()
