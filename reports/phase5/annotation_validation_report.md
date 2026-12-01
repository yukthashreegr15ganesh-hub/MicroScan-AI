# Phase 5: Annotation and Detection Validation Report
**MicroScan AI — AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning**  
**Date:** November 2026  
**Status:** Completed & Empirically Verified  

---

## 1. Executive Summary

A comprehensive validation of all 44,741 ground-truth annotations and an empirical direct-matching error analysis was conducted on the held-out test split (202 images, 4,764 particles). 

Key findings:
1. **Annotation Format Integrity:** 100% of the 44,741 bounding boxes across training, validation, and testing partitions adhere strictly to the YOLO normalized coordinate format ($x_c, y_c, w, h \in [0, 1]$) with zero out-of-bounds, zero-area, or unmapped class values.
2. **Detection Recall Boundary:** At $\text{IoU} \ge 0.50$, the detector successfully matches 1,824 ground-truth particles but **misses 2,940 particles** ($61.7\%$ false negative rate). The empirical recall is **$38.3\%$** ($34.89\%$ under YOLO multi-threshold mAP evaluation).
3. **Severe Small-Particle Bottleneck:** Over $53.6\%$ ($2,554$) of all test particles are small ($< 1,024\text{ px}^2$). For these particles, detector recall drops to **$27.9\%$** (1,841 missed).
4. **Fiber Elongation Disadvantage:** Fibers suffer from an empirical recall of only **$27.2\%$** (818 missed out of 1,124), compared to $41.7\%$ for Fragments.
5. **Crowding Penalty:** In dense specimens ($> 25$ particles/image), which contain $71.5\%$ of all particles, recall drops to **$35.8\%$**.

---

## 2. Dataset-Wide Annotation Audit

All 1,935 label files across the three splits were audited:

| Split | Images | Bounding Boxes | Fragments | Fibers | Box Validity Rate | Zero Area | Out-of-Bounds |
|---|---|---|---|---|---|---|---|
| **Train** | 1,531 | 35,930 | 28,502 (79.3%) | 7,428 (20.7%) | **100.0%** (35,930/35,930) | 0 | 0 |
| **Val** | 202 | 4,047 | 3,047 (75.3%) | 1,000 (24.7%) | **100.0%** (4,047/4,047) | 0 | 0 |
| **Test** | 202 | 4,764 | 3,640 (76.4%) | 1,124 (23.6%) | **100.0%** (4,764/4,764) | 0 | 0 |
| **Total** | **1,935** | **44,741** | **35,189 (78.6%)** | **9,552 (21.4%)** | **100.0%** (44,741/44,741) | **0** | **0** |

- **Box Coordinate Verification:** All $x_c, y_c, w, h$ are strictly positive floating point values $\le 1.0$.
- **Class Identifier Verification:** All class labels belong strictly to `{0, 1}`.
- **Image-Label Alignment:** Every image listed in `splits/*.txt` has a corresponding label file on disk.

---

## 3. Direct Bounding-Box Matching Analysis ($\text{IoU} \ge 0.50$)

On the 202 test images, pairwise intersection-over-union (IoU) matching was executed between ground truth boxes and model predictions (`conf=0.20`, `iou=0.40`, `imgsz=1024`):

| Metric | Overall | Fragment (Class 0) | Fiber (Class 1) |
|---|---|---|---|
| **Ground Truth Instances** | 4,764 | 3,640 | 1,124 |
| **Total Model Predictions** | 3,634 | 3,100 | 534 |
| **True Positives (TP)** | 1,824 | 1,518 | 306 |
| **False Positives (FP)** | 1,810 | 1,582 | 228 |
| **False Negatives / Missed (FN)** | 2,940 | 2,122 | 818 |
| **Direct Precision** | **50.19%** | 48.97% | 57.30% |
| **Direct Recall** | **38.29%** | 41.70% | 27.22% |
| **Direct F1 Score** | **0.4344** | 0.4504 | 0.3691 |

---

## 4. Root-Cause Breakdown of Detection Failures

### 4.1 Particle Size Sensitivity

| Size Category | Area Definition | Total GT | Matched TP | Missed FN | Empirical Recall |
|---|---|---|---|---|---|
| **Small** | $< 1,024\text{ px}^2$ ($< 32 \times 32$) | 2,554 (53.6%) | 713 | 1,841 | **27.92%** |
| **Medium** | $1,024 - 9,216\text{ px}^2$ ($32 \times 32 - 96 \times 96$) | 1,486 (31.2%) | 773 | 713 | **52.02%** |
| **Large** | $> 9,216\text{ px}^2$ ($> 96 \times 96$) | 724 (15.2%) | 338 | 386 | **46.69%** |

**Scientific Takeaway:** The detector's convolutional stride ($8, 16, 32$) combined with spatial downsampling causes severe attenuation of tiny particulates. Over $72\%$ of microplastics under $1,024\text{ px}^2$ fail to trigger activation above the $0.20$ confidence threshold.

### 4.2 Crowding & Cluster Degradation

| Crowding Category | Images | Total GT | Matched TP | Missed FN | Empirical Recall |
|---|---|---|---|---|---|
| **Sparse ($\le 25$ particles/image)** | 170 (84.2%) | 1,359 (28.5%) | 605 | 754 | **44.52%** |
| **Crowded ($> 25$ particles/image)** | 32 (15.8%) | 3,405 (71.5%) | 1,219 | 2,186 | **35.80%** |

**Scientific Takeaway:** Although crowded specimens represent only $15.8\%$ of images, they harbor **$71.5\%$ of all particles**. In crowded regions, overlapping bounding boxes trigger Non-Maximum Suppression (NMS) elimination, causing recall to drop to $35.8\%$.

### 4.3 Fiber Morphology Degradation
Fibers exhibit an aspect ratio typically $> 3.0$ and frequently curve across the field of view. 
- Axis-aligned rectangular bounding boxes include large areas of background pixels around diagonal or curved fibers, lowering contrast.
- The model often breaks a single long fiber into multiple fragments or misses faint, translucent filament ends entirely.

---

## 5. Visual Error Samples

Six representative composite error diagnostic images have been rendered and stored in `reports/phase5/error_samples/`:

- `error_sample_00_test_00003.jpg`: Crowded field showing high-density missed small fragments (orange) versus successfully matched prominent shards (green/cyan).
- `error_sample_01_test_00007.jpg`: Clustered particulates where touching fragments are partially merged or suppressed by NMS.
- `error_sample_02_test_00012.jpg`: False positive background pore detections (red) caused by illumination gradients on the cellulose membrane.
- `error_sample_03_test_00060.jpg`: Long diagonal fiber segmentation failure, highlighting the limitations of horizontal bounding boxes on filamentary geometry.
- `error_sample_04_test_00078.jpg`: Low-contrast translucent microplastics missed against membrane background.
- `error_sample_05_test_00080.jpg`: Mixed fiber-fragment specimen demonstrating class confusion between planar fragment slivers and fibers.

---

## 6. Scientific Conclusion & Operational Impact

The empirical verification unequivocally establishes that:
1. **The detector cannot be relied upon as an automated total particle counter.** It misses approximately $61.7\%$ of annotated particles, with disproportionate failure on particles $< 1,024\text{ px}^2$.
2. **Human verification is mandatory.** A human expert must review detections to accept verified particles and manually annotate missed particulates.
3. **No claim of certified concentration per litre is scientifically valid** with this detection recall rate.
