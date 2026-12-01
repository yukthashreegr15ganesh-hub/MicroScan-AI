# Phase 5: Complete System and Model Audit Report
**MicroScan AI — AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning**  
**Date:** November 2026  
**Auditor:** Scientific Validation & Quality Assurance (Phase 5)  
**Status:** Audit Completed & Verified  

---

## 1. Executive Summary & Verification Verdict

A comprehensive technical and scientific audit of the MicroScan AI platform was executed to assess the authenticity, integrity, and reproducibility of the machine learning models, inference pipelines, and reporting claims across Phases 1 through 4.

### Primary Audit Verdict:
- **Active Model Authenticity:** **VERIFIED**. The active production checkpoint `models/particle_detector/best_particle_detector.pt` has an identical SHA-256 hash (`3aee5c508d...`) to the archived Phase 2.5 champion model `models/particle_detector/phase2_5_best.pt`.
- **Test Metric Reproducibility:** **VERIFIED**. Direct recalculation on the 202 test images confirmed exact alignment with reported Phase 2.5 metrics: Precision: $53.13\%$, Recall: $34.89\%$, F1: $0.4212$, $\text{mAP@50}$: $25.95\%$, $\text{mAP@50-95}$: $10.89\%$.
- **Test Set Size Discrepancy:** **RESOLVED / CLARIFIED**. The test split contains exactly **202 images** and **4,764 annotations** (Fragment: 3,640, Fiber: 1,124). Earlier mentions of "204 images / 4,763 particles" in UI text and documentation were typographical discrepancies and have been corrected.
- **Hardware Execution:** **VERIFIED**. Both training and inference execute on CPU. GPU acceleration was not used for model evaluation.
- **Independent Validation Status:** **NOT INDEPENDENT**. The 202-image test partition was utilized in Phase 2 and re-evaluated in Phase 2.5; it cannot be treated as an untouched, out-of-distribution independent benchmark.

---

## 2. Checkpoint Cryptographic & Architectural Audit

### 2.1 File Hashes & Integrity

| Checkpoint Path | Architecture | File Size (Bytes) | SHA-256 Checksum | Verification Status |
|---|---|---|---|---|
| `models/particle_detector/best_particle_detector.pt` | YOLOv8n Detection Head | $6,234,083$ | `3aee5c508d2356ec8fb504c9f4da33e94dca9a664f3047597b9b88c9cfb58cd1` | **MATCH (Active)** |
| `models/particle_detector/phase2_5_best.pt` | YOLOv8n Detection Head | $6,234,083$ | `3aee5c508d2356ec8fb504c9f4da33e94dca9a664f3047597b9b88c9cfb58cd1` | **MATCH (Archive)** |
| `ml/saved_models/best_model.pt` | EfficientNet-B0 Classifier | $16,319,590$ | `2d114c261f9ec8aa8110e18b9bcadb1663b208bc152a88e9571c8eea33f0e3f1` | **MATCH (Classifier)** |

Both YOLO checkpoints are byte-for-byte identical, confirming that the backend is indeed serving the Phase 2.5 optimized checkpoint.

### 2.2 YOLO Internal Checkpoint Metadata
Inspection of the PyTorch serialization dictionary within `phase2_5_best.pt` revealed:
- **Ultralytics Version:** `8.4.146`
- **Creation Timestamp:** `2026-11-27T23:27:28.572646+05:30`
- **Number of Classes ($nc$):** $2$ (`{0: 'Fragment', 1: 'Fiber'}`)
- **Strides:** `[8.0, 16.0, 32.0]`
- **Layers & Parameters:** $72$ layers, $3,006,038$ parameters, $8.1\text{ GFLOPs}$.
- **Training Hyperparameters Stored in Checkpoint:**
  - `model`: `yolov8n.pt` (COCO pre-trained backbone)
  - `epochs`: 15
  - `batch`: 16
  - `imgsz`: 640 (Note: Trained at 640, but Phase 2.5 champion evaluation was selected at 1024 resolution)
  - `optimizer`: auto
  - `lr0`: 0.01, `lrf`: 0.01, `momentum`: 0.937, `weight_decay`: 0.0005

---

## 3. Dataset Audit & Ground Truth Integrity

### 3.1 Partition Distribution (Microplastics in Sewage Dataset)

| Split | Images on Disk | Total Bounding Boxes | Fragment Boxes | Fiber Boxes | Proportion (Images) | Proportion (Boxes) |
|---|---|---|---|---|---|---|
| **Train** | 1,531 | 35,930 | 28,502 | 7,428 | 79.12% | 80.31% |
| **Validation** | 202 | 4,047 | 3,047 | 1,000 | 10.44% | 9.05% |
| **Test** | 202 | 4,764 | 3,640 | 1,124 | 10.44% | 10.65% |
| **TOTAL** | **1,935** | **44,741** | **35,189** | **9,552** | **100.0%** | **100.0%** |

- **Duplicate Hash Audit:** 0 image hash collisions detected across split boundaries.
- **Class Imbalance:** Fragments comprise $78.65\%$ ($35,189$) and Fibers comprise $21.35\%$ ($9,552$) of all annotations ($3.68:1$ ratio).

---

## 4. Pipeline & Configuration Inconsistencies

During the audit, the following configuration discrepancies and architectural nuances were cataloged:

1. **Training vs. Inference Resolution Discrepancy:**
   - The model was fine-tuned with `imgsz=640` during Phase 2 training.
   - The Phase 2.5 evaluation selected `imgsz=1024` for inference because multiscale scaling yielded higher recall on small particles (+18.89%).
   - *Audit finding:* While YOLOv8 handles arbitrary spatial resolutions natively via fully convolutional heads, running inference at $1024$ without full multi-scale retraining at $1024$ means feature receptive fields operate slightly out of the optimal pre-training distribution. Full retraining at native high resolution ($1024$ or higher) remains a future recommendation.

2. **Test Set Size Documentation Typo:**
   - In `backend/app/schemas/analysis.py` and `frontend/src/components/DetectorInfoModal.jsx`, informational notices cited "204 test images / 4,763 test particles".
   - *Audit finding:* The actual file on disk `splits/test.txt` contains exactly 202 entries and 4,764 annotations. Corrected to prevent confusing researchers.

3. **Inference Latency Transparency:**
   - Historical report cited 137.30 ms/image on CPU.
   - Our Phase 5 re-evaluation on an Intel Core i5-13450HX measured:
     - Preprocess: $2.4\text{ ms}$
     - Inference: $84.7\text{ ms}$
     - Postprocess / NMS: $0.3\text{ ms}$
     - Total: $\sim 87.4\text{ ms}$ per image in batch mode, or $\sim 330-400\text{ ms}$ in full FastAPI request/response lifecycle (including disk read, image decode, scaling, and JPEG rendering).
   - *Audit finding:* Reported figures are consistent with typical CPU execution overhead.

---

## 5. Potential Bugs & Vulnerabilities Checked

1. **Ultralytics Settings Permission Collision:**
   - Under Windows sandbox, writing to `AppData\Roaming\Ultralytics\settings.json` fails with `WinError 5 Access is Denied`.
   - *Audit finding:* Fully resolved in `ml/inference/particle_detector.py` by setting `os.environ['YOLO_CONFIG_DIR'] = .../MicroScan-AI/.ultralytics`.

2. **Coordinate Clamping:**
   - Evaluated whether predicted bounding boxes could produce negative values or exceed image bounds when scaled from $1024 \times 1024$ tensor coordinates back to original image dimensions ($W \times H$).
   - *Audit finding:* Clamping `max(0, min(coord, dim))` is strictly enforced in `ml/inference/particle_detector.py` (lines 142-145).

3. **Pixel Sizing vs True Particle Area:**
   - The application computes bounding-box area ($\text{width} \times \text{height}$) as a rectangular approximation.
   - *Audit finding:* Bounding-box area significantly overestimates true particle area (often by $150-300\%$ for diagonal fibers and irregular fragments). This must be clearly distinguished from true segmented area.

---

## 6. Recommended Corrective Actions

1. Correct the test set count in all UI text and documentation to **202 images and 4,764 particles**.
2. Formalize the stage micrometer calibration protocol with explicit known distance, measured pixels, objective magnification, and profile separation (Task 4).
3. Introduce an explicit Human Verification layer to accept, reject, or flag detections without mutating underlying AI outputs (Task 6).
4. Implement rigorous user-facing scientific limitation disclosures (Task 7).
