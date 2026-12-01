# PHASE 5: SCIENTIFIC VALIDATION, RELIABILITY & MEASUREMENT INTEGRITY REPORT
**MicroScan AI — AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning**  
**Date:** November 2026  
**Auditor:** Quality Assurance, Model Governance & Scientific Validation Team  
**Status:** Complete, Verified, & Empirically Documented  

---

## 1. Executive Summary

Phase 5 was conducted to rigorously examine the scientific reliability, reproducibility, measurement integrity, and real-world boundaries of the MicroScan AI platform. Rather than manipulating thresholds or inventing performance claims, this phase focused on establishing verifiable facts, analyzing false negatives and false positives, evaluating dataset leakage risks, formalizing microscope calibration SOPs, and introducing a human-in-the-loop verification architecture.

### Primary Audit Findings:
1. **Checkpoint Cryptographic Identity:** The active model checkpoint `models/particle_detector/best_particle_detector.pt` is **cryptographically identical** (SHA-256: `3aee5c508d...`) to the Phase 2.5 champion model `models/particle_detector/phase2_5_best.pt`.
2. **Empirical Metric Reproducibility:** Historical Phase 2.5 test metrics were recalculated from scratch against the 202 test images: **Precision: 53.13%, Recall: 34.89%, F1-Score: 0.4212, mAP@50: 25.95%, mAP@50-95: 10.89%**. All recalculated metrics matched historical reports to 4 decimal places.
3. **Annotation Integrity:** All 44,741 ground-truth annotations across training (35,930), validation (4,047), and test (4,764) splits have 100% format validity with 0 zero-area and 0 out-of-bounds boxes.
4. **Substantial Detection Miss Rate Disclosed:** At $\text{IoU} \ge 0.50$, the detector matches 1,824 ground-truth particles but **misses 2,940 particles** ($61.7\%$ miss rate). Particles $< 1,024\text{ px}^2$ suffer a severe miss rate of **$72.1\%$** (recall $27.9\%$).
5. **Independent Validation Status:** The test split is **not an independent evaluation set** due to prior model exposure and consecutive frame sequence interleaving. True operational readiness requires external multi-site validation.
6. **Separated Human Verification Layer:** Built and tested a complete human verification architecture. Reviewer decisions (Accept, Reject, Needs Review, Manual Missed Particles) are stored separately in SQLite without mutating original AI predictions.
7. **Zero Regressions:** 28 out of 28 automated tests (16 Phase 3 + 12 Phase 5) and the Vite frontend production build passed with 100% success.

---

## 2. System and Pipeline Audit

### 2.1 Complete Architectural Verification
- **Dual Pipeline Design:**
  - *Whole-Slide Classifier:* PyTorch EfficientNet-B0 fine-tuned on ImaMPs ($224 \times 224$ input) with Grad-CAM activation heatmaps.
  - *Particle Object Detector:* Ultralytics YOLOv8n fine-tuned on Microplastics in Sewage Dataset ($1024 \times 1024$ multiscale input).
- **Execution Hardware:** Both models execute on CPU. GPU is utilized automatically if CUDA runtime is detected.
- **Inference Latency Breakdown:**
  - Raw PyTorch YOLO tensor inference: $84.7\text{ ms/image}$.
  - Full HTTP request lifecycle (decode, inference, morphology math, JPEG annotation rendering): $\sim 300 - 400\text{ ms}$.

### 2.2 System Configuration Table

| Parameter | Whole-Slide Classifier | Particle Detector |
|---|---|---|
| **Architecture** | EfficientNet-B0 | Ultralytics YOLOv8n |
| **Input Resolution** | $224 \times 224 \times 3$ | $1024 \times 1024 \times 3$ |
| **Classes** | Clean / Microplastic Present | Fragment (0), Fiber (1) |
| **Default Confidence** | $0.50$ (Binary Softmax) | $0.20$ (Detection Threshold) |
| **Default NMS IoU** | N/A | $0.40$ (Greedy NMS) |
| **Max Detections** | 1 | 515 |
| **Active Checkpoint** | `ml/saved_models/best_model.pt` | `models/particle_detector/phase2_5_best.pt` |

---

## 3. Checkpoint Verification & Provenance

### 3.1 Checkpoint Hash Audit

```text
[CHECKPOINT AUDIT RESULTS]
models/particle_detector/best_particle_detector.pt:
  SHA-256: 3aee5c508d2356ec8fb504c9f4da33e94dca9a664f3047597b9b88c9cfb58cd1
  Size: 6,234,083 bytes (Exact Match)

models/particle_detector/phase2_5_best.pt:
  SHA-256: 3aee5c508d2356ec8fb504c9f4da33e94dca9a664f3047597b9b88c9cfb58cd1
  Size: 6,234,083 bytes (Exact Match)

ml/saved_models/best_model.pt:
  SHA-256: 2d114c261f9ec8aa8110e18b9bcadb1663b208bc152a88e9571c8eea33f0e3f1
  Size: 16,319,590 bytes (Intact)
```

### 3.2 Provenance & Internal Checkpoint Metadata
- Checkpoint creation timestamp: `2026-11-27T23:27:28.572646+05:30`
- Framework version: `Ultralytics 8.4.146`
- Fused layers: 72 layers, 3,006,038 parameters, 8.1 GFLOPs.
- Internal training resolution: $640 \times 640$. Inference resolution: $1024 \times 1024$.

---

## 4. Dataset & Annotation Validation

### 4.1 Annotation Integrity Audit
A full traversal of all 1,935 label files across the three splits established:
- **Total Bounding Boxes Audited:** 44,741
- **Valid Bounding Boxes:** 44,741 (100.0%)
- **Zero-Area Boxes ($w \le 0$ or $h \le 0$):** 0
- **Out-of-Bounds Coordinates ($< 0$ or $> 1$):** 0
- **Invalid Class Labels:** 0

### 4.2 Exact Dataset Partition Figures

| Split | Images | Total Annotations | Fragment Annotations | Fiber Annotations | Class Ratio (Frag:Fib) |
|---|---|---|---|---|---|
| **Train** | 1,531 | 35,930 | 28,502 (79.3%) | 7,428 (20.7%) | 3.84 : 1 |
| **Validation** | 202 | 4,047 | 3,047 (75.3%) | 1,000 (24.7%) | 3.05 : 1 |
| **Test** | 202 | 4,764 | 3,640 (76.4%) | 1,124 (23.6%) | 3.24 : 1 |
| **Total** | **1,935** | **44,741** | **35,189 (78.6%)** | **9,552 (21.4%)** | **3.68 : 1** |

*Correction of Minor Discrepancy:* Previous documentation occasionally cited "204 test images / 4,763 particles". The physical disk audit confirmed exactly **202 images and 4,764 ground-truth annotations** in `splits/test.txt`. All schemas, UI dialogs, and reports have been synchronized to these verified figures.

---

## 5. Historical Detector Metrics & Their Limitations

### 5.1 Re-evaluation on Held-Out Test Set (202 Images, 4,764 Instances)

```text
Class          Images  Instances  Precision  Recall   mAP@50  mAP@50-95
all               202       4764      0.531   0.349    0.259      0.109
Fragment          165       3640      0.492   0.417    0.303      0.117
Fiber             182       1124      0.570   0.281    0.216      0.101
```

- Mean Precision: **$53.13\%$**
- Mean Recall: **$34.89\%$**
- Overall F1 Score: **$0.4212$**
- $\text{mAP@50}$: **$25.95\%$**
- $\text{mAP@50-95}$: **$10.89\%$**

### 5.2 Critical Scientific Limitations of These Metrics
1. **Low Sensitivity on Unseen Particulates:** A recall of $34.89\%$ indicates that the model detects roughly one out of three microplastics. It cannot be used as an automated total enumerator.
2. **Fiber Performance Deficit:** Fiber recall is only $28.11\%$ ($27.22\%$ in direct $\text{IoU} \ge 0.50$ matching). Transparent, thin, or curved filaments frequently fail to trigger detection.
3. **Optimistic Bias from Sequence Interleaving:** As analyzed in Section 7, the test set frames are spatially interleaved with training frames, meaning these metrics likely represent an upper bound that may degrade further on truly external water samples.

---

## 6. False-Positive and False-Negative Analysis

### 6.1 Direct Bounding-Box Matching Results ($\text{IoU} \ge 0.50$)

- **Total Ground Truth Particles:** 4,764
- **Total Model Predictions:** 3,634
- **True Positives (TP):** 1,824
- **False Positives (FP):** 1,810
- **False Negatives (Missed GT):** 2,940
- **Direct Precision:** $50.19\%$
- **Direct Recall:** $38.29\%$
- **Direct F1:** $0.4344$

### 6.2 Error Breakdown by Particle Size
- **Small ($< 1,024\text{ px}^2$):** 2,554 ground truth ($53.6\%$ of all particles). Matched: 713, Missed: 1,841. **Recall = 27.92%**.
- **Medium ($1,024 - 9,216\text{ px}^2$):** 1,486 ground truth. Matched: 773, Missed: 713. **Recall = 52.02%**.
- **Large ($> 9,216\text{ px}^2$):** 724 ground truth. Matched: 338, Missed: 386. **Recall = 46.69%**.

*Finding:* Small microplastics represent the vast majority of environmental contamination, yet the detector fails on nearly 3 out of 4 small particles.

### 6.3 Error Breakdown by Specimen Crowding
- **Sparse ($\le 25$ particles/image):** 170 images, 1,359 particles. **Recall = 44.52%**.
- **Crowded ($> 25$ particles/image):** 32 images, 3,405 particles ($71.5\%$ of all particles!). **Recall = 35.80%** (2,186 missed).

*Finding:* Touching particles in dense clusters cause Non-Maximum Suppression (NMS) to eliminate valid touching particles as duplicate boxes.

### 6.4 Visual Error Diagnostic Samples
Six representative composite diagnostic images were rendered to `reports/phase5/error_samples/`:
1. `error_sample_00_test_00003.jpg`: Demonstrates missed small particles in high-density fields.
2. `error_sample_01_test_00007.jpg`: Shows clustered fragment boundary mergers.
3. `error_sample_02_test_00012.jpg`: Illustrates false positive membrane pore staining.
4. `error_sample_03_test_00060.jpg`: Highlights diagonal fiber segmentation failure.
5. `error_sample_04_test_00078.jpg`: Highlights translucent particle miss under brightfield illumination.
6. `error_sample_05_test_00080.jpg`: Shows fragment-fiber class confusion.

---

## 7. Independent Validation Readiness

- **Status:** **NOT READY FOR CLAIMED INDEPENDENT GENERALIZATION**.
- **Evidence of Leakage Risk:**
  - The 1,935 images are consecutively numbered frames (`00000.jpg` to `01934.jpg`).
  - Split files reveal strict interleaving: `00002.jpg` (train), `00003.jpg` (test), `00004.jpg` (train).
  - In automated microscopy raster scanning, consecutive frames frequently capture adjacent overlapping fields on the same filter membrane with identical background illumination and pore structure.
  - The test split was already re-evaluated in Phase 2 and Phase 2.5; it is not an untouched set.
- **External Dataset Requirements:** True independent validation requires a new benchmark captured on a different microscope make/model, from distinct freshwater/marine water bodies, filtered on different membrane substrates (e.g. polycarbonate vs cellulose nitrate), annotated by independent researchers.

---

## 8. Microscope Calibration Protocol

- Formalized SOP documented in `reports/phase5/calibration_protocol.md`.
- **Mathematical Formula:** $S = D_{\text{known}} / P_{\text{measured}}$ ($\mu\text{m/pixel}$).
- **Profile Separation Implemented:** Users can derive and persist named laboratory profiles for specific objectives ($4\times$, $10\times$, $20\times$, $40\times$).
- **Validation Rules:**
  - Strict rejection of $D \le 0$ or $P \le 0$ with HTTP 422.
  - No universal default: user must supply or select a verified profile.
  - Pixel-only fallback (`px`, `px²`) enforced when uncalibrated.

---

## 9. Measurement & Counting Integrity

- Formalized SOP documented in `reports/phase5/measurement_integrity_report.md`.
- **Bounding Box Area $\neq$ True Particle Area:** Bounding box area overestimates irregular shards by $20-80\%$ and diagonal/curved fibers by $150-1,000\%$. All UI tables and reports now explicitly label this metric as **"Bounding-Box Envelope Area"**.
- **No Concentration Per Litre:** Strictly disallowed in all interfaces and APIs because uploaded images lack certified filtration volume ($V_{\text{filtered}}$) and chemical digestion recovery rates ($R_{\text{recovery}}$).
- **No Chemical Polymer Claim:** Clarified across all panels that optical microscopy categorizes morphology (Fragment/Fiber) and cannot confirm polymer composition (e.g. Polyethylene vs Polypropylene). FTIR/Raman is mandatory for chemical ID.

---

## 10. Human Verification Layer

A dedicated human verification architecture was engineered without mutating original AI predictions:
1. **Database Schema:**
   - Table `particle_detection_sessions`: Persists immutable `raw_ai_detections_json`, calibration metadata, and aggregate review counters.
   - Separate `human_decisions_json`: Tracks reviewer ID, decision (`accepted`, `rejected`, `needs_review`), notes, and timestamp for each detection ID.
   - Separate `manual_particles_json`: Tracks missed particles manually added by expert analysts.
2. **API Endpoints:**
   - `POST /api/detections/{session_id}/review`: Updates review decisions without modifying underlying AI outputs.
   - `POST /api/detections/{session_id}/manual-particle`: Records missed particles.
   - `GET /api/detections/{session_id}`: Retrieves complete audit summary.
3. **Frontend UI Integration:**
   - Interactive verification buttons (Check, Cross, Flag) in `ParticleDetailsTable.jsx`.
   - Dynamic counter badges: AI Candidates vs Human Verified Accepted.

---

## 11. User-Facing Scientific Disclosures

The frontend and backend were audited and updated to enforce scientifically honest terminology:
- Replaced ambiguous "Detected Particles" with **"AI-Predicted Candidate Particles"**.
- Replaced "Particle Area" with **"Bounding-Box Envelope Area"**.
- Added prominent Scientific Limitations Banner disclosing:
  > *"Empirical Recall Notice: The underlying YOLOv8n detector achieves ~34.89% multi-threshold recall on benchmark wastewater optical microscopy (missing approximately 61.7% of ground-truth annotations, with higher miss rates for particles < 1,024 px²). Detections are preliminary exploratory candidates; human verification is required. Optical sizing does not indicate volumetric concentration per litre or polymer chemical identity."*

---

## 12. Backend Test Results

Two automated regression test suites were executed:

### Suite 1: `scripts/test_particle_detector_api.py` (16 Tests)
- [Test 1] Detector initialization: **PASS**
- [Test 2] Valid microscopy upload: **PASS** (176 ms)
- [Test 3] Corrupt bytes rejection: **PASS** (HTTP 400)
- [Test 4] Unsupported format rejection: **PASS** (HTTP 400)
- [Test 5] Empty file rejection: **PASS** (HTTP 400)
- [Test 6] Confidence range rejection: **PASS** (HTTP 422)
- [Test 7] IoU range rejection: **PASS** (HTTP 422)
- [Test 8] Bounding-box boundaries: **PASS** (Within $2592 \times 1944$)
- [Test 9] Class-wise particle counting: **PASS**
- [Test 10] Annotated image generation: **PASS**
- [Test 11] Calibration disabled fallback: **PASS**
- [Test 12] Calibration enabled: **PASS**
- [Test 13] Detector info endpoint: **PASS**
- [Test 14] Classifier endpoint regression: **PASS**
- [Test 15] Grad-CAM overlay regression: **PASS**
- [Test 16] Health check regression: **PASS**
- **Outcome:** **16/16 Passed (100%)**

### Suite 2: `scripts/test_phase5_scientific_integrity.py` (12 Tests)
- [Test 1] Calibration formula ($S = D/P$): **PASS**
- [Test 2] Invalid calibration input rejection: **PASS** (HTTP 422)
- [Test 3] Calibration profile persistence: **PASS**
- [Test 4] Duplicate profile rejection: **PASS** (HTTP 400)
- [Test 5] Particle detection session creation: **PASS**
- [Test 6] Immutable AI prediction preservation in DB: **PASS**
- [Test 7] Human verification decision workflow: **PASS**
- [Test 8] Manual missed particle recording: **PASS**
- [Test 9] Verification audit trail retrieval: **PASS**
- [Test 10] Classifier regression check: **PASS**
- [Test 11] Grad-CAM regression check: **PASS**
- [Test 12] Health check regression: **PASS**
- **Outcome:** **12/12 Passed (100%)**

**Total Test Success Rate: 28 / 28 Automated Tests Passed (100%)**

---

## 13. Frontend Build Results

Execution of `npm run build` using Vite 6.4.6:
- **Build Status:** **SUCCESS (Exit Code 0)**
- **Modules Transformed:** 1,652
- **Build Duration:** 3.22 seconds
- **Generated Assets:**
  - `dist/index.html` ($0.81\text{ kB}$)
  - `dist/assets/index-7IZHyj4k.css` ($38.22\text{ kB}$)
  - `dist/assets/index-DIxUr5oC.js` ($333.14\text{ kB}$)
- Zero JSX, syntax, or lint errors.

---

## 14. Known Issues & Operational Vulnerabilities

1. **High Miss Rate on Particles $< 1,024\text{ px}^2$ ($72.1\%$ Missed):** Standard convolutional stride downsampling limits detection of micro-debris.
2. **NMS Clustering Suppression in Dense Fields ($64.2\%$ Missed in Crowded Images):** Overlapping particles are frequently eliminated as duplicate bounding boxes.
3. **Axis-Aligned Bounding Box Distortion on Fibers:** Diagonal or curved fibers overestimate area by up to $1,000\%$.
4. **Sequence Leakage in Benchmark Split:** Current test metrics represent in-distribution performance on interleaved sequential scans, not independent generalization.

---

## 15. Recommended Next Research Steps

1. **Instance Segmentation Upgrade:** Transition from bounding-box detection (YOLOv8n) to polygon instance segmentation (YOLOv8-seg or Mask R-CNN) to measure true cross-sectional particle area and perimeter.
2. **SAHI (Slicing Aided Hyper Inference):** Implement high-resolution patch slicing during inference to overcome the small-particle resolution limit without downsampling.
3. **Multi-Source External Benchmark Acquisition:** Assemble a truly independent evaluation dataset from 3 distinct freshwater bodies using independent stereomicroscopes.
4. **Spectroscopic Pairing:** Partner with an environmental analytical chemistry facility to benchmark optical AI detections against paired $\mu$-FTIR or $\mu$-Raman ground truth.
