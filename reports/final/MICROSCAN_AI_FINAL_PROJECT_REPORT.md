# MicroScan AI: AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning
## Final Comprehensive Project Report (Phases 1–9)

---

### Project Metadata
- **Project Title:** MicroScan AI — AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning
- **Project Workspace:** `C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI`
- **Active Particle Detector:** `models/particle_detector/phase7_yolov8s_champion.pt` (Ultralytics YOLOv8s, 11.13M parameters; SHA-256: `F831C5AB793A540F804D572A7CBC558C980F150987E14D9EA6135E69AE686147`)
- **Fallback Particle Detector:** `models/particle_detector/phase2_5_best.pt` (Ultralytics YOLOv8n, 3.01M parameters; SHA-256: `3AEE5C508D2356EC8FB504C9F4DA33E94DCA9A664F3047597B9B88C9CFB58CD1`)
- **Whole-Slide Screening Classifier:** `ml/saved_models/best_model.pt` (EfficientNet-B0; SHA-256: `2D114C261F9EC8AA8110E18B9BCADB1663B208BC152A88E9571C8EEA33F0E3F1`)
- **Primary Technology Stack:** PyTorch 2.3.1, Ultralytics YOLOv8, FastAPI, SQLAlchemy (SQLite), React 18.3.1, Vite 6.0, Tailwind CSS 3.4, Docker Compose / Nginx
- **Completion Date:** December 1, 2026

---

## 1. Abstract

Manual enumeration of microplastic contamination ($<5\,\text{mm}$ synthetic particulates) on membrane filters via optical stereomicroscopy is slow, labor-intensive, and susceptible to inter-observer variability. This report documents the engineering, empirical optimization, and verification of **MicroScan AI**, an end-to-end computer vision web platform for optical microplastic screening, particulate localization, morphological categorization, and micrometer-calibrated spatial measurement.

The system implements a strictly separated two-model inference pipeline:
1. **Whole-Slide Binary Screening (Image Classification):** An **EfficientNet-B0** classifier trained on a site-stratified 120-image freshwater subset of the **ImaMPs** dataset (Alejo et al., 2025; Zenodo DOI `10.5281/zenodo.18027599`), achieving **94.44% accuracy**, **0.9474 F1-score**, and **1.0000 ROC-AUC** on an 18-image held-out test set, paired with **Grad-CAM** visual saliency overlays.
2. **Discrete Particulate Localization (Object Detection):** An **Ultralytics YOLOv8s** object detector trained on the **EDAM-13 Microplastics in Sewage** stereomicroscopy dataset (Lee et al., *Microplastics* 2024; DOI `10.3390/microplastics3020016`; 1,935 images, 44,741 particles), categorizing individual particles into **Fragment** and **Fiber** morphologies. On the 202-image (4,047-particle) validation split at $800 \times 800$ resolution ($\text{conf}=0.20$), YOLOv8s improved over the Phase 2.5 YOLOv8n baseline across all metrics, reaching **58.55% precision**, **41.41% recall** ($+18.9\%$ relative), **0.4851 F1-score**, **33.11% mAP@50** ($+19.7\%$ relative), and **40.90% fiber recall** ($+27.0\%$ relative). Benchmark latency at $800 \times 800$ measured **38.14 ms** (**26.22 FPS**, **85.24 MB VRAM**) on an NVIDIA GeForce RTX 3050 6GB Laptop GPU and **162.97 ms** (**6.14 FPS**) on a 13th Gen Intel Core i5-13450HX CPU.

Scientific safeguards ensure that AI-predicted detections remain immutable in SQLite separately from human reviewer decisions (`accepted`, `rejected`, `needs_review`, manual additions), physical measurements ($\mu\text{m}$, $\mu\text{m}^2$) require explicit stage-micrometer optical calibration rather than assumed defaults, and optical detections are never overstated as chemical polymer identification or certified volumetric water concentration (particles/L). Furthermore, **independent external multi-center validation has not yet been completed** and remains required prior to clinical or regulatory deployment.

---

## 2. Introduction

Synthetic microplastics ($1\,\mu\text{m}\text{--}5\,\text{mm}$) originating from degraded macro-plastic waste, industrial abrasives, and synthetic textile shedding accumulate across freshwater reservoirs, rivers, wetlands, and municipal wastewater effluents. Routine environmental surveillance relies on vacuum filtration of water samples through microporous membrane filters (e.g., $0.22\text{--}0.45\,\mu\text{m}$ cellulose nitrate or glass fiber) followed by optical stereomicroscopy inspection.

While vibrational spectroscopy techniques such as micro-Fourier-Transform Infrared ($\mu\text{FTIR}$) and Raman microspectroscopy provide definitive polymer chemical identification, spectroscopic mapping across an entire filter disc is slow and capital-intensive. Optical microscopy screening remains the primary frontline bottleneck, requiring analysts to inspect densely populated filter fields containing hundreds of microscopic fragments and translucent fibers. **MicroScan AI** addresses this bottleneck by pairing rapid neural image classification and per-particle object detection with standardized optical calibration and human-in-the-loop verification.

---

## 3. Problem Statement

Automated optical microplastic analysis faces five core scientific and engineering challenges:
1. **Small-Particle Scale Collapse:** In the full-resolution ($2592 \times 1944$) EDAM-13 sewage microscopy dataset, **65.77% of fragments** have bounding box areas below $1,024\,\text{px}^2$ (median fragment area $540\,\text{px}^2$). Downsampling images for standard CNN/YOLO backbones collapses sub-$32\,\text{px}$ particulates below detection strides.
2. **Fiber Anisotropy & Bounding-Box Mismatch:** Microplastic fibers exhibit aspect ratios up to **19.27:1** and median bounding areas of $10,271\,\text{px}^2$. Axis-aligned rectangular boxes over diagonal or curved filaments include up to 90% empty membrane background, degrading IoU alignment.
3. **Dense Field Crowding & NMS Suppression:** Sewage filtration specimens contain up to **601 particles per image** (test split maximum **515 particles**), triggering greedy Non-Maximum Suppression (NMS) suppression and exceeding default `max_det=300` caps.
4. **Absence of Optical Calibration Standards:** Raw detector coordinates report pixel units that lack physical comparability across objectives ($10\times, 20\times, 40\times$) and camera sensors without stage-micrometer spatial scaling.
5. **Scientific Over-Claiming Risks:** Automated vision tools frequently blur binary image classification with particle counting, overwrite raw AI predictions with edits, fail to disclose miss rates, or imply polymer chemistry detection from RGB morphology alone.

---

## 4. Objectives

MicroScan AI was built across Phases 1–9 to satisfy six verifiable objectives:
1. **Curate & Audit Peer-Reviewed Optical Datasets:** Integrate both ImaMPs (image-level screening) and EDAM-13 (particle-level localization) with SHA-256 deduplication and partition integrity.
2. **Establish Interpretable Binary Screening:** Train and deploy an EfficientNet-B0 whole-slide classifier with Grad-CAM spatial attention overlays while explicitly scoping Grad-CAM as coarse interpretability rather than particle segmentation.
3. **Optimize Morphological Particle Detection:** Progressively diagnose and optimize YOLOv8 particle detection across small fragments and elongated fibers under strict hardware and validation constraints.
4. **Implement Micrometer Calibration & Measurement Integrity:** Provide a spatial scaling engine ($\mu\text{m/pixel}$) that defaults strictly to `pixels` (`calibrated_dimensions: null`) when uncalibrated.
5. **Enforce Immutable Human-in-the-Loop Review:** Persist original AI predictions separately from reviewer decisions and manual additions in SQLite.
6. **Deliver Production-Ready Full-Stack Software & Verification:** Build a FastAPI + React 18 web application with container deployment manifests, automated regression suites, and full documentation.

---

## 5. Existing Approaches vs. MicroScan AI

| Dimension | Manual Stereomicroscopy | Classical Thresholding (Otsu/Canny) | Spectroscopic Mapping ($\mu\text{FTIR}$/Raman) | MicroScan AI |
| :--- | :--- | :--- | :--- | :--- |
| **Throughput** | 30–90 min/filter | Seconds/frame | Hours/filter | **38.1 ms GPU / 163.0 ms CPU (800 px)** |
| **Particle Discrimination** | Manual visual judgment | Sensitive to pores, bubbles, lighting gradients | Chemical spectral matching | **YOLOv8s (Fragment vs. Fiber)** |
| **Sample Screening** | Manual whole-filter scan | Heuristic intensity rules | Automated full/point scan | **EfficientNet-B0 + Grad-CAM** |
| **Polymer Chemistry ID** | None (visual morphology) | None | Yes (PE, PP, PET, PS, etc.) | **None (explicitly disclosed)** |
| **Physical Sizing** | Eyepiece reticle | Raw pixels unless coded | Integrated calibrated stage | **Persistent Stage-Micrometer Profiles** |
| **Auditability** | Manual spreadsheets | Typically unlogged | Proprietary vendor logs | **Immutable AI + Review Logs in SQLite** |

---

## 6. Proposed System Architecture

MicroScan AI separates concerns into four cooperating layers:
1. **Presentation Layer (`frontend/`):** React 18.3.1 + Vite 6 single-page application featuring dual analysis modes (`Particle Detection & Morphology` and `Whole-Slide Classification`), interactive SVG-over-image canvas, sortable particle details table, calibration profile manager, human review controls, SQLite dashboard, and history browser.
2. **API & Business Logic Layer (`backend/app/`):** FastAPI REST service handling multipart image validation (`.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`, $\le 50\,\text{MB}$), Pydantic schema enforcement, annotated image rendering, optical calibration math, and verification state management.
3. **Deep Learning Inference Layer (`ml/inference/`):** Singleton CPU/GPU inference wrappers for `MicroplasticPredictor` + `GradCAMExplainer` (EfficientNet-B0) and `MicroplasticParticleDetector` (YOLOv8s champion with automatic YOLOv8n fallback).
4. **Persistence Layer (`backend/database/` & `backend/results/`):** SQLite database (`analyses`, `calibration_profiles`, `particle_detection_sessions`) paired with static file storage for converted PNG previews, Grad-CAM overlays, and rendered bounding-box images.

---

## 7. Dataset Descriptions

### 7.1 ImaMPs Dataset (Whole-Slide Binary Classification)
- **Citation & Source:** Alejo, R., Guzmán-Ponce, A., Villegas Camacho, O., Illescas, J., González-Ruiz, J. L., & Francisco Valencia, I. (2025). *ImaMPs: Extensive image dataset of microplastics in freshwater from tourist areas in the State of Mexico, Mexico.* Zenodo (`10.5281/zenodo.18027599`), CC-BY-4.0.
- **Full Repository:** 6,000 uncompressed TIFF images (29.58 GB total; `CLASE_0`: 3,000 clean/negative, `CLASE_1`: 3,000 microplastic-present) acquired on a Velab VE-S5C stereoscopic microscope over $0.22\,\mu\text{m}$ cellulose nitrate filters across Chalma Sanctuary River, "Las Ciénegas de Lerma" Wetlands, and "Miguel Alemán" Dam (Valle de Bravo).
- **Local Stratified Expansion Subset:** Due to host `C:` storage limits (4.48 GB free at expansion time), 120 TIFF images (~450 MB) were selectively streamed via custom `RemoteZipFile` HTTP Range streaming and balanced strictly across all three sampling sites (40 images per site: 20 Clean, 20 Microplastic Present).

### 7.2 EDAM-13 Microplastics in Sewage Dataset (Particle Detection)
- **Citation & Source:** Lee, G., Jung, J., Moon, S., Jung, J., & Jhang, K. (2024). *Microscopic Image Dataset with Segmentation and Detection Labels for Microplastic Analysis in Sewage.* *Microplastics* (MDPI), 3(2), 264–275. DOI: `10.3390/microplastics3020016`, CC BY-NC-SA 4.0.
- **Dataset Volume & Resolution:** **1,935 optical stereomicroscopy images** ($2592 \times 1944$ RGB JPEG) containing **44,741 verified ground-truth particles** (mean 23.12 particles/image; range 0 to 601 particles/image; 2 clean negative control images).
- **Morphological Classes:**
  - **Class 0 — Fragment:** 35,189 instances (**78.65%**).
  - **Class 1 — Fiber:** 9,552 instances (**21.35%**).
- **Partition Distribution (Batch-Preserved 79.1% / 10.4% / 10.4%):**
  - **Train (`0_train`):** 1,531 images | 35,930 boxes (28,502 Fragments, 7,428 Fibers).
  - **Validation (`1_valid`):** 202 images | 4,047 boxes (3,047 Fragments, 1,000 Fibers).
  - **Test (`2_test`):** 202 images | 4,764 boxes (3,640 Fragments, 1,124 Fibers).
- **Integrity Audits:** SHA-256 deduplication confirmed **zero cross-split duplicate images** and 100% valid normalized coordinates (0 zero-area or out-of-bounds boxes).

---

## 8. Data Preprocessing & Augmentation

### 8.1 Whole-Slide Classification Pipeline (`ml/preprocessing/`)
- Two-stage `StratifiedShuffleSplit` on composite $\text{Site} \times \text{Class}$ strata produced disjoint base partitions: **84 Train**, **18 Validation**, **18 Test**.
- Training images only were expanded $3\times$ to **252 training tensors** using geometric/photometric transforms; validation and test images received strictly deterministic bilinear resizing to $224 \times 224$ and ImageNet channel normalization ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).

### 8.2 Particle Detection Pipeline (`scripts/prepare_sewage_dataset.py` & YOLO)
- Original 3-channel `.npz` instance masks (`ch0=255` foreground gate, `ch1 ∈ {0, 100}` class, `ch2=inst_id`) were parsed via composite key grouping $(c_1+1)\times 100,000 + \text{inst\_id}$ and converted into normalized 5-column YOLO bounding labels (`class_id x_center y_center w h`).
- Images were staged on `D:` drive via NTFS junction to preserve `C:` headroom.
- Phase 7/8 reconciled input resolution trade-offs between $1024 \times 1024$ and $800 \times 800$ (detailed in Section 11.4).

---

## 9. Model Architectures

### 9.1 EfficientNet-B0 Classifier + Grad-CAM
- **Backbone:** PyTorch `EfficientNet-B0` (~4.0M trainable parameters) using MBConv inverted residual blocks with Squeeze-and-Excitation (SE) channel attention and a 2-class linear head (`No Microplastic Detected`, `Microplastic Present`).
- **Grad-CAM Target Layer:** Final convolutional stage `model.features[-1]` ($7 \times 7 \times 1280$), computing $\alpha_k^c = \frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A_{i,j}^k}$, ReLU-weighted channel combination, min-max normalization, bicubic upsampling, and 45% colormap overlay.

### 9.2 YOLOv8s Particle Detector (Champion) vs. YOLOv8n (Fallback)
- **Champion (`YOLOv8s`):** Anchor-free single-stage CSPDarknet53 + C2f backbone, PANet multi-scale feature neck ($P_3, P_4, P_5$), and decoupled classification/regression head (**11.13M parameters**, **28.4 GFLOPs** @ 800 px).
- **Fallback (`YOLOv8n`):** Lighter Nano variant (**3.01M parameters**, **8.1 GFLOPs**) retained automatically if `phase7_yolov8s_champion.pt` is absent.
- **Why Instance Segmentation (`YOLOv8-Seg`) Was Deferred:** A Phase 7 audit (`scripts/pilot_instance_segmentation.py`) inspecting 512 labels across 50 files confirmed EDAM-13 YOLO exports provide strictly 5-column axis-aligned boxes (`0%` polygon contours); converting boxes into 4-corner rectangles would train pseudo-segmentation masks and was rejected on scientific integrity grounds.

---

## 10. Training Methodology

- **Host Compute Hardware:**
  - **CPU:** 13th Gen Intel Core i5-13450HX (16 logical threads, 16 GB RAM).
  - **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (6,144 MiB VRAM, Driver 581.86).
- **Dual Python Environments:** Production backend executes safely on CPU (`torch 2.3.1+cpu`), while GPU training/benchmarking utilized an isolated virtual environment at `D:\microscan_staging\venv_gpu` (`torch 2.3.1+cu121`, `torchvision 0.18.1+cu121`, `numpy 1.26.4`).
- **EfficientNet-B0 Training Configuration:** AdamW ($\text{lr}=3\times 10^{-4}$, $\text{WD}=5\times 10^{-4}$), `CosineAnnealingLR`, Cross-Entropy with Label Smoothing ($\alpha=0.05$), batch size 12, early stopping patience $P=4$.
- **YOLOv8s Champion Training (`EXP-7.1`):** Initialized from COCO pretrained weights, trained on CUDA RTX 3050 for **15 epochs** in **987.95 s (16.4 min)** at `imgsz=800`, `batch=4`, AMP mixed precision, AdamW optimizer, Seed 42.

---

## 11. Experimental Results & Analytical Findings

### 11.1 Whole-Slide Classifier Progression (ImaMPs)

| Model Architecture | Dataset Condition | Val Acc | Val F1 | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CustomCNN** | Pilot ($n=61$, test $n=10$) | 55.6% | 0.000 | 30.0% | 0.0% | 0.0% | 0.000 | 0.480 |
| **MobileNetV2** | Pilot ($n=61$, test $n=10$) | 88.9% | 0.857 | 50.0% | 50.0% | 40.0% | 0.444 | 0.680 |
| **ResNet18** | Pilot ($n=61$, test $n=10$) | 100.0% | 1.000 | 70.0% | 75.0% | 60.0% | 0.667 | 0.800 |
| **Retrained ResNet18** | Expanded ($n=120$, test $n=18$) | 77.78% | 0.8000 | 77.78% | 69.23% | 100.0% | 0.8182 | 0.9630 |
| **EfficientNet-B0 (Prod)** | Expanded ($n=120$, test $n=18$) | 83.33% | 0.8000 | **94.44%** | **90.00%** | **100.0%** | **0.9474** | **1.0000** |

*Test Confusion Matrix (EfficientNet-B0, $n=18$):* $\text{TN}=8, \text{FP}=1, \text{FN}=0, \text{TP}=9$.

### 11.2 Particle Detector Test Set Progression (Phases 2 & 2.5 — EDAM-13 Test Split: 202 Images, 4,764 Particles)

| Phase / Model | Input Size | Settings | Precision (%) | Recall (%) | F1-Score | mAP@50 (%) | mAP@50–95 (%) | Fragment Recall | Fiber Recall |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 2 Baseline (YOLOv8n)** | $640\times 640$ train | Default NMS | 39.28 | 29.35 | 0.3360 | 24.24 | 9.60 | 30.49% | 28.20% |
| **Phase 2.5 Improved (YOLOv8n)** | $1024\times 1024$ | conf=0.20, iou=0.40, max_det=515 | 53.13 | 34.89 | 0.4212 | 25.95 | 10.89 | 41.68% | 28.11% |

### 11.3 Phase 7 Champion Selection (Standardized EDAM-13 Validation Split: 202 Images, 4,047 Particles; Test Split Held Untouched)

| Candidate | Params | Input Size | Precision (%) | Recall (%) | F1-Score | mAP@50 (%) | mAP@50–95 (%) | Fragment Recall | Fiber Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 2.5 Baseline (`YOLOv8n`)** | 3.01M | $800\times 800$ | 56.51 | 34.81 | 0.4308 | 27.65 | 11.83 | 37.41% | 32.20% |
| **EXP-7.2 (`YOLOv8n` Multi-Scale)** | 3.01M | $800\times 800$ | 57.19 | 35.10 | 0.4350 | 28.12 | 12.57 | 34.59% | 35.60% |
| **EXP-7.1 (`YOLOv8s` Champion)** | **11.13M** | **$800\times 800$** | **58.55** | **41.41** | **0.4851** | **33.11** | **15.23** | **41.91%** | **40.90%** |

- **YOLOv8s Relative Gains over YOLOv8n @ 800 px:** $+19.7\%$ mAP@50, $+28.7\%$ mAP@50–95, $+18.9\%$ overall recall, $+27.0\%$ fiber recall, $+12.6\%$ F1-score.

### 11.4 Key Scientific Investigations (Phases 6 & 8)
- **Tiled Inference Investigation (Phase 6):** Applying post-hoc $1024/768/512$ overlapping crops to full-frame-trained YOLOv8n degraded sample $F_1$ from `0.3412` to `0.0665–0.0808` because cropping removes macro membrane context and slices elongated fibers along tile borders (fiber recall dropped to `0.0%–2.7%`, false positives surged to `442–520`).
- **Metric Reconciliation (Phase 8):** Baseline variance ($F_1=0.4424$ at $1024\times 1024$ vs. $0.4308$ at $800\times 800$) resulted solely from input resolution downsampling across sub-$1,024\,\text{px}^2$ fragments ($65.77\%$ of dataset).
- **Confidence Sweep (Phase 8, Validation Split):** Increasing `conf` from `0.20` to `0.50` improves precision (`58.55% -> 85.75%`) but collapses recall (`41.41% -> 16.40%`). Setting `conf=0.20` preserves optimal operational balance ($F_1 = 0.4851$).
- **Illumination Shift Stress Test (Phase 8):** Simulated $\gamma = 0.7$ underexposure (`6.44` det/img) and $\gamma = 1.3$ overexposure (`6.52` det/img) varied by **$<5.3\%$** relative to $\gamma = 1.0$ baseline (`6.80` det/img).

---

## 12. Model Comparison Summary

MicroScan AI purposely deploys **two models rather than one**, each aligned with its ground-truth task:
- **EfficientNet-B0 (`best_model.pt`)** performs rapid **whole-image contamination triage** (`No Microplastic Detected` vs. `Microplastic Present`) on filtered sample membranes, supported by coarse $7\times 7$ Grad-CAM saliency maps.
- **YOLOv8s (`phase7_yolov8s_champion.pt`)** performs **instance-level particle localization** (`Fragment` vs. `Fiber`), bounding-box morphology measurement, and count aggregation. When YOLOv8s weights are unavailable, `phase2_5_best.pt` (`YOLOv8n`) loads cleanly as a fallback.

---

## 13. Backend Architecture (`backend/app/`)

- **Framework:** FastAPI + Uvicorn ASGI + SQLAlchemy ORM + SQLite (`backend/database/microscan.db`).
- **Environment Decoupling (Hardened in Phase 8 & 9):** `database.py`, `main.py`, `analyzer.py`, `predictor.py`, and `particle_detector.py` support `.env` overrides (`DATABASE_URL`, `RESULTS_STORAGE_DIR`, `UPLOAD_STORAGE_DIR`, `RAW_SAMPLES_DIR`, `CLASSIFIER_CHECKPOINT_PATH`, `DETECTOR_CHAMPION_PATH`, `DETECTOR_FALLBACK_PATH`, `ALLOWED_ORIGINS`, `DETECTOR_DEVICE`, `CLASSIFIER_DEVICE`) with automatic fallback to local project defaults when omitted.
- **Input Validation:** Strict extension allow-list (`.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`), empty-file HTTP 400 checks, corrupt-image HTTP 400 checks, 50 MB size limits, and Pydantic `Query`/body validation (HTTP 422).

---

## 14. Frontend Architecture (`frontend/src/`)

- **Stack:** React `18.3.1`, Vite `6.0.11`, Tailwind CSS `3.4.17`, Axios `1.7.9`, Lucide React `0.474.0`.
- **Pages:** `HomePage.jsx`, `AnalysisPage.jsx`, `DashboardPage.jsx`, `HistoryPage.jsx`, `AboutPage.jsx`.
- **Particle Detection Components:**
  - `ParticleDetectionView.jsx`: Dual hyperparameter sliders, calibration integration, upload zone, synchronized KPI cards (`AI Candidates`, `Fragments`, `Fibers`, `Human Verified`), scientific limitations box.
  - `DetectionCanvas.jsx`: High-precision SVG `viewBox` overlay over microscopy image, zoom ($25\%\text{--}800\%$), pan, Cyan (`#00E5FF`) Fragment boxes, Magenta (`#FF00FF`) Fiber boxes, Amber selection halo.
  - `ParticleDetailsTable.jsx`: Sortable/filterable particle morphology table with inline `Accept`, `Reject`, `Needs Review` action buttons.
  - `CalibrationPanel.jsx`: Stage-micrometer calculator, saved laboratory profile selector, and 3-tier calibration trust indicator.
  - `DetectorInfoModal.jsx`: Live modal querying `/api/detector-info` to display active `YOLOv8s` architecture, metrics, and disclosures.

---

## 15. REST API Design

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Root metadata, version, docs/UI paths |
| `GET` | `/api/health` | Backend health, classifier status, `detector_model` (`YOLOv8s`), detector readiness |
| `GET` | `/api/model-info` | EfficientNet-B0 classifier architecture and ImaMPs benchmark summary |
| `GET` | `/api/detector-info` | Active YOLOv8 detector architecture, settings, metrics, scientific disclosures |
| `POST` | `/api/analyze` | EfficientNet-B0 whole-slide classification + Grad-CAM heatmap generation |
| `GET` | `/api/samples` | Preloaded ImaMPs `.tif` sample library endpoints |
| `GET` | `/api/history` | Historical whole-slide SQLite analysis records |
| `GET` | `/api/statistics` | Aggregated whole-slide scan counts, contamination rate, mean latency |
| `POST` | `/api/detect-particles` | YOLOv8 particle detection, optional calibration, annotated image export, persistent session creation |
| `POST` | `/api/calibration/calculate` | Computes $\mu\text{m/px} = D_{\text{known}} / D_{\text{measured}}$ with $>0$ validation |
| `GET` / `POST` | `/api/calibration/profiles` | Lists or creates persistent microscope objective calibration profiles |
| `GET` | `/api/detections/{session_id}` | Fetches session merging immutable raw AI detections with human review decisions |
| `POST` | `/api/detections/{session_id}/review` | Records reviewer verdicts (`accepted`, `rejected`, `needs_review`) without mutating raw AI detections |
| `POST` | `/api/detections/{session_id}/manual-particle` | Appends human-annotated missed particles into `manual_particles_json` |

---

## 16. Calibration Methodology

Optical scale conversion uses a stage-micrometer reference formula:
$$S = \frac{D_{\text{known}}\,(\mu\text{m})}{D_{\text{measured}}\,(\text{px})}$$
From bounding box width $W_{\text{px}}$ and height $H_{\text{px}}$, physical estimates are computed as $W_{\mu\text{m}} = W_{\text{px}} \cdot S$, $H_{\mu\text{m}} = H_{\text{px}} \cdot S$, $\text{estimated\_length\_\mu m} = \max(W_{\text{px}}, H_{\text{px}})\cdot S$, and $A_{\mu\text{m}^2} = W_{\text{px}} H_{\text{px}} S^2$. Crucially, **uncalibrated uploads strictly output pixel units and `calibrated_dimensions: null`**—no universal pixel conversion factor is ever assumed.

---

## 17. Human-in-the-Loop Verification Architecture

`ParticleDetectionSession` separates raw model predictions from analyst review at the database schema level (`backend/app/models/analysis.py`):
- `raw_ai_detections_json`: Written once upon inference and never overwritten.
- `human_decisions_json`: Records per-particle verdicts keyed by detection ID (`accepted`, `rejected`, `needs_review`, reviewer ID, notes, timestamp).
- `manual_particles_json`: Records particles manually logged via API (`POST /api/detections/{session_id}/manual-particle`). *Note:* Manual particle creation is supported via REST API, whereas the interactive React canvas exposes review triage (`Accept`/`Reject`/`Flag`) rather than interactive freehand box drawing.

---

## 18. System Testing & Full-Stack Verification

All automated regression suites passed on December 1, 2026 after final Phase 9 refinements:
- **Summary Counter Unit Tests (`scripts/test_summary_counters.py`):** **7/7 PASS** (`3.145s`).
- **Phase 3 API Regression Suite (`scripts/test_particle_detector_api.py`):** **16/16 PASS** (corrupt bytes, `.pdf` rejection, empty upload, invalid thresholds, bounds clamping, pixel vs. calibrated dimensions, Grad-CAM, history/statistics).
- **Phase 5 Scientific Integrity Suite (`scripts/test_phase5_scientific_integrity.py`):** **12/12 PASS** (calibration formula, duplicate profile block, AI prediction immutability, review persistence, manual particle API).
- **Phase 8 Reliability Suite (`scripts/test_application_reliability.py`):** **8/8 PASS** (fault tolerance, 5 consecutive uploads, raw JSON byte identity).
- **Phase 9 Full-Stack Verification (`scripts/verify_phase9_full_stack.py`):** **11/11 PASS** + environment override verification (`ENV_OVERRIDE_TEST_PASS`).
- **Live Browser End-to-End Verification (`http://127.0.0.1:5173/`):** **14/14 acceptance points PASS** with **zero browser console errors** and **zero failed HTTP requests** (`200 OK` / `304 Not Modified` verified in Uvicorn logs). Uploading `val_00008.jpg` returned `Total AI Candidates = 10`, `Fragments = 9 (90.0%)`, `Fibers = 1 (10.0%)`, matching **10 table rows** and **10 visible SVG boxes** (`10 == 9 + 1 == 10`). Whole-slide classification on `MP1061.tif` returned `Microplastic Present (99.5%)` with visible Grad-CAM overlay.
- **Container & Deployment Audit (Step 3):** Validated YAML/Dockerfiles/Nginx config (`YAML valid! Services: ['backend', 'frontend']`) and fixed nested read-only mount + env-var wiring; **live container build/run was blocked** on this Windows host because the Docker Desktop daemon (`npipe:////./pipe/docker_engine`) is not running.

---

## 19. Hardware Latency & Stress Evaluation

Measured via `scripts/benchmark_hardware_latency.py` on `val_00005.jpg` ($2592 \times 1944$):

| Model | Device | Resolution | End-to-End Latency (ms) | Throughput (FPS) | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **YOLOv8s Champion** | GPU (RTX 3050 6GB) | $640 \times 640$ | 32.79 ms | 30.50 FPS | 69.48 MB |
| **YOLOv8s Champion** | GPU (RTX 3050 6GB) | **$800 \times 800$** | **38.14 ms** | **26.22 FPS** | **85.24 MB** |
| **YOLOv8s Champion** | GPU (RTX 3050 6GB) | $1024 \times 1024$ | 45.56 ms | 21.95 FPS | 112.51 MB |
| **YOLOv8s Champion** | CPU (i5-13450HX) | $640 \times 640$ | 111.05 ms | 9.00 FPS | — |
| **YOLOv8s Champion** | CPU (i5-13450HX) | **$800 \times 800$** | **162.97 ms** | **6.14 FPS** | — |
| **YOLOv8s Champion** | CPU (i5-13450HX) | $1024 \times 1024$ | 244.38 ms | 4.09 FPS | — |
| **YOLOv8n Fallback** | GPU (RTX 3050 6GB) | $800 \times 800$ | 29.95 ms | 33.39 FPS | 79.31 MB |
| **YOLOv8n Fallback** | CPU (i5-13450HX) | $800 \times 800$ | 79.36 ms | 12.60 FPS | — |

---

## 20. Limitations & Scientific Disclosures

1. **Moderate Recall & Small-Particle Miss Rate:** At validation $\text{conf}=0.20$, YOLOv8s achieves **41.41% recall**, leaving **~58.6%** of ground-truth annotations unpredicted (primarily particulates $<1,024\,\text{px}^2$). Automated counts require human verification.
2. **No Chemical Polymer Identification:** Visual RGB detection cannot differentiate synthetic polymers (PE, PP, PET, PS, PVC) from natural organic fibers or mineral particulates without Raman or FTIR spectroscopy.
3. **No Certified Volumetric Concentration:** Field-of-view particle counts cannot be reported as environmental concentration ($\text{particles/L}$) without filtered water volume and effective filter fraction protocols.
4. **Rectangular Bounding Box Area Approximation:** Bounding rectangles ($w \times h$) overestimate physical area for concave fragments and curved diagonal fibers.
5. **Lack of Independent External Validation:** **Independent external validation has not yet been completed.** EDAM-13 shares homogeneous sewage membrane acquisition conditions, and no other public optical stereomicroscopy dataset currently provides compatible multi-particle Fragment/Fiber bounding boxes.
6. **UI/Host Scope Boundaries:** Interactive freehand manual-box drawing is not implemented in the React frontend (manual additions are supported via backend API), and live Docker daemon deployment was not executed on this Windows host because the Docker engine service is stopped.

---

## 21. Future Scope

1. **Multi-Center External Dataset Validation:** Collect independent riverine, lake, marine, and treated drinking-water membrane scans across multiple laboratories with double-blind inter-annotator scoring ($\kappa > 0.85$) and evaluate YOLOv8s zero-shot.
2. **Polygon Instance Segmentation & Oriented Boxes (OBB):** Curate pixel-accurate polygon/oriented annotations to eliminate rectangular void distortion on curved fibers.
3. **Interactive Canvas Annotation Tooling:** Add click-and-drag bounding-box creation in `DetectionCanvas.jsx` wired directly to `POST /api/detections/{session_id}/manual-particle`.
4. **Spectroscopic Cross-Verification Linking:** Pair bounding box IDs with point-source FTIR/Raman spectra.

---

## 22. Conclusion

MicroScan AI delivers a reproducible, transparently scoped, full-stack deep learning system bridging whole-slide binary screening (`EfficientNet-B0` + Grad-CAM) and discrete particulate localization (`YOLOv8s` champion with `YOLOv8n` fallback). Grounded in real empirical benchmarks, explicit optical calibration physics, immutable AI/human separation, and rigorous automated and live browser testing, the system is ready for academic evaluation, GitHub publication, and future multi-center external validation.

---

## 23. References

1. Alejo, R., Guzmán-Ponce, A., Villegas Camacho, O., Illescas, J., González-Ruiz, J. L., & Francisco Valencia, I. (2025). *ImaMPs: Extensive image dataset of microplastics in freshwater from tourist areas in the State of Mexico, Mexico.* Zenodo. DOI: `10.5281/zenodo.18027599`.
2. Lee, G., Jung, J., Moon, S., Jung, J., & Jhang, K. (2024). *Microscopic Image Dataset with Segmentation and Detection Labels for Microplastic Analysis in Sewage.* *Microplastics* (MDPI), 3(2), 264–275. DOI: `10.3390/microplastics3020016`.
3. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8.* Ultralytics. https://github.com/ultralytics/ultralytics
4. Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* *Proceedings of the 36th International Conference on Machine Learning (ICML)*, PMLR 97:6105–6114.
5. Selvaraju, R. R., Cogswell, M., Das, A., Vedaldi, A., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* *IEEE International Conference on Computer Vision (ICCV)*, pp. 618–626.
6. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 4510–4520.
7. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 770–778.
