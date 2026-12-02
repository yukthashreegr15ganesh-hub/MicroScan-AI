# MicroScan AI: AI-Powered Microplastic Detection in Water

> **"Detecting Invisible Threats. Protecting Our Water."**  
> An end-to-end computer vision and deep learning platform for whole-slide freshwater contamination screening (**EfficientNet-B0 + Grad-CAM**), discrete particle morphological detection (**Ultralytics YOLOv8s**), micrometer optical calibration, and immutable human-in-the-loop verification.

---

## 1. Project Overview

Routine environmental monitoring of microplastics ($<5\,\text{mm}$) requires vacuum-filtering water samples onto membrane filters and visually enumerating synthetic fragments and fibers under an optical stereomicroscope—a labor-intensive workflow taking 30–90 minutes per filter.

**MicroScan AI** bridges manual optical microscopy and high-throughput screening through a strictly scoped dual-model architecture:
1. **Whole-Slide Screening (`EfficientNet-B0` + `Grad-CAM`):** Classifies whole stereomicroscopy frames (`Microplastic Present` vs. `No Microplastic Detected`) and generates coarse $7\times 7$ Grad-CAM saliency overlays explaining discriminative regions.
2. **Particle-Level Detection & Morphology (`YOLOv8s` Champion with `YOLOv8n` Fallback):** Localizes individual particles (`Fragment` vs. `Fiber`), computes bounding-box geometry and aspect ratios, and applies optional stage-micrometer optical calibration ($\mu\text{m}$ / $\mu\text{m}^2$).
3. **Immutable Human Verification Layer:** Preserves original raw AI predictions untouched in SQLite while recording reviewer confirmations, rejections, flags, and manual particle records separately.

---

## 2. Verified Visual Outputs & Interface

| Particle Detection & Validation Analysis | Whole-Slide Grad-CAM Saliency Overlay | Methodology & Scientific Disclosures UI |
| :---: | :---: | :---: |
| ![YOLOv8s Validation Sample](reports/phase8/error_analysis/validation_case_val_00005.jpg) | ![Grad-CAM Overlay](reports/gradcam_samples/test_overlay.png) | ![Methodology & Data UI](docs/screenshots/methodology_about_ui.png) |
| *YOLOv8s bounding-box localization & error audit (`val_00005.jpg`)* | *EfficientNet-B0 Grad-CAM overlay highlighting salient regions* | *Verified React 18 UI (`Methodology & Data` view)* |

---

## 3. Core Features

- **Dual Deep Learning Inference Modes:** Switch cleanly between **Particle Detection & Morphology (`YOLOv8s`)** and **Whole-Slide Classification (`EfficientNet-B0 + Grad-CAM`)**.
- **Interactive SVG Microscopy Canvas:** Zoom (`25%`–`800%`), pan, click-to-highlight particle halos (`Fragment`: Cyan, `Fiber`: Magenta), and synchronized sortable morphology table.
- **Stage-Micrometer Optical Calibration:** Save reusable laboratory objective profiles ($S = D_{\text{known},\mu\text{m}} / D_{\text{measured,px}}$). Uncalibrated uploads strictly output `pixels` (`calibrated_dimensions: null`).
- **Human-in-the-Loop Audit Trail:** Record `accepted`, `rejected`, or `needs_review` verdicts per detection while keeping `raw_ai_detections_json` byte-immutable in SQLite.
- **Native Microscopy Format Support:** Accepts `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg` up to `50 MB`.
- **Container & Environment Hardening:** Ready for Docker Compose + Nginx deployment with isolated persistent SQLite/results volumes and `.env` runtime configuration.

---

## 4. Architecture

```text
MicroScan-AI/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app, env-aware CORS, static mounts
│   │   ├── database.py          # SQLAlchemy + SQLite / DATABASE_URL engine
│   │   ├── models/analysis.py   # AnalysisRecord, CalibrationProfile, ParticleDetectionSession
│   │   ├── schemas/analysis.py  # Pydantic v2 request/response schemas
│   │   ├── routes/api.py        # 14 REST endpoints (/api/detect-particles, /api/analyze, etc.)
│   │   └── services/analyzer.py # EfficientNet-B0 + Grad-CAM orchestration
│   ├── database/                # Local SQLite database (gitignored)
│   ├── results/                 # Rendered PNG previews, heatmaps, annotated overlays (gitignored)
│   ├── uploads/                 # Staged uploads (gitignored)
│   └── requirements.txt         # Production API runtime dependencies
├── frontend/
│   ├── src/
│   │   ├── components/          # DetectionCanvas, ParticleDetailsTable, CalibrationPanel, DetectorInfoModal, ParticleDetectionView, Navbar, Footer
│   │   ├── pages/               # Home, Analysis, Dashboard, History, About
│   │   └── services/api.js      # Axios REST gateway
│   ├── Dockerfile               # Multi-stage Node 20 -> Nginx Alpine build
│   ├── nginx.conf               # Reverse proxy for /api/ & /static/
│   └── package.json             # React 18.3.1, Vite 6.0.11, Tailwind CSS 3.4.17
├── ml/
│   ├── inference/
│   │   ├── predictor.py         # EfficientNet-B0 whole-slide predictor
│   │   ├── gradcam.py           # Grad-CAM target layer overlay extractor
│   │   └── particle_detector.py # YOLOv8s champion + YOLOv8n fallback singleton
│   ├── preprocessing/           # Dataset streaming, splits, transformations
│   ├── training/                # Classifier training & evaluation utilities
│   ├── saved_models/            # EfficientNet-B0 checkpoint (best_model.pt)
│   └── requirements.txt         # Full ML training/benchmark dependencies
├── models/particle_detector/    # YOLOv8s champion & YOLOv8n fallback checkpoints
├── scripts/                     # Training, benchmarking, audit, and regression test suites
├── reports/
│   ├── final/                   # Final Project Report, Research Paper, Presentation/Viva, Checklist
│   └── phase*/                  # Phase 1–8 benchmark reports and JSON logs
├── Dockerfile.backend           # Python 3.10 FastAPI production image
├── docker-compose.production.yml# Decoupled production stack with persistent volumes
└── .env.example                 # Environment variable template
```

---

## 5. Technology Stack

- **Deep Learning:** PyTorch `2.3.1+`, TorchVision `0.18.1+`, Ultralytics YOLOv8 (`8.2+`), OpenCV, Pillow, NumPy `<2.0`
- **Backend:** FastAPI, Uvicorn, Pydantic v2, SQLAlchemy `2.0`, SQLite
- **Frontend:** React `18.3.1`, Vite `6.0.11`, Tailwind CSS `3.4.17`, Axios `1.7.9`, Lucide React
- **Infrastructure:** Docker Compose, Nginx Alpine, `.env` configuration decoupling

---

## 6. Datasets & Attribution

MicroScan AI uses two peer-reviewed open datasets, **never bundled raw in Git** (`.gitignore` excludes raw archives, `.zip`, `data/microplastics_sewage/`, and `ml/dataset/raw/`):

1. **ImaMPs Dataset (Whole-Slide Binary Screening):**
   - **Authors:** Alejo, R., Guzmán-Ponce, A., Villegas Camacho, O., Illescas, J., González-Ruiz, J. L., & Francisco Valencia, I. (2025).
   - **Title:** *ImaMPs: Extensive image dataset of microplastics in freshwater from tourist areas in the State of Mexico, Mexico.*
   - **DOI:** [`10.5281/zenodo.18027599`](https://doi.org/10.5281/zenodo.18027599) | **License:** `CC-BY-4.0`
   - **Usage:** 120 site-stratified stereomicroscopy TIFF images balanced across Chalma River, Lerma Wetlands, and Valle de Bravo Dam (84 Train / 18 Val / 18 Test).

2. **EDAM-13 Microplastics in Sewage Dataset (Particle Object Detection):**
   - **Authors:** Lee, G., Jung, J., Moon, S., Jung, J., & Jhang, K. (2024).
   - **Title:** *Microscopic Image Dataset with Segmentation and Detection Labels for Microplastic Analysis in Sewage.* *Microplastics* (MDPI), 3(2), 264–275.
   - **DOI:** [`10.3390/microplastics3020016`](https://doi.org/10.3390/microplastics3020016) | **License:** `CC BY-NC-SA 4.0`
   - **Usage:** 1,935 high-resolution images ($2592 \times 1944\,\text{px}$) with 44,741 verified particle instances (`35,189` Fragments, `9,552` Fibers) split by filtration batch (`1,531` Train / `202` Val / `202` Test).

---

## 7. Model Information, Checkpoints & Licensing

### Download Production Weights (GitHub Release `v1.0.0`)
Large `.pt` checkpoints (`42.99 MB` combined across the 3 production weights) are excluded from Git commits via `.gitignore` (`*.pt`) and packaged for distribution under **GitHub Releases (`v1.0.0`)**:
- **Release URL:** `https://github.com/yukthashreegr15ganesh-hub/MicroScan-AI/releases/tag/v1.0.0`

**Automated Download & SHA-256 Verification (Windows PowerShell):**
```powershell
# Run from MicroScan-AI root (downloads missing checkpoints and verifies SHA-256):
powershell -ExecutionPolicy Bypass -File scripts\download_models.ps1

# Verify existing local checkpoints offline:
powershell -ExecutionPolicy Bypass -File scripts\download_models.ps1 -VerifyOnly
```

**Expected Model Directory Structure:**
```text
MicroScan-AI/
├── models/
│   └── particle_detector/
│       ├── phase7_yolov8s_champion.pt   # YOLOv8s Champion (21.48 MB)
│       └── phase2_5_best.pt             # YOLOv8n Fallback (5.95 MB)
└── ml/
    └── saved_models/
        └── best_model.pt                # EfficientNet-B0 Classifier (15.56 MB)
```

| Role | Filename | Architecture | Parameters | Size | SHA-256 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Active Detector (Champion)** | `models/particle_detector/phase7_yolov8s_champion.pt` | Ultralytics YOLOv8s | 11.13 M | 21.48 MB | `F831C5AB793A540F804D572A7CBC558C980F150987E14D9EA6135E69AE686147` |
| **Detector Fallback** | `models/particle_detector/phase2_5_best.pt` | Ultralytics YOLOv8n | 3.01 M | 5.95 MB | `3AEE5C508D2356EC8FB504C9F4DA33E94DCA9A664F3047597B9B88C9CFB58CD1` |
| **Whole-Slide Classifier** | `ml/saved_models/best_model.pt` | EfficientNet-B0 | 4.01 M | 15.56 MB | `2D114C261F9EC8AA8110E18B9BCADB1663B208BC152A88E9571C8EEA33F0E3F1` |

### Licensing Summary
- **Application Code:** Academic / Research Open Source (verify repository `LICENSE` selection before distribution).
- **Ultralytics YOLOv8:** Dual-licensed under `AGPL-3.0` (open source) or Ultralytics Enterprise Commercial License. Note also that EDAM-13 carries **Non-Commercial (`CC BY-NC-SA 4.0`)** terms—derived EDAM-13 weights must respect non-commercial research constraints.
- **PyTorch / FastAPI / React:** Permissive BSD / MIT open-source licenses.

---

## 8. Installation & Setup

### Prerequisites
- Python `3.10+`
- Node.js `18+` (verified with Vite `6.0.11`)

### 1. Environment Configuration
```powershell
cd MicroScan-AI
Copy-Item .env.example .env
# Edit .env if overriding local checkpoint paths, CORS origins, or storage directories
```

### 2. Python Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

# Optional: Install ML training / research packages (and CUDA PyTorch wheel if GPU available)
pip install -r ml/requirements.txt
```

### 3. Frontend Dependencies & Build
```powershell
cd frontend
npm install
npm run build
cd ..
```

---

## 9. Running the Application

### Local Development Mode
**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
**Terminal 2 — React Vite Dev Server (`http://127.0.0.1:5173`):**
```powershell
cd frontend
npx vite --host 127.0.0.1 --port 5173
```

### Automated PowerShell Scripts
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

### Containerized Production Stack (Docker Compose)
> Download the model weights first so Docker mounts find all 3 checkpoints in `models/particle_detector/` and `ml/saved_models/`.
```powershell
# 1. Fetch & verify model checkpoints from GitHub Release v1.0.0
powershell -ExecutionPolicy Bypass -File scripts\download_models.ps1

# 2. Validate compose configuration and start production containers
docker compose -f docker-compose.production.yml config
docker compose -f docker-compose.production.yml up -d
```
- **Containerized Web UI (Nginx):** `http://localhost/`
- **Containerized Backend API Docs:** `http://localhost:8000/docs`

---

## 10. Verified Experimental Results

### Whole-Slide Screening (`EfficientNet-B0` on ImaMPs Held-Out Test Split, $n=18$)
- **Accuracy:** `94.44%` | **Precision:** `90.00%` | **Recall:** `100.0%` | **F1-Score:** `0.9474` | **ROC-AUC:** `1.0000`

### Particle Detection (`YOLOv8s` Champion on EDAM-13 Validation Split, $N=202$, 4,047 Particles @ 800 px, `conf=0.20`)

| Model Variant | Resolution | Precision | Recall | F1-Score | mAP@50 | mAP@50–95 | Fiber Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 2.5 Baseline (`YOLOv8n`) | $800\times 800$ | 56.51% | 34.81% | 0.4308 | 27.65% | 11.83% | 32.20% |
| **Phase 7 Champion (`YOLOv8s`)** | **$800\times 800$** | **58.55%** | **41.41%** | **0.4851** | **33.11%** | **15.23%** | **40.90%** |

- **Hardware Latency @ $800 \times 800$:** **38.14 ms** (**26.22 FPS**, **85.24 MB VRAM**) on NVIDIA RTX 3050 6GB GPU; **162.97 ms** (**6.14 FPS**) on Intel Core i5-13450HX CPU.

---

## 11. REST API Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend, classifier, and active `detector_model` (`YOLOv8s`) health |
| `GET` | `/api/detector-info` | Active detector architecture, benchmarks, and scientific disclosures |
| `POST` | `/api/analyze` | EfficientNet-B0 binary classification + Grad-CAM overlay generation |
| `POST` | `/api/detect-particles` | YOLOv8s particle detection, calibration, annotated export, session creation |
| `POST` | `/api/calibration/calculate` | Calculates micrometer scale factor $S = D_{\text{known},\mu\text{m}} / D_{\text{measured,px}}$ |
| `GET`/`POST` | `/api/calibration/profiles` | Lists or persists objective calibration profiles in SQLite |
| `GET` | `/api/detections/{session_id}` | Merges immutable raw AI predictions with human review verdicts |
| `POST` | `/api/detections/{session_id}/review` | Records `accepted` / `rejected` / `needs_review` decisions |
| `POST` | `/api/detections/{session_id}/manual-particle` | Appends human-recorded missed particles |
| `GET` | `/api/history` & `/api/statistics` | Returns SQLite history logs and laboratory dashboard KPIs |

Interactive OpenAPI Swagger UI is available at `http://127.0.0.1:8000/docs`.

---

## 12. Scientific Limitations & Scope

- **No Chemical Polymer Identification:** Optical vision distinguishes `Fragment` vs. `Fiber` shapes—it cannot identify PE, PP, PET, PS, or natural cellulose without FTIR/Raman spectroscopy.
- **No Certified Volumetric Concentration:** Counts apply only to the imaged field of view, not `particles/L`.
- **Recall Ceiling:** YOLOv8s misses **~58.6%** of validation particles (primarily $<1,024\,\text{px}^2$ fragments); human verification is mandatory.
- **External Validation Status:** **Independent external multi-center validation has not yet been completed.** EDAM-13 benchmarks reflect in-domain sewage stereomicroscopy performance.

---

## 13. Documentation & Future Scope

Comprehensive academic deliverables are stored under [`reports/final/`](reports/final/):
- [Final Project Report](reports/final/MICROSCAN_AI_FINAL_PROJECT_REPORT.md)
- [Academic Research Paper](reports/final/MICROSCAN_AI_RESEARCH_PAPER.md)
- [Presentation Script & 32 Viva Q&A](reports/final/MICROSCAN_AI_PRESENTATION_SCRIPT.md)
- [Final Completion Checklist](reports/final/FINAL_COMPLETION_CHECKLIST.md)

**Future Work:** Multi-center stereomicroscopy dataset acquisition across freshwater/marine matrices, pixel-accurate polygon instance segmentation / oriented boxes (`YOLOv8-OBB`), interactive canvas box drawing in React, and paired FTIR/Raman spectral integration.
