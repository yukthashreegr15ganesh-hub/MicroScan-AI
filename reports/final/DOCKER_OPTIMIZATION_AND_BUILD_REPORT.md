# MicroScan AI — Docker Optimization & Controlled Backend Build Report

**Project Directory:** `C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI`  
**Execution Date:** December 2, 2026  
**Built Image:** `microscan-ai-backend:latest` (ID: `3d538134bdbd`)  
**Total Controlled Build Duration:** **`184.68 seconds` (`3.08 minutes`)** (vs. multi-hour stall prior to optimization)

---

## 1. Executive Summary

Following the Docker Build Performance Audit ([DOCKER_BUILD_PERFORMANCE_AUDIT.md](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/reports/final/DOCKER_BUILD_PERFORMANCE_AUDIT.md)), all targeted build optimizations were applied without modifying model weights, training scripts, datasets, or scientific metrics.

The optimized backend container (`microscan-ai-backend:latest`) built cleanly from scratch in **3 minutes 5 seconds (`184.68 s`)**, cutting the Docker build context from **`234.01 MB` (`7,585` files)** down to **`88.00 KB` (`16` files)** (transferred to BuildKit as **`72.70 kB`**) and shrinking the Python dependency layer from **`9.608 GB`** (CUDA PyTorch + duplicate OpenCV) down to **`1.48 GB`** (CPU-only `torch==2.3.1+cpu` + `torchvision==0.18.1+cpu` + deduplicated `opencv-python-headless`). Live inference inside the running container was verified end-to-end across `/api/health`, `/api/detector-info`, `/api/detect-particles` (`YOLOv8s`), and `/api/analyze` (`EfficientNetB0` + Grad-CAM).

---

## 2. Files Modified & Created (Phase A)

| File Path | Action | Change Summary |
| :--- | :--- | :--- |
| [`.dockerignore`](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/.dockerignore) | Updated | Added recursive patterns (`**/node_modules`, `**/__pycache__`, `**/*.pyc`, `**/venv`, `**/dist`, `**/.vite`) and excluded `ml/saved_models/`, `ml/preprocessing/`, `ml/evaluation/`, `ml/training/{dataset,experiment_runner,retrain_expanded,train}.py`, `frontend/`, `scripts/`, `docs/`, `reports/`, `models/`, `data/`, `runs/`, `*.pt`, `*.pth`. |
| [`frontend/.dockerignore`](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/frontend/.dockerignore) | Created | Excluded `node_modules/`, `dist/`, `.vite/`, `.git/`, `*.log`, `.DS_Store`, `Thumbs.db` from standalone frontend builds. |
| [`backend/requirements.txt`](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/backend/requirements.txt) | Updated | Removed unused `scikit-learn>=1.5.0`; kept `requests>=2.31.0` (verified required transitively by `ultralytics`); pinned `torch==2.3.1` and `torchvision==0.18.1`. |
| [`Dockerfile.backend`](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/Dockerfile.backend) | Updated | Installed CPU-only `torch==2.3.1` + `torchvision==0.18.1` from `https://download.pytorch.org/whl/cpu` first; deduplicated `opencv-python` pulled transitively by `ultralytics` leaving `opencv-python-headless` only; restricted `COPY` instructions strictly to `backend/app`, `backend/requirements.txt`, `ml/inference`, `ml/training/__init__.py`, and `ml/training/models.py`. |
| [`ml/training/__init__.py`](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/ml/training/__init__.py) | Created | Explicit package marker enabling strict single-file `COPY` for `ml/training/models.py`. |

All trained weights (`models/particle_detector/phase7_yolov8s_champion.pt`, `models/particle_detector/phase2_5_best.pt`, `ml/saved_models/best_model.pt`), datasets, and scientific reports were preserved untouched.

---

## 3. Build Context & Dependency Changes

### 3.1 Build Context Comparison
- **Before Optimization:** `7,585` files — **`234.01 MB`** (`245,373,968` bytes), including `142.46 MB` of `.pt` files inside `ml/saved_models/` and `~91.06 MB` inside `frontend/node_modules/`.
- **After Optimization (Measured on Disk):** **`16` files — `88.00 KB`** (`90,116` bytes), transferring to BuildKit in **`0.1 s`** (`72.70 kB`).
- **Included Files Verified:** Only `Dockerfile.backend`, `backend/requirements.txt`, `backend/app/*` (`6` files), `ml/inference/*` (`3` files), `ml/training/__init__.py`, `ml/training/models.py`, `docker-compose.production.yml`, `README.md`, `ml/requirements.txt` (with only the required inference files copied into `/app`).

### 3.2 Dependency & Package Footprint Changes
- **CPU PyTorch Pinning:** Pulled `torch-2.3.1+cpu` (`190.4 MB` wheel) and `torchvision-0.18.1+cpu` (`1.6 MB` wheel) from `https://download.pytorch.org/whl/cpu`, avoiding all multi-gigabyte NVIDIA CUDA 12 wheels (`cublas`, `cudnn`, `nccl`, `triton`).
- **OpenCV Deduplication:** Uninstalled transitive `opencv-python-4.11.0.86` pulled by `ultralytics-8.4.225` and installed headless `opencv-python-headless-5.1.0.95` cleanly alongside `numpy-1.26.4`.
- **Unused Package Pruning:** Removed `scikit-learn>=1.5.0` from `backend/requirements.txt` (retained in `ml/requirements.txt` for training/evaluation scripts). Retained `requests` because `ultralytics` depends on it transitively.

---

## 4. Pre-Build Host Validation Results (Phase B)

Executed cleanly prior to running the Docker build:
- **Dependency & Package Imports:** `IMPORTS_OK: 2.3.1+cpu 0.18.1+cpu 8.4.146 5.0.0` (including `from ml.training.models import build_model`).
- **Compose Config Validation:** `docker compose -f docker-compose.production.yml config --quiet` exited `0` (`DOCKER_COMPOSE_CONFIG_VALID`, noting benign `version` field warning).
- **Full-Stack Verification Suite (`scripts/verify_phase9_full_stack.py`):** **11/11 PASS** (Health, Detector Info, Calibration calculation & persistence, `POST /api/analyze`, Uncalibrated/Calibrated `POST /api/detect-particles`, Session retrieval, Human Review & AI immutability, Manual particle API, History, Dashboard statistics).

---

## 5. Controlled Backend Build Metrics (Phase C)

Executed:
1. `docker builder prune -f` (exited `0`, `Total: 0B` stale cache reclaimed under default filter).
2. `docker compose -f docker-compose.production.yml build --progress=plain backend`

### Exact Build Stage Durations

| Build Stage | Description | Duration |
| :--- | :--- | :---: |
| `#1 – #5` | Load build definition, `.dockerignore`, and transfer context (`72.70 kB`) | **`0.3 s`** |
| `#6` | Base image `python:3.10-slim` (cached) | **`0.0 s`** |
| `#7` | `apt-get update && apt-get install` (`libglib2.0-0`, `libgl1`, `curl`) | **`23.6 s`** |
| `#8 – #10` | `WORKDIR`, create mount dirs, `COPY backend/requirements.txt` | **`0.4 s`** |
| `#11` | CPU PyTorch + FastAPI + Ultralytics + OpenCV headless deduplication (`1.48 GB` layer) | **`110.8 s`** |
| `#12 – #15` | `COPY` restricted backend/ML inference files (`~184 kB` total layers) | **`0.3 s`** |
| `#16` | `exporting layers` (`39.2 s`) + `unpacking image` (`8.9 s`) | **`48.3 s`** |
| **Total Wall-Clock Build** | Complete backend build & image export | **`184.68 s` (`3.08 min`)** |

### Resulting Backend Image Size & Layers
- **`microscan-ai-backend:latest` (`3d538134bdbd`):**
  - **Content Size (Compressed):** **`536 MB`**
  - **Unpacked Disk Usage:** **`2.38 GB`**
  - **Largest Custom Layers:** Python packages (`1.48 GB`, down from `9.608 GB`), system `apt` libs (`229 MB`), Python base (`~185 MB`), copied application source (`< 185 kB` combined).

---

## 6. Container Runtime & Live Inference Verification

Verified directly inside a running `microscan-ai-backend:latest` container (`docker run --rm -i ...`) with read-only model/report mounts and live `uvicorn` server on port `8000`:

1. **PyTorch CPU Verification:**
   - Output: `TORCH: 2.3.1+cpu CUDA: False CV2: 5.1.0 NP: 1.26.4`
2. **Startup & Checkpoint Loading:**
   - `[MicroplasticPredictor] Successfully loaded EfficientNetB0 from /app/models/classifier/best_model.pt on cpu`
   - `[ParticleDetector] Successfully loaded YOLOv8s particle detector!` (loaded `/app/models/detector/phase7_yolov8s_champion.pt`)
3. **Live HTTP Endpoints Verified (`200 OK`):**
   - `GET /api/health`: `status='healthy'`, `classifier='loaded'`, `gradcam='available'`, `particle_detector='loaded'`, `detector_model='YOLOv8s'`, `model_name='EfficientNetB0'`.
   - `GET /api/detector-info`: `Ultralytics YOLOv8s (Small Detection Head, 11.13M params)` with `/app/models/detector/phase7_yolov8s_champion.pt`.
   - `POST /api/detect-particles?confidence_threshold=0.20` (`val_00008.jpg`): **`10` particles detected** (`Fragment: 9`, `Fiber: 1`) in **`363.21 ms`**.
   - `POST /api/analyze` (`val_00008.jpg`): **`Microplastic Present` (`conf: 0.5566`)** with Grad-CAM heatmap generated (`/static/results/bb1da699975e45a4bb8b1ea4d488633f_gradcam.png`).

---

## 7. Remaining Issues & Recommendations

1. **Pre-Optimization Build Cache Still Retained:** `docker builder prune -f` pruned `0B` because the previous `19.43 GB` BuildKit cache (including the orphaned `9.608 GB` layer) was within the default retention window; running `docker builder prune -af` when idle will reclaim that unused cache safely.
2. **`YOLO_CONFIG_DIR` Override Precedence:** `ml/inference/particle_detector.py` unconditionally sets `os.environ['YOLO_CONFIG_DIR'] = .../app/.ultralytics`, overriding `ENV YOLO_CONFIG_DIR=/tmp/.ultralytics` inside `Dockerfile.backend`. It succeeds inside the container (`200 OK`), though switching to `os.environ.setdefault(...)` in a future maintenance pass would make read-only container filesystems supported cleanly.
3. **Full Compose Up Smoke Test:** Both `microscan-ai-backend:latest` (`2.38 GB` disk usage / `536 MB` content) and `microscan-ai-frontend:latest` (`103 MB`) are now built; starting the full two-container stack (`docker compose -f docker-compose.production.yml up -d`) was not executed here because Phase C scoped strictly to the controlled backend build.
