# MicroScan AI — Docker Build Performance Audit Report

**Project Directory:** `C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI`  
**Audit Date:** December 2, 2026  
**Host Environment:** Docker Desktop `4.90.0` | Docker Engine `29.7.2` | `C:` `61.16 GB` free | `D:` `108.41 GB` free  
**Problem Investigated:** Backend Docker image (`microscan-backend`) stalled for several hours at the `exporting layers` stage.

---

## 1. Executive Root Cause Summary

An empirical inspection of Docker BuildKit disk usage (`docker builder du`), `.dockerignore`, `Dockerfile.backend`, `docker-compose.production.yml`, `backend/requirements.txt`, and `ml/requirements.txt` identified **three primary bottlenecks** causing the multi-hour `exporting layers` hang:

1. **9.608 GB PyTorch + NVIDIA CUDA Layer Bloat (Critical Root Cause):**  
   `backend/requirements.txt` specifies `torch>=2.3.0`, `torchvision>=0.18.0`, and `ultralytics>=8.2.0` **without a PyTorch CPU wheel index**. When `Dockerfile.backend` executes `pip install` inside `python:3.10-slim` (Linux `x86_64`), standard PyPI installs full CUDA 12 GPU wheels and NVIDIA binary libraries (`nvidia-cublas`, `cudnn`, `cufft`, `cusolver`, `cusparse`, `nccl`, `nvjitlink`, `triton`), inflating the single `pip` BuildKit cache layer (`jfyhgmkuzcx9635y2ybafxtpi`) to **`9.608 GB`**—even though the backend runs CPU inference in container deployment (`DETECTOR_DEVICE=cpu`). Exporting and committing a single `9.61 GB` WSL2 image layer stalls Docker Desktop I/O for hours.
2. **Oversized Build Context (`234.01 MB`, `7,585` Files):**  
   `.dockerignore` currently excludes root `node_modules/` and `__pycache__/`, but **fails to use recursive patterns** (`**/node_modules`, `**/__pycache__`), and **fails to exclude `ml/saved_models/` (`142.46 MB` of `.pt` weights)**, `scripts/`, `docs/`, and `frontend/`. As a result, BuildKit transfers `7,585` files totaling **`234.01 MB`** (`245,373,968` bytes), and `COPY ml /app/ml` bakes **`142.46 MB` of unused experiment checkpoints** (`ml/saved_models/experiments/*.pt`) directly into the image despite `./ml/saved_models` already being mounted read-only at runtime.
3. **Duplicate & Unused Python Dependencies (`~250–300 MB` Excess):**  
   `ultralytics>=8.2.0` automatically pulls `opencv-python` (full GUI wheel), duplicating `opencv-python-headless` already declared in `backend/requirements.txt`. Additionally, `scikit-learn>=1.5.0` is listed in `backend/requirements.txt` despite having **zero imports** across `backend/app/` and `ml/inference/`.

Meanwhile, the frontend container (`microscan-ai-frontend:latest`, ID `098d41e3080a`) already built cleanly at **`103 MB`** using `node:20-alpine` -> `nginx:alpine`.

---

## 2. Docker Environment & Build Cache Inspection

Measured via `docker system df`, `docker images`, and `docker builder du` (read-only audit; no rebuild started):

- **Total Docker Images:** `11` images (`12.77 GB`)
  - `python:3.10-slim` (`e508a34e5491`): **`185 MB`** (cached)
  - `microscan-ai-frontend:latest` (`098d41e3080a`): **`103 MB`** (ready)
  - `microscan-backend`: **Not present** in `docker images` (aborted prior to image export completion)
- **Docker Build Cache (`docker builder du`):** `62` objects totaling **`19.43 GB` (`19.43 GB` reclaimable)**
  - Largest cached layer (`jfyhgmkuzcx9635y2ybafxtpi`): **`9.608 GB`** (stalled `pip install` CUDA PyTorch + dependencies layer)
  - Context / ML copy artifact (`obiq4newz8a1osijkwwl404q1`): **`740.1 MB`**

---

## 3. Build Context Size & Largest Included Files

Simulating Docker's exact `.dockerignore` exclusion behavior over the root build context (`.`) yields:

- **Current Build Context File Count:** **`7,585` files**
- **Current Build Context Size:** **`234.01 MB`** (`245,373,968` bytes)
- **Minimal Actually Required Backend Files (`backend/app/`, `backend/requirements.txt`, `ml/inference/`, `ml/training/models.py`, `ml/training/__init__.py`, `Dockerfile.backend`):** **`12` files — `71.07 KB` (`72,772` bytes)**

### Top 15 Largest Files Currently Entering the Docker Build Context

| Size | File Path Entering Context | Should Be Included? | Reason |
| :---: | :--- | :---: | :--- |
| **42.71 MB** | `ml/saved_models/experiments/resnet18_checkpoint.pt` | **No** | Experimental checkpoint; unused at inference time |
| **42.71 MB** | `ml/saved_models/experiments/resnet18_expanded.pt` | **No** | Experimental checkpoint; unused at inference time |
| **15.57 MB** | `ml/saved_models/experiments/efficientnetb0_checkpoint.pt` | **No** | Experimental checkpoint; unused at inference time |
| **15.57 MB** | `ml/saved_models/experiments/efficientnetb0_expanded.pt` | **No** | Experimental checkpoint; unused at inference time |
| **15.56 MB** | `ml/saved_models/best_model.pt` | **No** | Mounted read-only at runtime (`./ml/saved_models:/app/models/classifier:ro`) |
| **10.13 MB** | `frontend/node_modules/@esbuild/win32-x64/esbuild.exe` | **No** | Windows binary inside un-ignored `frontend/node_modules/` |
| **8.72 MB** | `ml/saved_models/experiments/mobilenetv2_checkpoint.pt` | **No** | Experimental checkpoint; unused at inference time |
| **4.70 MB** | `frontend/node_modules/lucide-react/dist/umd/lucide-react.js.map` | **No** | Frontend JS source map |
| **4.60 MB** | `frontend/node_modules/lucide-react/dist/cjs/lucide-react.js.map` | **No** | Frontend JS source map |
| **4.29 MB** | `frontend/node_modules/tailwindcss/peers/index.js` | **No** | Frontend Tailwind build tooling |
| **3.79 MB** | `frontend/node_modules/lucide-react/dist/umd/lucide-react.min.js.map` | **No** | Frontend JS source map |
| **2.81 MB** | `frontend/node_modules/.vite/deps/lucide-react.js.map` | **No** | Local Vite cache |
| **2.61 MB** | `frontend/node_modules/@rollup/rollup-win32-x64-msvc/...` | **No** | Windows Rollup binary |
| **2.07 MB** | `frontend/node_modules/@rollup/rollup-win32-x64-gnu/...` | **No** | Windows Rollup binary |
| **1.97 MB** | `frontend/node_modules/lucide-react/dist/dynamic.d.ts` | **No** | TypeScript declarations |

### Breakdown of Unnecessary Data Entering Context
- `ml/saved_models/` (`experiments/` + `best_model.pt`): **`142.46 MB`**
- `frontend/node_modules/`, `frontend/dist/`, `frontend/`: **`~91.06 MB`** (`>7,300` Windows build files)
- `scripts/` + `docs/`: **`~0.36 MB`**
- Note: `.dockerignore` successfully excluded `ml/dataset/`, `data/`, `models/`, `reports/`, `runs/`, `backend/database/`, `backend/results/`, `backend/uploads/`, and `.ultralytics/` — **none** of the 2.85 GB EDAM-13 archive or raw datasets entered the context.

---

## 4. Dependency Analysis (`backend/requirements.txt` vs. `ml/requirements.txt`)

Static AST/import verification across `backend/app/**/*.py`, `ml/inference/*.py`, and `ml/training/models.py` confirmed exact runtime package usage:

### Actual Packages Imported by Backend Container Runtime
- **Web & DB:** `fastapi`, `uvicorn`, `pydantic`, `sqlalchemy`, `python-multipart`
- **Inference & Visualization:** `torch`, `torchvision`, `ultralytics`, `numpy`, `pillow`, `cv2` (`opencv-python-headless`), `matplotlib` (used exclusively in `ml/inference/gradcam.py` line 108 via `matplotlib.colormaps[colormap_name]`)

### Duplications & Unused Packages in `backend/requirements.txt`
1. **PyTorch CUDA Wheels (`~8.0+ GB` bloat):**  
   `torch>=2.3.0` and `torchvision>=0.18.0` install Linux NVIDIA CUDA 12 libraries by default unless `--index-url https://download.pytorch.org/whl/cpu` (or `--extra-index-url`) is used.
2. **OpenCV Dual Installation (`~100+ MB` bloat):**  
   `backend/requirements.txt` requests `opencv-python-headless>=4.8.0`, while `ultralytics>=8.2.0` enforces `opencv-python>=4.6.0` (GUI build), resulting in **both** packages installed side-by-side in `site-packages/cv2`. Note also `Dockerfile.backend` installs `libgl1` specifically for GUI OpenCV compatibility; pure `opencv-python-headless` removes the need for X11/GL dependencies if `ultralytics` dependencies are explicitly pinned or `opencv-python` is replaced.
3. **`scikit-learn>=1.5.0` (`~45–60 MB` bloat):**  
   **Unused** in `backend/app/` and `ml/inference/` (only used in offline evaluation scripts). Can be kept solely in `ml/requirements.txt`.
4. **`requests>=2.31.0` (`~2 MB`):**  
   Not directly imported in `backend/app/` or `ml/inference/` (already installed transiently by `ultralytics` if needed).
5. **Optional `matplotlib` Elimination (`~120 MB` savings):**  
   `matplotlib` is imported only once (`gradcam.py` for `"turbo"` colormap mapping). Switching that single call to `cv2.applyColorMap(..., cv2.COLORMAP_TURBO)` would remove `matplotlib`, `fonttools`, `kiwisolver`, `contourpy`, and `pyparsing`, saving another `~120 MB` without changing visual colormap behavior or metrics (kept optional if preserving `gradcam.py` unchanged).

---

## 5. Production Model & Persistence Verification

All three production checkpoints and runtime volume mounts in `docker-compose.production.yml` were verified against disk artifacts:

| Model / Storage Role | Host Path Verified | Exact Size & SHA-256 | Container Mount & Env Var |
| :--- | :--- | :---: | :--- |
| **YOLOv8s Champion** | `models/particle_detector/phase7_yolov8s_champion.pt` | `21.48 MB` (`F831C5AB793A540F804D572A7CBC558C980F150987E14D9EA6135E69AE686147`) | `./models/particle_detector:/app/models/detector:ro` (`DETECTOR_CHAMPION_PATH`) |
| **YOLOv8n Fallback** | `models/particle_detector/phase2_5_best.pt` | `5.95 MB` (`3AEE5C508D2356EC8FB504C9F4DA33E94DCA9A664F3047597B9B88C9CFB58CD1`) | `./models/particle_detector:/app/models/detector:ro` (`DETECTOR_FALLBACK_PATH`) |
| **EfficientNet-B0 Classifier** | `ml/saved_models/best_model.pt` | `15.56 MB` (`2D114C261F9EC8AA8110E18B9BCADB1663B208BC152A88E9571C8EEA33F0E3F1`) | `./ml/saved_models:/app/models/classifier:ro` (`CLASSIFIER_CHECKPOINT_PATH`) |
| **SQLite Persistence** | Named volume `microscan_persistent_database` | Persistent | `/app/data/microscan.db` (`DATABASE_URL`) |
| **Results / Overlays** | Named volume `microscan_persistent_results` | Persistent | `/app/results` (`RESULTS_STORAGE_DIR`) |
| **Raw Uploads** | Named volume `microscan_persistent_uploads` | Persistent | `/app/uploads` (`UPLOAD_STORAGE_DIR`) |
| **Benchmark Metadata** | `./reports` | Mounted read-only | `./reports:/app/reports:ro` (for `/api/detector-info`) |

---

## 6. Proposed Optimizations (Do Not Rebuild Until Approved)

### 6.1 Fix Root `.dockerignore` (Reduces Context `234.01 MB -> 71.07 KB`)
Update root `.dockerignore` (and add `frontend/.dockerignore` excluding `node_modules/` and `dist/` for standalone frontend builds):

```gitignore
.git
.gitignore
**/__pycache__
**/*.pyc
**/*.pyo
.env
.env.*
**/venv
**/env
**/node_modules
**/dist
**/.vite
data/
runs/
notebooks/
scripts/
docs/
frontend/
backend/database/
backend/results/
backend/uploads/
ml/dataset/
ml/saved_models/
ml/preprocessing/
ml/evaluation/
models/
reports/
.ultralytics/
*.pt
*.pth
```

### 6.2 Split Inference-Only CPU Requirements (`backend/requirements.docker.txt` or `--index-url`)
Use **CPU-only PyTorch wheels** (`torch==2.3.1+cpu`, `torchvision==0.18.1+cpu`) in Docker since `Dockerfile.backend` runs CPU inference without an NVIDIA CUDA base runtime, and exclude `scikit-learn` (`ml/requirements.txt` retains full GPU/research training specs):

```dockerfile
# Stage / step 1: Install CPU-only PyTorch & TorchVision first (~550 MB unpacked vs ~8+ GB CUDA)
RUN pip install --no-cache-dir \
    torch==2.3.1 torchvision==0.18.1 \
    --index-url https://download.pytorch.org/whl/cpu

# Stage / step 2: Install Ultralytics without pulling redundant CUDA torch or GUI opencv-python
RUN pip install --no-cache-dir \
    fastapi>=0.115.0 \
    "uvicorn[standard]>=0.34.0" \
    pydantic>=2.10.0 \
    sqlalchemy>=2.0.0 \
    "numpy<2.0.0" \
    pillow>=11.0.0 \
    python-multipart>=0.0.20 \
    matplotlib>=3.9.0 \
    opencv-python-headless>=4.8.0 \
    ultralytics>=8.2.0 --extra-index-url https://download.pytorch.org/whl/cpu && \
    pip uninstall -y opencv-python || true && \
    pip install --no-cache-dir --force-reinstall opencv-python-headless>=4.8.0
```
*(Cleaner alternative: put these two explicit `pip` stages in `Dockerfile.backend` / `backend/requirements.docker.txt` while pruning `scikit-learn` from backend runtime.)*

### 6.3 Tighten `Dockerfile.backend` `COPY` Scope
Change `COPY ml /app/ml` to copy **only** the minimal inference modules required by FastAPI:

```dockerfile
COPY backend/app /app/backend/app
COPY ml/inference /app/ml/inference
COPY ml/training/__init__.py /app/ml/training/__init__.py
COPY ml/training/models.py /app/ml/training/models.py
```
*(Or keep `.dockerignore` excluding non-inference `ml/` directories so `COPY ml /app/ml` copies only those exact files cleanly.)*

### 6.4 Reclaim Stale Build Cache Before Rebuilding
Running `docker builder prune -f` prior to rebuilding frees the **`19.43 GB`** stale BuildKit cache (including the orphaned `9.608 GB` CUDA layer) without deleting any existing containers or tagged images.

---

## 7. Expected Size & Build Performance Impact

| Metric | Current Baseline | Proposed Optimized Target | Improvement |
| :--- | :---: | :---: | :---: |
| **Backend Build Context** | `234.01 MB` (`7,585` files) | **`71.07 KB` (`12` files)** | **-99.97% (`3,372x` smaller)** |
| **Unpacked Python Layer** | **`9.608 GB`** (CUDA PyTorch + dup OpenCV + sklearn) | **`~1.15 – 1.45 GB`** (CPU PyTorch + Ultralytics) | **~85% reduction** |
| **Final `microscan-backend` Image** | Stalled > several hrs (`~10.5+ GB` est.) | **`~1.35 – 1.65 GB`** | **Fast export (~1–3 min)** |
| **`microscan-frontend` Image** | `103 MB` (already built) | `103 MB` (unchanged; faster context with `frontend/.dockerignore`) | Ready |

---

## 8. Remaining Risks & Caveats

1. **Ultralytics Dependency Re-Installation of `opencv-python`:**  
   Installing `ultralytics>=8.2.0` from PyPI automatically lists `opencv-python` as a mandatory dependency unless `--no-deps` is used with manually pinned lightweight sub-dependencies (`pyyaml`, `requests`, `scipy`, `tqdm`, `psutil`, `py-cpuinfo`, `ultralytics-thop`), or `opencv-python` is uninstalled cleanly after `ultralytics` installs so `opencv-python-headless` remains intact (`cv2` import smoke test must be run after container build).
2. **CPU vs. GPU Container Choice:**  
   Switching container PyTorch to CPU-only wheels is ideal for standard Docker CPU hosts (latency `162.97 ms` @ 800 px for YOLOv8s). If future cloud deployment requires NVIDIA Container Toolkit (`nvidia-docker`) GPU inference inside Docker, a separate `Dockerfile.backend.gpu` using an `nvidia/cuda` base image should be maintained rather than shipping `9+ GB` CUDA wheels in the default image.
3. **Host `/api/samples` Static Directory:**  
   Because `ml/dataset/raw/` is excluded from the image and not mounted in `docker-compose.production.yml`, `GET /api/samples` inside the container returns `[]` cleanly while keeping file uploads completely functional. This avoids baking hundreds of MB of raw `.tif` images into production containers.
4. **No Docker Build Executed Yet:**  
   Per audit rules, all findings above were verified via read-only inspection and file-tree analysis; no containers have been rebuilt yet.
