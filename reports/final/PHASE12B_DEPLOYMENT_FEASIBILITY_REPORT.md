# PHASE 12B — PUBLIC CLOUD DEPLOYMENT FEASIBILITY & ARCHITECTURE REPORT

**Project:** MicroScan AI — AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning  
**Project Directory:** `C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI`  
**GitHub Repository:** https://github.com/yukthashreegr15ganesh-hub/MicroScan-AI  
**Model Release:** https://github.com/yukthashreegr15ganesh-hub/MicroScan-AI/releases/tag/v1.0.0  
**Audit Date:** December 2, 2026  
**Deployment Action Taken:** **Audit & Architecture Plan Only (No Cloud Services Activated)**

---

## 1. Executive Summary

Using real empirical memory, CPU, startup, and disk measurements gathered inside `microscan-ai-backend:latest` (`PyTorch 2.3.1+cpu` + `YOLOv8s` + `EfficientNet-B0` + `Grad-CAM`) and `microscan-ai-frontend:latest` (`Nginx` + `React`), this audit evaluates realistic low-cost public hosting options for MicroScan AI.

**Critical Finding:** Standard `512 MB` RAM free tiers (such as Render Free or Fly `512 MB`) **cannot run MicroScan AI** without crashing (`OOMKilled`). While idle container RSS stabilizes around **`291–382 MB`**, single-request inference rises to **`533–534 MB` RSS (`764–785 MB` container cgroup)** and four simultaneous inference requests spike container memory to **`1,198.5 MB` (`1.20 GB`) cgroup peak (`913.1 MB` Uvicorn RSS)**. Consequently, **minimum viable backend RAM is `2 GB` (`4 GB+` recommended for multi-user safety)**.

**Primary Recommendation:** Deploy the existing `docker-compose.production.yml` stack onto **Oracle Cloud Always Free (`VM.Standard.A1.Flex`: 2 OCPUs ARM64, 12 GB RAM, 50–200 GB Block Storage — `$0/month`)** behind **Caddy (automatic Let's Encrypt HTTPS)** with strict Nginx rate limiting and CORS origin pinning. If OCI Free Tier region capacity is unavailable, deploy identically onto a **`Hetzner Cloud CX22` VPS (`2 vCPU x86_64, 4 GB RAM, 40 GB NVMe — ~€5.39/mo` $\approx \$6/\text{mo}$)**.

---

## 2. Phase A — Measured Container Resource Profile (Empirical Benchmark)

All metrics below were measured directly inside running `microscan-ai-backend:latest` (`3d538134bdbd`) and `microscan-ai-frontend:latest` (`098d41e3080a`) containers using real $2592 \times 1944\,\text{px}$ stereomicroscopy imagery (`val_00008.jpg`, `1.51 MB`):

### 2.1 Startup & Model Load Timing

| Lifecycle Phase | Measured Duration | Details |
| :--- | :---: | :--- |
| **EfficientNet-B0 Model Load** | **`3.66 s`** | Loads `best_model.pt` (`15.56 MB`, `4.01M` params) on CPU |
| **YOLOv8s Champion Load** | **`1.44 s`** | Loads `phase7_yolov8s_champion.pt` (`21.48 MB`, `11.13M` params) on CPU |
| **Combined Model Load** | **`5.09 s`** | Sequential startup initialization |
| **Uvicorn App Boot (`/api/health` 200 OK)** | **`4.30 s`** | FastAPI + SQLAlchemy + model warmup |

### 2.2 Memory, CPU & Disk Utilization Profile

| Workload State | Uvicorn RSS | Container Cgroup Memory | CPU % Observed | Latency / Wall Time |
| :--- | :---: | :---: | :---: | :---: |
| **Idle Backend (`docker stats`, settled)** | — | **`290.8 MiB`** | `0.18%` | — |
| **Idle Frontend (`microscan-frontend`)** | — | **`12.96 MiB`** | `0.00%` | — |
| **Fresh Idle Backend (benchmark container)** | **`382.2 MB`** | **`595.3 MB`** | ~0% | — |
| **Single `POST /api/detect-particles` (`YOLOv8s`)** | **`533.4 MB`** | **`764.2 MB`** | **`540.7%`** (multi-core burst) | **`0.45 s`** |
| **Single `POST /api/analyze` (`EfficientNet + Grad-CAM`)** | **`533.8 MB`** | **`784.8 MB`** | **`123.9%`** | **`2.75 s`** |
| **4 Simultaneous Requests (`2× Detect + 2× Analyze`)** | **`913.1 MB` peak** | **`1,198.5 MB` (`1.20 GB`) HW Peak** | **`142.7%` avg** | **`5.71 s` total wall** |

### 2.3 Disk & Storage Growth Rate
- **Container Image Footprint:** Backend `2.38 GB` unpacked (`536 MB` compressed) + Frontend `103 MB` = **`2.48 GB`**
- **Mounted Model Checkpoints:** `42.99 MB` (`phase7_yolov8s_champion.pt` `21.48 MB` + `phase2_5_best.pt` `5.95 MB` + `best_model.pt` `15.56 MB`)
- **Generated Data Across 6 Test Requests (`val_00008.jpg`):** **`54.17 MB`** (`~9.0 MB` average per full pair due to converting high-res `.jpg` uploads into `7.77 MB` PNG previews + `6.56 MB` Grad-CAM PNGs).
  - At `100` uploaded microscopy scans/month: **`~0.9 GB – 1.5 GB/month`** upload/result disk growth. A minimum **`20–40 GB`** persistent disk (with periodic retention cleanup) is recommended.

---

## 3. Phase B — Production Deployment Requirements

| Component | Exact Technical Requirement |
| :--- | :--- |
| **Backend Container** | **Minimum `2 GB` RAM (`4 GB` recommended)**, `2+` vCPUs for PyTorch OpenMP inference (`540%` burst observed), Python 3.10 CPU container (`2.38 GB`). Single Uvicorn worker (`WORKERS=1`) recommended on `2–4 GB` hosts because multi-worker pre-forking duplicates `~530 MB` model weights per worker! |
| **Frontend Hosting** | Nginx `1.31` Alpine serving Vite bundle (`12.96 MiB` RAM), reverse-proxying `/api/` and `/static/` to backend, `client_max_body_size 50M`. |
| **Persistent Database** | Local block volume `/app/data/microscan.db` (SQLite works reliably on single-node block storage; **incompatible with stateless serverless / GCS FUSE / multi-instance horizontal scaling** without migrating to PostgreSQL). |
| **Persistent Uploads & Results** | Persistent named volumes `/app/uploads` and `/app/results` (`~15–40 GB` capacity). |
| **Model Download Strategy** | Automated hydration via GitHub Release `v1.0.0` + `SHA256SUMS.txt` verification (`models/particle_detector/` and `ml/saved_models/`) mounted `:ro`. |
| **HTTPS / TLS** | Automatic Let's Encrypt TLS termination (port `443` $\to$ internal Nginx/FastAPI) via Caddy or Certbot+Nginx; strict HSTS and `X-Forwarded-Proto`. |
| **CORS** | Set `ALLOWED_ORIGINS=https://<your-domain>` (never wildcard `*` with `allow_credentials=True`). |
| **Environment Variables** | `APP_ENV=production`, `DATABASE_URL`, `RESULTS_STORAGE_DIR`, `UPLOAD_STORAGE_DIR`, `DETECTOR_CHAMPION_PATH`, `DETECTOR_FALLBACK_PATH`, `CLASSIFIER_CHECKPOINT_PATH`, `ALLOWED_ORIGINS`, `DETECTOR_DEVICE=cpu`, `CLASSIFIER_DEVICE=cpu`. |
| **Health Checks** | HTTP probe `/api/health` (`30s` interval, `10s` timeout, `3` retries, `start_period: 20s` for `5.09s` model loading). |
| **Logging & Backups** | Container log rotation (`max-size: "10m", max-file: "5"`); daily cron `sqlite3 .backup` + tar of `/app/uploads` & `/app/results` (or block volume snapshots). |

---

## 4. Phase C — Low-Cost Cloud Hosting Comparison

Evaluated against verified 2025–2026 provider limits and MicroScan AI's measured **`1.20 GB` concurrent RAM peak** and **SQLite + file persistence** requirements:

| Provider / Tier | Free Tier? | CPU & RAM | Persistent Storage | Docker Compose? | Idle Shutdown | Payment / Card Req | Est. Monthly Cost | Suitability for MicroScan AI |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **Oracle Cloud Always Free (`VM.Standard.A1.Flex`)** | **Yes** | **2 OCPU ARM64, 12 GB RAM** *(Note: AMD `E2.1.Micro` is 1 GB only)* | **200 GB Block Storage** (persistent ext4) | **Full native Docker Compose** | Active instances stay up; OCI may reclaim `<20%` avg 7-day idle VMs | Card required for identity verification (`$0` charged within limits) | **`$0 / mo`** | **Best Free Fit:** `12 GB` RAM easily covers bursts + block storage keeps SQLite & images intact *(requires ARM64 image rebuild on VM)*. |
| **Hetzner Cloud `CX22`** | No | **2 vCPU x86_64, 4 GB RAM** | **40 GB NVMe SSD** | **Full native Docker Compose** | None (always on) | Card / PayPal | **`~€5.39 / mo`** (`~$6/mo`) | **Best Low-Cost x86_64:** Zero ARM64 rebuild issues, always-on, `4 GB` RAM (`3.3x` peak), persistent NVMe. |
| **DigitalOcean Basic Droplet** | No | 1 vCPU x86_64, 2 GB RAM | 50 GB SSD | Full native Docker Compose | None | Card / PayPal | **`$12 / mo`** | **Good x86_64 Alternative:** `2 GB` fits `1.20 GB` peak cleanly with `1 GB` swap safety buffer. |
| **Google Cloud Run** | Partial (`180k vCPU-s`, `360k GiB-s`, `2M req`) | Configurable up to 8 vCPU / 32 GB RAM | **Stateless!** GCS FUSE breaks SQLite locking; needs Cloud SQL (`~$7–$15/mo`) | Single container (`compose` unsupported natively) | Scales to zero (`~5–10s` cold starts) | Billing account + card required | **`$0–$5`** stateless (`~$12–$20+` w/ DB) | **Not Recommended As-Is:** Requires refactoring SQLite $\to$ PostgreSQL + S3/GCS storage refactor. |
| **Render (`Free` / `Starter`)** | Free `512 MB` (`$0`) / Starter (`$7`) | **512 MB RAM**, 0.5 vCPU | **None on Free**; `$0.25/GB` paid | Single Docker container per service | **Free sleeps after 15m** (`~50s` wake) | Card required for paid / disks | `$0` (crashes) / **`$27.50 / mo`** (`Standard 2GB + 10GB disk`) | **Free/Starter FAIL (`OOMKilled`)** — viable only at `$25/mo` Standard (`2 GB`) + disk cost. |
| **Hugging Face Spaces (`CPU Basic`)** | **Yes** (Personal) | 2 vCPU, **16 GB RAM** | **Ephemeral** unless `$5/mo` persistent storage | Single Docker Space only | **Sleeps after ~48h idle** | Optional `$9/mo` PRO / `$5/mo` disk | **`$0 / mo`** (ephemeral) / `$5+/mo` | **Demo-only unless paying storage:** Good RAM (`16 GB`), weak persistent SQLite/nginx separation. |
| **Railway / Fly.io** | Trial / Minimal | Usage-billed (`$10/GB RAM + $20/vCPU` on Railway) | Paid Volumes | Dockerfile supported (`fly` uses Machines) | Fly stops idle machines | Card required | **`~$15–$30 / mo`** (`2 GB` active) | **More expensive than Hetzner `CX22` (`~$6/mo`)** for `2–4 GB` RAM containers. |

---

## 5. Phase D — Production Security Audit

Inspecting [main.py](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/backend/app/main.py), [api.py](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/backend/app/routes/api.py), [nginx.conf](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/frontend/nginx.conf), and [Dockerfile.backend](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/Dockerfile.backend) identified **strong baseline upload hygiene** alongside **6 required pre-public security hardenings**:

### Existing Controls Verified
- **Upload Validation (`api.py`):** Strict extension allow-list (`.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`), `0`-byte rejection (`HTTP 400`), `50 MB` payload cap (`api.py` & Nginx `client_max_body_size 50M`), genuine PIL/OpenCV image byte decoding (blocks disguised executables/PDFs).
- **SQLite & Weight Isolation:** Local `microscan.db` excluded from Git and Docker images; weights mounted `:ro`; `microscan.db` is stored in `/app/data` and never mounted on HTTP `/static/`.
- **UUID Filenames:** Uploaded images and overlays use 128-bit UUIDv4 hex filenames (`5818a4b4...`), preventing path traversal or sequential enumeration.

### Required Security Hardening Before Public Exposure
1. **Rate Limiting (Critical DoS Protection):** Currently **no rate limit** protects `/api/detect-particles` or `/api/analyze`. Because 4 concurrent uploads hit `1.20 GB` RAM and `540%` CPU, add Nginx `limit_req_zone` (e.g., `5 req/min` burst `3` per IP on `/api/detect-particles` & `/api/analyze`) plus `limit_conn` to prevent OOM floods.
2. **Authentication / Access Control for Mutating Routes:** Unauthenticated public visitors can currently submit scans, create `calibration_profiles`, and post `/review` or `/manual-particle` verdicts. For public hosting, protect write routes (`POST /api/*`) via API key, HTTP Basic Auth in Nginx/Caddy, or Cloudflare Zero Trust Access.
3. **Lock Down Host Port `8000` & Pin `ALLOWED_ORIGINS`:** Remove `"8000:8000"` public host binding in production (bind `127.0.0.1:8000:8000` or rely solely on internal Docker network `backend:8000` behind TLS Nginx/Caddy) and set `ALLOWED_ORIGINS=https://<your-domain>` instead of localhost/wildcard.
4. **Security Headers & `nosniff` on `/static/results/`:** Add `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and strict CSP headers in Nginx/Caddy.
5. **Disk Retention Policy & EXIF Scrubbing:** `~9 MB` per request pair fills disks quickly under public traffic; add a scheduled retention script pruning old results >30 days (or cap upload size to `20 MB` for public demos) and consider authentication before exposing `/static/results/` if sensitive field metadata applies.
6. **Non-Root Backend Container User:** Add a non-root user (`USER microscan`) in `Dockerfile.backend` and change `ml/inference/particle_detector.py` line 15 from `os.environ['YOLO_CONFIG_DIR'] = ...` to `os.environ.setdefault(...)` so `/tmp/.ultralytics` honors read-only permissions.

---

## 6. Phase E — Recommended Public Deployment Architecture

**Recommended Architecture:** **Single-Node Persistent Docker Compose Stack with Caddy HTTPS Proxy** deployed on **Oracle Cloud Always Free (`2 OCPU ARM64, 12 GB RAM, 50+ GB Block Volume — $0/mo`)** (Primary) or **Hetzner Cloud `CX22` (`2 vCPU x86_64, 4 GB RAM, 40 GB NVMe — ~€5.39/mo`)** (Zero-Friction x86_64 Fallback).

```text
Internet Client (HTTPS :443)
        │
        ▼
[Caddy / Nginx TLS Reverse Proxy]  <-- Auto Let's Encrypt HTTPS, Security Headers, Rate Limit (5 req/min)
        │
        ├──► /           ──► [microscan-frontend (Nginx Alpine, 13 MB RAM)]
        └──► /api/, /static/
                         ──► [microscan-backend (FastAPI + PyTorch CPU + YOLOv8s + EfficientNet-B0)]
                             (1 Uvicorn Worker, ~380 MB idle / ~1.2 GB 4x peak, internal net only)
                                  ├── /app/data/microscan.db      (Persistent Block Volume)
                                  ├── /app/uploads/               (Persistent Block Volume)
                                  ├── /app/results/               (Persistent Block Volume)
                                  └── /app/models/*               (:ro from Release v1.0.0 w/ SHA-256 check)
```

### Exact Deployment Steps (When Ready to Provision)
1. **Provision VM & Firewall:** Launch Ubuntu 24.04 LTS VM (`OCI A1.Flex 2 OCPU / 12 GB` or `Hetzner CX22 2 vCPU / 4 GB`), open TCP ports **`22`, `80`, `443` only** (keep `8000` closed publicly), and add a `2 GB` swapfile (`fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile`) as OOM safety headroom.
2. **Install Docker Engine & Compose Plugin:** Install official Docker (`apt install docker-ce docker-compose-plugin`) and Git.
3. **Clone Repo & Download Verified `v1.0.0` Weights:**
   ```bash
   git clone https://github.com/yukthashreegr15ganesh-hub/MicroScan-AI.git
   cd MicroScan-AI
   mkdir -p models/particle_detector ml/saved_models
   BASE="https://github.com/yukthashreegr15ganesh-hub/MicroScan-AI/releases/download/v1.0.0"
   curl -fsSL "$BASE/phase7_yolov8s_champion.pt" -o models/particle_detector/phase7_yolov8s_champion.pt
   curl -fsSL "$BASE/phase2_5_best.pt" -o models/particle_detector/phase2_5_best.pt
   curl -fsSL "$BASE/best_model.pt" -o ml/saved_models/best_model.pt
   curl -fsSL "$BASE/SHA256SUMS.txt" -o release/v1.0.0/SHA256SUMS.txt
   (cd models/particle_detector && sha256sum -c <(grep -E "phase7|phase2_5" ../../release/v1.0.0/SHA256SUMS.txt))
   (cd ml/saved_models && sha256sum -c <(grep "best_model" ../../release/v1.0.0/SHA256SUMS.txt))
   ```
4. **Configure Production Environment & Hardening:**
   - Copy `.env.example` to `.env`, set `ALLOWED_ORIGINS=https://<your-domain>`, bind backend internally (`127.0.0.1:8000:8000` or internal network only), enable Nginx rate-limiting + security headers, and configure Caddy on `:80/:443` with your domain's DNS A-record pointing to the VM's public IP.
5. **Build & Start Production Stack:**
   - Run `docker compose -f docker-compose.production.yml up --build -d` (rebuilds natively for ARM64 on OCI or x86_64 on Hetzner in ~3 minutes).
6. **Verify Public HTTPS & Enable Backups:**
   - Confirm `https://<your-domain>/api/health` returns `200 OK` and schedule a daily cron job (`sqlite3` backup + volume snapshot).

---

## 7. Remaining Risks & Pre-Deployment Decisions

| Risk | Severity | Mitigation |
| :--- | :---: | :--- |
| **OCI ARM64 Capacity & Idle Reclamation** | Medium | Free A1 capacity can be scarce in popular regions (switch to Pay-As-You-Go staying in Free limits, or use Hetzner `CX22` ~€5.39/mo). Note ARM64 requires native container build on VM (`torch==2.3.1` CPU ARM64 compatibility test needed during first VM boot). |
| **Concurrent Inference Memory Spikes** | Medium | Keep `WORKERS=1` in Uvicorn (`~530 MB` per worker), add `2 GB` swap + `4 GB`–`12 GB` RAM host, and limit concurrent uploads in Nginx (`limit_req`). |
| **Unbounded `/app/results` Disk Growth** | Medium | `~9 MB` generated per full scan pair; enforce `20 MB` demo upload cap or cron cleanup of old files >30 days. |
| **Unauthenticated Public Write Endpoints** | High (if public) | Gate `/api/detect-particles`, `/api/analyze`, `/review`, and `/calibration/profiles` behind API key / Basic Auth / Cloudflare Access before sharing URL broadly. |
| **External Scientific Validation Pending** | Scope | Maintain visible scientific disclaimers across UI (`YOLOv8s` external multi-center validation pending; no polymer chemistry without FTIR/Raman). |
