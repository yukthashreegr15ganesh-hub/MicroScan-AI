# Phase 12C: Production Hardening and ARM64 Deployment Compatibility Report

**Project:** MicroScan AI  
**Target Cloud Platform:** Oracle Cloud Infrastructure (OCI) Always Free — `VM.Standard.A1.Flex` (2 OCPUs ARM64, 12 GB RAM)  
**Scope:** ARM64 container verification, API authentication & rate-limiting hardening, reverse proxy HTTPS configuration, backup & storage retention automation  
**Exclusions Observed:** No cloud resources provisioned, no paid services activated, no GitHub push performed, zero modifications to frozen trained `.pt` weights.

---

## 1. Executive Summary

MicroScan AI's Docker stack and FastAPI/React application have been hardened for public production deployment and verified end-to-end on both **Linux ARM64 (`aarch64`)** (via Docker Desktop QEMU emulation) and **Linux x86\_64 (`amd64`)**.

All three frozen production checkpoints—YOLOv8s champion, YOLOv8n fallback, and EfficientNet-B0 classifier—plus Grad-CAM explainability load and run cleanly on `linux/arm64` inside a non-root (`UID 10001`) container with zero weight modification.

---

## 2. ARM64 Compatibility Verification

### 2.1 PyTorch & Inference Dependency Strategy

An audit of `https://download.pytorch.org/whl/cpu` confirmed how the official CPU index resolves `torch==2.3.1` and `torchvision==0.18.1` across both architectures:

| Package | `linux/amd64` (x86\_64) | `linux/arm64` (OCI Ampere A1 / `aarch64`) |
|---|---|---|
| `torch` | `2.3.1+cpu` | `2.3.1` (`manylinux_2_17_aarch64`) |
| `torchvision` | `0.18.1+cpu` | `0.18.1` (`linux_aarch64`) |
| `numpy` | `1.26.4` (`<2.0.0`) | `1.26.4` (`<2.0.0`) |
| `opencv-python-headless` | `5.1.0` | `5.1.0` |
| `ultralytics` | `8.4.225` | `8.4.225` |

Because PyPI/CPU-index ARM64 wheels use `2.3.1` rather than the `+cpu` local version tag, [Dockerfile.backend](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/Dockerfile.backend) pins `torch==2.3.1` and `torchvision==0.18.1` against `--index-url https://download.pytorch.org/whl/cpu` without hardcoding `+cpu`. Verified results:
- **`linux/arm64` build & runtime:** `aarch64`, `uid=10001`, `torch 2.3.1`, `torchvision 0.18.1`, `numpy 1.26.4`, `cv2 5.1.0`, `ultralytics 8.4.225` (`410 MB` reported image size).
- **`linux/amd64` build & runtime preserved:** `x86_64`, `uid=10001`, `torch 2.3.1+cpu`, `torchvision 0.18.1+cpu`, `numpy 1.26.4`, `cv2 5.1.0`.
- **Frontend ARM64 image:** `microscan-ai-frontend` (`node:20-alpine` builder + `nginx:alpine`) built cleanly for `linux/arm64` (`102 MB`) and passed `nginx -t` on `aarch64`.

### 2.2 Live ARM64 Container Execution Results (`val_00008.jpg`)

Executed inside `microscan-ai-backend:arm64-test` (`--platform linux/arm64`, `uid=10001`, `YOLO_CONFIG_DIR=/tmp/.ultralytics`, `MPLCONFIGDIR=/tmp/.matplotlib`):

| Check | Result | Observed Details |
|---|---|---|
| Non-root execution | PASS | `arch=aarch64`, `uid=10001`, `gid=10001`, `YOLO_CONFIG_DIR=/tmp/.ultralytics` writable |
| PyTorch tensor ops | PASS | `torch.relu(torch.randn(4, 16) @ torch.randn(16, 8))` -> `(4, 8)` (`cuda_available=False`) |
| EfficientNet-B0 load & inference | PASS | Loaded in `2.31s`; predicted `Microplastic Present` (`conf=0.5566`, `12.0591s` under QEMU) |
| Grad-CAM overlay | PASS | Initialized `GradCAMExplainer`; generated RGB overlay (`6,558,188 bytes`, class `1`) |
| YOLOv8s champion load & inference | PASS | Loaded in `1.29s`; detected `10` particles (`Fragment=9`, `Fiber=1`), `28,294.57 ms` under QEMU |
| YOLOv8n fallback load & inference | PASS | Loaded in `0.52s`; detected `15` particles (`Fragment=13`, `Fiber=2`), `11,535.88 ms` under QEMU |
| ARM64 Uvicorn + Security | PASS | `GET /api/health` -> `200` (`auth_required=true`); `GET /docs` -> `404`; unauth `POST /api/analyze` -> `401` |

> **Note on timings:** All ARM64 execution timings above were measured under Windows Docker Desktop QEMU user-mode emulation, which incurs substantial binary translation overhead. Native OCI `VM.Standard.A1.Flex` Ampere Altra cores will execute substantially faster.

### 2.3 Frozen Model Checkpoints Verified Unchanged

| Checkpoint | Purpose | Observed SHA256 |
|---|---|---|
| `models/particle_detector/phase7_yolov8s_champion.pt` | YOLOv8s champion detector | `F831C5AB793A540F804D572A7CBC558C980F150987E14D9EA6135E69AE686147` |
| `models/particle_detector/phase2_5_best.pt` | YOLOv8n fallback detector | `3AEE5C508D2356EC8FB504C9F4DA33E94DCA9A664F3047597B9B88C9CFB58CD1` |
| `ml/saved_models/best_model.pt` | EfficientNet-B0 classifier | `2D114C261F9EC8AA8110E18B9BCADB1663B208BC152A88E9571C8EEA33F0E3F1` |

---

## 3. Production Security Hardening

| Hardening Control | Implementation | File(s) |
|---|---|---|
| **Token auth on mutating endpoints** | Constant-time `hmac.compare_digest` check via `verify_write_access` (`X-API-Key` or `Authorization: Bearer`) protecting `POST /api/analyze`, `POST /api/detect-particles`, `POST /api/calibration/profiles`, `POST /api/detections/{session_id}/review`, and `POST /api/detections/{session_id}/manual-particle`. Fail-closed `503` when `REQUIRE_API_AUTH=true` with unset `API_AUTH_TOKEN`; preserves unauthenticated local dev when disabled. | [security.py](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/backend/app/security.py), [api.py](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/backend/app/routes/api.py), [api.js](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/frontend/src/services/api.js), [Navbar.jsx](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/frontend/src/components/Navbar.jsx) |
| **Nginx rate limiting** | Added `inference_limit` (`10r/m`, `burst=3 nodelay`) on `/api/analyze` & `/api/detect-particles`, `api_limit` (`60r/m`, `burst=20 nodelay`) on `/api/`, `limit_req_status 429`, `real_ip_header X-Forwarded-For`, and `50M` max body size. | [nginx.conf](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/frontend/nginx.conf) |
| **Close public port 8000** | Bound backend port to `"127.0.0.1:8000:8000"` in production Compose so external traffic enters only through Nginx/Caddy. | [docker-compose.production.yml](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/docker-compose.production.yml) |
| **Security headers & server hiding** | Enabled `server_tokens off`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Content-Security-Policy` in Nginx; HSTS + header hardening in Caddy. | [nginx.conf](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/frontend/nginx.conf), [Caddyfile](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/deploy/Caddyfile) |
| **Production CORS & docs lock** | Rejected `*` fallback when `APP_ENV=production` (`["http://localhost", "http://127.0.0.1"]` safe default), restricted methods/headers, and added `DISABLE_PUBLIC_DOCS` flag disabling `/docs`, `/redoc`, `/openapi.json`. | [main.py](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/backend/app/main.py) |
| **Non-root container user** | Created `microscan` (`UID/GID 10001`), set `YOLO_CONFIG_DIR=/tmp/.ultralytics` and `MPLCONFIGDIR=/tmp/.matplotlib`, updated `ml/inference/particle_detector.py` to use `os.environ.setdefault(...)`, pinned `--workers 1`. | [Dockerfile.backend](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/Dockerfile.backend), [particle_detector.py](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/ml/inference/particle_detector.py) |
| **Storage retention cleanup** | Added dry-run-capable age-based cleanup utility (`RESULTS_RETENTION_DAYS=30`) included cleanly inside `/app/scripts/cleanup_storage.py`. | [cleanup_storage.py](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/scripts/cleanup_storage.py), [.dockerignore](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/.dockerignore) |

---

## 4. HTTPS Reverse Proxy, Backup & Recovery Readiness

1. **HTTPS Overlay ([docker-compose.https.yml](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/docker-compose.https.yml) & [deploy/Caddyfile](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/deploy/Caddyfile)):**
   - Configurable `{$DOMAIN_NAME:localhost}` placeholder (requires setting real DNS domain in `.env` at cloud provisioning time).
   - Automatic Let's Encrypt TLS, HTTP->HTTPS redirect, `50MB` `request_body` cap, HSTS/security headers, persistent `microscan_caddy_data` & `microscan_caddy_config` volumes, and resets direct `frontend` host port `80` so Caddy terminates ports `80`/`443` cleanly.
   - Validated via `caddy:2.8-alpine` (`caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile` -> `Valid configuration`) and `docker compose -f docker-compose.production.yml -f docker-compose.https.yml config --quiet`.
2. **SQLite Backup & Disaster Recovery ([deploy/backup_sqlite.sh](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/deploy/backup_sqlite.sh) & [deploy/RECOVERY.md](file:///C:/Users/Admin/.gemini/antigravity/scratch/MicroScan-AI/deploy/RECOVERY.md)):**
   - Lock-consistent `sqlite3.Connection.backup()` snapshot + `PRAGMA integrity_check` verification + SHA256 manifest + optional `results`/`uploads` archive + 14-day rotation.
   - Compose `restart: unless-stopped`, log rotation (`json-file`, `10m` x `5` / `3`), and upgrade guidance for migrating legacy `root`-owned persistent named volumes to `10001:10001`.

---

## 5. Verification Summary

| Suite / Check | Outcome | Observed Coverage |
|---|---|---|
| `python scripts/test_production_hardening.py` | PASS (`6/6`) | `401` on all 5 write endpoints without token, `X-API-Key` + `Bearer` pass, `503` fail-closed mode, `/api/health` `auth_required`, production CORS non-wildcard, `cleanup_storage.py` retention pruning |
| `python scripts/test_summary_counters.py` | PASS (`7/7`) | Detection counter aggregation & calibration isolation |
| `python scripts/test_particle_detector_api.py` | PASS (`16/16`) | Detector, classifier, Grad-CAM, calibration, validation & history regressions |
| `python scripts/test_phase5_scientific_integrity.py` | PASS (`12/12`) | Scientific integrity, calibration profiles & human review immutability |
| `python scripts/test_application_reliability.py` | PASS (`8/8`) | Fault tolerance, invalid MIME/bounds, stress & DB immutability |
| `python scripts/verify_phase9_full_stack.py` | PASS (`11/11`) | Full-stack FastAPI endpoint integration suite |
| `npm run build` (`frontend/`) | PASS | Production Vite bundle compiled (`3.42s`) with auth interceptor & Navbar Lab Key toggle |
| `docker compose ... config --quiet` | PASS | Base production & HTTPS Caddy Compose overlays validated |
| `caddy validate` (`caddy:2.8-alpine`) | PASS | Caddyfile syntax & automatic HTTP->HTTPS redirect verified |
| `docker build --platform linux/arm64` (`backend` & `frontend`) | PASS | Full ARM64 image builds + `nginx -t` + live `aarch64` inference & Uvicorn security verified |
| `docker build --platform linux/amd64` (`backend`) | PASS | x86\_64 build preserved (`torch 2.3.1+cpu`, `uid 10001`) |

---

## 6. Remaining Pre-Provisioning Checklist (User Actions Later)

1. Provision OCI `VM.Standard.A1.Flex` (2 OCPUs, 12 GB RAM, 50+ GB block volume) and open ingress TCP `80` and `443` only (plus `22` restricted to your admin IP).
2. Configure DNS `A` record pointing `DOMAIN_NAME` to the VM public IP, copy `.env.example` to `.env`, and set strong `API_AUTH_TOKEN`, `ALLOWED_ORIGINS`, and `DOMAIN_NAME`.
3. When upgrading any pre-existing host Docker volumes written as `root`, run a one-time `chown -R 10001:10001` on `microscan_persistent_database`, `microscan_persistent_results`, and `microscan_persistent_uploads`.
4. Note: Existing running local desktop containers (`microscan-backend`, `microscan-frontend`) were left undisturbed during hardening verification; rebuild them locally whenever you want the hardened configuration active on Docker Desktop.
