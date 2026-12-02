# PHASE 12A.2 — PUBLIC MODEL DOWNLOAD WORKFLOW VERIFICATION REPORT

**Project:** MicroScan AI — AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning  
**Project Directory:** `C:\Users\Admin\.gemini\antigravity\scratch\MicroScan-AI`  
**GitHub Repository:** https://github.com/yukthashreegr15ganesh-hub/MicroScan-AI  
**Verified Release:** https://github.com/yukthashreegr15ganesh-hub/MicroScan-AI/releases/tag/v1.0.0  
**Verification Date:** December 2, 2026  
**Overall Result:** **PASS (10/10 Tasks Verified End-to-End)**

---

## 1. Public Release Asset Accessibility (Tasks 1 & 2)

Checked public HTTP accessibility via `HEAD` and `GET` requests against `https://github.com/yukthashreegr15ganesh-hub/MicroScan-AI/releases/download/v1.0.0/...`:

| Release Asset | Public URL Status | Content-Length | Verified Matches |
| :--- | :---: | :---: | :---: |
| `phase7_yolov8s_champion.pt` | **HTTP `200 OK`** | `22,526,691` bytes (`21.48 MB`) | Exact match |
| `phase2_5_best.pt` | **HTTP `200 OK`** | `6,234,083` bytes (`5.95 MB`) | Exact match |
| `best_model.pt` | **HTTP `200 OK`** | `16,319,590` bytes (`15.56 MB`) | Exact match |
| `SHA256SUMS.txt` | **HTTP `200 OK`** | `256` bytes | Exact match |

### Decoded Public `SHA256SUMS.txt` Content
```text
F831C5AB793A540F804D572A7CBC558C980F150987E14D9EA6135E69AE686147 *phase7_yolov8s_champion.pt
3AEE5C508D2356EC8FB504C9F4DA33E94DCA9A664F3047597B9B88C9CFB58CD1 *phase2_5_best.pt
2D114C261F9EC8AA8110E18B9BCADB1663B208BC152A88E9571C8EEA33F0E3F1 *best_model.pt
```

---

## 2. Live Download & Integrity Verification in Temporary Directory (Tasks 3–6)

Copied `scripts/download_models.ps1` verbatim into isolated temporary directory `D:\microscan_staging\phase12a2_temp_test\scripts\download_models.ps1` so production checkpoints were never touched or overwritten.

- **Execution Command:** `powershell -ExecutionPolicy Bypass -File "D:\microscan_staging\phase12a2_temp_test\scripts\download_models.ps1"`
- **Exit Code:** **`0`**
- **Total Download & Verification Duration:** **`48.61 seconds`**

| Downloaded Temp Path | Downloaded Size | Computed SHA-256 | Matches `SHA256SUMS.txt`? |
| :--- | :---: | :--- | :---: |
| `D:\...\models\particle_detector\phase7_yolov8s_champion.pt` | `22,526,691` B | `F831C5AB793A540F804D572A7CBC558C980F150987E14D9EA6135E69AE686147` | **Yes (Exact)** |
| `D:\...\models\particle_detector\phase2_5_best.pt` | `6,234,083` B | `3AEE5C508D2356EC8FB504C9F4DA33E94DCA9A664F3047597B9B88C9CFB58CD1` | **Yes (Exact)** |
| `D:\...\ml\saved_models\best_model.pt` | `16,319,590` B | `2D114C261F9EC8AA8110E18B9BCADB1663B208BC152A88E9571C8EEA33F0E3F1` | **Yes (Exact)** |

---

## 3. CPU Model Loading & Inference Verification on Downloaded Files (Tasks 7 & 8)

Executed live CPU loading and forward inference directly from the freshly downloaded checkpoints inside `D:\microscan_staging\phase12a2_temp_test` on sample `data/microplastics_sewage/images/val_00008.jpg`:

| Model | Loaded From Temp Directory | Architecture & Params | CPU Inference Verification |
| :--- | :--- | :---: | :--- |
| **YOLOv8s Champion** | `...\phase7_yolov8s_champion.pt` | `11,136,374` params (`{0: 'Fragment', 1: 'Fiber'}`) | `38` candidate detections at `conf=0.20, iou=0.40, imgsz=800, device='cpu'` — **PASS** |
| **YOLOv8n Fallback** | `...\phase2_5_best.pt` | `3,011,238` params (`{0: 'Fragment', 1: 'Fiber'}`) | `31` candidate detections at `conf=0.20, iou=0.40, imgsz=1024, device='cpu'` — **PASS** |
| **EfficientNet-B0 Classifier** | `...\best_model.pt` | `EfficientNetB0` | `Microplastic Present` (`conf: 0.5566`) on `cpu` — **PASS** |

---

## 4. Negative Checksum Failure Handling Verification (Task 9)

Tested failure handling inside isolated directory `D:\microscan_staging\phase12a2_badsha_test` by modifying `ExpectedSha` for `phase2_5_best.pt` to `0000000000000000000000000000000000000000000000000000000000000000` and running against the live `v1.0.0` release URL:

- **Rejection Output Observed:**
  `[ERROR] Incomplete or corrupted download rejected: SHA-256 mismatch: expected 0000000000000000000000000000000000000000000000000000000000000000, got 3AEE5C508D2356EC8FB504C9F4DA33E94DCA9A664F3047597B9B88C9CFB58CD1`
- **Exit Code:** **`1`** (clean error exit)
- **Target File Created?:** **`False`** (`models\particle_detector\phase2_5_best.pt` absent)
- **Temporary Staging File Remaining?:** **`False`** (`.download.tmp` cleanly deleted)

---

## 5. Production Checkpoint Immutability Confirmation (Task 10)

All temporary staging folders (`D:\microscan_staging\phase12a2_temp_test` and `D:\microscan_staging\phase12a2_badsha_test`) were removed cleanly. Production checkpoints in `MicroScan-AI` were hashed before and after testing:

| Production File | Bytes (Before & After) | LastWriteTimeUTC (Before & After) | SHA-256 (Before & After) | Result |
| :--- | :---: | :---: | :--- | :---: |
| `models\particle_detector\phase7_yolov8s_champion.pt` | `22,526,691` | `2026-11-28T08:04:41.4337293Z` | `F831C5AB793A540F804D572A7CBC558C980F150987E14D9EA6135E69AE686147` | **Unchanged** |
| `models\particle_detector\phase2_5_best.pt` | `6,234,083` | `2026-11-27T17:57:28.8819999Z` | `3AEE5C508D2356EC8FB504C9F4DA33E94DCA9A664F3047597B9B88C9CFB58CD1` | **Unchanged** |
| `ml\saved_models\best_model.pt` | `16,319,590` | `2026-11-27T14:42:07.4253431Z` | `2D114C261F9EC8AA8110E18B9BCADB1663B208BC152A88E9571C8EEA33F0E3F1` | **Unchanged** |

---

## 6. Conclusion

The public **MicroScan AI `v1.0.0`** GitHub Release asset distribution workflow (`phase7_yolov8s_champion.pt`, `phase2_5_best.pt`, `best_model.pt`, `SHA256SUMS.txt`, and `scripts/download_models.ps1`) is **100% functional, reproducible, integrity-checked, and CPU-verified**.
