# MicroScan AI v1.0 — Production Model Weights

**Release Tag:** `v1.0.0`  
**Release Title:** MicroScan AI v1.0 — Production Model Weights  
**Repository:** https://github.com/yukthashreegr15ganesh-hub/MicroScan-AI

---

## Included Model Checkpoints (3 Production Artifacts)

| Asset Filename | Expected Project Path | Architecture & Purpose | Parameters | File Size | SHA-256 Checksum |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `phase7_yolov8s_champion.pt` | `models/particle_detector/phase7_yolov8s_champion.pt` | **YOLOv8s Champion Detector** — Particle localization & morphological categorization (`Fragment`, `Fiber`) | 11,136,374 | 21.48 MB (`22,526,691` B) | `F831C5AB793A540F804D572A7CBC558C980F150987E14D9EA6135E69AE686147` |
| `phase2_5_best.pt` | `models/particle_detector/phase2_5_best.pt` | **YOLOv8n Fallback Detector** — Lightweight fallback loaded automatically if champion weights are absent | 3,011,238 | 5.95 MB (`6,234,083` B) | `3AEE5C508D2356EC8FB504C9F4DA33E94DCA9A664F3047597B9B88C9CFB58CD1` |
| `best_model.pt` | `ml/saved_models/best_model.pt` | **EfficientNet-B0 Classifier** — Whole-slide screening (`Microplastic Present` vs `No Microplastic Detected`) + Grad-CAM | 4,010,110 | 15.56 MB (`16,319,590` B) | `2D114C261F9EC8AA8110E18B9BCADB1663B208BC152A88E9571C8EEA33F0E3F1` |

Total release weight payload: **42.99 MB** (`45,080,364` bytes).

---

## Quick Installation (Windows PowerShell)

```powershell
# Run from the MicroScan-AI repository root:
powershell -ExecutionPolicy Bypass -File scripts\download_models.ps1

# Verify existing local checkpoints without downloading:
powershell -ExecutionPolicy Bypass -File scripts\download_models.ps1 -VerifyOnly
```

### Expected Directory Layout
```text
MicroScan-AI/
├── models/
│   └── particle_detector/
│       ├── phase7_yolov8s_champion.pt
│       └── phase2_5_best.pt
└── ml/
    └── saved_models/
        └── best_model.pt
```

### Start Containerized Application After Model Setup
```powershell
docker compose -f docker-compose.production.yml up -d
```
- Web UI (Nginx): `http://localhost/`
- FastAPI Docs: `http://localhost:8000/docs`

---

## Dataset Attribution
1. **ImaMPs (Whole-Slide Classification):** Alejo, R., Guzmán-Ponce, A., Villegas Camacho, O., Illescas, J., González-Ruiz, J. L., & Francisco Valencia, I. (2025). *ImaMPs: Extensive image dataset of microplastics in freshwater from tourist areas in the State of Mexico, Mexico.* Zenodo. DOI: `10.5281/zenodo.18027599` (`CC-BY-4.0`).
2. **EDAM-13 Sewage Microplastics (Particle Detection):** Lee, G., Jung, J., Moon, S., Jung, J., & Jhang, K. (2024). *Microscopic Image Dataset with Segmentation and Detection Labels for Microplastic Analysis in Sewage.* *Microplastics* (MDPI), 3(2), 264–275. DOI: `10.3390/microplastics3020016` (`CC BY-NC-SA 4.0`).

---

## Model Limitations & Scientific Disclosures
- **Morphology Only — No Polymer Chemistry:** YOLOv8s classifies optical shape (`Fragment` vs. `Fiber`) and **cannot identify polymer chemistry** (PE, PP, PET, PS, etc.) without vibrational spectroscopy (FTIR / Raman).
- **Recall Ceiling:** YOLOv8s achieves `41.41%` validation recall (`33.11%` mAP@50, `0.4851` F1 @ `800×800`, `conf=0.20`), leaving `~58.6%` of small/obscured particles unpredicted. Human review via the built-in verification workflow is mandatory.
- **Independent External Validation Pending:** EDAM-13 test/validation splits share homogeneous wastewater microscopy acquisition conditions; external multi-center validation has not yet been completed.
- **Licensing Notice:** Ultralytics YOLOv8 is licensed under `AGPL-3.0` / Enterprise; EDAM-13 is `CC BY-NC-SA 4.0` (non-commercial research share-alike).
