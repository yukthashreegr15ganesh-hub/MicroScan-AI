# MicroScan AI: An End-to-End Deep Learning Pipeline for Optical Microplastic Screening, Morphological Detection, and Micrometer-Calibrated Verification

---

## Abstract

Routine optical surveillance of microplastic pollution ($<5\,\text{mm}$) across filtered water membranes suffers from severe analyst fatigue, inconsistent particle counts, and prohibitive reliance on slow vibrational spectroscopy for initial screening. We present **MicroScan AI**, a scientifically scoped two-tier computer vision platform integrating whole-slide binary contamination screening (**EfficientNet-B0** with **Grad-CAM** interpretability) and discrete particulate object detection (**Ultralytics YOLOv8s**) within an auditable clinical-style web framework. Trained and evaluated on two peer-reviewed open microscopy corpora—**ImaMPs** for whole-frame screening (120 site-stratified samples balanced across three Mexican freshwater sites) and **EDAM-13 Sewage Microplastics** for particulate localization (1,935 high-resolution $2592\times 1944$ stereomicroscopy fields containing 44,741 annotated **Fragment** and **Fiber** instances)—the EfficientNet-B0 classifier achieves **94.44% test accuracy** ($F_1=0.9474$, $\text{ROC-AUC}=1.0000$, $n=18$), while the GPU-trained YOLOv8s champion reaches **33.11% mAP@50**, **58.55% precision**, **41.41% recall** ($F_1=0.4851$), and **40.90% fiber recall** across the 202-image (4,047-particle) validation split at $800 \times 800$ resolution—representing a $+19.7\%$ relative mAP@50 improvement and $+27.0\%$ relative fiber recall gain over the YOLOv8n baseline while executing at **38.14 ms** (**26.22 FPS**, **85.24 MB VRAM**) on an RTX 3050 Laptop GPU and **162.97 ms** (**6.14 FPS**) on CPU. We further characterize why naive post-hoc tiled inference fails on full-frame-trained detectors ($F_1$ drop from `0.3412` to `0.0665–0.0808`), quantify resolution scaling effects across sub-$1,024\,\text{px}^2$ particles, enforce micrometer optical calibration without uncalibrated defaults, and separate immutable AI detections from human verification records. Crucially, we document that **the EDAM-13 test partition shares membrane acquisition conditions with training data and does not constitute an independent external evaluation**, motivating our multi-center external validation protocol.

**Keywords:** Microplastic Detection, Optical Stereomicroscopy, Deep Learning, YOLOv8s, EfficientNet-B0, Grad-CAM, Morphological Classification, Scientific Calibration, Human-in-the-Loop Verification.

---

## 1. Introduction

Microplastic particulates—synthetic polymer debris measuring between $1\,\mu\text{m}$ and $5\,\text{mm}$—are pervasive contaminants in municipal wastewater effluents, freshwater reservoirs, and potable water supplies. Standard analytical protocols extract particulates through oxidative digestion and vacuum membrane filtration, followed by visual sorting under optical stereomicroscopy prior to confirmatory Fourier-Transform Infrared ($\mu\text{FTIR}$) or Raman microspectroscopy. Because chemical spectroscopy across entire filter discs requires hours per specimen, manual optical microscopy remains the bottleneck in environmental monitoring.

While deep convolutional neural networks and single-stage object detectors offer high-throughput screening potential, practical adoption in water laboratories is hindered by three recurring methodological gaps:
1. **Conflating Image-Level Triage with Particle Counting:** Systems trained only on binary image labels frequently misuse coarse activation maps (e.g., Grad-CAM) as proxies for particle counts.
2. **Scale and Aspect-Ratio Sensitivity:** Optical microscopy specimens contain dense clusters where $>65\%$ of irregular fragments occupy less than $1,024\,\text{px}^2$, alongside elongated textile fibers exhibiting aspect ratios exceeding $19:1$.
3. **Lack of Metrological & Audit Guardrails:** Academic prototypes rarely integrate micrometer scale calibration, explicit false-negative disclosures, or immutable human review trails separating raw model output from expert corrections.

MicroScan AI addresses these gaps through a unified yet strictly modular architecture separating image-level screening, calibrated particle detection, and immutable human verification.

---

## 2. Related Work

Traditional optical microplastic detection relied on threshold-based image segmentation, edge filters, and morphological shape descriptors (circularity, elongation), which degrade rapidly in wastewater matrices containing cellulose pores, air bubbles, salt crystals, and biological detritus. Transfer learning with compact CNNs such as MobileNetV2, ResNet18, and EfficientNet has proven effective for binary sample presence triage when paired with rigorous cross-site stratification.

For multi-instance particulate localization, single-stage YOLO detectors balance real-time inference against dense clutter handling. Lee et al. (2024) introduced the EDAM-13 sewage microplastics dataset providing instance masks across dense filter membranes, demonstrating the utility of automated Fragment/Fiber discrimination while noting challenges in overlapping dense fields and transparent filaments. Complementary work on visual explainability employs Grad-CAM (Selvaraju et al., 2017) to inspect whether classifiers attend to polymer boundaries rather than membrane artifacts. Building on these foundations, MicroScan AI empirically evaluates capacity scaling (YOLOv8n vs. YOLOv8s), tiled vs. full-frame inference dynamics, optical resolution sensitivity, and laboratory-grade verification engineering.

---

## 3. Dataset and Methodology

### 3.1 Whole-Slide Screening Corpus (ImaMPs)
Whole-slide contamination classification utilizes a curated 120-image subset streamed selectively from the 6,000-image **ImaMPs** freshwater stereomicroscopy repository (Alejo et al., 2025; Velab VE-S5C microscope; $0.22\,\mu\text{m}$ cellulose nitrate membranes). Equal sampling across three ecologically distinct Mexican sites—Chalma Sanctuary River ($n=40$), Las Ciénegas de Lerma Wetlands ($n=40$), and Miguel Alemán Dam in Valle de Bravo ($n=40$)—and balanced binary classes (`Clean` $n=60$, `Microplastic Present` $n=60$) yielded site-stratified partitions: 84 base training images (expanded $3\times$ to 252 tensors via training-only transforms), 18 validation images, and 18 held-out test images. SHA-256 and perceptual hashing confirmed zero byte or perceptual duplicates across splits.

### 3.2 Particulate Object Detection Corpus (EDAM-13)
Particulate localization and morphological typing utilize the **EDAM-13 Microplastics in Sewage** dataset (Lee et al., 2024), comprising **1,935 RGB stereomicroscopy images** ($2592 \times 1944\,\text{px}$) and **44,741 verified particle instances**:
- **Fragment (Class 0):** 35,189 particles ($78.65\%$), median bounding area $540\,\text{px}^2$, $65.77\%$ smaller than $1,024\,\text{px}^2$, median aspect ratio $1.27$.
- **Fiber (Class 1):** 9,552 particles ($21.35\%$), median bounding area $10,271\,\text{px}^2$, aspect ratios reaching $19.27:1$.

Three-channel `.npz` ground-truth instance arrays (`ch0=255`, `ch1 ∈ {0, 100}`, `ch2=inst_id`) were converted into normalized 5-column YOLO bounding boxes without merging contiguous particles. Original batch-level partitions were preserved: Train ($1,531$ images, $35,930$ boxes), Validation ($202$ images, $4,047$ boxes: $3,047$ Fragments, $1,000$ Fibers), and Test ($202$ images, $4,764$ boxes: $3,640$ Fragments, $1,124$ Fibers), with zero cross-split SHA-256 hash duplicates.

---

## 4. Proposed System Architecture

MicroScan AI comprises two independent inference paths integrated behind a FastAPI REST gateway (`SQLite` persistence) and a React 18 interactive canvas:

1. **Pathway A — Screening & Saliency (`EfficientNet-B0` + `Grad-CAM`):** Processes $224 \times 224$ normalized images for binary screening and computes Grad-CAM activations from `model.features[-1]` ($7 \times 7 \times 1280$) upsampled onto the original preview image.
2. **Pathway B — Particle Localization & Calibration (`YOLOv8s` Champion):** Processes $800 \times 800$ input tensors with $\text{conf}=0.20$, class-aware NMS $\text{IoU}=0.40$, and `max_det=515`. Coordinates rescale back to native resolution $(W, H)$, outputting morphological counts (`Fragment`, `Fiber`), pixel bounding boxes, aspect ratios, and optional physical metrics ($\mu\text{m}$, $\mu\text{m}^2$) via user-supplied micrometer calibration profiles ($S = D_{\text{known},\mu\text{m}} / D_{\text{measured,px}}$).
3. **Immutable Human Verification Layer:** Raw AI detections persist untouched in `raw_ai_detections_json`, while reviewer decisions (`accepted`, `rejected`, `needs_review`) and manually recorded additions populate separate SQLite audit columns.

---

## 5. Experimental Setup

- **Hardware:** 13th Gen Intel Core i5-13450HX CPU (16 threads, 16 GB RAM) and NVIDIA GeForce RTX 3050 6GB Laptop GPU (6,144 MiB VRAM). Production API serving operates cleanly on CPU (`torch 2.3.1+cpu`), while GPU training and latency profiling utilized CUDA (`torch 2.3.1+cu121`, `numpy 1.26.4`).
- **Classifier Training:** AdamW ($\text{lr}=3\times 10^{-4}$, $\text{WD}=5\times 10^{-4}$), cosine annealing, cross-entropy with label smoothing ($\alpha=0.05$), early stopping $P=4$.
- **Detector Optimization & Integrity Discipline:** After Phase 2 ($640\times 640$) and Phase 2.5 ($1024\times 1024$) evaluations on the EDAM-13 test split, **the test split was strictly frozen**. All Phase 6 tiled experiments, Phase 7 GPU training (`EXP-7.1` YOLOv8s and `EXP-7.2` YOLOv8n multi-scale, 15 epochs, `imgsz=800`, `batch=4`, AMP, AdamW, Seed 42), and Phase 8 stress sweeps were conducted exclusively on the 202-image validation split using the standardized Ultralytics evaluation engine ($\text{conf}=0.20$, $\text{iou}=0.40$).

---

## 6. Results

### 6.1 Whole-Slide Screening Performance (ImaMPs Held-Out Test Split)
On the 18-image site-balanced test set, **EfficientNet-B0** outperformed ResNet18 (`77.78%` test acc, `0.8182` F1) and pilot MobileNetV2 (`50.0%` acc on $n=10$), achieving **94.44% accuracy**, **90.00% precision**, **100.0% recall** (zero false negatives), **0.9474 F1-score**, and **1.0000 ROC-AUC** ($\text{TN}=8, \text{FP}=1, \text{FN}=0, \text{TP}=9$).

### 6.2 Particle Detector Optimization (EDAM-13 Validation Split, $N=202$, 4,047 Particles)

| Model Configuration | Input Size | Precision (%) | Recall (%) | F1-Score | mAP@50 (%) | mAP@50–95 (%) | Fragment Recall (%) | Fiber Recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 2.5 Baseline (`YOLOv8n`) | $800\times 800$ | 56.51 | 34.81 | 0.4308 | 27.65 | 11.83 | 37.41 | 32.20 |
| Phase 7 Tuned (`EXP-7.2 YOLOv8n`) | $800\times 800$ | 57.19 | 35.10 | 0.4350 | 28.12 | 12.57 | 34.59 | 35.60 |
| **Phase 7 Champion (`EXP-7.1 YOLOv8s`)** | **$800\times 800$** | **58.55** | **41.41** | **0.4851** | **33.11** | **15.23** | **41.91** | **40.90%** |

*Historical Phase 2.5 Test Split Benchmark (`YOLOv8n` @ 1024 px, $N=202$, 4,764 instances):* Precision `53.13%`, Recall `34.89%`, F1 `0.4212`, mAP@50 `25.95%`, mAP@50–95 `10.89%`.

### 6.3 Stress Sweeps, Tiling Dynamics & Latency Benchmarks
- **Confidence Calibration:** Sweeping $\text{conf} \in [0.10, 0.60]$ on YOLOv8s confirmed $\text{conf}=0.20$ as optimal ($F_1=0.4851$, $\text{mAP@50}=33.11\%$); raising $\text{conf}$ to $0.50$ improves precision to `85.75%` at the cost of collapsing recall to `16.40%`.
- **Illumination Invariance:** Under gamma shifts ($\gamma=0.7$ underexposed to $\gamma=1.3$ overexposed), mean detections per image varied by $<5.3\%$ (`6.44` to `6.80` to `6.52`).
- **Post-Hoc Tiled Inference Failure:** Applying $512/768/1024$ sliding tiles (20% overlap) directly to full-frame YOLOv8n dropped sample $F_1$ from `0.3412` to `0.0665–0.0808` due to background context loss (false positives surged from `196` to `520`) and border severing of long fibers (fiber recall dropped to `0.0%–2.7%`).
- **Inference Throughput:** On $2592 \times 1944$ imagery scaled to $800 \times 800$, YOLOv8s executes end-to-end in **38.14 ms** (**26.22 FPS**, **85.24 MB VRAM**) on GPU and **162.97 ms** (**6.14 FPS**) on CPU.

---

## 7. Discussion

Two key architectural insights emerge from our experiments:
1. **Channel Capacity Governs Multi-Scale Microplastic Generalization:** Simply forcing aggressive scale jitter on YOLOv8n (`EXP-7.2`) could not preserve small fragment recall (`34.59%` vs. `37.41%` baseline) due to parameter bottlenecking (`3.01M` parameters). Increasing backbone/neck representation capacity to YOLOv8s (`11.13M` parameters) resolved this ceiling, unlocking a **$+27.0\%$ relative gain in fiber recall** alongside simultaneous gains in fragment precision and recall.
2. **Input Resolution Trade-off Is Predictable and Reconcilable:** Comparing Phase 2.5 baseline evaluations at $1024\times 1024$ ($F_1=0.4424$, Recall `36.07%`) versus $800\times 800$ ($F_1=0.4308$, Recall `34.81%`) demonstrated that downsampling shrinks median $23\times 23\,\text{px}$ fragments down toward $7\times 7\,\text{px}$ near the $P_3$ stride limit, trading `1.26%` recall for major compute efficiency.

---

## 8. Limitations & Methodological Disclosures

1. **Test Split Reuse & Absence of Independent External Validation:** During Phases 2 and 2.5, the EDAM-13 test partition (`2_test`, $N=202$) was evaluated and audited. Because `0_train`, `1_valid`, and `2_test` derive from a shared sewage stereomicroscopy domain using uniform optical acquisition, **previously reported EDAM-13 test figures must not be interpreted as untouched external multi-center validation**. A global search of Zenodo, Kaggle, and Mendeley repositories confirmed no other public optical stereomicroscopy dataset currently provides compatible multi-particle Fragment/Fiber bounding boxes; independent external validation remains uncompleted pending multi-center collection.
2. **Substantial False-Negative Ceiling:** YOLOv8s leaves **~58.6%** of validation particles undetected (dominated by $<1,024\,\text{px}^2$ fragments), making unsupervised automated particle enumeration scientifically invalid without human review.
3. **Orthogonal Bounding-Box Distortion:** Axis-aligned bounding boxes overestimate areas of irregular fragments and curved diagonal fibers; ground-truth polygon masks are absent from the public EDAM-13 YOLO export, deferring genuine instance segmentation.
4. **Spectroscopic & Volumetric Boundaries:** RGB microscopy detects morphological appearance, **not** polymer chemistry (requiring FTIR/Raman), and field counts do **not** represent volumetric water concentration (particles/L).

---

## 9. Conclusion

MicroScan AI establishes an empirically benchmarked, production-engineered pipeline combining EfficientNet-B0 whole-slide triage (with Grad-CAM explainability) and YOLOv8s morphological detection with stage-micrometer calibration and immutable human-in-the-loop auditability. By candidly scoping dataset limitations, detection miss rates, and external validation gaps alongside verified architectural gains, this work provides a reproducible foundation for automated microplastic screening workflows in environmental monitoring laboratories.

---

## 10. References

1. Alejo, R., Guzmán-Ponce, A., Villegas Camacho, O., Illescas, J., González-Ruiz, J. L., & Francisco Valencia, I. (2025). *ImaMPs: Extensive image dataset of microplastics in freshwater from tourist areas in the State of Mexico, Mexico.* Zenodo. DOI: `10.5281/zenodo.18027599`.
2. Lee, G., Jung, J., Moon, S., Jung, J., & Jhang, K. (2024). *Microscopic Image Dataset with Segmentation and Detection Labels for Microplastic Analysis in Sewage.* *Microplastics* (MDPI), 3(2), 264–275. DOI: `10.3390/microplastics3020016`.
3. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8.* https://github.com/ultralytics/ultralytics
4. Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* *ICML*, PMLR 97:6105–6114.
5. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* *IEEE ICCV*, pp. 618–626.
6. Prata, J. C., da Costa, J. P., Duarte, A. C., & Rocha-Santos, T. (2019). *Methods for sampling and detection of microplastics in water and sediment: A critical review.* *TrAC Trends in Analytical Chemistry*, 110, 150–159.
