# MicroScan AI — Academic Presentation Script & Viva Defense Preparation

---

## Part 1: Structured Presentation Script (12–15 Minutes)

### Slide 1: Project Introduction (0:00 – 1:00)
> "Good morning/afternoon to the panel. Our project is **MicroScan AI: AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning**. MicroScan AI is an end-to-end research software platform that analyzes optical microscopy images of filtered water samples using two specialized deep learning models—**EfficientNet-B0 with Grad-CAM** for whole-sample screening, and **Ultralytics YOLOv8s** for particle-level localization—combined with micrometer scale calibration and an immutable human-in-the-loop verification workflow."

### Slide 2: Problem Statement (1:00 – 2:00)
> "Water contamination surveillance depends on filtering water through membrane discs and inspecting them under an optical stereomicroscope. Doing this manually poses three major problems:
> 1. Scanning a single membrane takes an analyst **30 to 90 minutes**.
> 2. Visual fatigue causes inconsistent particle counts, especially on tiny sub-millimeter shards and translucent synthetic fibers.
> 3. Most AI prototypes either treat binary image classification as particle counting, report dimensions only in abstract pixels without microscope calibration, or overwrite model predictions during manual edits."

### Slide 3: Why Microplastic Detection Matters (2:00 – 2:45)
> "Microplastics—synthetic polymers smaller than 5 millimeters—persist across rivers, lakes, municipal wastewater effluent, and drinking water sources. Because they enter aquatic food webs and adsorb toxic pollutants, rapid monitoring is vital. Chemical spectroscopy like FTIR and Raman is the gold standard for identifying polymer chemistry, but it is too slow and expensive to scan every microscope field first. Automated optical vision bridges this gap as a fast, scalable frontline screening and counting assistant."

### Slide 4: System Architecture (2:45 – 3:45)
> "MicroScan AI is engineered as a full-stack application with four layers:
> - **React 18 + Tailwind CSS Frontend:** Features an interactive HTML5/SVG Detection Canvas with zoom/pan, a sortable morphological measurement table, a stage-micrometer calibration panel, and human verification controls.
> - **FastAPI REST Backend:** Validates image uploads up to 50 MB (`.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`), runs PyTorch/Ultralytics inference, renders annotated images, and manages calibration and review endpoints.
> - **Dual Deep Learning Engine:** Separates whole-slide screening (`EfficientNet-B0`) from object detection (`YOLOv8s` champion with `YOLOv8n` fallback).
> - **SQLite Audit Database:** Stores analysis history, saved microscope calibration profiles, and detection sessions where **raw AI detections remain strictly immutable** alongside separate human review records."

### Slide 5: Dataset Explanation (3:45 – 4:45)
> "We utilized two peer-reviewed datasets strictly matched to their tasks:
> 1. **ImaMPs (Alejo et al., 2025, Zenodo):** Used for whole-slide binary classification. From its 6,000 freshwater stereomicroscopy TIFFs across three Mexican aquatic sites, we created a site-balanced **120-image subset** (84 train expanded $3\times$ to 252, 18 validation, 18 held-out test) with zero byte or perceptual duplicates across splits.
> 2. **EDAM-13 Microplastics in Sewage (Lee et al., 2024, MDPI *Microplastics*):** Used for particle object detection. It contains **1,935 images** ($2592 \times 1944\,\text{px}$) and **44,741 annotated particles**: **35,189 Fragments (78.65%)** and **9,552 Fibers (21.35%)**, split by acquisition batch into 1,531 train, 202 validation, and 202 test images."

### Slide 6: EfficientNet-B0 Explanation (4:45 – 5:30)
> "Our first pathway uses **EfficientNet-B0** ($\sim 4.0\text{M}$ parameters) taking $224 \times 224$ inputs to screen whether a filter image contains microplastics. Compared against CustomCNN, MobileNetV2, and ResNet18 under identical splits, EfficientNet-B0's Squeeze-and-Excitation channel attention suppressed background cellulose membrane noise and achieved the best generalization. We pair it with **Grad-CAM** on `model.features[-1]` ($7 \times 7 \times 1280$) to display heatmaps highlighting influential regions—while clearly disclosing that Grad-CAM is coarse visual explainability, not a particle count or segmentation mask."

### Slide 7: YOLOv8s Explanation (5:30 – 6:30)
> "Our second pathway performs particle-level object detection using **Ultralytics YOLOv8s** (11.13M parameters, 28.4 GFLOPs at $800 \times 800$). YOLOv8 uses an anchor-free decoupled head with a CSPDarknet/C2f backbone and PANet multi-scale feature pyramid ($P_3, P_4, P_5$). Unlike the smaller YOLOv8n (3.01M params), YOLOv8s provides higher feature representation capacity needed to preserve tiny sub-$1,024\,\text{px}^2$ fragments (which make up 65.77% of fragments) and span high-aspect-ratio fibers up to 19.27:1."

### Slide 8: Training Process (6:30 – 7:30)
> "Training followed strict scientific discipline:
> - **Classifier:** Trained with AdamW ($\text{lr}=3\times 10^{-4}$), Cosine Annealing, and Label Smoothing ($\alpha=0.05$) to avoid overconfidence on organic debris.
> - **Particle Detector Progression:** After Phase 2 (YOLOv8n $640\text{px}$ CPU) and Phase 2.5 (YOLOv8n $1024\text{px}$ + tuned NMS `conf=0.20`, `iou=0.40`, `max_det=515`), we froze the EDAM-13 test split completely. We then established an isolated CUDA environment (`PyTorch 2.3.1+cu121`) on our **NVIDIA RTX 3050 6GB Laptop GPU** and trained our **YOLOv8s Champion** (`EXP-7.1`, 15 epochs, `imgsz=800`, batch 4, AMP, AdamW, Seed 42) in **16.4 minutes**, selecting the winner strictly on the 202-image validation split."

### Slide 9: Experimental Results (7:30 – 8:30)
> "Our empirical progression demonstrates clear improvements:
> - **Whole-Slide Classifier (`EfficientNet-B0`, $n=18$ test):** **94.44% accuracy**, **100.0% recall** (0 false negatives), **0.9474 F1-score**, and **1.0000 ROC-AUC**.
> - **Particle Detector (`YOLOv8s` Champion, $N=202$ validation @ 800 px):** Improved over the YOLOv8n baseline from 27.65% to **33.11% mAP@50** ($+19.7\%$ relative), from 34.81% to **41.41% recall** ($+18.9\%$ relative), **0.4851 F1**, and boosted **fiber recall from 32.20% to 40.90%** ($+27.0\%$ relative).
> - **Speed:** At $800 \times 800$, YOLOv8s executes in **38.14 ms (26.22 FPS)** using only **85.24 MB VRAM** on GPU, and **162.97 ms (6.14 FPS)** on CPU fallback."

### Slide 10: Calibration Explanation (8:30 – 9:15)
> "Bounding box pixels change whenever camera zoom changes. MicroScan AI provides a persistent Calibration Panel implementing $S = D_{\text{known},\mu\text{m}} / D_{\text{measured,px}}$ using a stage micrometer reference. When uncalibrated, we refuse to guess a micrometer conversion and strictly output `pixels`. When a verified profile (such as `1.85 µm/px`) is selected, the UI calculates calibrated width, length, and bounding area ($\mu\text{m}^2$)."

### Slide 11: Live Demonstration Sequence (9:15 – 11:00)
1. **Home Page & Health Monitor:** Point out top Navbar badges showing live status (`Classifier: EfficientNetB0`, `Detector: YOLOv8s`).
2. **Detector Specs Modal:** Open Detector Architecture modal verifying `Ultralytics YOLOv8s`, `800×800`, and benchmark disclosures.
3. **Upload Microscopy Image (`val_00008.jpg`):** Run detection in uncalibrated mode (`px only`), showing exact match between KPI cards (`10` AI Candidates: `9` Fragments, `1` Fiber), SVG bounding boxes, and table rows (`10`).
4. **Interactive Inspection & Calibration:** Click a row in the table to highlight its Amber halo on the canvas; toggle calibration factor (`1.85 µm/px`) to show live conversion to micrometers.
5. **Human Verification Layer:** Click **Accept** on particle #1 and **Reject** on particle #2; show counters updating (`Accepted: 1`, `Rejected: 1`, `Pending: 8`) while `AI Candidates` stays immutable at `10`.
6. **Whole-Slide Classification + Grad-CAM:** Switch mode, click real ImaMPs sample `MP1061.tif`, show `Microplastic Present (99.5%)` alongside its Grad-CAM saliency overlay.
7. **Dashboard & History:** Show SQLite analytics charts and filterable scan history modal.

### Slide 12: Limitations (11:00 – 11:45)
> "Scientific honesty is a core requirement of our engineering:
> 1. YOLOv8s recall is **41.41%** on validation, meaning ~58.6% of small/obscured particles are missed—human review is mandatory.
> 2. Optical microscopy categorizes shape (Fragment vs. Fiber); it **cannot identify polymer chemistry** (PE, PP, PET) without FTIR or Raman spectroscopy.
> 3. Counts reflect photographed fields of view, **not certified volumetric water concentration (particles/L)**.
> 4. Independent external multi-center validation has **not yet been completed** because EDAM-13 partitions share homogeneous sewage acquisition conditions."

### Slide 13: Future Improvements (11:45 – 12:15)
> "Next steps include executing our 4-step multi-center freshwater/marine validation protocol, collecting pixel-level polygon masks for genuine YOLOv8-Seg/OBB contour sizing, adding interactive canvas box-drawing wired to our manual-particle API, and pairing optical bounding boxes with FTIR/Raman spectral records."

### Slide 14: Conclusion (12:15 – 12:45)
> "In conclusion, MicroScan AI delivers a verified, high-speed, reproducible computer vision platform that integrates EfficientNet-B0 screening, YOLOv8s morphological detection, micrometer calibration, and immutable human review—ready for academic evaluation and responsible laboratory assistance. Thank you."

---

## Part 2: 32 Likely Viva Questions & Accurate Answers

### Architecture, Deep Learning & Object Detection

1. **Q: How does YOLO work conceptually, and why did you choose YOLOv8s for particle detection?**
   - **A:** YOLO ("You Only Look Once") is a single-stage object detector that predicts bounding-box coordinates and class probabilities across spatial grids in a single forward pass, making it far faster than two-stage detectors like Faster R-CNN. YOLOv8 improves on earlier versions via a C2f CSPDarknet backbone, PANet feature pyramid, and an anchor-free decoupled head separating classification and box regression. We chose **YOLOv8s** (11.13M params) over YOLOv8n (3.01M params) because empirical validation proved nano capacity bottlenecked small-fragment and elongated fiber features; scaling to YOLOv8s improved mAP@50 by $+19.7\%$ relative ($27.65\% \to 33.11\%$) and fiber recall by $+27.0\%$ relative ($32.20\% \to 40.90\%$).

2. **Q: What is the role of CNNs (Convolutional Neural Networks) in MicroScan AI?**
   - **A:** CNNs extract hierarchical spatial features through learned convolutional filters—early layers detect edges, bright refractive boundaries, and thin filaments, while deeper layers combine shapes and textures into semantic representations distinguishing microplastics from background filter pores and organic detritus.

3. **Q: How is Transfer Learning applied in your models, and why does it help?**
   - **A:** Both models initialize weights pretrained on large-scale natural image datasets (**ImageNet** for EfficientNet-B0/ResNet18/MobileNetV2; **COCO** for YOLOv8s/YOLOv8n) instead of random weights. Early convolutional filters already encode universal edge, contrast, and texture detectors, allowing convergence on limited microscopy data (`120` ImaMPs images, `1,531` EDAM-13 train images) without severe overfitting.

4. **Q: What is the fundamental difference between Image Classification and Object Detection in MicroScan AI?**
   - **A:** **Image classification** (`EfficientNet-B0`) assigns a single label to the entire microscopy frame (`Microplastic Present` vs. `No Microplastic Detected`). It cannot count particles or localize coordinates. **Object detection** (`YOLOv8s`) localizes every individual particle in the image with bounding boxes `[x1, y1, x2, y2]`, confidence scores, and per-instance class labels (`Fragment` vs. `Fiber`), enabling counts and dimensional sizing.

5. **Q: Why did you keep both EfficientNet-B0 and YOLOv8s instead of replacing EfficientNet-B0?**
   - **A:** They solve complementary tasks trained on two distinct datasets with different ground truth: ImaMPs has whole-frame clean vs. contaminated freshwater labels (binary screening across filter blanks and low turbidity samples), whereas EDAM-13 has dense wastewater particle bounding boxes (counting and morphology).

6. **Q: Why does YOLOv8 use a PANet neck ($P_3, P_4, P_5$), and why do tiny fragments fail first?**
   - **A:** PANet fuses deep semantic features upward and fine spatial features downward across strides 8 ($P_3$), 16 ($P_4$), and 32 ($P_5$). In EDAM-13, **65.77% of fragments** are smaller than $1,024\,\text{px}^2$. When resized from $2592 \times 1944$ to $800 \times 800$, a $23 \times 23\,\text{px}$ fragment shrinks to roughly $7 \times 7\,\text{px}$, smaller than one $8\times 8$ stride cell in $P_3$, causing spatial feature collapse.

7. **Q: Why did you reject instance segmentation (`YOLOv8-Seg`) in Phase 7?**
   - **A:** Auditing `data/microplastics_sewage/labels/` confirmed the dataset provides strictly 5-column axis-aligned boxes (`class cx cy w h`) and `0%` polygon segmentation contours. Converting rectangular boxes into fake 4-corner pseudo-polygons would train the mask head to output rectangles rather than true particle boundaries, violating scientific honesty.

8. **Q: Why did post-hoc tiled inference hurt YOLOv8n performance in Phase 6?**
   - **A:** Full-frame-trained YOLOv8 relies on global background cues (uniform lighting, membrane pore spacing). Cutting images into $512 \times 512$ tiles magnified membrane pores and stripped global context, inflating false positives from `196` to `520`, while tile seams cut long fibers in half—dropping fiber recall to `0.0%–2.7%` and collapsing $F_1$ from `0.3412` to `0.0665`.

### Evaluation Metrics & Post-Processing

9. **Q: Define Precision and Recall in the context of microplastic detection.**
   - **A:**
     - **Precision** $= \frac{\text{TP}}{\text{TP} + \text{FP}}$: Out of all particles the AI predicted, what fraction are actual microplastics (measures false-alarm suppression; YOLOv8s validation = **58.55%**).
     - **Recall** $= \frac{\text{TP}}{\text{TP} + \text{FN}}$: Out of all true microplastics actually present on the filter, what fraction did the AI find (measures sensitivity against missed particles; YOLOv8s validation = **41.41%**).

10. **Q: What is F1-Score, and why is it preferred over raw accuracy in object detection?**
    - **A:** $F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ is the harmonic mean balancing both false positives and missed detections. Raw "accuracy" is undefined in object detection because background regions without boxes represent infinitely many "true negatives" (`TN`). YOLOv8s achieved validation $F_1 = \mathbf{0.4851}$.

11. **Q: Explain IoU (Intersection over Union) and how it determines True Positives.**
    - **A:** $\text{IoU} = \frac{\text{Area}(\text{Box}_{\text{pred}} \cap \text{Box}_{\text{gt}})}{\text{Area}(\text{Box}_{\text{pred}} \cup \text{Box}_{\text{gt}})}$. It ranges from `0` (no overlap) to `1` (exact alignment). A predicted box is scored as a True Positive at $\text{IoU} \ge 0.50$ (for mAP@50) or across thresholds `[0.50:0.05:0.95]`.

12. **Q: What is the difference between mAP@50 and mAP@50–95?**
    - **A:** **mAP@50** averages precision across Precision-Recall curves of both classes (`Fragment`, `Fiber`) at a loose overlap threshold $\text{IoU} = 0.50$ (YOLOv8s = **33.11%**). **mAP@50–95** averages mAP across 10 progressively stricter thresholds from `0.50` to `0.95` (YOLOv8s = **15.23%**), penalizing inaccurate box coordinates and diagonal fiber bounding gaps.

13. **Q: How does Non-Maximum Suppression (NMS) work, and why did you tune `iou=0.40` and `max_det=515`?**
    - **A:** Object detectors generate many overlapping candidate boxes around the same particle. NMS keeps the highest-confidence box and suppresses overlapping neighbors whose IoU exceeds the threshold. Standard `max_det=300` truncated crowded wastewater filters holding up to `515–601` particles, so raising `max_det=515` and tuning `iou=0.40` preserved adjacent fragments without double-counting the same particle.

14. **Q: How did you choose the default confidence threshold (`0.20`), and what happens if you increase it to `0.50`?**
    - **A:** Phase 8 swept `conf` from `0.10` to `0.60`. At `conf=0.20`, YOLOv8s reaches peak balanced performance ($F_1 = 0.4851$, $P=58.55\%$, $R=41.41\%$). Raising it to `0.50` raises precision to `85.75%` but collapses recall to `16.40%`—missing over 83% of particles. Lowering to `0.10` adds false alarms (`P` drops to `56.35%`) for minor F1 change.

15. **Q: What causes False Positives and False Negatives in optical microplastic detection?**
    - **A:**
      - **False Positives (FP):** Cellulose filter pore intersections, drying meniscus rings, air bubbles, salt crystals, and organic algae filaments mimicking plastic fibers.
      - **False Negatives (FN):** Sub-$1,024\,\text{px}^2$ fragments lost during downsampling, low-contrast/transparent fibers, dense overlapping clusters suppressed by NMS, and overexposed highlights.

### Explainability, Bounding Boxes & Calibration

16. **Q: How does Grad-CAM work mathematically, and what are its limitations?**
    - **A:** Grad-CAM computes gradients of target class score $y^c$ with respect to final convolutional feature maps $A^k$ (`model.features[-1]`, $7 \times 7 \times 1280$), averages gradients spatially ($\alpha_k^c$) to measure channel importance, computes $\text{ReLU}(\sum_k \alpha_k^c A^k)$, and upsamples the $7 \times 7$ map onto the image. Because its native resolution is $7 \times 7$ ($32\times$ downsampled), it highlights **coarse attention regions**, never pixel-accurate particle masks or counts.

17. **Q: Why do rectangular Bounding Boxes overestimate fiber physical area?**
    - **A:** Fibers are thin, curved, or diagonal filaments (aspect ratios up to `19.27:1`). An axis-aligned rectangle `[x1, y1, x2, y2]` spanning a $45^\circ$ diagonal fiber encompasses up to `90%` empty background membrane, making $w \times h$ much larger than true cross-sectional polymer area.

18. **Q: Explain your Microscope Optical Calibration math and why you refuse a universal default.**
    - **A:** Spatial scale factor $S = \frac{\text{known\_distance\_um}}{\text{measured\_distance\_px}}$ converts pixel spans into micrometers ($W_{\mu\text{m}} = W_{\text{px}}\cdot S$, $A_{\mu\text{m}^2} = W_{\text{px}}H_{\text{px}}\cdot S^2$). Because physical microns/pixel depend entirely on the objective lens ($10\times, 20\times, 40\times$) and camera sensor resolution, assuming any hardcoded default would fabricate fake scientific measurements. Uncalibrated images strictly output `pixels`.

### Datasets, Data Leakage, Hardware & Engineering

19. **Q: How did you prevent Data Leakage when splitting ImaMPs and EDAM-13?**
    - **A:** For ImaMPs, we applied two-stage `StratifiedShuffleSplit` by $\text{Site} \times \text{Class}$ *before* training augmentation so transformed variants never entered Val or Test, and verified zero byte/perceptual duplicates via SHA-256 and perceptual hashing. For EDAM-13, we preserved the original acquisition-batch partitions (`0_train`, `1_valid`, `2_test`) with zero SHA-256 duplicates rather than randomly shuffling frames from identical membrane runs.

20. **Q: Why do you disclose that EDAM-13 Test Metrics are NOT Independent External Validation?**
    - **A:** True external validation requires evaluating an already-trained model zero-shot on samples collected from different laboratories, water matrices, and stereomicroscopes. Because `0_train`, `1_valid`, and `2_test` come from the same published sewage setup (and Phases 2/2.5 previously evaluated `2_test`), EDAM-13 metrics measure *in-domain generalization*, not multi-center external validity.

21. **Q: How did GPU acceleration improve training and inference, and how does the system run on CPU-only machines?**
    - **A:** Using `PyTorch 2.3.1+cu121` with AMP mixed precision on the **NVIDIA RTX 3050 6GB GPU**, YOLOv8s trained 15 epochs in `16.4 minutes` (vs. $>1.8$ hours for smaller YOLOv8n on CPU) and runs inference in **38.14 ms (26.22 FPS, 85.24 MB VRAM)** at $800 \times 800$. In CPU-only deployment, inference runs cleanly at **162.97 ms (6.14 FPS)**—well within web responsiveness limits—with `phase2_5_best.pt` (`79.36 ms` CPU) as fallback.

22. **Q: Why was Phase 8 baseline F1 slightly different at 800 px (`0.4308`) vs 1024 px (`0.4424`)?**
    - **A:** Downsampling high-resolution microscopy frames from $1024 \times 1024$ to $800 \times 800$ shrinks median particle size from $23 \times 23\,\text{px}$ down toward $7 \times 7\,\text{px}$, pushing `1.26%` of marginal small particles below detection sensitivity while gaining $\sim 3\times$ inference speed.

23. **Q: How does MicroScan AI prevent human verification from corrupting AI model history?**
    - **A:** `ParticleDetectionSession` in SQLite stores AI output in `raw_ai_detections_json` permanently upon inference and stores analyst verdicts (`accepted`, `rejected`, `needs_review`) and notes in separate `human_decisions_json` and `manual_particles_json` columns. We verified via automated tests that raw AI JSON bytes remain 100% identical before and after reviews.

24. **Q: Can MicroScan AI tell whether a particle is Polyethylene (PE) or Polypropylene (PP)?**
    - **A:** **No.** Standard RGB optical stereomicroscopy detects surface geometry and contrast morphology (`Fragment` vs. `Fiber`), not molecular bond vibrations. Polymer identification strictly requires FTIR or Raman spectroscopy.

25. **Q: Why can't the system report particles per liter (particles/L)?**
    - **A:** A microscope frame covers only a small field of view on a filter membrane. Reporting volumetric concentration requires sample filtration volume, whole-filter area ratio, blank controls, and recovery correction—none of which are guaranteed by uploading a single micrograph.

26. **Q: What happens if a user uploads an empty file, corrupt bytes, or a PDF?**
    - **A:** FastAPI enforces an extension allow-list (`.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`), checks for 0-byte payloads and $>50\,\text{MB}$ limits, and decodes bytes via PIL/OpenCV—returning structured **HTTP 400** errors cleanly without crashing or storing corrupt DB rows. Out-of-bounds thresholds (`conf=1.5`) return **HTTP 422**.

27. **Q: Why did you isolate PyTorch GPU into `D:\microscan_staging\venv_gpu` instead of replacing system Python?**
    - **A:** CUDA PyTorch wheels exceed $2.4\,\text{GB}$ and `C:` drive had limited free space; isolating `venv_gpu` on `D:` drive prevented disk exhaustion and preserved complete stability of the verified CPU backend runtime.

28. **Q: What happened during your Phase 5.2 summary counter bug fix?**
    - **A:** `particle_detector.py` originally returned lowercase `class_counts` keys (`fragment`, `fiber`), while the React summary cards read capitalized keys or mismatched fields, showing zero counts even when boxes appeared. We fixed backend dual keys and derived summary cards authoritatively from `result.detections` in `ParticleDetectionView.jsx`, verified by 7 unit tests and live DOM tests (`10 == 9 + 1 == 10`).

29. **Q: How did you resolve Windows Ultralytics permission conflicts?**
    - **A:** Ultralytics attempts to write `settings.json` into `AppData\Roaming\Ultralytics`, triggering `PermissionError` in restricted shells. Setting `YOLO_CONFIG_DIR` to `<project_root>/.ultralytics` (or `/tmp/.ultralytics` in Docker) eliminates host permission collisions.

30. **Q: What role does Nginx play in your production `docker-compose.production.yml`?**
    - **A:** Nginx serves the compiled Vite React bundle cleanly on port `80`, reverse-proxies `/api/` and `/static/` traffic to the internal `backend:8000` container with `client_max_body_size 50M`, and avoids exposing internal backend ports unnecessarily.

31. **Q: How does container persistence work so data isn't lost on restart?**
    - **A:** Named Docker volumes (`microscan_persistent_database` mounted to `/app/data` and `microscan_persistent_results` mounted to `/app/results`) decouple SQLite and annotated overlays from ephemeral containers, while model checkpoints mount read-only (`:ro`).

32. **Q: How is Label Smoothing ($\alpha = 0.05$) used in training EfficientNet-B0?**
    - **A:** Label smoothing replaces hard binary targets `[0.0, 1.0]` with `[0.025, 0.975]`, penalizing overconfident logits on optically ambiguous wetland samples (e.g., Lerma algae filaments) and improving test generalization (`94.44%` test accuracy).
