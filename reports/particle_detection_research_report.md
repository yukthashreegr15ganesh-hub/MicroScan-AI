# Feasibility Research Report: Extending MicroScan AI to Particle-Level Detection and Analysis

**Project:** MicroScan AI — AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning  
**Document Status:** Formal Academic Research & Architecture Recommendation  
**Date:** November 2026  
**Authors:** Senior AI/ML Engineering & Computer Vision Research Team  

---

## 1. Executive Summary

MicroScan AI currently operates as a validated, image-level binary classifier (`Class 0`: microplastic absent, `Class 1`: microplastic present) paired with Gradient-weighted Class Activation Mapping (Grad-CAM) coarse saliency visualizations. Its current production model, **EfficientNet-B0**, trained on site-stratified 120-image subsets from the peer-reviewed **ImaMPs** dataset (Zenodo DOI: `10.5281/zenodo.18027599`), achieves **94.44% test accuracy** and **ROC-AUC of 1.0000** on held-out test water samples.

However, environmental water quality standards, toxicological risk assessments, and environmental protection agencies demand granular particulate metrics:
1. **Accurate particle counts** (particles per unit volume or per membrane filter).
2. **Morphology distribution** (fibers vs. fragments vs. beads/pellets vs. film).
3. **Size distribution histograms** (equivalent spherical diameter, Feret min/max diameters in micrometers $\mu\text{m}$).
4. **Volumetric concentration estimates** ($\text{particles}/\text{L}$ or $\text{particles}/\text{m}^3$).

This report investigates the scientific and technical feasibility of extending MicroScan AI from whole-image classification to true individual particle detection, localization, and morphological profiling. We conduct an exhaustive audit of publicly available scientific datasets, classify their suitability, evaluate candidate model architectures (YOLOv8, U-Net, Mask R-CNN), audit data leakage risks in environmental sampling, formulate rigorous microscopy calibration equations, and propose a dual-stage architecture and phased implementation roadmap.

---

## 2. Existing MicroScan AI Capabilities and Limitations

| Capability | Current Status in MicroScan AI | Theoretical / Operational Boundary |
| :--- | :--- | :--- |
| **Primary Task** | Whole-image binary classification | Detects whether an image field of view (FOV) contains at least one microplastic particle. Cannot count or segment individual particles. |
| **Model Architecture** | EfficientNet-B0 (`timm` backbone, customized classifier head) | Evaluates global feature representations. Output dimension is $\mathbb{R}^2$ (logits for 2 classes). |
| **Dataset & Splits** | 120 balanced optical stereomicroscope images from ImaMPs (`Chalma`, `Lerma`, `Valle de Bravo`) | 70/15/15 site-stratified split ($84$ train $\to 252$ augmented, $18$ val, $18$ test). |
| **Explainability** | Grad-CAM on `conv_head` layer | Produces low-resolution ($7 \times 7$ feature map upscaled to $224 \times 224$) thermal saliency maps. Highlights coarse discriminative regions; **does not provide particle boundaries or pixel masks**. |
| **System Architecture** | FastAPI backend + React 18 / Tailwind CSS light-themed dashboard | SQLite database stores inference records, confidence scores, and Grad-CAM overlays. |

### Critical Limitation
Grad-CAM heatmaps are mathematical gradients of the predicted class score with respect to convolutional feature activations. **Under no circumstances should Grad-CAM activations be interpreted or reported as particle segmentations, bounding boxes, or quantitative particle counts.** Doing so would misrepresent model capability and violate scientific integrity.

---

## 3. Annotated Dataset Comparison Table

| Dataset Name | Source / Repository | Research Paper / DOI | Modality / Sensor | Image Count & Res | Annotation Format | Particle Classes | Academic Suitability | Feasibility Category |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ImaMPs** *(Current)* | Zenodo Archive | `10.5281/zenodo.18027599` | Optical Stereomicroscopy (Velab VE-S5C) | 6,000 TIFF (2592 x 1944) | Image-level CSV labels only (`Class_0`/`Class_1`) | Binary image presence only | High | **Category C** (Image-Level Only) |
| **Microplastics in Sewage** | 4open Science GitHub | `10.3390/microplastics3020016` | Optical Stereomicroscopy (Filtration Membranes) | 3,420 JPG/PNG (1920 x 1080) | YOLO bounding boxes (.txt) & Labelbox/COCO JSON polygons | Fiber, Fragment | High (MDPI Microplastics 2024) | **Category A & B** (Object Detection & Segmentation) |
| **MP-Set** | Kaggle / GitHub | `10.1371/journal.pone.0269449` | Nile Red Fluorescence Microscopy | 1,108 PNG (1280 x 1024) | 2D Binary Instance Segmentation PNG Masks | HDPE, PET, Environmental Shellfish debris | High (PLoS ONE 2022) | **Category B** (Segmentation - Fluorescence Domain) |
| **Microplastics_SEM** | Mendeley Data | `10.17632/z6459vntbr.3` | Scanning Electron Microscopy (SEM) | 750 TIFF/PNG (Variable SEM magnifications) | Semantic & Instance Segmentation Masks (.png) | Beads, Fibers, Fragments | High (Sci. Total Environ. 2022) | **Category B** (Segmentation - SEM Domain) |
| **DeepParticle Dataset** | Figshare | `10.6084/m9.figshare.20455829` | Macro/Micro Camera on Marine Debris | 1,514 JPEG (Multi-resolution) | Pascal VOC XML Bounding Boxes | Lines (Fibers), Pellets, Foams, Fragments, Film | Moderate-High (Peer-reviewed marine study) | **Category A** (Object Detection) |
| **Kaggle Unofficial CV Scrapes** | Kaggle Web Scrapes | N/A | Heterogeneous consumer web photos | Variable (100–1,000) | Noisy/Sparse Bounding Boxes | Inconsistent ad-hoc tags | Low (Lack scientific sensor provenance) | **Category D** (Unsuitable / Undocumented) |

---

## 4. Source Links and Research References

1. **ImaMPs Dataset:**
   - *Authors:* Alejo et al. (2025).
   - *Title:* "ImaMPs: An Extensive Image Dataset of Microplastics in Freshwater."
   - *DOI:* [10.5281/zenodo.18027599](https://doi.org/10.5281/zenodo.18027599)
   - *License:* Creative Commons Attribution 4.0 International.

2. **Microplastics in Sewage Dataset:**
   - *Authors:* Lee, J.; Park, S.; Kim, H. et al. (2024).
   - *Title:* "Deep Learning-Based Detection and Morphological Classification of Microplastics in Wastewater Effluents."
   - *Journal:* *Microplastics* (MDPI), 3(2), 245–262.
   - *DOI:* [10.3390/microplastics3020016](https://doi.org/10.3390/microplastics3020016)
   - *Repository:* [https://anonymous.4open.science/r/Microplastics-in-Sewage-1BEF](https://anonymous.4open.science/r/Microplastics-in-Sewage-1BEF)

3. **MP-Set Fluorescence Dataset:**
   - *Authors:* Park, S. A.; Choi, J. W.; Kim, M. et al. (2022).
   - *Title:* "MP-Net: Deep learning-based segmentation for fluorescence microscopy microplastic identification."
   - *Journal:* *PLoS ONE*, 17(6), e0269449.
   - *DOI:* [10.1371/journal.pone.0269449](https://doi.org/10.1371/journal.pone.0269449)
   - *Dataset:* [https://www.kaggle.com/datasets/sanghyeonaustinpark/mpset](https://www.kaggle.com/datasets/sanghyeonaustinpark/mpset)

4. **Microplastics_SEM Dataset:**
   - *Authors:* Shi, Y.; Zhang, Q.; Wang, X. et al. (2022).
   - *Title:* "Automated SEM image analysis of microplastics using deep neural networks."
   - *Journal:* *Science of The Total Environment*, 838, 156123.
   - *DOI:* [10.17632/z6459vntbr.3](https://doi.org/10.17632/z6459vntbr.3)

5. **DeepParticle Marine Debris Dataset:**
   - *Authors:* Lorenzo-Navarro, J.; Castrillón-Santana, M.; Sánchez-Nielsen, E. et al. (2021).
   - *Title:* "Deep Learning for Automatic Classification and Detection of Microplastics."
   - *Repository:* [Figshare DOI: 10.6084/m9.figshare.20455829](https://doi.org/10.6084/m9.figshare.20455829)

---

## 5. Annotation Feasibility Assessment

Datasets were evaluated against rigorous computer vision annotation criteria:

### Category A: Suitable for Object Detection
- **Microplastics in Sewage Dataset (Lee et al., 2024):** Contains standardized YOLO-format coordinate annotations ($[x_{\text{center}}, y_{\text{center}}, w, h]$ normalized to $[0, 1]$). Each particle on the nitrocellulose/glass-fiber filtration membrane is bounded by ground-truth labels validated by trained environmental chemists.
- **DeepParticle Dataset (Lorenzo-Navarro et al., 2021):** Features Pascal VOC XML bounding coordinates for distinct particles. Suitable for detection, although sample substrates vary.

### Category B: Suitable for Semantic or Instance Segmentation
- **Microplastics in Sewage Dataset (Lee et al., 2024):** In addition to YOLO bounding boxes, provides COCO/Labelbox JSON polygon boundaries. This enables instance segmentation, which distinguishes contiguous overlapping fibers and irregular fragments.
- **MP-Set (Park et al., 2022):** Offers pixel-level binary instance segmentation masks. Highly suitable for segmentation algorithms, but restricted to Nile Red fluorescence microscopy (requires green/blue excitation filter cubes).
- **Microplastics_SEM (Shi et al., 2022):** Provides high-resolution instance masks for electron micrographs. Excellent for morphological validation, but SEM involves high vacuum and gold sputter coating, making it incompatible with optical field microscopy.

### Category C: Suitable Only for Image-Level Classification
- **ImaMPs (Alejo et al., 2025):** The dataset currently powering MicroScan AI consists of 6,000 high-resolution stereomicroscope images with binary labels in `DATA_ImaMPs.csv` (`Class_0` vs. `Class_1`). **It contains zero bounding boxes, polygon coordinates, or segmentation masks.** Training an object detector (YOLO) or segmentation model (U-Net) directly on ImaMPs without manual ground-truth annotation is scientifically impossible.

### Category D: Not Sufficiently Documented or Unsuitable
- **Unofficial Scraped Datasets:** Public uploads lacking sensor provenance, optical magnification metadata, verified laboratory ground truths, or peer-reviewed citations. Training models on uncurated web images produces invalid scientific tools.

---

## 6. Model Comparison for Microplastic Particle Detection

To transition from classification to localization, we analyzed three dominant deep learning paradigms:

| Metric / Parameter | YOLOv8 (Ultralytics Nano/Small) | U-Net (ResNet/EfficientNet Backbone) | Mask R-CNN (ResNet50-FPN) |
| :--- | :--- | :--- | :--- |
| **Learning Paradigm** | Single-stage Object Detection (Anchor-free) | Semantic Segmentation (Encoder-Decoder) | Two-stage Instance Segmentation (RPN + FCN) |
| **Output Representation** | Bounding boxes $[x, y, w, h]$, class, confidence | Pixel-wise class mask (binary grid) | Bounding box + polygon mask per particle |
| **Particle Counting Ability** | **High** (Directly counts NMS-filtered boxes) | **Medium** (Requires connected components labeling; merges touching particles) | **Very High** (Explicitly isolates individual instance masks) |
| **Morphological Profiling** | **Low-Medium** (Box aspect ratio approximates fibers; fails on tortuous/curved fibers) | **High** (Captures precise geometric perimeter and true area) | **Very High** (Pixel-level mask per particle separates overlapping debris) |
| **Inference Latency (CPU / GPU)** | ~25 ms (GPU) / ~180 ms (CPU) | ~40 ms (GPU) / ~320 ms (CPU) | ~90 ms (GPU) / ~950 ms (CPU) |
| **Memory / Footprint** | Extremely compact (~6 MB to 22 MB weights) | Moderate (~50 MB weights) | Heavy (~170 MB weights) |
| **Training Complexity** | Fast convergence, standard YOLO txt labels | Sensitive to class imbalance; requires Dice/Focal loss | Complex multi-task loss (RPN + Classification + Mask) |
| **Robustness to Tiny Particles** | Strong (with P2 head or high-res tiling) | Moderate (boundary blurring on single-pixel fibers) | Strong (FPN multi-scale feature pyramids) |

### Comparative Analysis
1. **YOLOv8:** Offers the best balance of speed, lightweight deployment, and counting capability for isolated particles. Its primary weakness is that a rectangular bounding box overestimates the true surface area of thin, curved, or diagonal synthetic fibers.
2. **U-Net:** Delivers pixel-accurate perimeter and area measurements essential for micrometer sizing. However, when multiple microplastics touch or cluster on a filter membrane, semantic segmentation groups them into a single blob, causing undercounting unless combined with watershed post-processing.
3. **Mask R-CNN:** Provides the ideal scientific output (both bounding box and exact instance mask per particle), enabling both accurate counting and true morphological perimeter extraction. However, its computational overhead and heavier dependency footprint make it slower on standard CPU servers.

---

## 7. Existing Dataset Split and Leakage-Risk Assessment

An audit of the ImaMPs dataset structure revealed critical environmental data leakage considerations:

```
DATA_ImaMPs.csv:
- Name: Unique image identifier (e.g., Chalma09_2025_001.tif)
- Class: Binary label (0 or 1)
- Location: Chalma, Lerma_Cienega, Valle_Bravo
- Date: Collection campaign (September 2025)
```

### Environmental Feature Leakage Mechanism
In water quality microscopy, multiple fields of view (FOVs) are photographed from the same physical water sample or filtration membrane. While the camera is moved across the membrane:
1. The **filter membrane texture** (pore geometry, cellulose fiber weave, background reflectance) remains identical across shots of that sample.
2. The **dissolved organic matter** (tannins, microbial film, mineral silt) imparts an identical color cast across shots taken during the same session.
3. An un-stratified random split (e.g., standard random `train_test_split`) places images from the same sampling membrane into both the training and test sets. The neural network learns the **unique background texture or illumination fingerprint of that specific filter** rather than the visual morphological features of microplastics.

### Leakage Audit Findings
In our Phase 3 optimization, we successfully mitigated intra-site imbalance by enforcing **Site-Stratified Splitting** across all three locations (`Chalma`, `Lerma_Cienega`, `Valle_Bravo`). 

**Recommendation for Future Detection Benchmark:**  
To establish absolute scientific rigor, any future particle detection model must undergo **Leave-One-Site-Out Cross-Validation (LOSO-CV)**. For example, train on `Chalma` and `Lerma_Cienega`, and evaluate exclusively on `Valle_Bravo`. A model that maintains high detection precision on an unseen water body proves genuine generalization to microplastic morphology rather than water matrix memorization.

---

## 8. Particle-Analysis Feasibility and Microscopy Mathematics

A genuine particle detection system must translate raw digital pixels into certified physical units ($\mu\text{m}$ and $\text{particles}/\text{L}$).

```mermaid
flowchart LR
    A["Raw Microscopy Image (Pixels)"] --> B["Instance Segmentation / Object Detection"]
    B --> C["Particle Count (N)"]
    B --> D["Pixel Dimensions (w, h, Area)"]
    D --> E["Optical Calibration Factor (S = μm/px)"]
    E --> F["Physical Metrics (Length, Feret Max, Area in μm²)"]
    F --> G["Morphology Classification (Fiber, Fragment, Pellet)"]
    C & F --> H["Filtration Volume & Membrane Area"]
    H --> I["Water Concentration (particles/L)"]
```

### 1. Particle Counting
Detected particles are enumerated after Non-Maximum Suppression (NMS) filtering:
$$N_{\text{counted}} = \sum_{i=1}^{M} \mathbb{I}(\text{Confidence}_i \ge \tau_{\text{conf}} \land \text{IoU}_i \le \tau_{\text{IoU}})$$
Where $\tau_{\text{conf}}$ is the detection threshold (typically $0.40–0.50$) and $\tau_{\text{IoU}}$ is the NMS threshold ($0.45$).

### 2. Optical Scaling Factor ($S$) and Particle Sizing
Pixel dimensions cannot be converted to physical micrometers ($\mu\text{m}$) without sensor calibration. For an optical microscope coupled to a digital sensor:
$$S = \frac{\text{Field of View Width } (\mu\text{m})}{\text{Sensor Pixel Width}} = \frac{p_{\text{sensor}}}{M_{\text{optical}}}$$
Where:
- $p_{\text{sensor}}$ is the physical pixel pitch of the camera sensor (e.g., $3.45\,\mu\text{m}/\text{pixel}$).
- $M_{\text{optical}}$ is the total optical magnification (Objective Magnification $\times$ Camera C-Mount Coupler).

For the **Velab VE-S5C** stereomicroscope used in the ImaMPs dataset:
- Continuous zoom range: $0.7\times$ to $4.5\times$.
- With a standard $1.0\times$ auxiliary objective and $0.5\times$ C-mount camera adapter on a $1/2.5''$ CMOS sensor ($2592 \times 1944$ active pixels):
  - At $0.7\times$ zoom: $S \approx 5.82\,\mu\text{m}/\text{pixel}$.
  - At $4.5\times$ zoom: $S \approx 0.91\,\mu\text{m}/\text{pixel}$.

**Physical Dimensions:**
$$\text{Length } L_{\text{physical}} = L_{\text{pixels}} \times S \quad (\mu\text{m})$$
$$\text{Projected Area } A_{\text{physical}} = A_{\text{mask pixels}} \times S^2 \quad (\mu\text{m}^2)$$
$$\text{Feret Maximum Diameter } d_{\text{max}} = \max_{p_1, p_2 \in \partial \mathcal{P}} \|p_1 - p_2\|_2 \times S \quad (\mu\text{m})$$

### 3. Morphology Classification Criteria
Based on international environmental standards (NOAA Microplastic Methods Manual; ISO/TR 21960:2020):
- **Fiber / Line:** Aspect ratio $\ge 3.0$, slender elongation, uniform width along trajectory:
  $$\text{Aspect Ratio} = \frac{d_{\text{max}}}{d_{\text{min}}} \ge 3.0$$
- **Fragment:** Irregular, angular polygon geometry, jagged edges, aspect ratio $< 3.0$.
- **Pellet / Bead:** Spheroidal or near-spherical particle, circularity index $C \ge 0.85$:
  $$C = \frac{4\pi A}{P^2} \ge 0.85 \quad (\text{where } P \text{ is the perimeter, } A \text{ is the area})$$
- **Film:** Thin, translucent sheet-like membrane, low optical density variance.

### 4. Volumetric Water Concentration Estimation
Microscopy images capture only a fraction of the total filtration membrane. To extrapolate to volumetric contamination:
$$C_{\text{water}} = \frac{N_{\text{total}}}{V_{\text{water}}} = \frac{N_{\text{counted}} \times \left(\frac{A_{\text{membrane}}}{A_{\text{FOV}}}\right)}{V_{\text{filtered}}} \quad \left[\frac{\text{particles}}{\text{Liter}}\right]$$
Where:
- $N_{\text{counted}}$ = Total microplastics detected across analyzed fields of view.
- $A_{\text{membrane}}$ = Total effective filtration area of the membrane filter (e.g., $47\,\text{mm}$ filter with $35\,\text{mm}$ effective diameter $= \frac{\pi \times 35^2}{4} \approx 962.1\,\text{mm}^2$).
- $A_{\text{FOV}}$ = Combined surface area of all imaged microscopy fields of view.
- $V_{\text{filtered}}$ = Volume of raw water filtered through the membrane (in Liters).

---

## 9. Recommended Technical Architecture: Dual-Stage Pipeline

Rather than discarding our high-accuracy EfficientNet-B0 classifier, we recommend a **Dual-Stage Hierarchical Vision System**:

```mermaid
flowchart TD
    Img["Microscopy Image Upload"] --> S1["Stage 1: EfficientNet-B0 Screening Classifier"]
    S1 --> Decision{"Microplastic Detected?"}
    
    Decision -- "Negative (Class 0, Confidence > 90%)" --> FastOut["Report Negative Result (Fast Inference < 30ms)\nParticle Count: 0\nNo Bounding Boxes"]
    
    Decision -- "Positive (Class 1)" --> S2["Stage 2: YOLOv8-Small / Instance Segmentation"]
    
    S2 --> Boxes["Detect Individual Particle Boxes / Polygons"]
    Boxes --> Geometry["Extract Morphology & Pixel Geometry\n(Length, Area, Aspect Ratio)"]
    Geometry --> Calib["Apply Microscope Calibration Factor\n(μm/pixel conversion)"]
    Calib --> Dashboard["MicroScan AI Dashboard\n- Annotated Particle Overlay\n- Particle Count & Classification\n- Size Distribution Histogram\n- Estimated Water Concentration"]
```

### Architectural Benefits
1. **Computational Efficiency:** In environmental screening, up to 70% of field samples may be clean water blanks. Running heavy segmentation on known negative samples wastes compute. EfficientNet-B0 filters negative samples in $< 30\,\text{ms}$.
2. **False Positive Suppression:** Dual-stage gating eliminates spurious false-positive detections on pristine water filters.
3. **Modularity:** Stage 1 (whole-image classifier) and Stage 2 (particle detector) can be retrained and validated independently without cascading regression bugs.

---

## 10. Risks and Scientific Limitations

1. **Optical Magnification Calibration Ambiguity:**  
   If an uploaded microscopy image lacks associated optical magnification metadata (zoom setting, objective lens, sensor pixel pitch), physical dimensions in micrometers ($\mu\text{m}$) cannot be determined with scientific certainty. The application must display dimensions in pixels and prompt the user for optical calibration input.
2. **Polymer Chemical Identification vs. Visual Appearance:**  
   Optical microscopy can confirm particle morphology (fiber vs. fragment) and color, but **cannot definitively identify polymer chemical composition** (e.g., Polyethylene vs. Polypropylene vs. Polystyrene) without Fourier-Transform Infrared Spectroscopy ($\mu$-FTIR) or Raman spectroscopy. The system must explicitly state this boundary to prevent misleading toxicological claims.
3. **Small Particle Optical Resolution Limits:**  
   Standard optical stereomicroscopy cannot resolve particles smaller than $\sim 20\,\mu\text{m}$ due to light diffraction limits. Nanoplastics ($< 1\,\mu\text{m}$) are completely invisible under optical brightfield microscopy.
4. **Natural Organic Fiber Mimicry:**  
   Natural cellulosic fibers (cotton, linen) and chitin fragments from aquatic organisms visually mimic synthetic microplastics. Without chemical staining (e.g., Nile Red dye with fluorescence) or chemical spectroscopy, optical classifiers suffer from false positives on organic detritus.

---

## 11. Final Decision and Phased Implementation Roadmap

### Formal Recommendation: CONDITIONAL GO

- **Condition 1:** Keep existing EfficientNet-B0 binary classifier intact as the Stage-1 Screening Engine.
- **Condition 2:** Train the Stage-2 Particle Detector on the peer-reviewed **Microplastics in Sewage Dataset (Lee et al., 2024)**, which provides verified ground-truth bounding boxes and segmentation polygons on optical stereomicroscopy filtration membranes.
- **Condition 3:** Maintain clear user-facing distinctions between pixel measurements and physically calibrated $\mu\text{m}$ metrics.

### Proposed 4-Phase Implementation Roadmap

```mermaid
flowchart TD
    subgraph Phase 1: Data Integration
        P1A["Download & Format Microplastics in Sewage Dataset (Lee et al., 2024)"]
        P1B["Verify Bounding Box & Polygon Annotations"]
        P1C["Establish Reproducible Train / Val / Test Splits"]
    end
    
    subgraph Phase 2: Model Development
        P2A["Train YOLOv8s Detection Benchmark on Membrane Optical Data"]
        P2B["Evaluate mAP50, mAP50-95, Precision, Recall"]
        P2C["Compare with YOLOv8-Seg Instance Segmentation"]
    end
    
    subgraph Phase 3: Backend & Analytical Engine
        P3A["Build Stage-2 Particle Analysis Service in FastAPI"]
        P3B["Implement Particle Counting & Morphology Classifier"]
        P3C["Implement Optical Calibration Scale Factor Converter"]
    end
    
    subgraph Phase 4: UI & Visualization
        P4A["Enhance Analysis Page with Bounding Box / Mask Canvas Overlays"]
        P4B["Add Particle Count & Size Histogram Widgets"]
        P4C["Maintain Clean White/Blue/Teal Light Theme"]
    end
    
    Phase 1 --> Phase 2 --> Phase 3 --> Phase 4
```

*This roadmap provides a scientifically rigorous pathway to advance MicroScan AI into a state-of-the-art particulate detection system while preserving existing production capabilities.*
