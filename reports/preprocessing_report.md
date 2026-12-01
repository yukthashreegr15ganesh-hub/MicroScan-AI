# Data Preprocessing & Validation Report: MicroScan AI

## 1. Objectives & Methodological Principles

Microscopic optical identification of microplastics requires strict adherence to computer vision preprocessing standards. Unlike macroscopic object detection where scale and orientation variations are often arbitrary, stereomicroscopic images of suspended water particulates present specific physical characteristics:
- Particulates are illuminated with directional and ambient optical bands.
- Particulates vary from micro-fibers ($<50\,\mu\text{m}$) to irregular fragments.
- Membrane background textures possess subtle cellulose matrix patterns.

Hence, transformations that distort aspect ratios or wash out particle boundaries must be rigorously avoided.

---

## 2. Image Pipeline Architecture

The preprocessing pipeline (`ml/preprocessing/pipeline.py`) implements a five-stage standardized procedure:

```
Raw Multiformat Images (.tif, .png, .jpg)
                  │
                  ▼
         Integrity Verification (PIL .verify())
                  │
                  ▼
         RGB Color Space Standardization
                  │
                  ▼
      Stratified Partitioning (70% / 15% / 15%)
                  │
                  ├─────────────────────────────┬─────────────────────────────┐
                  ▼                             ▼                             ▼
            Train Split                    Val Split                     Test Split
                  │                             │                             │
    Scientific Augmentation             Deterministic Resize           Deterministic Resize
    (Rot 90°, Flip, Jitter)                  (224x224)                      (224x224)
                  │                             │                             │
    Bilinear Resize (224x224)                   │                             │
                  │                             │                             │
    Standard Tensor Normalization       Standard Tensor Normalization Standard Tensor Normalization
   (mean=[0.485,0.456,0.406])          (mean=[0.485,0.456,0.406])    (mean=[0.485,0.456,0.406])
```

---

## 3. Data Leakage Prevention

A fundamental flaw in naive machine learning workflows is applying augmentation prior to splitting, which allows perturbed variants of the same physical microscope field to leak into validation or test sets.

**Guarantees in MicroScan AI:**
1. **Split-First Policy:** The master raw image set is partitioned into disjoint index sets before any transformation or augmentation.
2. **Deterministic Validation & Testing:** Validation and test images undergo strictly non-destructive bilinear interpolation to $224 \times 224$ pixels and channel normalization. Zero augmentations are applied to test or validation splits.
3. **Traceability:** Every processed file maintains an exact mapping back to its source Zenodo record in `ml/dataset/processed/split_manifest.csv`.

---

## 4. Stratified Dataset Distribution

The dataset was split using stratified sampling based on actual metadata labels:

| Partition | Class 0 (No Microplastics) | Class 1 (Microplastics Present) | Total Processed Samples | Percentage of Base Samples |
| :--- | :--- | :--- | :--- | :--- |
| **Train (augmented $3\times$)** | 63 | 63 | **126** | ~70% (21 base images $\times$ 3 per class) |
| **Validation (unaltered)** | 5 | 4 | **9** | ~15% |
| **Test (held-out unaltered)** | 5 | 5 | **10** | ~15% |
| **Total** | **73** | **72** | **145** | **100%** |

---

## 5. Normalization Parameters

Pixel intensities are scaled to $[0.0, 1.0]$ and standardized per-channel according to the ImageNet distribution:
$$\mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$
$$x_{\text{normalized}} = \frac{x - \mu}{\sigma}$$
This aligns the feature representations with transfer learning feature extractors (ResNet50, MobileNetV2) and prevents gradient explosion in custom CNNs.
