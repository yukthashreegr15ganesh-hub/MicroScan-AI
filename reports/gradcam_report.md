# Explainable AI (Grad-CAM) Methodology & Evaluation Report: MicroScan AI

## 1. Introduction & Objectives

In automated environmental microscopy, deep learning models are frequently deployed as "black box" classifiers. To build scientific trust, facilitate expert verification, and detect potential spatial artifacts, **MicroScan AI** integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** into its core inference pipeline and user interface.

### Objectives
1. Provide spatial explainability for every microscopy specimen analyzed.
2. Reveal which optical regions (particulate boundaries, refractive variations, or background textures) drive the neural network's decision.
3. Establish a clear scientific boundary between coarse gradient-weighted receptive field heatmaps and calibrated instance segmentation masks.

---

## 2. Mathematical Formulation of Grad-CAM

Grad-CAM computes visual explanations by utilizing the gradients flowing into the final convolutional layer of the network.

### Step 1: Neuron Importance Weights
Let $y^c$ denote the model's output score (logit) for target class $c \in \{\text{No Microplastic}, \text{Microplastic Present}\}$, and let $A^k \in \mathbb{R}^{u \times v}$ represent the activation map of channel $k$ in the final convolutional layer.

The gradient of the score $y^c$ with respect to activation map $A^k$ is spatially pooled using global average pooling:

$$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^u \sum_{j=1}^v \frac{\partial y^c}{\partial A_{i,j}^k}$$

where $Z = u \times v$ represents the spatial dimensions of the feature map. The weight $\alpha_k^c$ captures the importance of feature channel $k$ for class $c$.

### Step 2: Rectified Weighted Combination
A linear combination of forward activation maps is computed and passed through a Rectified Linear Unit (ReLU) to retain features that exert a positive influence toward the target class:

$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)$$

Features that correlate negatively with class $c$ are filtered out by the ReLU operator.

### Step 3: Normalization & Bilinear Overlay
The coarse activation map $L^c \in \mathbb{R}^{7 \times 7}$ is min-max normalized to $[0.0, 1.0]$:

$$L_{\text{norm}}^c = \frac{L^c - \min(L^c)}{\max(L^c) - \min(L^c) + \epsilon}$$

It is then bicubically upsampled to match the native specimen dimensions ($W \times H$) and blended with the original 3-channel optical image using a perceptually uniform colormap (Turbo / Jet):

$$I_{\text{overlay}} = (1 - \alpha) \cdot I_{\text{original}} + \alpha \cdot \text{Colormap}(L_{\text{norm}}^c), \quad \alpha = 0.45$$

---

## 3. Architecture Target Layers

Grad-CAM targets the deepest convolutional stage prior to global average pooling:

| Architecture | Target Layer in PyTorch | Feature Map Resolution |
| :--- | :--- | :--- |
| **EfficientNet-B0 (Production Model)** | `model.features[-1]` | $7 \times 7 \times 1280$ |
| **ResNet18** | `model.layer4[-1]` | $7 \times 7 \times 512$ |
| **MobileNetV2** | `model.features[-1]` | $7 \times 7 \times 1280$ |
| **CustomCNN** | `model.features[12]` (Block 4 Conv2d) | $14 \times 14 \times 256$ |

---

## 4. Interpretation Guidelines for Environmental Researchers

When reviewing the side-by-side visualization on the Analysis page:

```
[Original Specimen]                     [Grad-CAM Saliency Overlay]
-------------------                     ---------------------------
Microscope Field (RGB)      =====>      Warm Colors (Red, Orange, Yellow): Strongest positive influence
Filter Membrane Texture                 Cool Colors (Blue, Purple): Minimal/neutral contribution
Particulate Inclusions                  Dark Background: Inactive background filter matrix
```

1. **True Positive Microplastic Detections:**
   The saliency heatmap focuses tightly on high-contrast particulate silhouettes, optical edges, and sharp light-scattering boundaries characteristic of synthetic polymer fragments and fibers.
2. **Negative Controls (Clean Filters):**
   The activation map exhibits diffuse, low-intensity background activations distributed evenly across the cellulose membrane, indicating the absence of localized particulate anomalies.
3. **Artifact / Debris Detection:**
   If the heatmap highlights an irregular edge or organic clump, the researcher can immediately spot potential false positive triggers (such as wetland organic detritus).

---

## 5. Critical Academic Disclosures & Limitations

1. **Receptive Field Coarseness:**
   The feature maps at the final convolutional stage have a native resolution of $7 \times 7$ pixels ($32\times$ downsampling from the $224 \times 224$ input). While bicubic interpolation yields a smooth heatmap overlay, the effective spatial resolution reflects receptive fields, **not single-pixel boundaries**.
2. **Not a Particle Segmentation Mask:**
   Grad-CAM heatmaps must **never** be cited or reported as:
   - Precise polygon bounding boxes.
   - Instance segmentation masks (such as Mask R-CNN or U-Net masks).
   - Quantitative particle area or perimeter measurements ($\mu\text{m}^2$).
   - Automated particle counts.
3. **Scientific Scoping:**
   Quantitative particle counting and morphological categorization (fibers, fragments, pellets, films, foams) remain formally designated as future extensions contingent upon the availability of ground-truth pixel-level mask annotations.
