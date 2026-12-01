# Phase 5: Measurement and Counting Integrity Report
**MicroScan AI — AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning**  
**Date:** November 2026  
**Status:** Completed & Empirically Verified  

---

## 1. Executive Summary

This report establishes the measurement boundaries, quantitative integrity, and limitations of particle counts and morphological metrics produced by MicroScan AI.

### Critical Declarations:
1. **Bounding Box Area $\neq$ True Particle Area:** Bounding box area ($\text{width} \times \text{height}$) is an outer rectangular bounding envelope. It severely overestimates actual microplastic particle area—by $150\%$ to $350\%$ for diagonal or curved fibers, and by $20\%$ to $80\%$ for irregular shards. The UI and documentation must never label bounding-box area as "true particle area".
2. **AI Particle Count $\neq$ True Sample Count:** Because the model achieves an empirical recall of $38.3\%$ ($34.89\%$ multi-threshold mAP), it misses roughly 6 out of every 10 annotated particles. AI-predicted counts are **preliminary exploratory candidates**, not certified volumetric counts.
3. **No Concentration Per Litre:** Calculating volumetric particle concentration (particles/L) is scientifically invalid without a documented, certified water sampling volume, pre-treatment digestion recovery rate, and total membrane filtration area calculation. MicroScan AI does not report concentration per litre.

---

## 2. Morphological Metric Audits

### 2.1 Bounding Box Dimensions & Aspect Ratio
The detector reports:
- $\text{width\_px} = x_2 - x_1$
- $\text{height\_px} = y_2 - y_1$
- $\text{area\_px2} = \text{width\_px} \times \text{height\_px}$
- $\text{aspect\_ratio} = \max(\text{width}, \text{height}) / \min(\text{width}, \text{height})$

### 2.2 Mathematical Error in Bounding Box Area
For an elongated fiber of thickness $t = 10\text{ px}$ and length $L = 200\text{ px}$ aligned at a $45^\circ$ angle:
- True Particle Area $\approx 10 \times 200 = 2,000\text{ px}^2$.
- Axis-aligned Bounding Box:
  - $\text{Width} = L \cos(45^\circ) \approx 141.4\text{ px}$
  - $\text{Height} = L \sin(45^\circ) \approx 141.4\text{ px}$
  - $\text{Bounding Box Area} \approx 141.4 \times 141.4 \approx 20,000\text{ px}^2$.
- **Overestimation Factor:** **10× (1,000%)!**
- *Conclusion:* Labeling bounding-box area as particle area is scientifically deceptive. All UI elements must strictly label this metric as **"Bounding-Box Area (2D Envelope)"**. True cross-sectional area requires instance segmentation masks (e.g. YOLOv8-seg or Mask R-CNN), which is a future roadmap item.

---

## 3. Counting Integrity & Non-Maximum Suppression (NMS)

### 3.1 Overlapping & Clustered Particles
Under dense specimen conditions ($> 25$ particles/image), particulates frequently touch or overlap on the filtration membrane.
- The detector uses standard greedy NMS with $\text{IoU} = 0.40$.
- When two touching fragments have overlapping bounding boxes exceeding $\text{IoU} = 0.40$, NMS discards the lower-confidence particle as a duplicate, causing an artificial reduction in count.
- Conversely, when a single long curved fiber is detected in segments, NMS may fail to merge them, inflating the count.

### 3.2 Maximum Detection Limit ($max\_det$)
- The default limit is set to $515$ detections per image.
- In our test set audit, the maximum particle count in any single image was $214$ particles.
- Therefore, the $515$ threshold does not artificially clip genuine detections in current benchmark datasets, but protects memory against runaway predictions on noisy textures.

---

## 4. Concentration Estimation Restrictions

Estimating contamination levels in water requires the standard volumetric equation:

$$C_{\text{water}} = \frac{N_{\text{total\_filter}}}{V_{\text{filtered}} \times R_{\text{recovery}}}$$

Where:
- $N_{\text{total\_filter}}$: Total microplastics on the entire membrane filter ($A_{\text{membrane}} / A_{\text{FOV}} \times N_{\text{FOV}}$).
- $V_{\text{filtered}}$: Exact volume of freshwater or wastewater vacuum-filtered (in Litres).
- $R_{\text{recovery}}$: Chemical digestion recovery efficiency ($\%$ of microplastics preserved after $\text{H}_2\text{O}_2$/Fenton reaction).

Because an arbitrary uploaded image lacks certified $V_{\text{filtered}}$, known membrane grid coordinates, and digestion recovery documentation:
> **MANDATORY POLICY:** MicroScan AI shall **never** report particle concentration per litre, contamination index, or regulatory safety compliance scores.

---

## 5. Summary of Required UI Labeling Changes

| Legacy / Informal Label | Required Scientifically Accurate Term |
|---|---|
| "Detected Particles" | "AI-Predicted Candidate Particles" |
| "Particle Area" | "Bounding-Box Envelope Area" |
| "Particle Size" | "Calibrated Dimensional Estimate" |
| "Particle Count" | "Predicted Bounding Boxes (Unverified)" |
| "Total Count" | "AI Count vs. Human-Verified Count" |
