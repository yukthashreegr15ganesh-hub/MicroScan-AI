# Phase 5: Scientific Microscope Calibration Protocol
**MicroScan AI — AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning**  
**Date:** November 2026  
**Document Code:** PROTOCOL-CALIB-01  
**Status:** Approved Standard Operating Procedure (SOP)  

---

## 1. Objective & Scope

This protocol establishes the mandatory standard operating procedure for deriving, validating, and applying optical-to-physical dimension conversion factors in MicroScan AI. 

### Core Scientific Directives:
1. **No Universal Default Factor:** The historical test factor of $1.85\,\mu\text{m/px}$ must **never** be applied automatically to user specimens. Microscope sensor pixel pitches, objective focal lengths, camera C-mount reducers ($0.5\times$, $0.7\times$, $1.0\times$), and optical tube lengths vary between laboratories.
2. **Mandatory Certified Calibration Graticule:** Calibration must be performed using a physical stage micrometer (e.g. $1.0\text{ mm}$ divided into $100$ increments of $10\,\mu\text{m}$, NIST-traceable or ISO/IEC 17025 accredited).
3. **Profile Separation:** Separate calibration profiles must be maintained for each objective lens ($4\times$, $10\times$, $20\times$, $40\times$) and imaging resolution. A factor derived at $10\times$ must **never** be silently applied to a $40\times$ image.
4. **Pixel-Only Fallback:** In the absence of an explicit, validated calibration factor, the system must strictly report all dimensions in raw pixel units (`px`, `px²`).

---

## 2. Derivation Mathematics & Formula

The spatial calibration scale factor $S$ in micrometres per pixel ($\mu\text{m/pixel}$) is defined as:

$$S = \frac{D_{\text{known}}}{P_{\text{measured}}}$$

Where:
- $D_{\text{known}}$: Certified physical distance on the stage micrometer in micrometres ($\mu\text{m}$).
- $P_{\text{measured}}$: Measured length in the digital microscopy image in pixels ($\text{px}$).

### Dimensional Estimations for Bounding Boxes:
When calibration factor $S$ is active:
- $\text{Width}_{\mu\text{m}} = \text{Width}_{\text{px}} \times S$
- $\text{Height}_{\mu\text{m}} = \text{Height}_{\text{px}} \times S$
- $\text{Bounding Area}_{\mu\text{m}^2} = \text{Bounding Area}_{\text{px}^2} \times S^2$
- $\text{Estimated Major Dimension}_{\mu\text{m}} = \max(\text{Width}_{\mu\text{m}}, \text{Height}_{\mu\text{m}})$

*Scientific Caveat:* All physical dimensions are **calibrated rectangular estimates** of the 2D bounding envelope, not true segmented particle volume.

---

## 3. Step-by-Step Laboratory Calibration Procedure

1. **Mount Stage Micrometer:** Clean the certified stage micrometer with optical lens paper and place securely on the stereomicroscope mechanical stage.
2. **Select Target Objective & Illumination:** Engage the desired objective lens (e.g. $10\times$). Adjust Kohler or ring-light illumination to achieve maximum contrast on the graticule ruling.
3. **Capture Calibration Image:** Using the exact camera resolution and software aspect ratio intended for specimen scanning, capture a sharp image of the micrometer scale.
4. **Measure Reference Pixel Span:** In MicroScan AI's Calibration Tool or image analysis software, measure the distance between $N$ division marks:
   - Example: Across $50$ divisions of $10\,\mu\text{m}$ ($D_{\text{known}} = 500\,\mu\text{m}$), the line spans $270.27$ pixels.
   - Result: $S = 500 / 270.27 = 1.85\,\mu\text{m/pixel}$.
5. **Save to Laboratory Profile:** Record:
   - Profile Name (e.g. `Velab_VE-S5C_10x_FullRes`)
   - Objective Magnification (`10x`)
   - Known Distance ($\mu\text{m}$)
   - Measured Distance ($\text{px}$)
   - Camera & Microscope Model
6. **Periodic Recalibration:** Re-calibrate whenever optical components, C-mount adapters, or digital camera binning modes are modified.

---

## 4. System Enforcement Rules

- **Zero-Value & Negative Input Rejection:** Input $D_{\text{known}} \le 0$ or $P_{\text{measured}} \le 0$ must trigger immediate validation errors (HTTP 422).
- **Profile Tagging:** Every analysis record that utilizes calibration must permanently store the specific `profile_name` and `calibration_factor` applied.
- **Explicit Labeling:** All UI headers and reports must label calibrated measurements as:
  > *"Calibrated Dimensional Estimate ($\mu\text{m}$) — Profile: [Profile Name]"*
- **No Polymer Claim:** Standard optical calibration provides spatial scale only; it does **not** provide spectroscopic chemical confirmation (FTIR/Raman required).
