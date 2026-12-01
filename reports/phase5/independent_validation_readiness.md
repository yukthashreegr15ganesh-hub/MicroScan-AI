# Phase 5: Independent Validation Readiness Assessment
**MicroScan AI — AI-Powered Microplastic Detection in Water Using Computer Vision and Deep Learning**  
**Date:** November 2026  
**Status:** Completed & Empirically Documented  

---

## 1. Executive Summary

A critical scientific question in environmental deep learning is whether held-out test partitions represent genuinely independent, out-of-distribution evaluation benchmarks.

This audit investigated:
1. **Prior Exposure & Re-use:** The 202-image test split was used in Phase 2 baseline benchmarking and re-evaluated during Phase 2.5 hyperparameter selection. Therefore, it is mathematically **compromised as an untouched test set**.
2. **Acquisition Sequence Interleaving:** The 1,935 images originate from a continuous acquisition sequence (`00000.jpg` through `01934.jpg`). In Phase 1, partitions were assigned pseudo-randomly across interleaved indices (e.g. `00002` train, `00003` test, `00004` train).
3. **Temporal & Optical Leakage Risk:** Adjacent frames frequently share identical filter membrane background textures, illumination gradients, optical aberrations, and particulate debris.
4. **Readiness Verdict:** **NOT READY FOR CLAIMED INDEPENDENT GENERALIZATION**. The system cannot claim independent field validation until evaluated on completely distinct external water bodies, distinct microscope hardware, and independent operators.

---

## 2. Sequence Analysis & Split Assignment Patterns

An empirical analysis of split assignments across all 1,935 sequential images revealed tight interleaving of consecutive frames:

```
00000.jpg -> train
00001.jpg -> train
00002.jpg -> train
00003.jpg -> test   <-- Interleaved test frame
00004.jpg -> train  <-- Immediately preceded & followed by training frames
00005.jpg -> val
00006.jpg -> val
00007.jpg -> test   <-- Interleaved test frame
00008.jpg -> val
00009.jpg -> val
00010.jpg -> train
00011.jpg -> test
00012.jpg -> test
00013.jpg -> train
```

### Risk of Micro-Field Overlap:
In automated stereomicroscopy raster scanning:
- Sequential frames often overlap spatially by $10-30\%$ to ensure complete membrane coverage.
- Sequential frames capture the exact same cellulose pore structure, lighting conditions, and camera sensor fixed-pattern noise (FPN).
- Evaluating a model on `00003.jpg` when `00002.jpg` and `00004.jpg` were in the training set allows convolutional kernels to memorize background membrane textures rather than genuine generalizable microplastic morphology.

---

## 3. Metadata Availability & Split Leakage Audit

### 3.1 Metadata Inspection
- **Original Source:** *Microplastics in Sewage Dataset* (Lee et al., 2024, DOI: 10.3390/microplastics3020016).
- **Available Files on Disk:** Extracted images and binary mask annotations.
- **External Batch / Site Metadata:** The archive provided flat sequential filenames (`00000.jpg` to `01934.jpg`). No auxiliary CSV or tabular metadata specifying water treatment facility IDs, sampling dates, filtration batches, or stage (influent vs effluent) was included in the public release.
- **Scientific Scoping Rule:** In accordance with scientific integrity rules, **we do not fabricate or hallucinate grouping identifiers**. The absence of site-level grouping metadata is documented here as an inherent structural limitation of the published benchmark.

### 3.2 Cross-Split Duplicate Hash Audit
- Exact cryptographic SHA-256 duplicate image hashes across splits: **0 collisions**.
- While no identical duplicate images exist, sequential spatial correlation remains an unmitigated risk.

---

## 4. Requirements for Genuine Independent Laboratory Validation

To establish true operational readiness for environmental water surveillance, an independent validation study must satisfy the following strict criteria:

1. **Hardware Independence:** Evaluation on imagery captured with a different microscope (e.g. Leica, Olympus, or Nikon stereomicroscope) and different camera sensors.
2. **Geographical & Source Independence:** Samples from distinct geographic basins (e.g. agricultural runoff, freshwater lakes, marine estuaries) rather than a single municipal sewage facility.
3. **Filter Membrane Diversity:** Testing across different filtration substrates (e.g. polycarbonate track-etched, cellulose nitrate, glass fiber, silicon membrane filters).
4. **Operator Independence:** Samples prepared and annotated by independent environmental analysts with inter-annotator agreement ($\kappa \ge 0.85$).
5. **Spectroscopic Verification Pairing:** Subsetting optical test detections with paired $\mu$-FTIR (Fourier Transform Infrared Spectroscopy) or $\mu$-Raman spectroscopy to independently confirm true synthetic polymer identity.

---

## 5. Formal Recommendations

- **Do Not Reorganize Splits:** In accordance with preservation constraints, the existing split files `splits/*.txt` are preserved to maintain comparability with published Phase 1–4 reports.
- **Mandatory Reporting Disclosure:** All model metrics must be reported as *in-distribution held-out validation*, never as *independent field generalization*.
