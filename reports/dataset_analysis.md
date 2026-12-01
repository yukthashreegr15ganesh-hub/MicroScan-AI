# Dataset Analysis Report: ImaMPs Freshwater Microplastics Image Dataset

## 1. Executive Summary & Dataset Source

The primary dataset investigated and incorporated into **MicroScan AI** is **ImaMPs** (*Images of Microplastics in Freshwater from tourist areas in the State of Mexico, Mexico*).

- **Official Zenodo Record:** [10.5281/zenodo.18027599](https://doi.org/10.5281/zenodo.18027599)
- **Publication Year:** 2025
- **Digital Object Identifier (DOI):** `10.5281/zenodo.18027599`
- **Hosting Repository:** Zenodo Open Science Repository
- **License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`)
- **Citation:**
  > Alejo, R., Guzmán-Ponce, A., Villegas Camacho, O., Illescas, J., González-Ruiz, J. L., & Francisco Valencia, I. (2025). *ImaMPs: Extensive image dataset of microplastics in freshwater from tourist areas in the State of Mexico, Mexico*. Zenodo. https://doi.org/10.5281/zenodo.18027599

---

## 2. Dataset Files & Archive Inspection

The official Zenodo repository contains four primary downloadable components:

| Filename | File Size | Description | Local Status |
| :--- | :--- | :--- | :--- |
| `DATA_ImaMPs.csv` | 362 KB | Master metadata index (6,000 image entries) | Fully downloaded & verified |
| `Technical_Specifications_VE-S5C_ENG.pdf` | 226 KB | Technical datasheet of the Velab VE-S5C microscope | Fully downloaded & verified |
| `CLASE_0.zip` | 13.48 GB (14,475,467,956 bytes) | 3,000 raw TIFF microscopy images without microplastics | Inspected via remote HTTP Range streaming; stratified samples extracted |
| `CLASE_1.zip` | 14.07 GB (15,107,538,911 bytes) | 3,000 raw TIFF microscopy images with microplastics | Inspected via remote HTTP Range streaming; stratified samples extracted |

---

## 3. Metadata Analysis & Class Distribution

The metadata lookup table `DATA_ImaMPs.csv` was programmatically analyzed with `pandas`:

- **Total Registered Images:** 6,000 unique records
- **Class Balance:** Perfectly balanced 50:50 distribution
  - **Class_0 (`N_Microplastics`):** 3,000 images (50.0%)
  - **Class_1 (`Microplastics`):** 3,000 images (50.0%)

### Distribution by Freshwater Sampling Site

Water samples were obtained in situ from three key hydrological and tourist zones in the State of Mexico:

| Sampling Location | Class_0 (`N_Microplastics`) | Class_1 (`Microplastics`) | Total Images |
| :--- | :--- | :--- | :--- |
| **"Miguel Alemán" Dam (Valle de Bravo)** | 1,000 | 1,001 | 2,001 |
| **Chalma Sanctuary River (Ocuilan)** | 1,000 | 1,000 | 2,000 |
| **"Las Ciénegas de Lerma" Wetlands (Lerma)** | 1,000 | 999 | 1,999 |
| **Total** | **3,000** | **3,000** | **6,000** |

---

## 4. Image Format, Dimensions & Microscopy Hardware

### Imaging Hardware
- **Microscope:** Velab VE-S5C stereoscopic optical microscope.
- **Filter Membrane:** Cellulose nitrate / cellulose ester membranes (0.22 µm pore size) used during freshwater filtration.
- **Illumination:** Adjustable RGB optical bands and stereoscopic zoom.

### Technical Image Specifications
- **Container Format:** Tagged Image File Format (`.tif` / TIFF).
- **Color Space:** 24-bit Truecolor RGB (3 channels, 8 bits per channel, `uint8`).
- **Native Resolutions in Dataset:**
  - **$2040 \times 1528$ pixels:** 4,272 images (71.2% of dataset)
    - 2,226 Microplastics, 2,046 Non-Microplastics
  - **$1016 \times 760$ pixels:** 1,728 images (28.8% of dataset)
    - 774 Microplastics, 954 Non-Microplastics

---

## 5. Data Integrity & Verification

1. **Missing Files / Corrupted Headers:**
   - Both zip archives were verified using HTTP Range requests against Zenodo's central directory.
   - Zero missing entries in `DATA_ImaMPs.csv` (no null values across IDE, Name, Site, Date, Label_Class, or Size).
   - Zero duplicate filenames across the 6,000 entries.
2. **Extraction Strategy:**
   - To accommodate local storage constraints (local C: drive free space is 4.05 GB; full uncompressed dataset requires ~28 GB), a Python seekable range-request client (`RemoteZipFile`) was built.
   - A stratified subset of 60 real TIFF images (30 Class 0, 30 Class 1) was downloaded directly into `ml/dataset/raw/CLASE_0` and `ml/dataset/raw/CLASE_1`, representing all three collection sites and both resolutions.

---

## 6. Investigation of Additional Datasets & Domain Transfer Restrictions

In addition to ImaMPs, other microplastic datasets were evaluated:

1. **MP-Set (Fluorescence Microscopy / Nile Red staining):**
   - Uses Nile Red fluorophore dye excited under specific ultraviolet/blue light wavelengths.
   - *Reason for non-merging:* Optical stereomicroscopy (ImaMPs) captures natural light reflection and physical membrane texture; fluorescence captures distinct emission signals on black backgrounds. Blindly merging these domains would cause severe covariate shift and feature confusion.
2. **Microplastic Hyperspectral Imaging (HSI/FTIR Plankton samples):**
   - Contains multi-band infrared spectra rather than standard optical microscopy.
   - *Reason for non-merging:* Fundamentally different sensor physics (chemical absorption vs. visible optical scattering).
3. **SEM / Electron Microscopy Micrographs:**
   - High-vacuum nanoscale grayscale electron scans.
   - *Reason for non-merging:* Grayscale nanoscale textures are incompatible with stereomicroscopic RGB color distributions.

**Conclusion:** To maintain scientific rigor and prevent domain contamination, MicroScan AI trains exclusively on real optical stereomicroscopy samples from the ImaMPs standard.

---

## 7. Dataset Limitations

1. **Image-Level vs. Particle-Level Annotations:** The official ImaMPs dataset provides strictly binary image-level labels (`Class_0` vs. `Class_1`). It does *not* provide ground-truth bounding box coordinates (`[xmin, ymin, xmax, ymax]`) or per-pixel segmentation masks. Therefore, image classification is scientifically sound, whereas claiming automated morphology categorization (fiber vs. fragment) without verified per-particle ground truth would be scientifically invalid.
2. **Varied Optical Scale:** Two distinct sensor resolutions ($2040 \times 1528$ and $1016 \times 760$) are present in the dataset due to different camera zoom levels on the Velab VE-S5C microscope, necessitating resolution normalization during preprocessing.
