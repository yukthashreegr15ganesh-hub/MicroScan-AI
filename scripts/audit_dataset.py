import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from PIL import Image

sys.path.append(os.path.abspath("."))

def compute_image_hash(filepath):
    """Computes SHA-256 and average perceptual hash of image pixels."""
    with open(filepath, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()
    
    with Image.open(filepath) as img:
        img_gray = img.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
        arr = np.array(img_gray)
        avg = arr.mean()
        phash = "".join(["1" if p > avg else "0" for p in arr.flatten()])
        
    return file_hash, phash

def audit_dataset():
    print("="*60)
    print("TASK 1: DATASET AUDIT & LEAKAGE INVESTIGATION")
    print("="*60)
    
    raw_dir = "ml/dataset/raw"
    processed_dir = "ml/dataset/processed"
    manifest_path = os.path.join(processed_dir, "split_manifest.csv")
    
    # 1. Check raw dataset files
    c0_files = [f for f in os.listdir(os.path.join(raw_dir, "CLASE_0")) if f.lower().endswith((".tif", ".png"))]
    c1_files = [f for f in os.listdir(os.path.join(raw_dir, "CLASE_1")) if f.lower().endswith((".tif", ".png"))]
    print(f"Raw CLASE_0 count: {len(c0_files)}")
    print(f"Raw CLASE_1 count: {len(c1_files)}")
    
    # 2. Inspect Split Manifest
    if os.path.exists(manifest_path):
        manifest = pd.read_csv(manifest_path)
        print(f"\nManifest loaded ({len(manifest)} base images):")
        print(pd.crosstab(manifest["split"], manifest["label"], margins=True))
        print("\nManifest distribution across sites if available:")
        if "Site" in manifest.columns:
            print(pd.crosstab(manifest["split"], manifest["Site"]))
        else:
            print("Site column not directly in manifest. Joining with DATA_ImaMPs.csv...")
            meta = pd.read_csv("ml/dataset/raw/DATA_ImaMPs.csv", skiprows=2)
            manifest["clean_name"] = manifest["filename"].apply(lambda x: os.path.splitext(x)[0])
            joined = manifest.merge(meta, left_on="clean_name", right_on="Name", how="left")
            print(pd.crosstab(joined["split"], joined["Site"]))
            print("\nDistribution across Size:")
            print(pd.crosstab(joined["split"], joined["Size"]))
            print("\nDistribution of Label vs Split vs Site:")
            print(pd.crosstab([joined["split"], joined["label"]], joined["Site"]))
    
    # 3. Check for duplicates / identical images
    print("\n--- Checking for Duplicates across Raw Images ---")
    file_hashes = {}
    phashes = {}
    duplicates = []
    perceptual_dups = []
    
    all_raw = []
    for f in c0_files:
        all_raw.append((os.path.join(raw_dir, "CLASE_0", f), "CLASE_0", f))
    for f in c1_files:
        all_raw.append((os.path.join(raw_dir, "CLASE_1", f), "CLASE_1", f))
        
    for path, cfolder, fname in all_raw:
        fhash, phash = compute_image_hash(path)
        if fhash in file_hashes:
            duplicates.append((fname, file_hashes[fhash]))
        else:
            file_hashes[fhash] = (cfolder, fname)
            
        if phash in phashes:
            perceptual_dups.append((fname, phashes[phash]))
        else:
            phashes[phash] = (cfolder, fname)
            
    print(f"Exact byte duplicates found: {len(duplicates)}")
    if duplicates:
        print("Duplicates:", duplicates)
        
    print(f"Perceptually identical images (distance=0): {len(perceptual_dups)}")
    if perceptual_dups:
        print("Perceptual duplicates (exact same low-frequency pattern):", perceptual_dups)
        
    # 4. Check for leakage between splits in processed directory
    print("\n--- Checking for Data Leakage Across Processed Splits ---")
    splits = ["train", "val", "test"]
    split_images = {s: [] for s in splits}
    for s in splits:
        for c in ["0", "1"]:
            cdir = os.path.join(processed_dir, s, c)
            if os.path.exists(cdir):
                for f in os.listdir(cdir):
                    # strip augmentation suffix to get base filename
                    base = f.replace("_rot90", "").replace("_fliph", "").replace(".png", "")
                    split_images[s].append((base, c, f))
                    
    train_bases = set(b for b, c, f in split_images["train"])
    val_bases = set(b for b, c, f in split_images["val"])
    test_bases = set(b for b, c, f in split_images["test"])
    
    train_val_overlap = train_bases.intersection(val_bases)
    train_test_overlap = train_bases.intersection(test_bases)
    val_test_overlap = val_bases.intersection(test_bases)
    
    print(f"Base images in train: {len(train_bases)}")
    print(f"Base images in val:   {len(val_bases)}")
    print(f"Base images in test:  {len(test_bases)}")
    print(f"Overlap between Train and Val:  {train_val_overlap}")
    print(f"Overlap between Train and Test: {train_test_overlap}")
    print(f"Overlap between Val and Test:   {val_test_overlap}")
    
    audit_results = {
        "raw_counts": {"CLASE_0": len(c0_files), "CLASE_1": len(c1_files)},
        "exact_duplicates": duplicates,
        "perceptual_duplicates": perceptual_dups,
        "split_overlaps": {
            "train_val": list(train_val_overlap),
            "train_test": list(train_test_overlap),
            "val_test": list(val_test_overlap)
        }
    }
    with open("reports/dataset_audit_results.json", "w") as f:
        json.dump(audit_results, f, indent=2)
    print("\nAudit results saved to reports/dataset_audit_results.json")

if __name__ == "__main__":
    audit_dataset()
