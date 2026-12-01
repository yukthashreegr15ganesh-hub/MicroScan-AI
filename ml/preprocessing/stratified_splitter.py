import os
import sys
import shutil
import json
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.append(os.path.abspath("."))

def process_expanded_dataset(seed=42):
    print("="*60)
    print("OBJECTIVE 2: SITE-STRATIFIED BALANCED DATASET SPLITTING")
    print("="*60)
    
    meta_df = pd.read_csv("ml/dataset/raw/expanded_manifest.csv")
    print(f"Loaded expanded manifest with {len(meta_df)} base images.")
    print("Class distribution:\n", meta_df["Label_Class"].value_counts())
    print("Site distribution:\n", meta_df["Site"].value_counts())
    print("Cross-tabulation (Site x Class):\n", pd.crosstab(meta_df["Site"], meta_df["Label_Class"]))

    # Construct stratification key combining Site and Class (e.g., 'Chalma_Class_0')
    meta_df["strata_key"] = meta_df["Site"] + "_" + meta_df["IDE"]
    meta_df["label"] = meta_df["IDE"].apply(lambda x: 1 if x == "Class_1" else 0)
    meta_df["class_folder"] = meta_df["IDE"].apply(lambda x: "CLASE_1" if x == "Class_1" else "CLASE_0")
    meta_df["filename"] = meta_df["Name"] + ".tif"
    meta_df["full_path"] = meta_df.apply(
        lambda r: os.path.join("ml/dataset/raw", r["class_folder"], r["filename"]), axis=1
    )

    # First split: 70% Train, 30% Temp (Val + Test)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(sss1.split(meta_df, meta_df["strata_key"]))
    
    train_df = meta_df.iloc[train_idx].copy()
    temp_df = meta_df.iloc[temp_idx].copy()

    # Second split: 50% Val, 50% Test of the 30% Temp (i.e. 15% Val, 15% Test overall)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_sub_idx, test_sub_idx = next(sss2.split(temp_df, temp_df["strata_key"]))

    val_df = temp_df.iloc[val_sub_idx].copy()
    test_df = temp_df.iloc[test_sub_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)

    print("\n--- SPLIT SUMMARY ---")
    print("Samples per split:\n", combined["split"].value_counts())
    print("\nSite x Split breakdown:\n", pd.crosstab(combined["split"], combined["Site"]))
    print("\nClass x Split breakdown:\n", pd.crosstab(combined["split"], combined["label"]))
    print("\nFull Strata x Split cross-tabulation:\n", pd.crosstab(combined["strata_key"], combined["split"]))

    # Save manifest
    processed_dir = "ml/dataset/processed"
    os.makedirs(processed_dir, exist_ok=True)
    combined.to_csv(os.path.join(processed_dir, "split_manifest.csv"), index=False)

    # Clean existing processed folders
    for s in ["train", "val", "test"]:
        for c in ["0", "1"]:
            p = os.path.join(processed_dir, s, c)
            if os.path.exists(p):
                shutil.rmtree(p)
            os.makedirs(p, exist_ok=True)

    # Process and write normalized images
    target_size = (224, 224)
    stats = {"train": {0: 0, 1: 0}, "val": {0: 0, 1: 0}, "test": {0: 0, 1: 0}}

    for _, row in combined.iterrows():
        img_path = row["full_path"]
        split = row["split"]
        label_str = str(row["label"])
        base_name = row["Name"]

        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            resized = rgb_img.resize(target_size, Image.Resampling.BILINEAR)

            dest_file = f"{base_name}.png"
            dest_path = os.path.join(processed_dir, split, label_str, dest_file)
            resized.save(dest_path, "PNG")
            stats[split][row["label"]] += 1

            # Scientific Augmentations ONLY for training split
            if split == "train":
                # Aug 1: Rotate 90
                aug1 = resized.transpose(Image.Transpose.ROTATE_90)
                aug1.save(os.path.join(processed_dir, split, label_str, f"{base_name}_rot90.png"), "PNG")
                stats[split][row["label"]] += 1

                # Aug 2: Flip Horizontal
                aug2 = resized.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                aug2.save(os.path.join(processed_dir, split, label_str, f"{base_name}_fliph.png"), "PNG")
                stats[split][row["label"]] += 1

    with open(os.path.join(processed_dir, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print("\nDataset processing complete!")
    print(json.dumps(stats, indent=2))
    return stats

if __name__ == "__main__":
    process_expanded_dataset(seed=42)
