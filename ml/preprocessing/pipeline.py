import os
import glob
import shutil
import json
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms
from sklearn.model_selection import train_test_split

class PreprocessingPipeline:
    """
    Scientifically sound preprocessing pipeline for microplastic microscopy images.
    - Loads TIFF, PNG, JPG formats.
    - Validates image integrity and mode.
    - Performs stratified splitting (70% train, 15% val, 15% test).
    - Prevents data leakage: augmentations applied strictly to the train split.
    - Resizes to standard model resolution (224x224).
    - Standardizes and normalizes pixel distributions.
    """
    def __init__(self, raw_dir="ml/dataset/raw", processed_dir="ml/dataset/processed", target_size=(224, 224), seed=42):
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.target_size = target_size
        self.seed = seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Standard normalization statistics
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

        # PyTorch transforms for evaluation/inference (deterministic)
        self.eval_transform = transforms.Compose([
            transforms.Resize(self.target_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])

        # PyTorch transforms for training (scientific augmentation)
        # Avoid heavy distortions that destroy particle morphology
        self.train_transform = transforms.Compose([
            transforms.Resize(self.target_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])

    @staticmethod
    def load_and_validate_image(path):
        """Validates readability and converts image safely to RGB PIL Image."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image not found at {path}")
        try:
            with Image.open(path) as img:
                img.verify()
            # Reopen after verify
            with Image.open(path) as img:
                return img.convert("RGB")
        except Exception as e:
            raise ValueError(f"Corrupted or invalid image file {path}: {e}")

    def collect_raw_samples(self):
        """Scans raw_dir for images in CLASE_0 (no microplastics) and CLASE_1 (microplastics)."""
        samples = []
        class_mapping = {
            "CLASE_0": {"label": 0, "class_name": "No Microplastic Detected"},
            "CLASE_1": {"label": 1, "class_name": "Microplastic Present"}
        }
        
        for cdir, meta in class_mapping.items():
            full_cdir = os.path.join(self.raw_dir, cdir)
            if not os.path.exists(full_cdir):
                continue
            for f in os.listdir(full_cdir):
                if f.lower().endswith((".tif", ".tiff", ".png", ".jpg", ".jpeg")):
                    img_path = os.path.join(full_cdir, f)
                    try:
                        # Validate readability
                        with Image.open(img_path) as img:
                            w, h = img.size
                        samples.append({
                            "path": img_path,
                            "filename": f,
                            "class_folder": cdir,
                            "label": meta["label"],
                            "class_name": meta["class_name"],
                            "width": w,
                            "height": h
                        })
                    except Exception as err:
                        print(f"Skipping unreadable file {img_path}: {err}")
        
        df = pd.DataFrame(samples)
        return df

    def perform_stratified_split(self, df):
        """Splits raw dataset into 70% train, 15% val, 15% test using stratified sampling."""
        # 70% train, 30% temp
        train_df, temp_df = train_test_split(
            df, test_size=0.30, random_state=self.seed, stratify=df["label"]
        )
        # 15% val, 15% test (50/50 split of 30%)
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, random_state=self.seed, stratify=temp_df["label"]
        )
        
        train_df = train_df.copy()
        val_df = val_df.copy()
        test_df = test_df.copy()
        
        train_df["split"] = "train"
        val_df["split"] = "val"
        test_df["split"] = "test"
        
        combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        return combined_df

    def process_and_save(self, split_df, augment_factor=2):
        """
        Processes images and writes them to:
        ml/dataset/processed/{train, val, test}/{class_0, class_1}/
        Augmentation is applied strictly to training images.
        """
        os.makedirs(self.processed_dir, exist_ok=True)
        stats = {"train": {0: 0, 1: 0}, "val": {0: 0, 1: 0}, "test": {0: 0, 1: 0}}
        
        # Clean destination
        for split in ["train", "val", "test"]:
            for c in ["0", "1"]:
                os.makedirs(os.path.join(self.processed_dir, split, c), exist_ok=True)
                
        for _, row in split_df.iterrows():
            img = self.load_and_validate_image(row["path"])
            split = row["split"]
            label = str(row["label"])
            base_name = os.path.splitext(row["filename"])[0]
            
            # Save original standardized image (resized to 224x224 RGB PNG)
            out_img = img.resize(self.target_size, Image.Resampling.BILINEAR)
            dest_name = f"{base_name}.png"
            dest_path = os.path.join(self.processed_dir, split, label, dest_name)
            out_img.save(dest_path, "PNG")
            stats[split][row["label"]] += 1
            
            # Apply augmentation only for training set
            if split == "train" and augment_factor > 1:
                # Augmentation 1: 90 deg rotation
                aug1 = out_img.transpose(Image.Transpose.ROTATE_90)
                aug1.save(os.path.join(self.processed_dir, split, label, f"{base_name}_rot90.png"), "PNG")
                stats[split][row["label"]] += 1
                
                # Augmentation 2: Horizontal flip
                aug2 = out_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                aug2.save(os.path.join(self.processed_dir, split, label, f"{base_name}_fliph.png"), "PNG")
                stats[split][row["label"]] += 1
                
        # Save split manifest
        split_df.to_csv(os.path.join(self.processed_dir, "split_manifest.csv"), index=False)
        with open(os.path.join(self.processed_dir, "dataset_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
            
        return stats

if __name__ == "__main__":
    pipeline = PreprocessingPipeline()
    df = pipeline.collect_raw_samples()
    print(f"Collected {len(df)} raw valid images.")
    split_df = pipeline.perform_stratified_split(df)
    stats = pipeline.process_and_save(split_df, augment_factor=2)
    print("\nProcessing complete! Dataset distribution:")
    print(json.dumps(stats, indent=2))
