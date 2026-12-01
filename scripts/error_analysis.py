import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from PIL import Image

sys.path.append(os.path.abspath("."))
from ml.inference.predictor import MicroplasticPredictor

def run_error_analysis():
    print("="*60)
    print("TASK 2: ERROR ANALYSIS ON HELD-OUT TEST SET")
    print("="*60)
    
    predictor = MicroplasticPredictor()
    test_dir = "ml/dataset/processed/test"
    meta = pd.read_csv("ml/dataset/raw/DATA_ImaMPs.csv", skiprows=2)
    
    test_results = []
    
    for true_label_str in ["0", "1"]:
        class_folder = os.path.join(test_dir, true_label_str)
        if not os.path.exists(class_folder):
            continue
        for fname in sorted(os.listdir(class_folder)):
            if not fname.lower().endswith((".png", ".jpg", ".tif")):
                continue
            img_path = os.path.join(class_folder, fname)
            
            # Predict
            pred = predictor.predict(img_path, original_filename=fname)
            
            true_label = int(true_label_str)
            pred_label = 1 if pred["prediction"] == "Microplastic Present" else 0
            is_correct = (true_label == pred_label)
            
            # Match with raw metadata
            base_id = os.path.splitext(fname)[0]
            row_match = meta[meta["Name"] == base_id]
            site = row_match["Site"].values[0] if len(row_match) > 0 else "Unknown"
            orig_size = row_match["Size"].values[0] if len(row_match) > 0 else "Unknown"
            
            # Inspect image pixel stats
            with Image.open(img_path) as img:
                arr = np.array(img.convert("RGB"))
                mean_intensity = float(arr.mean())
                std_intensity = float(arr.std())
            
            test_results.append({
                "filename": fname,
                "base_id": base_id,
                "true_label": true_label,
                "true_class": "Microplastic" if true_label == 1 else "No Microplastic",
                "pred_label": pred_label,
                "pred_class": pred["prediction"],
                "confidence": pred["confidence"],
                "prob_no_microplastic": pred["raw_probabilities"]["no_microplastic"],
                "prob_microplastic": pred["raw_probabilities"]["microplastic_present"],
                "is_correct": is_correct,
                "error_type": "None" if is_correct else ("False Positive" if pred_label == 1 else "False Negative"),
                "site": site,
                "original_resolution": orig_size,
                "mean_intensity": round(mean_intensity, 2),
                "std_intensity": round(std_intensity, 2)
            })
            
    df_res = pd.DataFrame(test_results)
    
    print("\n--- PREDICTIONS SUMMARY TABLE ---")
    cols = ["filename", "true_class", "pred_class", "confidence", "prob_microplastic", "is_correct", "error_type", "site", "original_resolution"]
    print(df_res[cols].to_string(index=False))
    
    fps = df_res[df_res["error_type"] == "False Positive"]
    fns = df_res[df_res["error_type"] == "False Negative"]
    
    print(f"\nTotal Test Samples: {len(df_res)}")
    print(f"Correct: {df_res['is_correct'].sum()} / {len(df_res)} ({df_res['is_correct'].mean()*100:.1f}%)")
    print(f"False Positives (Clean predicted as Microplastic): {len(fps)}")
    print(f"False Negatives (Microplastic predicted as Clean): {len(fns)}")
    
    print("\n--- ERROR DISTRIBUTION BY SAMPLING SITE ---")
    print(pd.crosstab(df_res["site"], df_res["error_type"]))
    
    print("\n--- ERROR DISTRIBUTION BY ORIGINAL RESOLUTION ---")
    print(pd.crosstab(df_res["original_resolution"], df_res["error_type"]))
    
    # Save detailed report
    report_dict = {
        "total_test_samples": len(df_res),
        "accuracy": float(df_res["is_correct"].mean()),
        "false_positives_count": len(fps),
        "false_negatives_count": len(fns),
        "samples": test_results
    }
    with open("reports/error_analysis_report.json", "w") as f:
        json.dump(report_dict, f, indent=2)
    print("\nSaved error report to reports/error_analysis_report.json")

if __name__ == "__main__":
    run_error_analysis()
