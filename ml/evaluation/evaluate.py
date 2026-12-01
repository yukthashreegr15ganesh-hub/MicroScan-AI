import os
import sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath("."))
from ml.training.models import build_model
from ml.training.dataset import MicroplasticDataset

def evaluate_test_set(checkpoint_path="ml/saved_models/best_model.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n==================================================")
    print(f"EVALUATING MODEL ON HELD-OUT TEST SET")
    print(f"==================================================")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
        
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_name = checkpoint.get("model_name", "CustomCNN")
    print(f"Loaded checkpoint for architecture: {model_name} (saved at epoch {checkpoint.get('epoch')})")
    
    model = build_model(model_name=model_name, num_classes=2, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    
    test_ds = MicroplasticDataset(root_dir="ml/dataset/processed", split="test")
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)
    
    all_targets = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)
            
            all_targets.extend(targets.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            
    # Metrics
    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    try:
        auc = roc_auc_score(all_targets, all_probs)
    except Exception:
        auc = 0.5
        
    cm = confusion_matrix(all_targets, all_preds).tolist()
    clf_report = classification_report(
        all_targets, all_preds, target_names=["No Microplastics", "Microplastic Present"], output_dict=True
    )
    
    print("\n--- TEST SET EVALUATION RESULTS ---")
    print(f"Accuracy:  {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall:    {rec * 100:.2f}%")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print(f"Confusion Matrix: \n{np.array(cm)}")
    
    results = {
        "model_name": model_name,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "test_samples": len(all_targets),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(auc),
        "confusion_matrix": cm,
        "classification_report": clf_report,
        "evaluation_timestamp": checkpoint.get("timestamp")
    }
    
    with open("ml/saved_models/evaluation_report.json", "w") as f:
        json.dump(results, f, indent=2)
        
    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm_arr = np.array(cm)
    plt.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Test Set)")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["No MP (0)", "MP (1)"])
    plt.yticks(tick_marks, ["No MP (0)", "MP (1)"])
    
    thresh = cm_arr.max() / 2.
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            plt.text(j, i, format(cm_arr[i, j], "d"),
                     horizontalalignment="center",
                     color="white" if cm_arr[i, j] > thresh else "black")
                     
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png", dpi=200)
    plt.savefig("ml/saved_models/confusion_matrix.png", dpi=200)
    plt.close()
    
    print("\nSaved evaluation results to ml/saved_models/evaluation_report.json and reports/confusion_matrix.png")
    return results

if __name__ == "__main__":
    evaluate_test_set()
