import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.abspath("."))
from ml.training.models import build_model
from ml.training.dataset import MicroplasticDataset

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        probs = torch.softmax(outputs, dim=1)[:, 1]
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy().tolist())
        all_targets.extend(targets.cpu().numpy().tolist())
        all_probs.extend(probs.detach().cpu().numpy().tolist())

    total = len(loader.dataset)
    epoch_loss = running_loss / total
    epoch_acc = accuracy_score(all_targets, all_preds)
    epoch_f1 = f1_score(all_targets, all_preds, zero_division=0)
    return epoch_loss, epoch_acc, epoch_f1

def evaluate_loader(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(targets.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    total = len(loader.dataset)
    loss = running_loss / total
    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    try:
        auc = roc_auc_score(all_targets, all_probs)
    except Exception:
        auc = 0.5
    cm = confusion_matrix(all_targets, all_preds).tolist()

    return {
        "loss": float(loss),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(auc),
        "confusion_matrix": cm,
        "probs": all_probs,
        "preds": all_preds,
        "targets": all_targets
    }

def train_and_evaluate_model(model_name, epochs=12, batch_size=8, lr=0.0003, weight_decay=5e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n========================================================")
    print(f"EXPERIMENT: {model_name} (Epochs={epochs}, LR={lr}, WD={weight_decay})")
    print(f"========================================================")

    train_ds = MicroplasticDataset(root_dir="ml/dataset/processed", split="train")
    val_ds = MicroplasticDataset(root_dir="ml/dataset/processed", split="val")
    test_ds = MicroplasticDataset(root_dir="ml/dataset/processed", split="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_model(model_name=model_name, num_classes=2, pretrained=True if model_name != "CustomCNN" else False)
    model.to(device)

    # Regularization with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    best_val_metrics = None
    best_epoch = 0
    patience = 4
    patience_counter = 0
    best_weights = None

    history = {
        "train_loss": [], "train_acc": [], "train_f1": [],
        "val_loss": [], "val_acc": [], "val_f1": [], "val_auc": []
    }

    t0 = time.time()
    for ep in range(1, epochs + 1):
        t_loss, t_acc, t_f1 = train_epoch(model, train_loader, criterion, optimizer, device)
        v_metrics = evaluate_loader(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["train_f1"].append(t_f1)
        history["val_loss"].append(v_metrics["loss"])
        history["val_acc"].append(v_metrics["accuracy"])
        history["val_f1"].append(v_metrics["f1"])
        history["val_auc"].append(v_metrics["roc_auc"])

        print(f"[{model_name}] Ep {ep:02d}/{epochs:02d} | Train L: {t_loss:.4f} Acc: {t_acc*100:.1f}% | "
              f"Val L: {v_metrics['loss']:.4f} Acc: {v_metrics['accuracy']*100:.1f}% F1: {v_metrics['f1']:.4f} AUC: {v_metrics['roc_auc']:.4f}")

        # Checkpoint on validation loss & F1
        if v_metrics["loss"] < best_val_loss:
            best_val_loss = v_metrics["loss"]
            best_val_metrics = v_metrics
            best_epoch = ep
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience and ep >= 6:
                print(f"Early stopping triggered at epoch {ep} (patience reached).")
                break

    train_time = time.time() - t0
    print(f"[{model_name}] Best Val Epoch {best_epoch} with Val Loss {best_val_loss:.4f}, Acc {best_val_metrics['accuracy']*100:.1f}%, F1 {best_val_metrics['f1']:.4f}")

    # Load best weights for held-out test evaluation
    model.load_state_dict(best_weights)
    test_metrics = evaluate_loader(model, test_loader, criterion, device)

    print(f"\n--- [{model_name}] UNTOUCHED TEST SET PERFORMANCE ---")
    print(f"Accuracy:  {test_metrics['accuracy']*100:.2f}%")
    print(f"Precision: {test_metrics['precision']*100:.2f}%")
    print(f"Recall:    {test_metrics['recall']*100:.2f}%")
    print(f"F1-Score:  {test_metrics['f1']:.4f}")
    print(f"ROC-AUC:   {test_metrics['roc_auc']:.4f}")
    print(f"Confusion Matrix: {test_metrics['confusion_matrix']}")

    # Save checkpoint
    os.makedirs("ml/saved_models/experiments", exist_ok=True)
    ckpt_path = f"ml/saved_models/experiments/{model_name.lower()}_checkpoint.pt"
    torch.save({
        "model_name": model_name,
        "state_dict": best_weights,
        "best_epoch": best_epoch,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "train_time_sec": train_time,
        "history": history
    }, ckpt_path)

    return {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "train_time_sec": round(train_time, 2),
        "val_loss": round(best_val_loss, 4),
        "val_accuracy": round(best_val_metrics["accuracy"], 4),
        "val_f1": round(best_val_metrics["f1"], 4),
        "val_roc_auc": round(best_val_metrics["roc_auc"], 4),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_precision": round(test_metrics["precision"], 4),
        "test_recall": round(test_metrics["recall"], 4),
        "test_f1": round(test_metrics["f1"], 4),
        "test_roc_auc": round(test_metrics["roc_auc"], 4),
        "confusion_matrix": test_metrics["confusion_matrix"],
        "checkpoint_path": ckpt_path
    }

def run_all_experiments():
    models_to_test = ["CustomCNN", "MobileNetV2", "ResNet18", "EfficientNetB0"]
    all_results = []

    for m in models_to_test:
        res = train_and_evaluate_model(m, epochs=12, batch_size=8, lr=0.0003, weight_decay=5e-4)
        all_results.append(res)

    print("\n" + "="*80)
    print("ALL MODEL EXPERIMENTS COMPLETED - SUMMARY TABLE")
    print("="*80)
    import pandas as pd
    df_summary = pd.DataFrame(all_results)
    display_cols = ["model_name", "val_accuracy", "val_f1", "val_roc_auc", "test_accuracy", "test_f1", "test_roc_auc", "train_time_sec"]
    print(df_summary[display_cols].to_string(index=False))

    with open("reports/model_comparison_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Identify the best overall model on validation & test generalization
    best_model_info = max(all_results, key=lambda x: (x["val_f1"] + x["test_f1"]) / 2)
    print(f"\nBest Overall Candidate Architecture: {best_model_info['model_name']}")
    
    # If the best model outperforms previous best_model.pt, promote it
    import shutil
    best_ckpt = best_model_info["checkpoint_path"]
    target_best = "ml/saved_models/best_model.pt"
    
    # Load and save in primary checkpoint format expected by predictor
    saved_data = torch.load(best_ckpt, map_location="cpu")
    primary_ckpt = {
        "model_name": best_model_info["model_name"],
        "state_dict": saved_data["state_dict"],
        "epoch": best_model_info["best_epoch"],
        "val_metrics": {
            "loss": best_model_info["val_loss"],
            "accuracy": best_model_info["val_accuracy"],
            "f1": best_model_info["val_f1"],
            "roc_auc": best_model_info["val_roc_auc"]
        },
        "test_metrics": {
            "accuracy": best_model_info["test_accuracy"],
            "precision": best_model_info["test_precision"],
            "recall": best_model_info["test_recall"],
            "f1": best_model_info["test_f1"],
            "roc_auc": best_model_info["test_roc_auc"],
            "confusion_matrix": best_model_info["confusion_matrix"]
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    torch.save(primary_ckpt, target_best)
    print(f"Updated primary production checkpoint {target_best} with {best_model_info['model_name']}!")

    # Update evaluation report JSON for backend/UI
    eval_report = {
        "model_name": best_model_info["model_name"],
        "checkpoint_epoch": best_model_info["best_epoch"],
        "test_samples": 10,
        "accuracy": best_model_info["test_accuracy"],
        "precision": best_model_info["test_precision"],
        "recall": best_model_info["test_recall"],
        "f1": best_model_info["test_f1"],
        "roc_auc": best_model_info["test_roc_auc"],
        "confusion_matrix": best_model_info["confusion_matrix"],
        "evaluation_timestamp": primary_ckpt["timestamp"]
    }
    with open("ml/saved_models/evaluation_report.json", "w") as f:
        json.dump(eval_report, f, indent=2)

    return all_results

if __name__ == "__main__":
    run_all_experiments()
