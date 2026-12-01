import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath("."))
from ml.training.models import build_model
from ml.training.dataset import MicroplasticDataset

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []

    for images, targets in dataloader:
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

    total = len(dataloader.dataset)
    epoch_loss = running_loss / total
    epoch_acc = accuracy_score(all_targets, all_preds)
    epoch_f1 = f1_score(all_targets, all_preds, zero_division=0)
    return epoch_loss, epoch_acc, epoch_f1

def evaluate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, targets in dataloader:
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

    total = len(dataloader.dataset)
    val_loss = running_loss / total
    val_acc = accuracy_score(all_targets, all_preds)
    val_prec = precision_score(all_targets, all_preds, zero_division=0)
    val_rec = recall_score(all_targets, all_preds, zero_division=0)
    val_f1 = f1_score(all_targets, all_preds, zero_division=0)
    try:
        val_auc = roc_auc_score(all_targets, all_probs)
    except Exception:
        val_auc = 0.5

    return {
        "loss": val_loss,
        "accuracy": val_acc,
        "precision": val_prec,
        "recall": val_rec,
        "f1": val_f1,
        "roc_auc": val_auc
    }

def run_training(model_name="CustomCNN", epochs=15, batch_size=16, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n==================================================")
    print(f"TRAINING MODEL: {model_name} on {device}")
    print(f"==================================================")

    train_ds = MicroplasticDataset(root_dir="ml/dataset/processed", split="train")
    val_ds = MicroplasticDataset(root_dir="ml/dataset/processed", split="val")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = build_model(model_name=model_name, num_classes=2, pretrained=(model_name != "CustomCNN"))
    model = model.to(device)

    # Balanced class weights if slight imbalance
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history = {
        "train_loss": [], "train_acc": [], "train_f1": [],
        "val_loss": [], "val_acc": [], "val_precision": [],
        "val_recall": [], "val_f1": [], "val_auc": []
    }

    best_val_f1 = -1.0
    best_epoch = 0
    os.makedirs("ml/saved_models", exist_ok=True)
    best_model_path = f"ml/saved_models/best_model.pt"

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        t_loss, t_acc, t_f1 = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step(val_metrics["loss"])

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["train_f1"].append(t_f1)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auc"].append(val_metrics["roc_auc"])

        print(f"Epoch [{epoch:02d}/{epochs:02d}] "
              f"Train Loss: {t_loss:.4f} Acc: {t_acc*100:.1f}% | "
              f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']*100:.1f}% "
              f"F1: {val_metrics['f1']:.4f} AUC: {val_metrics['roc_auc']:.4f}")

        # Checkpoint if best validation F1 score (or best loss if tied)
        if val_metrics["f1"] > best_val_f1 or (val_metrics["f1"] == best_val_f1 and val_metrics["loss"] < min(history["val_loss"])):
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch
            checkpoint = {
                "model_name": model_name,
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_metrics": val_metrics,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            torch.save(checkpoint, best_model_path)

    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed:.1f}s. Best Epoch: {best_epoch} with Val F1: {best_val_f1:.4f}")

    # Save history
    with open("ml/saved_models/training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Plot training curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss", color="#0284c7")
    plt.plot(history["val_loss"], label="Val Loss", color="#ea580c")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curves")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train Acc", color="#0284c7")
    plt.plot(history["val_acc"], label="Val Acc", color="#16a34a")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curves")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    os.makedirs("reports", exist_ok=True)
    plt.savefig("reports/training_curves.png", dpi=200)
    plt.close()

    return best_model_path, history

if __name__ == "__main__":
    run_training(model_name="CustomCNN", epochs=12, batch_size=8, lr=0.0005)
