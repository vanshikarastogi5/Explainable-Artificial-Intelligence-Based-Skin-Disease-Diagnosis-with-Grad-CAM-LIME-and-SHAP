"""
evaluation/metrics.py
Full evaluation pipeline — Accuracy, Precision, Recall, F1, AUC-ROC, Confusion Matrix.
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    RocCurveDisplay, roc_curve, auc
)
from tqdm import tqdm


from config import CLASSES, CLASS_NAMES, PLOT_DIR, RESULTS_DIR


# ─── Run inference on a DataLoader ────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, dataloader, device) -> tuple:
    """
    Run full inference and collect labels, predictions, and probabilities.

    Returns:
        y_true : (N,) int array of ground-truth labels
        y_pred : (N,) int array of predicted labels
        y_prob : (N, num_classes) float array of softmax probabilities
    """
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for imgs, labels in tqdm(dataloader, desc="Inference"):
        imgs = imgs.to(device)
        logits = model(imgs)
        probs  = F.softmax(logits, dim=1).cpu().numpy()
        preds  = probs.argmax(axis=1)

        all_labels.append(labels.numpy())
        all_preds.append(preds)
        all_probs.append(probs)

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    return y_true, y_pred, y_prob


# ─── Core metrics ─────────────────────────────────────────────────────────────

def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                        y_prob: np.ndarray) -> dict:
    """
    Compute Accuracy, Precision, Recall, F1, AUC-ROC.

    Returns:
        metrics dict with scalar and per-class values
    """
    metrics = {}

    metrics["accuracy"]  = accuracy_score(y_true, y_pred)
    metrics["precision"] = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    metrics["recall"]    = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    metrics["f1"]        = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # AUC-ROC (one-vs-rest for multi-class)
    try:
        metrics["auc_roc"] = roc_auc_score(
            y_true, y_prob, multi_class="ovr", average="weighted"
        )
    except ValueError:
        metrics["auc_roc"] = None

    # Per-class metrics
    metrics["per_class"] = {}
    for i, cls in enumerate(CLASSES):
        y_true_bin = (y_true == i).astype(int)
        y_prob_cls = y_prob[:, i]
        fpr, tpr, _ = roc_curve(y_true_bin, y_prob_cls)
        metrics["per_class"][CLASS_NAMES[cls]] = {
            "f1":      f1_score(y_true, y_pred, labels=[i], average="micro", zero_division=0),
            "auc_roc": auc(fpr, tpr),
            "support": int((y_true == i).sum()),
        }

    # Full classification report
    metrics["classification_report"] = classification_report(
        y_true, y_pred,
        target_names=[CLASS_NAMES[c] for c in CLASSES],
        zero_division=0
    )

    print("\n" + "="*60)
    print("  Model Evaluation Results")
    print("="*60)
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1-Score  : {metrics['f1']:.4f}")
    if metrics["auc_roc"] is not None:
      print(f"  AUC-ROC   : {metrics['auc_roc']:.4f}")
    else:
      print("  AUC-ROC   : N/A")
    print("-"*60)
    print(metrics["classification_report"])

    return metrics


# ─── Confusion Matrix ─────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          save_path: str = None, normalize: bool = True):
    """
    Plot and optionally save a confusion matrix heatmap.

    Args:
        normalize: if True, shows row-normalized percentages
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt, vmax = ".2f", 1.0
    else:
        fmt, vmax = "d", cm.max()

    labels = [CLASS_NAMES[c] for c in CLASSES]

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                vmin=0, vmax=vmax, ax=ax)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix" + (" (Normalized)" if normalize else ""), fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(PLOT_DIR, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Confusion matrix saved to {save_path}")
    plt.show()


# ─── AUC-ROC Curves ───────────────────────────────────────────────────────────

def plot_roc_curves(y_true: np.ndarray, y_prob: np.ndarray,
                    save_path: str = None):
    """
    Plot per-class One-vs-Rest ROC curves with AUC values.
    """
    n_classes = y_prob.shape[1]
    labels    = [CLASS_NAMES[c] for c in CLASSES]

    colors = ["#E24B4A","#378ADD","#1D9E75","#7F77DD","#EF9F27","#D85A30","#0F6E56"]

    fig, ax = plt.subplots(figsize=(8, 6))
    for i in range(n_classes):
        y_true_bin = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(y_true_bin, y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=1.5,
                label=f"{labels[i]} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("One-vs-Rest ROC Curves", fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(PLOT_DIR, "roc_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"ROC curves saved to {save_path}")
    plt.show()


# ─── Training history plot ────────────────────────────────────────────────────

def plot_training_history(history: dict, model_name: str = "model",
                          save_path: str = None):
    """
    Plot train/val loss and accuracy curves.

    Args:
        history: dict with keys train_loss, val_loss, train_acc, val_acc
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "b-o", ms=4, label="Train Loss")
    ax1.plot(epochs, history["val_loss"],   "r-o", ms=4, label="Val Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title(f"{model_name} — Loss"); ax1.legend()

    ax2.plot(epochs, history["train_acc"], "b-o", ms=4, label="Train Acc")
    ax2.plot(epochs, history["val_acc"],   "r-o", ms=4, label="Val Acc")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title(f"{model_name} — Accuracy"); ax2.legend()

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(PLOT_DIR, f"{model_name}_training_history.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Training history plot saved to {save_path}")
    plt.show()


# ─── Save metrics to JSON ─────────────────────────────────────────────────────

def save_metrics(metrics: dict, model_name: str):
    path = os.path.join(RESULTS_DIR, f"{model_name}_metrics.json")
    # Remove non-serializable items
    save_data = {k: v for k, v in metrics.items() if k != "classification_report"}
    with open(path, "w") as f:
        json.dump(save_data, f, indent=2, default=float)
    print(f"Metrics saved to {path}")