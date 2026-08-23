"""
evaluate.py
Run full evaluation on test set — metrics, confusion matrix, ROC curves.

Usage:
python evaluate.py --model_path checkpoints/efficientnet_best.pth
python evaluate.py --model_path checkpoints/resnet50_best.pth --fairness
"""

import os
import json
import argparse
import torch

from config import RESULTS_DIR

from data.data_loader import get_dataloaders

from evaluation.metrics import (
    run_inference,
    compute_all_metrics,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_training_history,
    save_metrics
)


# ==========================================================
# Load Model
# ==========================================================

def load_model(checkpoint_path, device):

    checkpoint = torch.load(checkpoint_path, map_location=device)

    model_name = checkpoint.get("model_name", "efficientnet")

    if model_name == "efficientnet":

        from models.efficientnet_model import build_efficientnet

        model = build_efficientnet()

    elif model_name == "resnet50":

        from models.resnet50_model import build_resnet50

        model = build_resnet50()

    elif model_name == "vit":

        from models.vit_model import build_vit

        model = build_vit()

    else:

        raise ValueError(f"Unknown model : {model_name}")

    model.load_state_dict(checkpoint["state_dict"])

    model.to(device)

    model.eval()

    print(f"\nLoaded Model : {model_name}")

    val_acc = checkpoint.get("val_acc", None)

    if val_acc is not None:
        print(f"Validation Accuracy : {val_acc:.4f}")
    else:
        print("Validation Accuracy : N/A")

    return model, model_name


# ==========================================================
# Evaluation
# ==========================================================

def evaluate(args):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nRunning Evaluation on {device}")

    model, model_name = load_model(
        args.model_path,
        device
    )

    # Folder Dataset
    _, _, test_loader = get_dataloaders()

    y_true, y_pred, y_prob = run_inference(
        model,
        test_loader,
        device
    )

    metrics = compute_all_metrics(
        y_true,
        y_pred,
        y_prob
    )

    save_metrics(
        metrics,
        model_name
    )

    plot_confusion_matrix(
        y_true,
        y_pred,
        normalize=True
    )

    plot_roc_curves(
        y_true,
        y_prob
    )

    history_path = os.path.join(
        RESULTS_DIR,
        f"{model_name}_training_history.json"
    )

    if os.path.exists(history_path):

        with open(history_path, "r") as f:

            history = json.load(f)

        plot_training_history(
            history,
            model_name
        )

    # ======================================================
    # Fairness Evaluation
    # ======================================================

    if args.fairness:

        from evaluation.fairness import (
            FairnessEvaluator,
            simulate_skin_tone_labels
        )

        print("\nRunning Fairness Evaluation...")

        skin_tones = simulate_skin_tone_labels(
            len(y_true)
        )

        evaluator = FairnessEvaluator()

        results = evaluator.evaluate(
            y_true,
            y_pred,
            skin_tones
        )

        evaluator.plot_group_performance(results)

        evaluator.plot_per_class_disparity(
            y_true,
            y_pred,
            skin_tones
        )

    print("\nEvaluation Completed Successfully.")

    return metrics


# ==========================================================
# Arguments
# ==========================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        required=True,
        type=str,
        help="Checkpoint Path"
    )

    parser.add_argument(
        "--fairness",
        action="store_true",
        help="Run Fairness Evaluation"
    )

    return parser.parse_args()


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    args = parse_args()

    evaluate(args)