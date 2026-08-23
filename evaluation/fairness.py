"""
evaluation/fairness.py
Skin tone fairness evaluation — addresses Research Gap #3.

Evaluates model performance across Fitzpatrick skin tone scale groups
to identify and quantify bias in classification accuracy.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLASSES, CLASS_NAMES, PLOT_DIR, FITZPATRICK_GROUPS


class FairnessEvaluator:
    """
    Evaluates model performance stratified by Fitzpatrick skin tone scale.

    The Fitzpatrick scale classifies skin tones I–VI:
      I–II  : Light (typically burns, rarely tans)
      III–IV : Medium (sometimes burns, gradually tans)
      V–VI  : Dark (rarely burns, tans easily)

    This evaluator computes per-group accuracy, F1, and disparity ratios.
    """

    def __init__(self, class_names: list = None):
        self.class_names  = class_names or [CLASS_NAMES[c] for c in CLASSES]
        self.group_names  = list(FITZPATRICK_GROUPS.keys())
        self.group_scales = FITZPATRICK_GROUPS

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 skin_tone_labels: np.ndarray) -> dict:
        """
        Compute per-group accuracy and F1.

        Args:
            y_true           : (N,) ground-truth class labels
            y_pred           : (N,) predicted class labels
            skin_tone_labels : (N,) Fitzpatrick scale values (1–6) per sample

        Returns:
            results dict with per-group and disparity metrics
        """
        results = {"groups": {}, "disparity": {}}

        for group_name, scale_values in self.group_scales.items():
            mask = np.isin(skin_tone_labels, scale_values)
            if mask.sum() == 0:
                print(f"  Warning: No samples found for group '{group_name}'")
                continue

            g_true = y_true[mask]
            g_pred = y_pred[mask]

            acc = accuracy_score(g_true, g_pred)
            f1  = f1_score(g_true, g_pred, average="weighted", zero_division=0)

            results["groups"][group_name] = {
                "n_samples":  int(mask.sum()),
                "accuracy":   round(acc, 4),
                "f1":         round(f1, 4),
                "scale_range": scale_values,
            }

        # ── Disparity metrics ─────────────────────────────────────────────────
        accs = [v["accuracy"] for v in results["groups"].values()]
        f1s  = [v["f1"]       for v in results["groups"].values()]

        results["disparity"] = {
            "accuracy_max_gap":  round(max(accs) - min(accs), 4),
            "f1_max_gap":        round(max(f1s) - min(f1s), 4),
            "accuracy_ratio":    round(min(accs) / max(accs), 4) if max(accs) > 0 else 0,
            "f1_ratio":          round(min(f1s) / max(f1s), 4) if max(f1s) > 0 else 0,
        }

        # Fairness interpretation
        ratio = results["disparity"]["accuracy_ratio"]
        if ratio >= 0.95:
            fairness_level = "High fairness (≥95% accuracy parity)"
        elif ratio >= 0.85:
            fairness_level = "Moderate fairness (85–94% accuracy parity)"
        else:
            fairness_level = "Low fairness (<85% accuracy parity) — bias detected"
        results["disparity"]["fairness_assessment"] = fairness_level

        self._print_report(results)
        return results

    def _print_report(self, results: dict):
        print("\n" + "="*60)
        print("  Fairness Evaluation — Fitzpatrick Skin Tone Scale")
        print("="*60)
        for gname, gdata in results["groups"].items():
            print(f"  {gname.capitalize():8s} (Type {gdata['scale_range']}) | "
                  f"N={gdata['n_samples']:5d} | "
                  f"Acc={gdata['accuracy']:.4f} | F1={gdata['f1']:.4f}")
        print("-"*60)
        d = results["disparity"]
        print(f"  Accuracy gap : {d['accuracy_max_gap']:.4f}")
        print(f"  F1 gap       : {d['f1_max_gap']:.4f}")
        print(f"  Accuracy ratio (min/max): {d['accuracy_ratio']:.4f}")
        print(f"  Assessment   : {d['fairness_assessment']}")

    def plot_group_performance(self, results: dict, save_path: str = None):
        """
        Bar chart comparing accuracy and F1 across skin tone groups.
        """
        groups = list(results["groups"].keys())
        accs   = [results["groups"][g]["accuracy"] for g in groups]
        f1s    = [results["groups"][g]["f1"]       for g in groups]
        x      = np.arange(len(groups))
        width  = 0.35

        fig, ax = plt.subplots(figsize=(7, 4))
        bars1 = ax.bar(x - width/2, accs, width, label="Accuracy", color="#378ADD", alpha=0.85)
        bars2 = ax.bar(x + width/2, f1s,  width, label="F1-Score",  color="#1D9E75", alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels([g.capitalize() for g in groups])
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score")
        ax.set_title("Model Performance by Skin Tone Group (Fitzpatrick Scale)")
        ax.legend()
        ax.axhline(y=min(accs), color="#E24B4A", linestyle="--", alpha=0.5,
                   label=f"Min accuracy ({min(accs):.3f})")

        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        if save_path is None:
            save_path = os.path.join(PLOT_DIR, "fairness_by_skin_tone.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Fairness plot saved to {save_path}")
        plt.show()

    def plot_per_class_disparity(self, y_true: np.ndarray, y_pred: np.ndarray,
                                 skin_tone_labels: np.ndarray, save_path: str = None):
        """
        Heatmap: F1 per class × skin tone group.
        Reveals which disease classes suffer most from skin tone bias.
        """
        n_classes = len(self.class_names)
        groups    = list(self.group_scales.keys())
        matrix    = np.zeros((n_classes, len(groups)))

        for j, (gname, scale_vals) in enumerate(self.group_scales.items()):
            mask = np.isin(skin_tone_labels, scale_vals)
            if mask.sum() < 5:
                continue
            for i in range(n_classes):
                y_t_bin = (y_true[mask] == i).astype(int)
                y_p_bin = (y_pred[mask] == i).astype(int)
                if y_t_bin.sum() > 0:
                    matrix[i, j] = f1_score(y_t_bin, y_p_bin, zero_division=0)

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(matrix, annot=True, fmt=".2f", cmap="YlGnBu",
                    xticklabels=[g.capitalize() for g in groups],
                    yticklabels=self.class_names, ax=ax,
                    vmin=0, vmax=1)
        ax.set_xlabel("Skin Tone Group")
        ax.set_ylabel("Disease Class")
        ax.set_title("F1-Score by Class and Skin Tone (Fairness Heatmap)")
        plt.tight_layout()

        if save_path is None:
            save_path = os.path.join(PLOT_DIR, "fairness_heatmap.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Fairness heatmap saved to {save_path}")
        plt.show()


# ─── Synthetic skin tone labels (for testing without annotated data) ──────────

def simulate_skin_tone_labels(n: int, seed: int = 42) -> np.ndarray:
    """
    Generate simulated Fitzpatrick scale labels (1–6) for testing.
    Distribution: lighter tones slightly more common (ISIC dataset bias).
    """
    rng = np.random.default_rng(seed)
    weights = [0.25, 0.25, 0.20, 0.15, 0.10, 0.05]   # I–VI
    labels  = rng.choice([1, 2, 3, 4, 5, 6], size=n, p=weights)
    return labels


if __name__ == "__main__":
    # Demo with random data
    n = 500
    y_true          = np.random.randint(0, 7, n)
    y_pred          = np.random.randint(0, 7, n)
    skin_tone_labels = simulate_skin_tone_labels(n)

    evaluator = FairnessEvaluator()
    results   = evaluator.evaluate(y_true, y_pred, skin_tone_labels)
    evaluator.plot_group_performance(results)