"""
xai/shap_explainer.py
SHAP (SHapley Additive exPlanations) for skin lesion classification.

Uses DeepExplainer (gradient-based, fast) for CNNs and
GradientExplainer as fallback — both via the shap library.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from PIL import Image
import shap

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SHAP_N_SAMPLES, IMG_SIZE, CLASSES, CLASS_NAMES


class SHAPExplainer:
    """
    SHAP explanation for a trained skin disease classification model.

    Uses shap.DeepExplainer which is the fastest option for PyTorch CNNs.
    Falls back to GradientExplainer if DeepExplainer is unavailable.

    Args:
        model      : trained PyTorch model (must output logits)
        background : (N, 3, H, W) background tensor for SHAP baseline
                     (typically a sample from training set, N ≈ 50–100)
        device     : torch.device
    """

    def __init__(self, model: torch.nn.Module, background: torch.Tensor,
                 device: torch.device):
        self.model      = model.eval()
        self.device     = device
        self.background = background.to(device)

        # timm's EfficientNet uses SiLU(inplace=True). In-place ops corrupt
        # the activations DeepExplainer's backward hooks rely on, so disable
        # them before building either explainer.
        self._disable_inplace(self.model)

        print("Initializing SHAP GradientExplainer...")
        try:
            self.explainer = shap.GradientExplainer(self.model, self.background)
            print("Using SHAP GradientExplainer")
        except Exception as e:
            print(f"GradientExplainer failed: {e}")
            print("Falling back to DeepExplainer...")
            self.explainer = shap.DeepExplainer(self.model, self.background)
            print("Using SHAP DeepExplainer")

        print("SHAP explainer ready.")

    def _disable_inplace(self, module: torch.nn.Module):
        """Recursively turn off inplace=True on activation layers (SiLU, ReLU, etc.)."""
        for child in module.children():
            if hasattr(child, "inplace"):
                try:
                    child.inplace = False
                except Exception:
                    pass
            self._disable_inplace(child)

    def explain(self, image_path: str, target_class: int = None,
                transform=None) -> dict:
        """
        Compute SHAP values for one image.

        Args:
            image_path  : path to dermoscopic image
            target_class: class index to explain. None = top-1 prediction
            transform   : torchvision transform; if None, uses default normalization

        Returns:
            dict with keys: shap_values, input_tensor, image, pred_class, probs
        """
        import torchvision.transforms as T

        if transform is None:
            transform = T.Compose([
                T.Resize((IMG_SIZE, IMG_SIZE)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])

        original = np.array(Image.open(image_path).convert("RGB")
                            .resize((IMG_SIZE, IMG_SIZE)))

        pil_img       = Image.open(image_path).convert("RGB")
        input_tensor  = transform(pil_img).unsqueeze(0).to(self.device)

        # Get prediction
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs  = F.softmax(logits, dim=1)[0].cpu().numpy()

        if target_class is None:
            target_class = int(probs.argmax())

        print(f"Computing SHAP values for class '{CLASSES[target_class]}' "
              f"(confidence={probs[target_class]*100:.1f}%)...")
        shap_values = self.explainer.shap_values(input_tensor)
        # shap_values: list of (1, 3, H, W) arrays, one per class

        return {
            "shap_values":  shap_values,
            "input_tensor": input_tensor.cpu().numpy(),
            "image":        original,
            "pred_class":   target_class,
            "probs":        probs,
        }

    def visualize(self, result: dict, class_names: list = None,
                  save_path: str = None):
        """
        Visualize SHAP attributions as a heatmap overlaid on the image.

        Positive SHAP values (red) → region pushed prediction toward target class
        Negative SHAP values (blue) → region pushed prediction away
        """
        if class_names is None:
            class_names = list(CLASS_NAMES.values())

        shap_values  = result["shap_values"]
        original     = result["image"]
        pred_class   = result["pred_class"]
        probs        = result["probs"]

        # SHAP's return format changed across versions:
        #  - old shap: list of arrays, one per class -> shap_values[class][0]
        #  - new shap: single ndarray (batch, C, H, W, num_classes)
        if isinstance(shap_values, list):
            sv_target = shap_values[pred_class][0]          # (3, H, W)
        else:
            sv_arr = np.asarray(shap_values)
            if sv_arr.ndim == 5:                             # (batch, C, H, W, classes)
                sv_target = sv_arr[0, ..., pred_class]        # (3, H, W)
            elif sv_arr.ndim == 4:                            # (batch, C, H, W) single output
                sv_target = sv_arr[0]
            else:
                raise ValueError(f"Unexpected SHAP values shape: {sv_arr.shape}")
        sv_map = sv_target.sum(axis=0)                       # (H, W)

        # Normalize for display
        abs_max = np.abs(sv_map).max() + 1e-8
        sv_norm = sv_map / abs_max                      # [-1, 1]

        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        pred_name  = class_names[pred_class]
        fig.suptitle(
            f"SHAP — Predicted: {pred_name} ({probs[pred_class]*100:.1f}%)",
            fontsize=13, fontweight="bold"
        )

        # Original image
        axes[0].imshow(original)
        axes[0].set_title("Original")
        axes[0].axis("off")

        # SHAP heatmap (diverging colormap: blue=negative, red=positive)
        im = axes[1].imshow(sv_norm, cmap="RdBu_r", vmin=-1, vmax=1)
        axes[1].set_title("SHAP Attribution Map")
        axes[1].axis("off")
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04,
                     label="Contribution ←  →")

        # Overlay
        overlay = self._overlay_shap(original, sv_norm)
        axes[2].imshow(overlay)
        axes[2].set_title("SHAP Overlay")
        axes[2].axis("off")

        # Class probabilities
        colors = ["#E24B4A" if i == pred_class else "#B5D4F4"
                  for i in range(len(class_names))]
        axes[3].barh(class_names, probs, color=colors)
        axes[3].set_xlim(0, 1)
        axes[3].set_title("Class Probabilities")
        axes[3].invert_yaxis()

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"SHAP figure saved to {save_path}")
        return fig

    def _overlay_shap(self, original: np.ndarray, sv_norm: np.ndarray,
                      alpha: float = 0.55) -> np.ndarray:
        """Blend SHAP heatmap over the original image."""
        import cv2
        colormap = plt.cm.RdBu_r
        sv_uint8 = np.uint8((sv_norm + 1) / 2 * 255)
        colored  = colormap(sv_uint8 / 255.0)[:, :, :3]
        colored  = (colored * 255).astype(np.uint8)
        colored  = cv2.resize(colored, (original.shape[1], original.shape[0]))
        return np.uint8(alpha * colored + (1 - alpha) * original)

    def global_feature_importance(self, shap_values_list: list,
                                  class_names: list = None,
                                  save_path: str = None):
        """
        Plot mean absolute SHAP values per class (global importance summary).

        Args:
            shap_values_list: list of result dicts from self.explain() over many images
            class_names     : display names for each class
        """
        if class_names is None:
            class_names = list(CLASS_NAMES.values())

        mean_abs = []
        for r in shap_values_list:
            sv = r["shap_values"]
            if isinstance(sv, list):
                svs = [np.abs(sv[c][0]).mean() for c in range(len(class_names))]
            else:
                sv_arr = np.asarray(sv)
                if sv_arr.ndim == 5:
                    svs = [np.abs(sv_arr[0, ..., c]).mean() for c in range(len(class_names))]
                else:
                    svs = [np.abs(sv_arr[0]).mean() for c in range(len(class_names))]
            mean_abs.append(svs)

        mean_abs  = np.array(mean_abs).mean(axis=0)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(class_names, mean_abs, color="#7F77DD")
        ax.set_xlabel("Mean |SHAP| (global importance)")
        ax.set_title("Global SHAP Feature Importance per Class")
        ax.invert_yaxis()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig


# ─── Helper: build background tensor from DataLoader ──────────────────────────

def build_background_tensor(dataloader, n_samples: int = SHAP_N_SAMPLES,
                             device: torch.device = None):
    """
    Sample n_samples images from a DataLoader to use as SHAP background.
    Returns a (n_samples, 3, H, W) float tensor.
    """
    if device is None:
        device = torch.device("cpu")
    samples = []
    for imgs, _ in dataloader:
        samples.append(imgs)
        if sum(b.size(0) for b in samples) >= n_samples:
            break
    background = torch.cat(samples, dim=0)[:n_samples].to(device)
    print(f"Background tensor: {background.shape}")
    return background


# ─── Quick test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("SHAP explainer module loaded successfully.")
    print("Usage:")
    print("  from xai.shap_explainer import SHAPExplainer, build_background_tensor")
    print("  bg = build_background_tensor(train_loader, n_samples=50)")
    print("  explainer = SHAPExplainer(model, bg, device)")
    print("  result = explainer.explain('path/to/image.jpg')")
    print("  explainer.visualize(result, class_names)")