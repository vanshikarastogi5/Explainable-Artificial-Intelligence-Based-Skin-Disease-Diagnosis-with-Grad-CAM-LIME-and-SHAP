"""
xai/lime_explainer.py
LIME (Local Interpretable Model-Agnostic Explanations) for skin lesion images.

LIME perturbs the input image by masking superpixels and fits a local
linear model to identify which regions positively/negatively affect the prediction.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
from lime import lime_image
from skimage.segmentation import mark_boundaries

from config import LIME_NUM_SAMPLES, LIME_NUM_FEATURES, IMG_SIZE, CLASSES, CLASS_NAMES


class LIMEExplainer:
    """
    LIME explanation for a trained skin disease classification model.

    Args:
        model    : trained PyTorch model (eval mode expected)
        device   : torch.device
        img_size : resize images to (img_size, img_size)
    """

    def __init__(self, model: torch.nn.Module, device: torch.device,
                 img_size: int = IMG_SIZE):
        self.model    = model
        self.device   = device
        self.img_size = img_size
        self.explainer = lime_image.LimeImageExplainer()

    def _predict_fn(self, images: np.ndarray) -> np.ndarray:
        """
        Batch prediction function expected by LIME.
        Input : (N, H, W, 3) uint8 numpy array
        Output: (N, num_classes) float32 softmax probabilities
        """
        self.model.eval()
        batch = []
        for img in images:
            pil  = Image.fromarray(img.astype(np.uint8)).resize((self.img_size, self.img_size))
            arr  = np.array(pil, dtype=np.float32) / 255.0
            # ImageNet normalization
            arr  = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
            batch.append(arr.transpose(2, 0, 1))  # (3, H, W)

        tensor = torch.FloatTensor(np.stack(batch)).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs  = F.softmax(logits, dim=1).cpu().numpy()
        return probs

    def explain(self, image_path: str,
                target_class: int = None,
                num_samples: int = LIME_NUM_SAMPLES,
                num_features: int = LIME_NUM_FEATURES,
                hide_rest: bool = False,
                positive_only: bool = False) -> dict:
        """
        Generate a LIME explanation for one image.

        Args:
            image_path   : path to dermoscopic image
            target_class : class to explain. None = top-1 prediction
            num_samples  : number of perturbed samples for LIME
            num_features : number of superpixels to show
            hide_rest    : grey out non-relevant regions
            positive_only: show only positively contributing regions

        Returns:
            result dict with keys: explanation, image, pred_class, probs, mask, temp
        """
        original = np.array(Image.open(image_path).convert("RGB").resize(
            (self.img_size, self.img_size)
        ))

        print(f"Running LIME with {num_samples} samples — this may take 30–90 seconds...")
        explanation = self.explainer.explain_instance(
            original,
            self._predict_fn,
            top_labels=len(CLASSES),
            hide_color=0,
            num_samples=num_samples,
            random_seed=42,
        )

        # Determine target class
        probs = self._predict_fn(original[np.newaxis])[0]
        if target_class is None:
            target_class = int(probs.argmax())

        # Get image + mask for the target class
        temp, mask = explanation.get_image_and_mask(
            target_class,
            positive_only=positive_only,
            num_features=num_features,
            hide_rest=hide_rest,
        )

        return {
            "explanation":  explanation,
            "image":        original,
            "temp":         temp,
            "mask":         mask,
            "pred_class":   target_class,
            "probs":        probs,
        }

    def visualize(self, result: dict, class_names: list = None,
                  save_path: str = None):
        """
        Visualize a LIME explanation (4-panel figure).

        Args:
            result     : dict returned by self.explain()
            class_names: list of class name strings
            save_path  : optional path to save the figure
        """
        if class_names is None:
            class_names = list(CLASS_NAMES.values())

        original   = result["image"]
        temp       = result["temp"]
        mask       = result["mask"]
        pred_class = result["pred_class"]
        probs      = result["probs"]

        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        pred_name  = class_names[pred_class]
        fig.suptitle(
            f"LIME — Predicted: {pred_name} ({probs[pred_class]*100:.1f}%)",
            fontsize=13, fontweight="bold"
        )

        # Original
        axes[0].imshow(original)
        axes[0].set_title("Original")
        axes[0].axis("off")

        # Superpixel boundaries
        axes[1].imshow(mark_boundaries(original / 255.0, mask))
        axes[1].set_title("Superpixels")
        axes[1].axis("off")

        # LIME explanation overlay
        axes[2].imshow(mark_boundaries(temp / 255.0, mask))
        green = mpatches.Patch(color="green", label="Supports prediction")
        red   = mpatches.Patch(color="red",   label="Against prediction")
        axes[2].legend(handles=[green, red], loc="lower right", fontsize=8)
        axes[2].set_title("LIME Explanation")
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
            print(f"LIME figure saved to {save_path}")
        plt.show()

    def get_feature_importance(self, result: dict, target_class: int = None) -> list:
        """
        Return sorted list of (superpixel_id, importance_weight) for the target class.
        Useful for quantitative comparison of LIME feature importance.
        """
        explanation  = result["explanation"]
        target_class = target_class or result["pred_class"]
        local_exp    = explanation.local_exp[target_class]
        return sorted(local_exp, key=lambda x: abs(x[1]), reverse=True)


# ─── Quick test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("LIME explainer module loaded successfully.")
    print("Usage:")
    print("  from xai.lime_explainer import LIMEExplainer")
    print("  explainer = LIMEExplainer(model, device)")
    print("  result = explainer.explain('path/to/image.jpg')")
    print("  explainer.visualize(result, class_names)")