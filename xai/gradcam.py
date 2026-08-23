"""
xai/gradcam.py
Grad-CAM and Grad-CAM++ implementation for skin lesion explanations.

Grad-CAM: "Gradient-weighted Class Activation Mapping" (Selvaraju et al., 2017)
Grad-CAM++: Improved version with better multi-instance localization (Chattopadhay et al., 2018)
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image


class GradCAM:
    """
    Grad-CAM for any CNN model.

    Args:
        model      : trained PyTorch model
        target_layer: the Conv layer to hook (e.g. model.layer4[-1] for ResNet)
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor,
                 target_class: int = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor : (1, 3, H, W) preprocessed image tensor
            target_class : class index. If None, uses the predicted class.

        Returns:
            heatmap: (H, W) numpy array in [0, 1]
        """
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)

        # Forward pass
        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Zero gradients, backward on target class score
        self.model.zero_grad()
        class_score = output[0, target_class]
        class_score.backward()

        # Pool gradients across spatial dimensions → weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam, int(target_class), output.softmax(dim=1)[0].detach().cpu().numpy()


class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++ — addresses coarse heatmap issue by using second-order gradients.
    Provides more precise localization of lesion features.
    """

    def generate(self, input_tensor: torch.Tensor,
                 target_class: int = None) -> np.ndarray:
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)

        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        class_score = output[0, target_class]
        class_score.backward()

        # Grad-CAM++ weighting
        grads = self.gradients                        # (1, C, h, w)
        acts  = self.activations                      # (1, C, h, w)

        grads_power_2 = grads ** 2
        grads_power_3 = grads ** 3
        sum_acts = acts.sum(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        eps    = 1e-7
        alpha  = grads_power_2 / (2 * grads_power_2 + sum_acts * grads_power_3 + eps)
        weights = (alpha * F.relu(grads)).mean(dim=(2, 3), keepdim=True)

        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam, int(target_class), output.softmax(dim=1)[0].detach().cpu().numpy()


# ─── Visualization helpers ────────────────────────────────────────────────────

def overlay_heatmap(heatmap: np.ndarray, original_image: np.ndarray,
                    alpha: float = 0.5, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on the original image.

    Args:
        heatmap        : (H, W) in [0, 1]
        original_image : (H, W, 3) uint8 RGB
        alpha          : transparency of heatmap overlay

    Returns:
        overlay: (H, W, 3) uint8 RGB
    """
    h, w = original_image.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8   = np.uint8(255 * heatmap_resized)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

    overlay = (alpha * colored_heatmap + (1 - alpha) * original_image).astype(np.uint8)
    return overlay


def visualize_gradcam(image_path: str, model, target_layer,
                      transform, class_names: list,
                      target_class: int = None,
                      use_pp: bool = True,
                      save_path: str = None):
    """
    Full pipeline: load image → run Grad-CAM → plot overlay.

    Args:
        image_path  : path to input dermoscopic image
        model       : trained PyTorch model
        target_layer: the conv layer to visualize
        transform   : torchvision transform for the image
        class_names : list of class name strings
        target_class: override prediction (None = use top-1 prediction)
        use_pp      : True = Grad-CAM++, False = standard Grad-CAM
        save_path   : if given, saves the figure to disk
    """
    device = next(model.parameters()).device

    # Load original image (keep for display)
    original = np.array(Image.open(image_path).convert("RGB"))
    input_tensor = transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)

    # Generate CAM
    cam_cls = GradCAMPlusPlus if use_pp else GradCAM
    cam = cam_cls(model, target_layer)
    heatmap, pred_class, probs = cam.generate(input_tensor, target_class)

    overlay = overlay_heatmap(heatmap, cv2.resize(original, (224, 224)))

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle(
        f"{'Grad-CAM++' if use_pp else 'Grad-CAM'} — Predicted: "
        f"{class_names[pred_class]} ({probs[pred_class]*100:.1f}%)",
        fontsize=13, fontweight="bold"
    )

    # Original
    axes[0].imshow(cv2.resize(original, (224, 224)))
    axes[0].set_title("Original")
    axes[0].axis("off")

    # Heatmap only
    h_img = cv2.resize(heatmap, (224, 224))
    axes[1].imshow(h_img, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Heatmap")
    axes[1].axis("off")
    plt.colorbar(cm.ScalarMappable(cmap="jet"), ax=axes[1], fraction=0.046, pad=0.04)

    # Overlay
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    # Probability bar chart
    colors = ["#E24B4A" if i == pred_class else "#B5D4F4" for i in range(len(class_names))]
    axes[3].barh(class_names, probs, color=colors)
    axes[3].set_xlim(0, 1)
    axes[3].set_title("Class Probabilities")
    axes[3].invert_yaxis()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Grad-CAM figure saved to {save_path}")
    plt.show()
    return heatmap, pred_class, probs


# ─── Quick test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":

    from models.efficientnet_model import build_efficientnet

    model = build_efficientnet()
    model.eval()

    target_layer = model.backbone.conv_head

    cam = GradCAMPlusPlus(model, target_layer)

    dummy_input = torch.randn(1, 3, 224, 224)

    heatmap, pred, probs = cam.generate(dummy_input)

    print(
        f"Heatmap shape: {heatmap.shape} | "
        f"Predicted class: {pred} | "
        f"Confidence: {probs[pred]:.3f}"
    )