"""
explain.py
Generate XAI explanations for a single image using Grad-CAM, LIME, or SHAP.

Usage:
    python explain.py --model_path results/checkpoints/efficientnet_best.pth \
                      --xai gradcam --image_path path/to/lesion.jpg

    python explain.py --model_path results/checkpoints/resnet50_best.pth \
                      --xai lime --image_path path/to/lesion.jpg

    python explain.py --model_path results/checkpoints/efficientnet_best.pth \
                      --xai shap --image_path path/to/lesion.jpg \
                      --data_csv data/isic/ISIC_2019_Training_GroundTruth.csv
"""

import os
import sys
import argparse
import torch

from config import DATA_DIR, XAI_OUTPUT_DIR, CLASS_NAMES, CLASSES


def load_model_and_name(checkpoint_path, device):
    ckpt       = torch.load(checkpoint_path, map_location=device)
    model_name = ckpt.get("model_name", "efficientnet")

    if model_name == "resnet50":
        from models.resnet50_model import build_resnet50
        model = build_resnet50()
    elif model_name == "efficientnet":
        from models.efficientnet_model import build_efficientnet
        model = build_efficientnet()
    elif model_name == "vit":
        from models.vit_model import build_vit
        model = build_vit()
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    print(f"Loaded {model_name} from {checkpoint_path}")
    return model, model_name


def run_gradcam(model, model_name, image_path, device, args):
    from xai.gradcam import GradCAMPlusPlus, GradCAM, visualize_gradcam
    from data.data_loader import get_inference_transform

    # Choose target layer
    if model_name == "resnet50":
        target_layer = model.layer4[-1]
    elif model_name == "efficientnet":
        # Last conv block in EfficientNet backbone
        target_layer = model.backbone.conv_head
    else:
        raise ValueError("Grad-CAM is best suited for CNN models (ResNet50, EfficientNet).")

    transform = get_inference_transform()
    class_names = [CLASS_NAMES[c] for c in CLASSES]
    save_path = os.path.join(XAI_OUTPUT_DIR, f"gradcam_{os.path.basename(image_path)}.png")

    visualize_gradcam(
        image_path=image_path,
        model=model,
        target_layer=target_layer,
        transform=transform,
        class_names=class_names,
        use_pp=True,  # use Grad-CAM++ for better precision
        save_path=save_path,
    )
    return save_path


def run_lime(model, image_path, device, args):
    from xai.lime_explainer import LIMEExplainer

    explainer   = LIMEExplainer(model, device)
    class_names = [CLASS_NAMES[c] for c in CLASSES]
    result      = explainer.explain(
        image_path,
        num_samples=args.lime_samples,
        num_features=args.lime_features,
    )
    save_path = os.path.join(XAI_OUTPUT_DIR, f"lime_{os.path.basename(image_path)}.png")
    explainer.visualize(result, class_names=class_names, save_path=save_path)

    # Print top feature importances
    importance = explainer.get_feature_importance(result)
    print("\nTop LIME feature importances (superpixel, weight):")
    for sp_id, weight in importance[:5]:
        direction = "positive ↑" if weight > 0 else "negative ↓"
        print(f"  Superpixel {sp_id:4d}: {weight:+.4f}  ({direction})")

    return save_path


def run_shap(model, image_path, device, args):
    from xai.shap_explainer import SHAPExplainer, build_background_tensor
    from data.data_loader import get_dataloaders

    if not args.data_csv:
        raise ValueError("--data_csv is required for SHAP (needs background samples from training data)")

    img_dir = os.path.join(DATA_DIR, "images")
    train_loader, _, _ = get_dataloaders(args.data_csv, img_dir, batch_size=64)
    background = build_background_tensor(train_loader, n_samples=50, device=device)

    explainer   = SHAPExplainer(model, background, device)
    class_names = [CLASS_NAMES[c] for c in CLASSES]
    result      = explainer.explain(image_path)
    save_path   = os.path.join(XAI_OUTPUT_DIR, f"shap_{os.path.basename(image_path)}.png")
    explainer.visualize(result, class_names=class_names, save_path=save_path)
    return save_path


def explain(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nXAI Explanation — Method: {args.xai.upper()} | Device: {device}\n")

    if not os.path.exists(args.image_path):
        raise FileNotFoundError(f"Image not found: {args.image_path}")

    model, model_name = load_model_and_name(args.model_path, device)

    if args.xai == "gradcam":
        save_path = run_gradcam(model, model_name, args.image_path, device, args)
    elif args.xai == "lime":
        save_path = run_lime(model, args.image_path, device, args)
    elif args.xai == "shap":
        save_path = run_shap(model, args.image_path, device, args)
    else:
        raise ValueError(f"Unknown XAI method: {args.xai}")

    print(f"\nExplanation saved to: {save_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Generate XAI explanations")
    p.add_argument("--model_path",   type=str, required=True,
                   help="Path to model checkpoint (.pth)")
    p.add_argument("--xai",          type=str, required=True,
                   choices=["gradcam", "lime", "shap"],
                   help="XAI method to use")
    p.add_argument("--image_path",   type=str, required=True,
                   help="Path to the input dermoscopic image")
    p.add_argument("--data_csv",     type=str, default=None,
                   help="CSV path (required for SHAP background)")
    p.add_argument("--lime_samples", type=int, default=1000,
                   help="Number of LIME perturbation samples")
    p.add_argument("--lime_features",type=int, default=10,
                   help="Number of LIME superpixel features to show")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    explain(args)