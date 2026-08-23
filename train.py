"""
train.py
Main training script — supports ResNet50, EfficientNet, ViT.
Usage:
    python train.py --model efficientnet --epochs 30 --batch_size 32
    python train.py --model resnet50 --epochs 25 --unfreeze_epoch 10
    python train.py --model vit --epochs 20 --lr 5e-5
"""
import os
import sys
import argparse
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm

from config import (
    DATA_DIR, RESULTS_DIR, CHECKPOINT_DIR, NUM_CLASSES,
    LEARNING_RATE, NUM_EPOCHS, BATCH_SIZE, EARLY_STOPPING_PATIENCE, CLASSES
)
from data.data_loader import (
    get_dataloaders,
    compute_class_weights,
    load_dataframes
)

def get_model(model_name: str):
    if model_name == "resnet50":
        from models.resnet50_model import build_resnet50
        return build_resnet50()
    elif model_name == "efficientnet":
        from models.efficientnet_model import build_efficientnet
        return build_efficientnet()
    elif model_name == "vit":
        from models.vit_model import build_vit
        return build_vit()
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose from resnet50, efficientnet, vit")


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss    = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.3f}")

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device, split="Val"):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in tqdm(loader, desc=f"  [{split}]", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        outputs      = model(imgs)
        loss         = criterion(outputs, labels)
        total_loss  += loss.item() * imgs.size(0)
        preds        = outputs.argmax(dim=1)
        correct     += (preds == labels).sum().item()
        total       += imgs.size(0)

    return total_loss / total, correct / total

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  XAI Skin Disease Diagnosis — Training")
    print(f"  Model: {args.model.upper()} | Device: {device}")
    print(f"{'='*60}\n")

    # ── Data ─────────────────────────────────────────────────────────────

    print(f"\nLoading dataset from: {DATA_DIR}")

    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size
    )

    train_samples, _, _ = load_dataframes()

    class_weights = compute_class_weights(train_samples).to(device)

    
    # ── Model ─────────────────────────────────────────────────────────────────
    model     = get_model(args.model).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-5
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── Training loop ─────────────────────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc  = 0.0
    patience_ctr  = 0
    best_ckpt     = os.path.join(CHECKPOINT_DIR, f"{args.model}_best.pth")

    for epoch in range(1, args.epochs + 1):

        # Unfreeze full backbone after unfreeze_epoch
        if epoch == args.unfreeze_epoch:

            print(f"\n[Epoch {epoch}] Unfreezing full backbone for fine-tuning...")

            if hasattr(model, "unfreeze_all"):
                model.unfreeze_all()

            optimizer = optim.AdamW(
                model.parameters(),
                lr=args.lr * 0.1,
                weight_decay=1e-5
            )

            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=args.epochs - epoch,
                eta_min=1e-7
            )

        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch
        )

        val_loss, val_acc = validate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0

        print(
            f"Epoch [{epoch:3d}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
            f"Time: {elapsed:.1f}s"
        )

        if val_acc > best_val_acc:

            best_val_acc = val_acc
            patience_ctr = 0

            torch.save({
                "epoch": epoch,
                "model_name": args.model,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_acc": val_acc,
                "classes": CLASSES,
            }, best_ckpt)

            print(f"Best model saved (val_acc={val_acc:.4f})")

        else:

            patience_ctr += 1

            if patience_ctr >= EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping triggered after {epoch} epochs.")
                break
    
        # ── Final test evaluation ───────────────────────────────

    print("\nLoading best checkpoint for test evaluation...")

    if not os.path.exists(best_ckpt):
        raise FileNotFoundError(
            f"Checkpoint not found: {best_ckpt}"
        )

    ckpt = torch.load(best_ckpt, map_location=device)

    model.load_state_dict(ckpt["state_dict"])

    test_loss, test_acc = validate(
        model,
        test_loader,
        criterion,
        device,
        split="Test"
    )

    print(f"\nTest Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")

    # ── Save history ──────────────────────────────────────────────────────────

    history_path = os.path.join(
        RESULTS_DIR,
        f"{args.model}_training_history.json"
    )

    history["test_loss"] = test_loss
    history["test_acc"] = test_acc

    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"Training history saved to {history_path}")
    print(f"Best checkpoint saved to {best_ckpt}")
    return model, history

# ─── Argument parser ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train XAI skin disease model")
    p.add_argument("--model",         type=str,   default="efficientnet",
                   choices=["resnet50", "efficientnet", "vit"])
    p.add_argument("--epochs",        type=int,   default=NUM_EPOCHS)
    p.add_argument("--batch_size",    type=int,   default=BATCH_SIZE)
    p.add_argument("--lr",            type=float, default=LEARNING_RATE)
    p.add_argument("--unfreeze_epoch",type=int,   default=10,
                   help="Epoch at which to unfreeze the full backbone")
    return p.parse_args()


if __name__ == "__main__":
    args  = parse_args()
    model, history = train(args)