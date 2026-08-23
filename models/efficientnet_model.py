"""
models/efficientnet_model.py
EfficientNet-B3 with transfer learning for skin lesion classification.
This is the primary/recommended model in this project.
"""

import torch
import torch.nn as nn
import timm


from config import NUM_CLASSES, DROPOUT_RATE, PRETRAINED


class EfficientNetSkin(nn.Module):
    """
    EfficientNet-B3 pretrained on ImageNet, fine-tuned for skin disease classification.

    Architecture changes:
      - Replace classifier head with: Dropout → Linear(num_classes)
      - Unfreeze last 2 blocks for fine-tuning (rest frozen initially)
    """

    def __init__(self, num_classes: int = NUM_CLASSES,
                 pretrained: bool = PRETRAINED,
                 dropout: float = DROPOUT_RATE):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b3",
            pretrained=pretrained,
            num_classes=0,   # remove default head
            drop_rate=dropout,
        )
        in_features = self.backbone.num_features  # 1536 for B3
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        self._freeze_backbone()

    def _freeze_backbone(self):
        """Freeze all layers except the last 2 blocks."""
        for name, param in self.backbone.named_parameters():
            param.requires_grad = False
        # Unfreeze blocks 5 & 6
        for name, param in self.backbone.named_parameters():
            if "blocks.5" in name or "blocks.6" in name or "conv_head" in name:
                param.requires_grad = True

    def unfreeze_all(self):
        """Call after initial training to fine-tune the full network."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return feature embeddings (before classifier) — used by XAI."""
        return self.backbone(x)


def build_efficientnet(num_classes: int = NUM_CLASSES) -> EfficientNetSkin:
    model = EfficientNetSkin(num_classes=num_classes)
    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"EfficientNet-B3 | Total params: {total:,} | Trainable: {trainable:,}")
    return model


if __name__ == "__main__":
    import torch
    model = build_efficientnet()
    x = torch.randn(4, 3, 224, 224)
    out = model(x)
    print(f"Output shape: {out.shape}")   # (4, 7)