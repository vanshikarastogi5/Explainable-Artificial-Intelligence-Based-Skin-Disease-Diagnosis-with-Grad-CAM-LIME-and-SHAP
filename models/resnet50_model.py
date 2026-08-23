"""
models/resnet50_model.py
ResNet50 with transfer learning for skin lesion classification.
"""

import torch
import torch.nn as nn
from torchvision import models


from config import NUM_CLASSES, DROPOUT_RATE, PRETRAINED


class ResNet50Skin(nn.Module):
    """
    ResNet50 pretrained on ImageNet, fine-tuned for skin disease classification.

    - Replaces the FC head with: Dropout → FC(2048→512) → ReLU → Dropout → FC(512→num_classes)
    - Initial training: backbone frozen, head trained
    - Fine-tuning: layer4 + head unfrozen
    """

    def __init__(self, num_classes: int = NUM_CLASSES,
                 pretrained: bool = PRETRAINED,
                 dropout: float = DROPOUT_RATE):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)

        # Keep everything except the final FC layer
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # output: (B, 2048, 1, 1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(2048, 512),
            nn.ReLU(inplace=False),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )

        # Expose layer4 for Grad-CAM targeting
        self.layer4 = backbone.layer4
        self._rebuild_with_layer4(backbone)
        self._freeze_backbone()

    def _rebuild_with_layer4(self, backbone):
        """Rebuild features to expose layer4 as an attribute for Grad-CAM."""
        self.conv1   = backbone.conv1
        self.bn1     = backbone.bn1
        self.relu    = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1  = backbone.layer1
        self.layer2  = backbone.layer2
        self.layer3  = backbone.layer3
        self.layer4  = backbone.layer4
        self.avgpool = backbone.avgpool
        del self.features   # remove the Sequential we added

    def _freeze_backbone(self):
        for name, param in self.named_parameters():
            if "layer4" not in name and "classifier" not in name:
                param.requires_grad = False

    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return self.classifier(x)
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x


def build_resnet50(num_classes: int = NUM_CLASSES) -> ResNet50Skin:
    model = ResNet50Skin(num_classes=num_classes)
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ResNet50 | Total params: {total:,} | Trainable: {trainable:,}")
    return model


if __name__ == "__main__":
    model = build_resnet50()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"Output shape: {out.shape}")  # (2, 7)