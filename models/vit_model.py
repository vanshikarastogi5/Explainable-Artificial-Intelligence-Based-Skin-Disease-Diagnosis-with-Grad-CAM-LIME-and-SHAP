"""
models/vit_model.py
Vision Transformer (ViT-B/16) for skin lesion classification.
ViT offers native attention-based interpretability.
"""

import torch
import torch.nn as nn
import timm


from config import NUM_CLASSES, DROPOUT_RATE, PRETRAINED


class ViTSkin(nn.Module):
    """
    ViT-B/16 pretrained on ImageNet-21k, fine-tuned for skin disease classification.
    Attention maps from ViT provide an additional interpretability signal.
    """

    def __init__(self, num_classes: int = NUM_CLASSES,
                 pretrained: bool = PRETRAINED,
                 dropout: float = DROPOUT_RATE):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=pretrained,
            num_classes=0,          # remove classification head
            drop_rate=dropout,
            attn_drop_rate=0.1,
        )
        in_features = self.backbone.embed_dim   # 768 for ViT-B
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        self._freeze_backbone()

    def _freeze_backbone(self):
        """Freeze all except the last 4 transformer blocks + head."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        n_blocks = len(self.backbone.blocks)
        for i, block in enumerate(self.backbone.blocks):
            if i >= n_blocks - 4:
                for param in block.parameters():
                    param.requires_grad = True
        for param in self.backbone.norm.parameters():
            param.requires_grad = True

    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cls_token = self.backbone(x)   # (B, embed_dim)
        return self.classifier(cls_token)
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns feature embeddings before classification.
        Useful for SHAP, LIME and feature visualization.
        """
        return self.backbone(x)

    def get_attention_maps(self, x: torch.Tensor):
        """
        Extract attention maps from the last transformer block.
        Useful for attention-based visualization.
        Returns: attention weights (B, num_heads, seq_len, seq_len)
        """
        attn_maps = []

        def hook_fn(module, input, output):
            attn_maps.append(output)

        # Register hook on last block's attention
        handle = self.backbone.blocks[-1].attn.register_forward_hook(hook_fn)
        _ = self(x)
        handle.remove()
        return attn_maps[0] if attn_maps else None


def build_vit(num_classes: int = NUM_CLASSES) -> ViTSkin:
    model = ViTSkin(num_classes=num_classes)
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ViT-B/16 | Total params: {total:,} | Trainable: {trainable:,}")
    return model


if __name__ == "__main__":
    model = build_vit()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"Output shape: {out.shape}")  # (2, 7)