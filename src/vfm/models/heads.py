"""Classification heads for VFM features."""
from __future__ import annotations

import torch
import torch.nn as nn


class LinearProbe(nn.Module):
    """A simple linear classifier on top of frozen features.

    Used as the standard probe to evaluate representation quality
    of vision foundation models (DINOv2, CLIP, etc.).

    Args:
        in_dim: Input feature dimension (e.g., 768 for ViT-B).
        num_classes: Number of target classes.
        dropout: Dropout probability before linear (default 0.0).
        use_bn: Apply BatchNorm1d before linear (default True, helps stability).
    """

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        dropout: float = 0.0,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        layers = []
        if use_bn:
            layers.append(nn.BatchNorm1d(in_dim, affine=False))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(in_dim, num_classes))
        self.head = nn.Sequential(*layers)

        # Linear weight init (small std)
        nn.init.trunc_normal_(self.head[-1].weight, std=0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: Feature tensor of shape (B, in_dim).

        Returns:
            Logits of shape (B, num_classes).
        """
        return self.head(x)


class VFMClassifier(nn.Module):
    """Combines a VFM backbone with a classification head.

    Args:
        backbone: A VFM backbone (e.g., DINOv2Backbone) returning
                  a dict with 'cls' key.
        head: A classification head taking (B, embed_dim) -> (B, num_classes).
    """

    def __init__(self, backbone: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)["cls"]
        return self.head(feats)


if __name__ == "__main__":
    # Quick self-test
    from dinov2_backbone import DINOv2Backbone

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = DINOv2Backbone("dinov2_vitb14", freeze=True).to(device)
    head = LinearProbe(in_dim=backbone.embed_dim, num_classes=10).to(device)
    classifier = VFMClassifier(backbone, head).to(device)

    x = torch.randn(4, 3, 224, 224, device=device)
    logits = classifier(x)
    print(f"Input:  {tuple(x.shape)}")
    print(f"Logits: {tuple(logits.shape)}  (expected (4, 10))")

    # 학습 가능 파라미터 수 확인
    n_total = sum(p.numel() for p in classifier.parameters())
    n_train = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
    print(f"Total params:     {n_total / 1e6:.2f} M")
    print(f"Trainable params: {n_train / 1e3:.2f} K  (linear probe only)")
