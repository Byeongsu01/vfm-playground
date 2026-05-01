"""DINOv2 backbone wrapper for VFM Playground."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


# 모델 이름 -> (torch.hub 이름, embedding dim)
DINOV2_VARIANTS = {
    "dinov2_vits14": ("dinov2_vits14", 384),
    "dinov2_vitb14": ("dinov2_vitb14", 768),
    "dinov2_vitl14": ("dinov2_vitl14", 1024),
    "dinov2_vitg14": ("dinov2_vitg14", 1536),
}


class DINOv2Backbone(nn.Module):
    """Wrapper around torch.hub DINOv2 models.

    Args:
        name: One of DINOV2_VARIANTS keys.
        pretrained: If True, load pretrained weights (default True).
        freeze: If True, freeze all parameters (default True for linear probing).
    """

    def __init__(
        self,
        name: str = "dinov2_vitb14",
        pretrained: bool = True,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        if name not in DINOV2_VARIANTS:
            raise ValueError(
                f"Unknown DINOv2 variant: {name}. "
                f"Choose from {list(DINOV2_VARIANTS.keys())}"
            )

        hub_name, embed_dim = DINOV2_VARIANTS[name]
        self.name = name
        self.embed_dim = embed_dim

        # torch.hub로 모델 로드
        self.model = torch.hub.load(
            "facebookresearch/dinov2",
            hub_name,
            pretrained=pretrained,
        )

        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()
        self.frozen = freeze

    def train(self, mode: bool = True):
        """Override: keep backbone in eval mode if frozen."""
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    @torch.no_grad() if False else (lambda f: f)  # placeholder for clarity
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            x: Image tensor of shape (B, 3, H, W). H, W must be multiples of 14.

        Returns:
            Dict with:
              - 'cls':     (B, embed_dim) — global image feature
              - 'patches': (B, N, embed_dim) — per-patch features
        """
        if self.frozen:
            with torch.no_grad():
                out = self.model.forward_features(x)
        else:
            out = self.model.forward_features(x)

        return {
            "cls": out["x_norm_clstoken"],
            "patches": out["x_norm_patchtokens"],
        }


if __name__ == "__main__":
    # Quick self-test
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DINOv2Backbone("dinov2_vitb14", freeze=True).to(device)
    x = torch.randn(2, 3, 224, 224, device=device)
    out = model(x)
    print(f"CLS: {tuple(out['cls'].shape)}")
    print(f"Patches: {tuple(out['patches'].shape)}")
    print(f"embed_dim: {model.embed_dim}")
