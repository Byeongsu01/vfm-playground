"""Compare similarity between two images using DINOv2 embeddings.

Usage:
    python scripts/compare_similarity.py \
        --image-a path/to/img1.png \
        --image-b path/to/img2.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

# src/ 폴더를 import path에 추가
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vfm.data.transforms import get_eval_transform
from vfm.models.dinov2_backbone import DINOv2Backbone


def load_and_embed(
    image_path: str,
    model: DINOv2Backbone,
    transform,
    device: str,
) -> torch.Tensor:
    """Load an image and return its CLS embedding."""
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
    return out["cls"]  # (1, 768)


def interpret_similarity(score: float) -> str:
    """Human-friendly interpretation of cosine similarity."""
    if score >= 0.7:
        return "VERY SIMILAR ⭐"
    if score >= 0.5:
        return "SIMILAR"
    if score >= 0.3:
        return "SOMEWHAT RELATED"
    if score >= 0.1:
        return "DIFFERENT"
    return "VERY DIFFERENT"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two images via DINOv2 embeddings.")
    parser.add_argument("--image-a", required=True, type=str)
    parser.add_argument("--image-b", required=True, type=str)
    parser.add_argument("--model", default="dinov2_vitb14")
    parser.add_argument("--image-size", default=224, type=int)
    args = parser.parse_args()

    for path in [args.image_a, args.image_b]:
        if not Path(path).exists():
            print(f"❌ Image not found: {path}")
            sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[1/3] Loading {args.model} ...")
    model = DINOv2Backbone(name=args.model, pretrained=True, freeze=True)
    model = model.to(device).eval()
    transform = get_eval_transform(image_size=args.image_size)

    print(f"[2/3] Extracting embeddings ...")
    print(f"      A: {args.image_a}")
    print(f"      B: {args.image_b}")
    emb_a = load_and_embed(args.image_a, model, transform, device)
    emb_b = load_and_embed(args.image_b, model, transform, device)

    # Cosine similarity (방향만 비교, 크기 무시)
    cos_sim = F.cosine_similarity(emb_a, emb_b, dim=1).item()

    # L2 distance (절대 거리, 참고용)
    l2_dist = torch.norm(emb_a - emb_b, p=2).item()

    print(f"[3/3] Similarity scores:")
    print(f"      Cosine similarity:  {cos_sim:.4f}")
    print(f"      L2 distance:        {l2_dist:.2f}")
    print(f"      Interpretation: {interpret_similarity(cos_sim)}")

    print("\n✅ Comparison complete")


if __name__ == "__main__":
    main()
