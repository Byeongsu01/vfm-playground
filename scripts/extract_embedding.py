"""Extract a DINOv2 embedding from a single image.

Usage:
    python scripts/extract_embedding.py --image path/to/image.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

# src/ 폴더를 import path에 추가
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vfm.data.transforms import get_eval_transform
from vfm.models.dinov2_backbone import DINOv2Backbone


def extract_embedding(
    image_path: str,
    model_name: str = "dinov2_vitb14",
    image_size: int = 224,
    device: str = "cuda",
) -> torch.Tensor:
    """Run a single image through DINOv2 and return its CLS embedding.

    Args:
        image_path: Path to image file (PNG/JPG/WebP).
        model_name: DINOv2 variant to use.
        image_size: Input size (must be multiple of 14).
        device: 'cuda' or 'cpu'.

    Returns:
        CLS embedding tensor of shape (1, embed_dim).
    """
    device = device if torch.cuda.is_available() else "cpu"

    # 1. 모델 로드 (frozen, eval mode)
    model = DINOv2Backbone(name=model_name, pretrained=True, freeze=True)
    model = model.to(device).eval()

    # 2. 이미지 로드 + 전처리
    img = Image.open(image_path).convert("RGB")
    original_size = img.size
    transform = get_eval_transform(image_size=image_size)
    tensor = transform(img).unsqueeze(0).to(device)  # (1, 3, 224, 224)

    # 3. 임베딩 추출
    with torch.no_grad():
        out = model(tensor)
        cls_embedding = out["cls"]  # (1, 768)

    return cls_embedding, original_size, tensor.shape


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract DINOv2 embedding from an image.")
    parser.add_argument("--image", required=True, type=str, help="Path to input image")
    parser.add_argument("--model", default="dinov2_vitb14", help="DINOv2 variant")
    parser.add_argument("--image-size", default=224, type=int, help="Input size (multiple of 14)")
    args = parser.parse_args()

    if not Path(args.image).exists():
        print(f"❌ Image not found: {args.image}")
        sys.exit(1)

    print(f"[1/3] Loading {args.model} ...")
    print(f"[2/3] Processing image: {args.image}")

    embedding, original_size, processed_shape = extract_embedding(
        image_path=args.image,
        model_name=args.model,
        image_size=args.image_size,
    )

    print(f"      Original size: {original_size[0]}x{original_size[1]}")
    print(f"      After preprocessing: {processed_shape}")

    # 임베딩 통계 출력
    print(f"[3/3] Extracted embedding:")
    print(f"      Shape: {embedding.shape}")
    first_values = [f"{v:.3f}" for v in embedding[0, :8].tolist()]
    print(f"      First 8 values: [{', '.join(first_values)}, ...]")
    print(f"      L2 norm: {embedding.norm().item():.2f}")
    print(f"      Mean: {embedding.mean().item():.4f}, Std: {embedding.std().item():.4f}")

    print("\n✅ Embedding extracted successfully")


if __name__ == "__main__":
    main()
