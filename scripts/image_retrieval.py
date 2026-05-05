"""Image retrieval system using DINOv2 embeddings.

Build a gallery embedding bank from a folder, then for each query image
return the top-K most similar gallery images.

Usage:
    python scripts/image_retrieval.py \
        --gallery data/test_images/gallery \
        --query data/test_images/query/query_cat.png \
        --top-k 3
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


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def load_image_tensor(path: Path, transform) -> torch.Tensor:
    """Load an image and apply preprocessing."""
    img = Image.open(path).convert("RGB")
    return transform(img)  # (3, H, W)


def build_gallery_bank(
    gallery_dir: Path,
    model: DINOv2Backbone,
    transform,
    device: str,
    batch_size: int = 16,
) -> tuple[torch.Tensor, list[Path]]:
    """Compute embeddings for all images in gallery_dir.

    Returns:
        embeddings: (N, embed_dim) L2-normalized
        paths: list of N image paths in same order
    """
    paths = sorted(
        p for p in gallery_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images found in {gallery_dir}")

    all_embeddings = []
    print(f"  Building bank from {len(paths)} images...")

    # Batch 처리: 메모리 효율 + 속도
    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i:i + batch_size]
        tensors = [load_image_tensor(p, transform) for p in batch_paths]
        batch = torch.stack(tensors).to(device)  # (B, 3, 224, 224)

        with torch.no_grad():
            out = model(batch)
            embeddings = out["cls"]  # (B, embed_dim)

        all_embeddings.append(embeddings.cpu())

    embeddings = torch.cat(all_embeddings, dim=0)  # (N, embed_dim)

    # Cosine similarity 빠르게 계산하려고 미리 L2 정규화
    embeddings = F.normalize(embeddings, p=2, dim=1)

    return embeddings, paths


def retrieve(
    query_path: Path,
    gallery_emb: torch.Tensor,
    gallery_paths: list[Path],
    model: DINOv2Backbone,
    transform,
    device: str,
    top_k: int = 3,
) -> list[tuple[float, Path]]:
    """Retrieve top-K similar images from the gallery for a query.

    Returns:
        List of (similarity_score, gallery_path), sorted by score descending.
    """
    # Query 임베딩 추출
    tensor = load_image_tensor(query_path, transform).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
        query_emb = out["cls"]  # (1, embed_dim)

    # 정규화 + dot product = cosine similarity
    query_emb = F.normalize(query_emb, p=2, dim=1).cpu()  # (1, D)
    similarities = (query_emb @ gallery_emb.T).squeeze(0)  # (N,)

    # Top-K 추출
    top_scores, top_indices = similarities.topk(min(top_k, len(gallery_paths)))

    return [
        (score.item(), gallery_paths[idx])
        for score, idx in zip(top_scores, top_indices)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Image retrieval with DINOv2.")
    parser.add_argument("--gallery", required=True, type=str,
                        help="Directory containing gallery images")
    parser.add_argument("--query", required=True, type=str,
                        help="Path to query image")
    parser.add_argument("--top-k", default=3, type=int, help="Number of results")
    parser.add_argument("--model", default="dinov2_vitb14")
    parser.add_argument("--image-size", default=224, type=int)
    args = parser.parse_args()

    gallery_dir = Path(args.gallery)
    query_path = Path(args.query)

    if not gallery_dir.is_dir():
        print(f"❌ Gallery directory not found: {gallery_dir}")
        sys.exit(1)
    if not query_path.exists():
        print(f"❌ Query image not found: {query_path}")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[1/3] Loading {args.model} ...")
    model = DINOv2Backbone(name=args.model, pretrained=True, freeze=True)
    model = model.to(device).eval()
    transform = get_eval_transform(image_size=args.image_size)

    print(f"[2/3] Building gallery bank from: {gallery_dir}")
    gallery_emb, gallery_paths = build_gallery_bank(
        gallery_dir, model, transform, device,
    )
    print(f"  Bank shape: {tuple(gallery_emb.shape)}")

    print(f"[3/3] Retrieving top-{args.top_k} for query: {query_path.name}")
    results = retrieve(
        query_path, gallery_emb, gallery_paths,
        model, transform, device, top_k=args.top_k,
    )

    print(f"\n{'='*55}")
    print(f"  Query: {query_path.name}")
    print(f"{'='*55}")
    for rank, (score, path) in enumerate(results, start=1):
        print(f"  #{rank}  similarity={score:.4f}  {path.name}")
    print(f"{'='*55}\n")

    print("✅ Retrieval complete")


if __name__ == "__main__":
    main()
