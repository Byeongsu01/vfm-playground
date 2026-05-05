"""Extract a few CIFAR-10 images as PNG for embedding/similarity demos."""
from __future__ import annotations

from pathlib import Path

from torchvision.datasets import CIFAR10


# CIFAR-10 클래스 인덱스
# 0: airplane, 1: automobile, 2: bird, 3: cat, 4: deer
# 5: dog, 6: frog, 7: horse, 8: ship, 9: truck

GALLERY_PLAN = {
    "airplane": (0, 2),  # (class_idx, n_images)
    "cat": (3, 2),
    "dog": (5, 2),
    "frog": (6, 2),
    "ship": (8, 2),
}

QUERY_PLAN = {
    "cat": 3,
    "dog": 5,
    "ship": 8,
}


def main() -> None:
    dataset = CIFAR10(root="./data/processed", train=False, download=False)

    gallery_dir = Path("data/test_images/gallery")
    query_dir = Path("data/test_images/query")
    gallery_dir.mkdir(parents=True, exist_ok=True)
    query_dir.mkdir(parents=True, exist_ok=True)

    print("[gallery]")
    for class_name, (class_idx, n) in GALLERY_PLAN.items():
        saved = 0
        for img, label in dataset:
            if label == class_idx:
                saved += 1
                path = gallery_dir / f"{class_name}_{saved:03d}.png"
                img.save(path)
                print(f"  saved {path}")
                if saved >= n:
                    break

    print("\n[query]")
    for class_name, class_idx in QUERY_PLAN.items():
        found = False
        for img, label in reversed(list(dataset)):
            if label == class_idx:
                path = query_dir / f"query_{class_name}.png"
                img.save(path)
                print(f"  saved {path}")
                found = True
                break
        if not found:
            print(f"  warning: no image found for {class_name}")

    print("\n✅ Test images prepared")


if __name__ == "__main__":
    main()
