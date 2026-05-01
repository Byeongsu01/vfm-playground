"""Image transforms for DINOv2 / VFM inputs.

DINOv2 requires inputs to be multiples of patch size (14).
ImageNet normalization is used since DINOv2 was pretrained with it.
"""
from __future__ import annotations

from torchvision import transforms

# DINOv2 / ImageNet normalization
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _check_multiple_of_14(size: int) -> None:
    if size % 14 != 0:
        raise ValueError(
            f"image_size must be a multiple of 14 for DINOv2, got {size}. "
            f"Try 224, 252, 280, 336, or 518."
        )


def get_train_transform(image_size: int = 224) -> transforms.Compose:
    """Training transforms with light augmentation.

    Args:
        image_size: Final crop size. Must be multiple of 14.
    """
    _check_multiple_of_14(image_size)
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.15)),   # 224 -> 257
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transform(image_size: int = 224) -> transforms.Compose:
    """Evaluation transforms (deterministic, no augmentation).

    Args:
        image_size: Final crop size. Must be multiple of 14.
    """
    _check_multiple_of_14(image_size)
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.15)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


if __name__ == "__main__":
    from PIL import Image
    import torch

    # Quick self-test with a dummy PIL image (32x32 like CIFAR-10)
    dummy_img = Image.new("RGB", (32, 32), color=(128, 64, 200))

    train_tf = get_train_transform(image_size=224)
    eval_tf = get_eval_transform(image_size=224)

    train_out = train_tf(dummy_img)
    eval_out = eval_tf(dummy_img)

    print(f"Train output shape: {tuple(train_out.shape)}  (expected (3, 224, 224))")
    print(f"Eval  output shape: {tuple(eval_out.shape)}   (expected (3, 224, 224))")
    print(f"Train output dtype: {train_out.dtype}")
    print(f"Train output range: [{train_out.min():.2f}, {train_out.max():.2f}]")

    # Test 14의 배수 체크
    try:
        get_eval_transform(image_size=225)  # 14의 배수 아님 -> 에러 기대
    except ValueError as e:
        print(f"\n[OK] Caught expected error: {e}")
