"""Train a linear probe on CIFAR-10 with a frozen DINOv2 backbone."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vfm.data.transforms import get_eval_transform, get_train_transform  # noqa: E402
from vfm.engine.trainer import Trainer  # noqa: E402
from vfm.models.dinov2_backbone import DINOv2Backbone  # noqa: E402
from vfm.models.heads import LinearProbe, VFMClassifier  # noqa: E402

NUM_CLASSES = 10
DEBUG_SUBSET_SIZE = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a DINOv2 linear probe on CIFAR-10."
    )
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run a smoke test with 1 epoch and a small dataset subset.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(config_device: str) -> torch.device:
    if config_device == "cuda" and not torch.cuda.is_available():
        print("Config requested CUDA, but CUDA is unavailable. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(config_device)


def make_subset(dataset: Any, max_size: int) -> Subset[Any]:
    size = min(max_size, len(dataset))
    return Subset(dataset, list(range(size)))


def make_dataloader(
    dataset: Any, cfg: DictConfig, shuffle: bool, device: torch.device
) -> DataLoader[Any]:
    num_workers = int(cfg.data.num_workers)
    return DataLoader(
        dataset,
        batch_size=int(cfg.data.batch_size),
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def build_datasets(cfg: DictConfig, debug: bool) -> tuple[Any, Any]:
    if str(cfg.data.name).lower() != "cifar10":
        raise ValueError(
            f"Only CIFAR-10 is supported by this script, got data.name={cfg.data.name}"
        )

    image_size = int(cfg.data.image_size)
    train_dataset = CIFAR10(
        root=str(cfg.data.root),
        train=True,
        transform=get_train_transform(image_size),
        download=True,
    )
    val_dataset = CIFAR10(
        root=str(cfg.data.root),
        train=False,
        transform=get_eval_transform(image_size),
        download=True,
    )

    if debug:
        train_dataset = make_subset(train_dataset, DEBUG_SUBSET_SIZE)
        val_dataset = make_subset(val_dataset, DEBUG_SUBSET_SIZE)

    return train_dataset, val_dataset


def build_model(cfg: DictConfig) -> VFMClassifier:
    backbone = DINOv2Backbone(
        name=str(cfg.model.name),
        pretrained=bool(cfg.model.pretrained),
        freeze=bool(cfg.model.freeze_backbone),
    )
    head = LinearProbe(in_dim=backbone.embed_dim, num_classes=NUM_CLASSES)
    return VFMClassifier(backbone=backbone, head=head)


def main() -> None:
    args = parse_args()
    cfg = OmegaConf.load(args.config)

    set_seed(int(cfg.training.seed))
    device = resolve_device(str(cfg.training.device))
    epochs = 1 if args.debug else int(cfg.training.epochs)
    log_dir = Path(str(cfg.logging.output_dir)) / str(cfg.logging.experiment_name)

    print(f"Using device: {device}")
    print(f"Log directory: {log_dir}")
    if args.debug:
        print(f"Debug mode: epochs=1, subset_size={DEBUG_SUBSET_SIZE}")

    train_dataset, val_dataset = build_datasets(cfg, args.debug)
    train_loader = make_dataloader(train_dataset, cfg, shuffle=True, device=device)
    val_loader = make_dataloader(val_dataset, cfg, shuffle=False, device=device)

    model = build_model(cfg)
    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=float(cfg.training.lr),
        weight_decay=float(cfg.training.weight_decay),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        amp=bool(cfg.training.amp),
        log_dir=str(log_dir),
    )
    trainer.fit(num_epochs=epochs)


if __name__ == "__main__":
    main()
