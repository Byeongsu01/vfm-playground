"""Training loop utilities for VFM classifiers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


class Trainer:
    """Trainer for image classification models.

    The expected model contract is ``images -> logits``. This is compatible with
    ``VFMClassifier`` from ``src.vfm.models.heads`` and standard torchvision-style
    datasets returning ``(image, label)`` batches.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any],
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        device: torch.device | str,
        amp: bool,
        log_dir: str,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = torch.device(device)
        self.amp = amp and self.device.type == "cuda"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = nn.CrossEntropyLoss()
        self.scaler = GradScaler(enabled=self.amp)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self.best_val_acc = 0.0

        self.model.to(self.device)

    def train_one_epoch(self, epoch: int) -> float:
        """Train for one epoch and return the average loss."""
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        progress = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch} [train]",
            leave=False,
        )
        for batch in progress:
            images, targets = self._unpack_batch(batch)
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            batch_size = images.size(0)

            self.optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=self.amp):
                logits = self._get_logits(self.model(images))
                loss = self.criterion(logits, targets)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item() * batch_size
            total_samples += batch_size
            progress.set_postfix(loss=total_loss / max(total_samples, 1))

        return total_loss / max(total_samples, 1)

    def evaluate(self, loader: DataLoader[Any]) -> float:
        """Evaluate top-1 accuracy on a dataloader."""
        self.model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            progress = tqdm(loader, desc="eval", leave=False)
            for batch in progress:
                images, targets = self._unpack_batch(batch)
                images = images.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                with autocast(enabled=self.amp):
                    logits = self._get_logits(self.model(images))

                preds = logits.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)
                progress.set_postfix(acc=correct / max(total, 1))

        return correct / max(total, 1)

    def fit(self, num_epochs: int) -> None:
        """Run the full training loop and save the best validation checkpoint."""
        try:
            for epoch in range(1, num_epochs + 1):
                train_loss = self.train_one_epoch(epoch)
                val_acc = self.evaluate(self.val_loader)

                self.writer.add_scalar("train_loss", train_loss, epoch)
                self.writer.add_scalar("val_acc", val_acc, epoch)
                self.writer.flush()

                if val_acc > self.best_val_acc:
                    self.best_val_acc = val_acc
                    self._save_checkpoint(epoch, train_loss, val_acc)

                self._step_scheduler(val_acc)

                print(
                    f"Epoch {epoch}/{num_epochs} "
                    f"train_loss={train_loss:.4f} "
                    f"val_acc={val_acc:.4f} "
                    f"best_val_acc={self.best_val_acc:.4f}"
                )
        finally:
            self.writer.close()

    def _save_checkpoint(self, epoch: int, train_loss: float, val_acc: float) -> None:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_loss": train_loss,
            "val_acc": val_acc,
        }
        if self.scheduler is not None and hasattr(self.scheduler, "state_dict"):
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(checkpoint, self.log_dir / "best_model.pt")

    def _step_scheduler(self, val_acc: float) -> None:
        if self.scheduler is None:
            return

        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(val_acc)
        else:
            self.scheduler.step()

    @staticmethod
    def _get_logits(output: torch.Tensor | Mapping[str, torch.Tensor]) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            return output
        if "logits" in output:
            return output["logits"]
        raise TypeError(
            "Model output must be a logits tensor or a mapping with a 'logits' key."
        )

    @staticmethod
    def _unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(batch, Mapping):
            image_keys = ("image", "images", "x", "inputs")
            target_keys = ("target", "targets", "label", "labels", "y")

            images = next((batch[key] for key in image_keys if key in batch), None)
            targets = next((batch[key] for key in target_keys if key in batch), None)
            if images is None or targets is None:
                raise KeyError(
                    "Mapping batches must include an image key "
                    f"{image_keys} and a target key {target_keys}."
                )
            return images, targets

        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            return batch[0], batch[1]

        raise TypeError("Batch must be a (images, targets) pair or a mapping batch.")
