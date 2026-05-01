# VFM Playground

PyTorch experiments with Vision Foundation Models (DINOv2).

## Environment
- Ubuntu, Python 3.10.12
- PyTorch 2.5.1 + CUDA 12.1
- GPU: NVIDIA GeForce RTX 4060 Laptop (8GB)

## Setup
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Quick Start
    # 1. DINOv2 smoke test
    python scripts/extract_features.py

    # 2. CIFAR-10 linear probing
    python scripts/train_linear_probe.py --config configs/default.yaml

## Project Structure
    src/vfm/        core library (models, data, engine, utils)
    scripts/        CLI entry points
    configs/        YAML experiment configs
    notebooks/      exploratory analysis
    tests/          pytest
    data/           datasets (gitignored)
    checkpoints/    model weights (gitignored)
    outputs/        experiment runs (gitignored)

## Results

### CIFAR-10 Linear Probing
- Backbone: DINOv2 ViT-B/14 (frozen, 86.6M params)
- Head: nn.Linear(768, 10) (7.69K trainable params)
- Optimizer: AdamW, lr=1e-3, cosine schedule, 20 epochs
- AMP enabled

| Epoch | train_loss | val_acc |
|-------|-----------:|--------:|
| 1     | 0.1069     | 0.9804  |
| 3     | 0.0470     | 0.9814  (best) |
| 7     | 0.0347     | 0.9806  |

Best validation accuracy: **98.14%** at epoch 3.
Training saturated quickly — typical for strong VFM backbones on CIFAR-10.
