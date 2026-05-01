# Project Agent Guide

## Project: VFM Playground
PyTorch-based experiments with Vision Foundation Models (DINOv2 primary).

## Stack
- Python 3.10, PyTorch 2.5+, CUDA 12.1
- GPU: RTX 4060 Laptop, 8GB VRAM
- Code style: black + ruff, line length 100
- Type hints required for public functions
- Configs as YAML in configs/, loaded via OmegaConf

## Directory Rules
- New models      -> src/vfm/models/
- New datasets    -> src/vfm/data/datasets.py
- Train/eval loop -> src/vfm/engine/
- Entry point CLI -> scripts/
- Never commit data/, checkpoints/, outputs/ (see .gitignore)

## VFM-Specific Rules
- DINOv2 input size MUST be multiple of 14 (e.g., 224, 252, 518)
- Use ImageNet mean=[0.485, 0.456, 0.406] std=[0.229, 0.224, 0.225]
- Default crop: 224x224
- For linear probing, freeze backbone (freeze_backbone=true)
- Load pretrained via torch.hub.load('facebookresearch/dinov2', ...)

## Coding Conventions
- All scripts accept --config argument (OmegaConf YAML)
- Add --debug flag for smoke tests (1 epoch, small subset)
- Log to outputs/runs/{experiment_name}/
- Use tqdm for progress bars
- Use AMP (torch.cuda.amp) for training on RTX 4060

## Memory Constraints (RTX 4060, 8GB)
- ViT-S/B: batch_size up to 128 OK
- ViT-L: batch_size 16-32 with AMP
- Always use mixed precision for training

## Testing
- Run: pytest tests/ -v
- Smoke test new training scripts before full runs
- Verify output shapes (CLS: [B, D], patches: [B, N, D])
