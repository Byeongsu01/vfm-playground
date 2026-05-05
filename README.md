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

### 1. Linear Probing (supervised classification)
    python scripts/extract_features.py
    python scripts/train_linear_probe.py --config configs/default.yaml

### 2. Image Embedding & Similarity (zero-shot)
    # Prepare test images from CIFAR-10
    python scripts/prepare_test_images.py

    # Extract single image embedding
    python scripts/extract_embedding.py --image data/test_images/gallery/cat_001.png

    # Compare two images
    python scripts/compare_similarity.py \
        --image-a data/test_images/gallery/cat_001.png \
        --image-b data/test_images/gallery/cat_002.png

    # Image retrieval (top-K search)
    python scripts/image_retrieval.py \
        --gallery data/test_images/gallery \
        --query data/test_images/query/query_cat.png \
        --top-k 5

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
- Optimizer: AdamW, lr=1e-3, cosine schedule
- AMP enabled

| Epoch | train_loss | val_acc |
|-------|-----------:|--------:|
| 1     | 0.1069     | 0.9804  |
| 3     | 0.0470     | 0.9814  (best) |
| 7     | 0.0347     | 0.9806  |

Best validation accuracy: 98.14% at epoch 3.

### Zero-shot Image Retrieval (no training)
DINOv2 raw embedding + L2 normalization + cosine similarity.
Gallery: 10 CIFAR-10 images (5 classes, 2 each).
Query: 3 unseen CIFAR-10 images.

| Query    | Top-1 Match  | Score  | Top-1 Correct? |
|----------|--------------|-------:|---------------:|
| cat      | cat_001.png  | 0.3825 | yes            |
| dog      | dog_001.png  | 0.4339 | yes            |
| ship     | ship_002.png | 0.2896 | yes            |

Top-1 accuracy: 100%.
Even on 32x32 low-resolution inputs, raw DINOv2 embeddings preserve
class-level ranking information sufficient for retrieval applications.

### Key Insight
Raw embedding cosine similarity has compressed absolute values
(typically 0.0 ~ 0.4 range) due to DINOv2's self-supervised pretraining.
However, **relative ranking** between classes remains intact, which
makes raw embeddings well-suited for retrieval tasks even without
any task-specific training.
