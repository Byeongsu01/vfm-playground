"""DINOv2 smoke test: load model, run forward pass, print shapes."""
import torch


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/4] Using device: {device}")
    if device == "cuda":
        print(f"      GPU: {torch.cuda.get_device_name(0)}")
        print(f"      VRAM total: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print("[2/4] Loading DINOv2 ViT-B/14 from torch.hub ...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      Parameters: {n_params / 1e6:.1f} M")

    print("[3/4] Running forward pass with dummy 224x224 image ...")
    dummy = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad():
        cls_feat = model(dummy)
        out = model.forward_features(dummy)

    print("[4/4] Output shapes:")
    print(f"      CLS feature        : {tuple(cls_feat.shape)}  -> (B, D)")
    print(f"      Patch tokens       : {tuple(out['x_norm_patchtokens'].shape)}  -> (B, N, D)")
    print(f"      Register tokens    : {tuple(out['x_norm_clstoken'].shape)}  -> (B, D)")

    if device == "cuda":
        mem_gb = torch.cuda.memory_allocated() / 1e9
        print(f"\nGPU memory used: {mem_gb:.2f} GB")

    print("\n✅ DINOv2 smoke test passed!")


if __name__ == "__main__":
    main()
