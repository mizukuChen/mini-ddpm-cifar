from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.data import (
    DEFAULT_DATA_DIR,
    LatentDataset,
    decode_scaled_latents,
    denormalize,
    encode_cifar10_train_latents,
    load_frozen_vae,
)
from src.eval import compute_psnr, compute_ssim

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Encode CIFAR-10 training set using a frozen ConvVAE and verify latent scaling round-trip."
    )
    parser.add_argument(
        "--vae-ckpt",
        type=str,
        default="runs/vae_f4_8x8x4/best.pt",
        help="Path to trained VAE checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .pt cache path (defaults to runs/latents_vae_f4_8x8x4_train.pt or *_smoke.pt).",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="CIFAR-10 root directory.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp", action="store_true", help="Enable CUDA autocast during encoding.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke encoding on 256 samples with CPU-friendly defaults.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    vae_ckpt_path = resolve_path(args.vae_ckpt)
    if args.output is not None:
        output_path = resolve_path(args.output)
    else:
        default_name = (
            "runs/latents_vae_f4_8x8x4_smoke.pt"
            if args.smoke
            else "runs/latents_vae_f4_8x8x4_train.pt"
        )
        output_path = PROJECT_ROOT / default_name

    batch_size = 64 if args.smoke and args.batch_size == 256 else args.batch_size
    num_workers = 0 if args.smoke and args.num_workers == 2 else args.num_workers
    max_samples = 256 if args.smoke else None

    vae, _ = load_frozen_vae(vae_ckpt_path, device)
    assert all(not p.requires_grad for p in vae.parameters()), "VAE parameters must be frozen."

    meta = encode_cifar10_train_latents(
        vae=vae,
        vae_ckpt_path=vae_ckpt_path,
        output_path=output_path,
        data_dir=args.data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        amp=args.amp,
        seed=args.seed,
        max_samples=max_samples,
    )

    # Round-trip verification on the first 8 training images + dataset stats check.
    ds_noflip = LatentDataset(output_path, horizontal_flip=False, posterior_mode="sample")
    ds_flip = LatentDataset(output_path, horizontal_flip=True, posterior_mode="sample")
    scale_factor = float(meta["scale_factor"])

    z_batch = torch.stack([ds_noflip[i][0] for i in range(8)], dim=0)
    assert tuple(z_batch.shape) == (8, *meta["latent_shape"]), f"Unexpected latent shape: {z_batch.shape}"

    z_flip_sample, label_sample = ds_flip[0]
    assert tuple(z_flip_sample.shape) == tuple(meta["latent_shape"])
    assert isinstance(label_sample, int)

    # Check full cached dataset std after scaling.
    all_loader = DataLoader(ds_noflip, batch_size=256, shuffle=False, num_workers=0)
    all_scaled = torch.cat([batch_z for batch_z, _ in all_loader], dim=0)
    runtime_scaled_std = float(all_scaled.std(unbiased=False).item())

    data_root = Path(args.data_dir) if args.data_dir is not None else DEFAULT_DATA_DIR
    raw_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    raw_train = datasets.CIFAR10(root=str(data_root), train=True, transform=raw_transform, download=False)
    orig_imgs = torch.stack([Subset(raw_train, range(8))[i][0] for i in range(8)], dim=0).to(device)

    with torch.no_grad():
        recon_imgs = decode_scaled_latents(vae, z_batch.to(device), scale_factor)

    orig_01 = denormalize(orig_imgs)
    recon_01 = denormalize(recon_imgs)
    psnr_vals = compute_psnr(orig_01, recon_01, data_range=1.0)
    ssim_vals = compute_ssim(orig_01, recon_01, data_range=1.0)

    print("=== Latent Encoding & Round-Trip Summary ===")
    print(f"VAE checkpoint     : {vae_ckpt_path}")
    print(f"Output cache       : {output_path}")
    print(f"Device / AMP       : {device} / {meta['amp']}")
    print(f"Encoded samples    : {meta['num_samples']}")
    print(f"Latent shape       : {meta['latent_shape']}")
    print(f"Encode time (s)    : {meta['encode_time_seconds']:.4f}")
    print(f"mu_mean / mu_std   : {meta['mu_mean']:.6f} / {meta['mu_std']:.6f}")
    print(f"sigma_mean         : {meta['sigma_mean']:.6f}")
    print(f"z_mean / z_std     : {meta['z_mean']:.6f} / {meta['z_std']:.6f}")
    print(f"scale_factor       : {scale_factor:.6f}")
    print(f"scaled_z_std (ref) : {meta['scaled_z_std']:.6f}")
    print(f"scaled_z_std (run) : {runtime_scaled_std:.6f}")
    print(f"Round-trip 8 imgs  : PSNR = {psnr_vals.mean().item():.2f} dB, SSIM = {ssim_vals.mean().item():.4f}")


if __name__ == "__main__":
    main()
