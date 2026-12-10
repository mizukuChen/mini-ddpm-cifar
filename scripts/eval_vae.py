from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import make_grid, save_image

from src.data import DEFAULT_DATA_DIR, denormalize, get_cifar10_dataloaders
from src.eval import compute_psnr, compute_ssim
from src.models import ConvVAE, vae_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and compare f=2 and f=4 CIFAR-10 VAEs.")
    parser.add_argument("--ckpt-f2", type=str, default=None, help="Checkpoint path for 16x16x4 VAE.")
    parser.add_argument("--ckpt-f4", type=str, default=None, help="Checkpoint path for 8x8x4 VAE.")
    parser.add_argument("--data-dir", type=str, default=None, help="CIFAR-10 root directory.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save metrics and figures.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-prior-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--smoke", action="store_true", help="Fast smoke evaluation using smoke checkpoints.")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_vae_from_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[ConvVAE, dict[str, Any]]:
    """Instantiate ConvVAE and load weights from a self-describing checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = ConvVAE.from_config(cfg["model"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def evaluate_model(
    model: ConvVAE,
    ckpt: dict[str, Any],
    test_loader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Run deterministic reconstruction evaluation and posterior diagnostics."""
    cfg = ckpt["config"]
    kl_weight = float(cfg["loss"]["kl_weight"])

    psnr_all: list[torch.Tensor] = []
    ssim_all: list[torch.Tensor] = []
    mse_px_sum = 0.0
    kl_sample_sum = 0.0
    kl_dim_sum = 0.0
    total_images = 0

    mu_sum = 0.0
    mu_sq_sum = 0.0
    sigma_sum = 0.0
    sigma_sq_sum = 0.0
    total_latent_elems = 0
    latent_shape: list[int] | None = None

    for step, (x, _) in enumerate(test_loader):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(device, non_blocking=(device.type == "cuda"))
        bsz = x.shape[0]

        mu, logvar = model.encode(x)
        x_recon = model.decode(mu)

        if latent_shape is None:
            latent_shape = list(mu.shape[1:])

        losses = vae_loss(x, x_recon, mu, logvar, kl_weight=kl_weight)
        mse_px_sum += losses["recon_mse_per_pixel"].item() * bsz
        kl_sample_sum += losses["kl_loss"].item() * bsz
        kl_dim_sum += losses["kl_per_dim"].item() * bsz
        total_images += bsz

        x_01 = denormalize(x)
        xr_01 = denormalize(x_recon)
        psnr_all.append(compute_psnr(x_01, xr_01, data_range=1.0).cpu())
        ssim_all.append(compute_ssim(x_01, xr_01, data_range=1.0).cpu())

        mu_f = mu.float()
        sigma_f = torch.exp(0.5 * logvar.float())
        mu_sum += mu_f.sum().item()
        mu_sq_sum += (mu_f ** 2).sum().item()
        sigma_sum += sigma_f.sum().item()
        sigma_sq_sum += (sigma_f ** 2).sum().item()
        total_latent_elems += mu_f.numel()

    psnr_cat = torch.cat(psnr_all, dim=0)
    ssim_cat = torch.cat(ssim_all, dim=0)

    mu_mean = mu_sum / total_latent_elems
    mu_var = max(mu_sq_sum / total_latent_elems - mu_mean ** 2, 0.0)
    mu_std = math.sqrt(mu_var)
    sigma_mean = sigma_sum / total_latent_elems
    z_var = max((mu_sq_sum + sigma_sq_sum) / total_latent_elems - mu_mean ** 2, 0.0)
    z_std = math.sqrt(z_var)

    assert latent_shape is not None
    latent_dims = int(math.prod(latent_shape))

    return {
        "name": cfg["name"],
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "param_counts": model.count_parameters(),
        "latent_shape": latent_shape,
        "latent_dims": latent_dims,
        "compression_ratio": 3072.0 / latent_dims,
        "kl_weight": kl_weight,
        "num_eval_images": total_images,
        "psnr_mean": float(psnr_cat.mean().item()),
        "psnr_std": float(psnr_cat.std(unbiased=False).item()),
        "ssim_mean": float(ssim_cat.mean().item()),
        "ssim_std": float(ssim_cat.std(unbiased=False).item()),
        "mse_px": mse_px_sum / total_images,
        "kl_per_sample": kl_sample_sum / total_images,
        "kl_per_dim": kl_dim_sum / total_images,
        "mu_mean": mu_mean,
        "mu_std": mu_std,
        "sigma_mean": sigma_mean,
        "z_std": z_std,
    }


def pick_one_per_class(test_dataset) -> tuple[torch.Tensor, list[int]]:
    """Select the first test image for each of the 10 CIFAR-10 classes."""
    selected_imgs: dict[int, torch.Tensor] = {}
    for idx in range(len(test_dataset)):
        img, label = test_dataset[idx]
        label = int(label)
        if label not in selected_imgs:
            selected_imgs[label] = img
            if len(selected_imgs) == 10:
                break
    labels = list(range(10))
    batch = torch.stack([selected_imgs[c] for c in labels], dim=0)
    return batch, labels


@torch.no_grad()
def save_recon_comparison_grid(
    model_f2: ConvVAE,
    model_f4: ConvVAE,
    test_dataset,
    device: torch.device,
    out_path: Path,
) -> None:
    """Plot a 3x10 grid comparing original images and both deterministic reconstructions."""
    x_cpu, labels = pick_one_per_class(test_dataset)
    x = x_cpu.to(device)
    xr_f2, _, _, _ = model_f2(x, deterministic=True)
    xr_f4, _, _, _ = model_f4(x, deterministic=True)

    rows = [
        ("Original", denormalize(x_cpu).permute(0, 2, 3, 1).numpy()),
        ("16x16x4 (f=2)", denormalize(xr_f2.cpu()).permute(0, 2, 3, 1).numpy()),
        ("8x8x4 (f=4)", denormalize(xr_f4.cpu()).permute(0, 2, 3, 1).numpy()),
    ]

    fig, axes = plt.subplots(3, 10, figsize=(15, 4.8))
    for r, (row_label, imgs) in enumerate(rows):
        for c in range(10):
            ax = axes[r, c]
            ax.imshow(imgs[c])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(CIFAR10_CLASSES[labels[c]], fontsize=9)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=9, fontweight="bold")
    fig.suptitle("CIFAR-10 Deterministic Reconstruction Comparison (10 Classes)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


@torch.no_grad()
def generate_prior_samples(
    model: ConvVAE,
    num_samples: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample z ~ N(0, I) with a fixed seed and decode to [0, 1] images."""
    latent_h = 32 // model.downsample_factor
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(num_samples, model.latent_channels, latent_h, latent_h, generator=gen).to(device)
    imgs = model.decode(z).cpu()
    return denormalize(imgs)


def save_prior_comparison(
    prior_f2: torch.Tensor,
    prior_f4: torch.Tensor,
    out_dir: Path,
) -> None:
    """Save individual 8x8 prior grids and a side-by-side comparison figure."""
    nrow = int(math.sqrt(prior_f2.shape[0]))
    grid_f2 = make_grid(prior_f2, nrow=nrow, padding=2)
    grid_f4 = make_grid(prior_f4, nrow=nrow, padding=2)

    save_image(grid_f2, out_dir / "prior_samples_f2.png")
    save_image(grid_f4, out_dir / "prior_samples_f4.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    axes[0].imshow(np.transpose(grid_f2.numpy(), (1, 2, 0)))
    axes[0].set_title("Prior Samples z ~ N(0, I): 16x16x4 (f=2)")
    axes[0].axis("off")

    axes[1].imshow(np.transpose(grid_f4.numpy(), (1, 2, 0)))
    axes[1].set_title("Prior Samples z ~ N(0, I): 8x8x4 (f=4)")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "prior_comparison.png", dpi=180)
    plt.close(fig)


def write_markdown_summary(results: list[dict[str, Any]], out_path: Path) -> None:
    """Write a clean Markdown summary table for both evaluated VAEs."""
    lines = [
        "# Task 5: CIFAR-10 VAE Evaluation Summary",
        "",
        "| Model | Latent | Ratio | Params | PSNR (dB) | SSIM | MSE/px | KL/dim | mu_std | z_std |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        latent_str = "x".join(str(d) for d in r["latent_shape"])
        psnr_str = f"{r['psnr_mean']:.2f} ± {r['psnr_std']:.2f}"
        ssim_str = f"{r['ssim_mean']:.4f} ± {r['ssim_std']:.4f}"
        lines.append(
            f"| {r['name']} | {latent_str} | {r['compression_ratio']:.1f}x | "
            f"{r['param_counts']['total']:,} | {psnr_str} | {ssim_str} | "
            f"{r['mse_px']:.5f} | {r['kl_per_dim']:.4f} | {r['mu_std']:.4f} | {r['z_std']:.4f} |"
        )
    lines.append("")
    lines.append(f"Evaluated on {results[0]['num_eval_images']} CIFAR-10 test images (deterministic reconstruction via posterior mean `mu`).")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    ckpt_f2_path = resolve_path(
        args.ckpt_f2 or ("runs/vae_f2_16x16x4_smoke/best.pt" if args.smoke else "runs/vae_f2_16x16x4/best.pt")
    )
    ckpt_f4_path = resolve_path(
        args.ckpt_f4 or ("runs/vae_f4_8x8x4_smoke/best.pt" if args.smoke else "runs/vae_f4_8x8x4/best.pt")
    )
    output_dir = resolve_path(
        args.output_dir or ("runs/eval_vae_smoke" if args.smoke else "reports/t5_cifar_vae/assets")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    batch_size = 32 if args.smoke else args.batch_size
    num_workers = 0 if args.smoke else args.num_workers
    max_batches = 2 if args.smoke else None

    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_DIR
    _, test_loader = get_cifar10_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        horizontal_flip=False,
        download=True,
        pin_memory=(device.type == "cuda"),
    )

    model_f2, ckpt_f2 = load_vae_from_checkpoint(ckpt_f2_path, device)
    model_f4, ckpt_f4 = load_vae_from_checkpoint(ckpt_f4_path, device)

    res_f2 = evaluate_model(model_f2, ckpt_f2, test_loader, device, max_batches=max_batches)
    res_f4 = evaluate_model(model_f4, ckpt_f4, test_loader, device, max_batches=max_batches)
    results = [res_f2, res_f4]

    save_recon_comparison_grid(
        model_f2, model_f4, test_loader.dataset, device, output_dir / "recon_comparison_grid.png"
    )
    prior_f2 = generate_prior_samples(model_f2, args.num_prior_samples, args.seed, device)
    prior_f4 = generate_prior_samples(model_f4, args.num_prior_samples, args.seed, device)
    save_prior_comparison(prior_f2, prior_f4, output_dir)

    summary_payload = {
        "smoke": bool(args.smoke),
        "device": str(device),
        "ckpt_f2": str(ckpt_f2_path),
        "ckpt_f4": str(ckpt_f4_path),
        "results": results,
    }
    with open(output_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)
    write_markdown_summary(results, output_dir / "eval_summary.md")

    print((output_dir / "eval_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
