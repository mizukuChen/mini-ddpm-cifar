from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image

from src.data import DEFAULT_DATA_DIR, decode_scaled_latents, denormalize, load_frozen_vae
from src.diffusion import GaussianDiffusion
from src.eval import (
    InceptionFeatureExtractor,
    compute_feature_stats,
    frechet_distance,
    get_or_compute_cifar10_real_stats,
)
from src.models import UNet

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REAL_CACHE = PROJECT_ROOT.parent / "_shared" / "eval_cache" / "cifar10_test_inception_v3_stats.npz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Pixel DDPM vs Latent Diffusion (FID trajectories, sampling speed, 4-way grid)."
    )
    parser.add_argument("--pixel-dir", type=str, default=None, help="Pixel DDPM run directory.")
    parser.add_argument("--ldm-dir", type=str, default=None, help="LDM run directory.")
    parser.add_argument("--output-dir", type=str, default=None, help="Evaluation output directory.")
    parser.add_argument("--data-dir", type=str, default=None, help="CIFAR-10 root directory.")
    parser.add_argument("--real-stats-cache", type=str, default=str(DEFAULT_REAL_CACHE))
    parser.add_argument("--num-gen-samples", type=int, default=5000)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--sample-batch-size", type=int, default=128)
    parser.add_argument("--fid-batch-size", type=int, default=128)
    parser.add_argument("--timing-batch-size", type=int, default=64)
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp", action="store_true", help="Enable CUDA autocast during sampling.")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke evaluation on smoke runs.")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return None


def load_diffusion_ema_checkpoint(
    ckpt_path: Path, device: torch.device
) -> tuple[UNet, GaussianDiffusion, dict[str, Any]]:
    """Load EMA U-Net weights and GaussianDiffusion from a training checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = UNet.from_config(cfg["model"]).to(device)
    model.load_state_dict(ckpt["ema_state_dict"]["ema_model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    diff_cfg = cfg["diffusion"]
    diffusion = GaussianDiffusion(
        timesteps=int(diff_cfg["timesteps"]),
        beta_start=float(diff_cfg["beta_start"]),
        beta_end=float(diff_cfg["beta_end"]),
        schedule=str(diff_cfg.get("schedule", "linear")),
    ).to(device)
    return model, diffusion, ckpt


@torch.no_grad()
def generate_and_extract_features(
    model: UNet,
    diffusion: GaussianDiffusion,
    ckpt: dict[str, Any],
    extractor: InceptionFeatureExtractor,
    num_samples: int,
    sample_steps: int,
    sample_batch_size: int,
    fid_batch_size: int,
    seed: int,
    device: torch.device,
    use_amp: bool,
    vae: torch.nn.Module | None = None,
    keep_grid_n: int = 0,
) -> tuple[np.ndarray, torch.Tensor | None]:
    """Generate samples deterministically from seeded noise and extract 2048-D Inception features."""
    cfg = ckpt["config"]
    mode = cfg["mode"]
    clip_x0 = bool(cfg["diffusion"].get("clip_x0", False))
    scale_factor = ckpt.get("scale_factor", None)
    model_cfg = cfg["model"]
    sample_shape = (
        int(model_cfg["in_channels"]),
        int(model_cfg["image_size"]),
        int(model_cfg["image_size"]),
    )

    gen = torch.Generator(device="cpu").manual_seed(seed)
    feats_list: list[np.ndarray] = []
    kept_imgs: list[torch.Tensor] = []
    kept_count = 0

    for start in range(0, num_samples, sample_batch_size):
        bsz = min(sample_batch_size, num_samples - start)
        x_T = torch.randn((bsz, *sample_shape), generator=gen, dtype=torch.float32)

        raw_out = diffusion.sample_ddim(
            model=model,
            device=device,
            x_T=x_T,
            num_steps=sample_steps,
            eta=0.0,
            sample_shape=sample_shape,
            clip_x0=clip_x0,
            amp=use_amp,
            show_progress=False,
        )

        if mode == "latent":
            assert vae is not None and scale_factor is not None
            imgs = decode_scaled_latents(vae, raw_out, float(scale_factor))
        else:
            imgs = raw_out

        imgs_01 = denormalize(imgs)

        if kept_count < keep_grid_n:
            take = min(bsz, keep_grid_n - kept_count)
            kept_imgs.append(imgs_01[:take].cpu())
            kept_count += take

        for f_start in range(0, bsz, fid_batch_size):
            f_end = min(f_start + fid_batch_size, bsz)
            feats = extractor(imgs_01[f_start:f_end])
            feats_list.append(feats.cpu().numpy())

    all_feats = np.concatenate(feats_list, axis=0)
    grid_tensor = torch.cat(kept_imgs, dim=0) if kept_imgs else None
    return all_feats, grid_tensor


@torch.no_grad()
def benchmark_sampling_speed(
    model: UNet,
    diffusion: GaussianDiffusion,
    ckpt: dict[str, Any],
    batch_size: int,
    sample_steps: int,
    repeats: int,
    device: torch.device,
    use_amp: bool,
    vae: torch.nn.Module | None = None,
) -> dict[str, float]:
    """Measure median end-to-end sampling time (DDIM + VAE decode for LDM) after 1 warmup."""
    cfg = ckpt["config"]
    mode = cfg["mode"]
    clip_x0 = bool(cfg["diffusion"].get("clip_x0", False))
    scale_factor = ckpt.get("scale_factor", None)
    model_cfg = cfg["model"]
    sample_shape = (
        int(model_cfg["in_channels"]),
        int(model_cfg["image_size"]),
        int(model_cfg["image_size"]),
    )

    # Warmup
    warm_x = torch.randn((batch_size, *sample_shape), device=device, dtype=torch.float32)
    warm_out = diffusion.sample_ddim(
        model=model,
        device=device,
        x_T=warm_x,
        num_steps=sample_steps,
        eta=0.0,
        sample_shape=sample_shape,
        clip_x0=clip_x0,
        amp=use_amp,
        show_progress=False,
    )
    if mode == "latent":
        assert vae is not None and scale_factor is not None
        _ = decode_scaled_latents(vae, warm_out, float(scale_factor))
    sync_if_cuda(device)

    ddim_times: list[float] = []
    decode_times: list[float] = []
    total_times: list[float] = []

    for i in range(repeats):
        gen = torch.Generator(device="cpu").manual_seed(9000 + i)
        x_T = torch.randn((batch_size, *sample_shape), generator=gen, dtype=torch.float32).to(device)

        sync_if_cuda(device)
        t0 = time.perf_counter()
        out = diffusion.sample_ddim(
            model=model,
            device=device,
            x_T=x_T,
            num_steps=sample_steps,
            eta=0.0,
            sample_shape=sample_shape,
            clip_x0=clip_x0,
            amp=use_amp,
            show_progress=False,
        )
        sync_if_cuda(device)
        t1 = time.perf_counter()

        if mode == "latent":
            assert vae is not None and scale_factor is not None
            _ = decode_scaled_latents(vae, out, float(scale_factor))
            sync_if_cuda(device)
            t2 = time.perf_counter()
            ddim_sec = t1 - t0
            dec_sec = t2 - t1
            tot_sec = t2 - t0
        else:
            ddim_sec = t1 - t0
            dec_sec = 0.0
            tot_sec = t1 - t0

        ddim_times.append(ddim_sec)
        decode_times.append(dec_sec)
        total_times.append(tot_sec)

    med_ddim = statistics.median(ddim_times)
    med_dec = statistics.median(decode_times)
    med_tot = statistics.median(total_times)
    return {
        "batch_size": float(batch_size),
        "sample_steps": float(sample_steps),
        "repeats": float(repeats),
        "ddim_median_sec": med_ddim,
        "vae_decode_median_sec": med_dec,
        "total_median_sec": med_tot,
        "ms_per_image": (med_tot / batch_size) * 1000.0,
    }


def evaluate_run_checkpoints(
    run_dir: Path,
    extractor: InceptionFeatureExtractor,
    real_mu: np.ndarray,
    real_sigma: np.ndarray,
    num_gen_samples: int,
    sample_steps: int,
    sample_batch_size: int,
    fid_batch_size: int,
    seed: int,
    device: torch.device,
    use_amp: bool,
    keep_grid_n: int,
) -> tuple[list[dict[str, Any]], torch.Tensor | None, dict[str, Any], UNet, GaussianDiffusion, dict[str, Any], torch.nn.Module | None]:
    """Evaluate all ckpt_step_*.pt checkpoints in a run directory."""
    ckpt_paths = sorted(run_dir.glob("ckpt_step_*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No ckpt_step_*.pt files found in {run_dir}")

    results: list[dict[str, Any]] = []
    vae: torch.nn.Module | None = None
    last_grid: torch.Tensor | None = None
    last_model: UNet | None = None
    last_diff: GaussianDiffusion | None = None
    last_ckpt: dict[str, Any] | None = None

    for idx, ckpt_path in enumerate(ckpt_paths):
        model, diffusion, ckpt = load_diffusion_ema_checkpoint(ckpt_path, device)
        if ckpt["config"]["mode"] == "latent" and vae is None:
            vae_ckpt_path = resolve_path(ckpt["vae_ckpt"])
            vae, _ = load_frozen_vae(vae_ckpt_path, device)

        is_final = idx == len(ckpt_paths) - 1
        feats, grid_imgs = generate_and_extract_features(
            model=model,
            diffusion=diffusion,
            ckpt=ckpt,
            extractor=extractor,
            num_samples=num_gen_samples,
            sample_steps=sample_steps,
            sample_batch_size=sample_batch_size,
            fid_batch_size=fid_batch_size,
            seed=seed,
            device=device,
            use_amp=use_amp,
            vae=vae,
            keep_grid_n=keep_grid_n if is_final else 0,
        )
        gen_mu, gen_sigma = compute_feature_stats(feats)
        fid = frechet_distance(real_mu, real_sigma, gen_mu, gen_sigma)

        record = {
            "checkpoint": ckpt_path.name,
            "step": int(ckpt["step"]),
            "samples_seen": int(ckpt["samples_seen"]),
            "cumulative_train_seconds": float(ckpt["cumulative_train_seconds"]),
            "peak_vram_mb": float(ckpt.get("peak_vram_mb", 0.0)),
            "fid": float(fid),
        }
        results.append(record)
        print(
            f"  [{ckpt['config']['name']}] step={record['step']:>6} | "
            f"samples={record['samples_seen']:>7} | train_s={record['cumulative_train_seconds']:>7.2f}s | "
            f"FID={record['fid']:.4f}"
        )

        last_model, last_diff, last_ckpt = model, diffusion, ckpt
        if is_final:
            last_grid = grid_imgs

    assert last_model is not None and last_diff is not None and last_ckpt is not None
    train_meta = load_json_if_exists(run_dir / "train_meta.json") or {}
    return results, last_grid, train_meta, last_model, last_diff, last_ckpt, vae


def plot_fid_curves(
    pixel_records: list[dict[str, Any]],
    ldm_records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    p_samples = [r["samples_seen"] / 1e6 for r in pixel_records]
    p_times = [r["cumulative_train_seconds"] for r in pixel_records]
    p_fids = [r["fid"] for r in pixel_records]

    l_samples = [r["samples_seen"] / 1e6 for r in ldm_records]
    l_times = [r["cumulative_train_seconds"] for r in ldm_records]
    l_fids = [r["fid"] for r in ldm_records]

    axes[0].plot(p_samples, p_fids, marker="o", linewidth=2.0, label="Pixel DDPM (32x32)", color="#1f77b4")
    axes[0].plot(l_samples, l_fids, marker="s", linewidth=2.0, label="Latent LDM (8x8x4)", color="#d95f02")
    axes[0].set_title("FID vs Training Samples Seen")
    axes[0].set_xlabel("Training Samples Seen (Millions)")
    axes[0].set_ylabel("FID (lower is better)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(p_times, p_fids, marker="o", linewidth=2.0, label="Pixel DDPM (32x32)", color="#1f77b4")
    axes[1].plot(l_times, l_fids, marker="s", linewidth=2.0, label="Latent LDM (8x8x4)", color="#d95f02")
    axes[1].set_title("FID vs Cumulative Training Time")
    axes[1].set_xlabel("Cumulative Training Time (s)")
    axes[1].set_ylabel("FID (lower is better)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def save_four_way_comparison(
    data_dir: str | Path | None,
    vae: torch.nn.Module,
    pixel_samples_01: torch.Tensor,
    ldm_samples_01: torch.Tensor,
    device: torch.device,
    out_path: Path,
    num_cols: int = 8,
) -> None:
    """Save 4-row labeled grid: Real | VAE Recon | Pixel DDPM | LDM."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    norm_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    test_ds = datasets.CIFAR10(root=str(root), train=False, transform=norm_transform, download=False)
    real_norm = torch.stack([Subset(test_ds, range(num_cols))[i][0] for i in range(num_cols)], dim=0).to(device)

    vae.eval()
    mu, _ = vae.encode(real_norm)
    recon_norm = vae.decode(mu)

    rows = [
        ("Real CIFAR-10", denormalize(real_norm).cpu()),
        ("VAE Recon (8x8x4)", denormalize(recon_norm).cpu()),
        ("Pixel DDPM (32x32)", pixel_samples_01[:num_cols].cpu()),
        ("Latent LDM (8x8x4)", ldm_samples_01[:num_cols].cpu()),
    ]

    fig, axes = plt.subplots(4, num_cols, figsize=(num_cols * 1.45, 6.2))
    for r_idx, (row_label, imgs) in enumerate(rows):
        for c_idx in range(num_cols):
            ax = axes[r_idx, c_idx]
            img_np = imgs[c_idx].permute(1, 2, 0).clamp(0.0, 1.0).numpy()
            ax.imshow(img_np)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=10, fontweight="bold", rotation=0, labelpad=62, va="center")

    fig.suptitle("CIFAR-10: Real vs VAE Reconstruction vs Pixel DDPM vs Latent LDM", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0.06, 0.0, 1.0, 0.96])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_sample_grid(imgs_01: torch.Tensor, out_path: Path) -> None:
    nrow = max(1, int(math.isqrt(imgs_01.shape[0])))
    grid = make_grid(imgs_01.cpu(), nrow=nrow, padding=2)
    save_image(grid, out_path)


def write_summary_markdown(summary: dict[str, Any], out_path: Path) -> None:
    proto = summary["protocol"]
    px_meta = summary["pixel_train_meta"]
    ldm_meta = summary["ldm_train_meta"]
    px_speed = summary["pixel_sampling_speed"]
    ldm_speed = summary["ldm_sampling_speed"]

    lines = [
        "# Task 6 Evaluation Summary (Pixel DDPM vs Latent LDM)",
        "",
        "## Protocol",
        f"- **Device / AMP**: `{proto['device']}` / `{proto['amp']}`",
        f"- **FID Feature Extractor**: `torchvision Inception-v3` (`pretrained={proto['pretrained_inception']}`, 2048-D pool3, resized to `299x299`)",
        f"- **Real Reference**: CIFAR-10 test set (`{proto['num_real_images']}` images)",
        f"- **Generated Samples per Checkpoint**: `{proto['num_gen_samples']}` (`DDIM {proto['sample_steps']} steps, eta=0.0, seed={proto['seed']}`)",
        "",
        "## Training Cost & Model Comparison",
        "| Model | Params | Steps | Samples Seen | Train Time (s) | Throughput (img/s) | Peak VRAM (MB) | Final FID |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Pixel DDPM (`32x32`) | {px_meta.get('param_count', 0):,} | {px_meta.get('total_steps', 0)} | "
            f"{px_meta.get('samples_seen', 0):,} | {px_meta.get('cumulative_train_seconds', 0.0):.2f} | "
            f"{px_meta.get('images_per_sec', 0.0):.1f} | {px_meta.get('peak_vram_mb', 0.0):.1f} | "
            f"{summary['pixel_checkpoints'][-1]['fid']:.4f} |"
        ),
        (
            f"| Latent LDM (`8x8x4`) | {ldm_meta.get('param_count', 0):,} | {ldm_meta.get('total_steps', 0)} | "
            f"{ldm_meta.get('samples_seen', 0):,} | {ldm_meta.get('cumulative_train_seconds', 0.0):.2f} | "
            f"{ldm_meta.get('images_per_sec', 0.0):.1f} | {ldm_meta.get('peak_vram_mb', 0.0):.1f} | "
            f"{summary['ldm_checkpoints'][-1]['fid']:.4f} |"
        ),
        "",
        "## End-to-End Sampling Speed (Median)",
        "| Model | Batch Size | DDIM Steps | DDIM Time (s) | VAE Decode Time (s) | Total Time (s) | Latency (ms/img) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Pixel DDPM | {int(px_speed['batch_size'])} | {int(px_speed['sample_steps'])} | "
            f"{px_speed['ddim_median_sec']:.4f} | {px_speed['vae_decode_median_sec']:.4f} | "
            f"{px_speed['total_median_sec']:.4f} | {px_speed['ms_per_image']:.2f} |"
        ),
        (
            f"| Latent LDM (incl. VAE decode) | {int(ldm_speed['batch_size'])} | {int(ldm_speed['sample_steps'])} | "
            f"{ldm_speed['ddim_median_sec']:.4f} | {ldm_speed['vae_decode_median_sec']:.4f} | "
            f"{ldm_speed['total_median_sec']:.4f} | {ldm_speed['ms_per_image']:.2f} |"
        ),
        "",
        "## Checkpoint FID Trajectory",
        "| Model | Step | Samples Seen | Cumulative Train Time (s) | FID |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in summary["pixel_checkpoints"]:
        lines.append(
            f"| Pixel DDPM | {r['step']} | {r['samples_seen']:,} | {r['cumulative_train_seconds']:.2f} | {r['fid']:.4f} |"
        )
    for r in summary["ldm_checkpoints"]:
        lines.append(
            f"| Latent LDM | {r['step']} | {r['samples_seen']:,} | {r['cumulative_train_seconds']:.2f} | {r['fid']:.4f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    pixel_dir = resolve_path(
        args.pixel_dir if args.pixel_dir else ("runs/ddpm_pixel_32x32_smoke" if args.smoke else "runs/ddpm_pixel_32x32")
    )
    ldm_dir = resolve_path(
        args.ldm_dir if args.ldm_dir else ("runs/ldm_f4_8x8x4_smoke" if args.smoke else "runs/ldm_f4_8x8x4")
    )
    out_dir = resolve_path(
        args.output_dir if args.output_dir else ("runs/eval_t6_ldm_smoke" if args.smoke else "runs/eval_t6_ldm")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    num_gen_samples = 16 if args.smoke and args.num_gen_samples == 5000 else args.num_gen_samples
    sample_steps = 5 if args.smoke and args.sample_steps == 50 else args.sample_steps
    sample_batch_size = 8 if args.smoke and args.sample_batch_size == 128 else args.sample_batch_size
    fid_batch_size = 8 if args.smoke and args.fid_batch_size == 128 else args.fid_batch_size
    timing_batch_size = 8 if args.smoke and args.timing_batch_size == 64 else args.timing_batch_size
    timing_repeats = 2 if args.smoke and args.timing_repeats == 5 else args.timing_repeats
    num_workers = 0 if args.smoke and args.num_workers == 2 else args.num_workers
    max_real_samples = 64 if args.smoke else None
    keep_grid_n = min(64, num_gen_samples)
    pretrained_inception = not args.smoke

    print(f"=== Task 6 Evaluation | device={device} | smoke={args.smoke} | gen={num_gen_samples} | steps={sample_steps} ===")

    extractor = InceptionFeatureExtractor(pretrained=pretrained_inception).to(device)
    real_cache_path = None if args.smoke else resolve_path(args.real_stats_cache)
    real_mu, real_sigma, num_real_images = get_or_compute_cifar10_real_stats(
        extractor=extractor,
        data_dir=args.data_dir,
        cache_path=real_cache_path,
        batch_size=fid_batch_size,
        num_workers=num_workers,
        device=device,
        max_samples=max_real_samples,
    )
    print(f"Real reference stats ready: {num_real_images} CIFAR-10 test images.")

    print("Evaluating Pixel DDPM checkpoints...")
    pixel_records, pixel_grid, pixel_meta, pixel_model, pixel_diff, pixel_ckpt, _ = evaluate_run_checkpoints(
        run_dir=pixel_dir,
        extractor=extractor,
        real_mu=real_mu,
        real_sigma=real_sigma,
        num_gen_samples=num_gen_samples,
        sample_steps=sample_steps,
        sample_batch_size=sample_batch_size,
        fid_batch_size=fid_batch_size,
        seed=args.seed,
        device=device,
        use_amp=use_amp,
        keep_grid_n=keep_grid_n,
    )

    print("Evaluating Latent LDM checkpoints...")
    ldm_records, ldm_grid, ldm_meta, ldm_model, ldm_diff, ldm_ckpt, vae = evaluate_run_checkpoints(
        run_dir=ldm_dir,
        extractor=extractor,
        real_mu=real_mu,
        real_sigma=real_sigma,
        num_gen_samples=num_gen_samples,
        sample_steps=sample_steps,
        sample_batch_size=sample_batch_size,
        fid_batch_size=fid_batch_size,
        seed=args.seed,
        device=device,
        use_amp=use_amp,
        keep_grid_n=keep_grid_n,
    )

    print("Benchmarking end-to-end sampling speed...")
    pixel_speed = benchmark_sampling_speed(
        model=pixel_model,
        diffusion=pixel_diff,
        ckpt=pixel_ckpt,
        batch_size=timing_batch_size,
        sample_steps=sample_steps,
        repeats=timing_repeats,
        device=device,
        use_amp=use_amp,
        vae=None,
    )
    ldm_speed = benchmark_sampling_speed(
        model=ldm_model,
        diffusion=ldm_diff,
        ckpt=ldm_ckpt,
        batch_size=timing_batch_size,
        sample_steps=sample_steps,
        repeats=timing_repeats,
        device=device,
        use_amp=use_amp,
        vae=vae,
    )
    print(
        f"  Pixel DDPM: total={pixel_speed['total_median_sec']:.4f}s ({pixel_speed['ms_per_image']:.2f} ms/img)"
    )
    print(
        f"  Latent LDM: ddim={ldm_speed['ddim_median_sec']:.4f}s + vae={ldm_speed['vae_decode_median_sec']:.4f}s "
        f"= total={ldm_speed['total_median_sec']:.4f}s ({ldm_speed['ms_per_image']:.2f} ms/img)"
    )

    assert pixel_grid is not None and ldm_grid is not None and vae is not None
    plot_fid_curves(pixel_records, ldm_records, out_dir / "fid_curves.png")
    save_sample_grid(pixel_grid, out_dir / "pixel_samples_grid.png")
    save_sample_grid(ldm_grid, out_dir / "ldm_samples_grid.png")
    save_four_way_comparison(
        data_dir=args.data_dir,
        vae=vae,
        pixel_samples_01=pixel_grid,
        ldm_samples_01=ldm_grid,
        device=device,
        out_path=out_dir / "comparison_4way.png",
        num_cols=8,
    )

    vae_pretrain_meta = load_json_if_exists(PROJECT_ROOT / "runs" / "vae_f4_8x8x4" / "train_meta.json")
    latent_cache_meta_name = (
        "latents_vae_f4_8x8x4_smoke_meta.json" if args.smoke else "latents_vae_f4_8x8x4_train_meta.json"
    )
    latent_encode_meta = load_json_if_exists(PROJECT_ROOT / "runs" / latent_cache_meta_name)

    summary: dict[str, Any] = {
        "protocol": {
            "device": str(device),
            "amp": use_amp,
            "pretrained_inception": pretrained_inception,
            "num_real_images": num_real_images,
            "num_gen_samples": num_gen_samples,
            "sample_steps": sample_steps,
            "eta": 0.0,
            "seed": args.seed,
            "real_stats_cache": str(real_cache_path) if real_cache_path is not None else None,
        },
        "pixel_train_meta": pixel_meta,
        "ldm_train_meta": ldm_meta,
        "vae_pretrain_meta": vae_pretrain_meta,
        "latent_encode_meta": latent_encode_meta,
        "pixel_checkpoints": pixel_records,
        "ldm_checkpoints": ldm_records,
        "pixel_sampling_speed": pixel_speed,
        "ldm_sampling_speed": ldm_speed,
    }
    with (out_dir / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    write_summary_markdown(summary, out_dir / "eval_summary.md")

    print(f"=== Evaluation complete. Artifacts written to {out_dir} ===")


if __name__ == "__main__":
    main()
