from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

from scripts.eval_ldm import (
    DEFAULT_REAL_CACHE,
    benchmark_sampling_speed,
    evaluate_run_checkpoints,
    load_diffusion_ema_checkpoint,
    load_json_if_exists,
    resolve_device,
    resolve_path,
    save_sample_grid,
)
from src.data import DEFAULT_DATA_DIR, decode_scaled_latents, denormalize, load_frozen_vae
from src.eval import get_or_compute_cifar10_real_stats, InceptionFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Task 7 latent ablation: LDM f=2 (16x16x4) vs LDM f=4 (8x8x4)."
    )
    parser.add_argument("--f2-dir", type=str, default=None, help="LDM f=2 (16x16x4) run directory.")
    parser.add_argument("--f4-dir", type=str, default=None, help="LDM f=4 (8x8x4) run directory.")
    parser.add_argument(
        "--f4-eval-summary",
        type=str,
        default=None,
        help="Optional Task 6 eval_summary.json to reuse f=4 FID trajectory and timing.",
    )
    parser.add_argument(
        "--vae-eval-summary",
        type=str,
        default="reports/t5_cifar_vae/assets/eval_summary.json",
        help="Task 5 VAE eval_summary.json containing PSNR/SSIM/KL reconstruction metrics.",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Evaluation output directory.")
    parser.add_argument(
        "--recompute-f4",
        action="store_true",
        help="Force recomputing f=4 checkpoints and sampling speed instead of reusing Task 6 summary.",
    )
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


def find_final_checkpoint(run_dir: Path) -> Path:
    last_path = run_dir / "last.pt"
    if last_path.exists():
        return last_path
    ckpt_paths = sorted(run_dir.glob("ckpt_step_*.pt"))
    if ckpt_paths:
        return ckpt_paths[-1]
    raise FileNotFoundError(f"No last.pt or ckpt_step_*.pt found in {run_dir}")


@torch.no_grad()
def sample_uncurated_grid(
    ckpt_path: Path,
    num_images: int,
    sample_steps: int,
    sample_batch_size: int,
    seed: int,
    device: torch.device,
    use_amp: bool,
) -> tuple[torch.Tensor, dict[str, Any], torch.nn.Module]:
    """Deterministically generate `num_images` uncurated samples in [0, 1] from a latent checkpoint."""
    model, diffusion, ckpt = load_diffusion_ema_checkpoint(ckpt_path, device)
    cfg = ckpt["config"]
    model_cfg = cfg["model"]
    clip_x0 = bool(cfg["diffusion"].get("clip_x0", False))
    scale_factor = float(ckpt["scale_factor"])
    vae_ckpt_path = resolve_path(ckpt["vae_ckpt"])
    vae, _ = load_frozen_vae(vae_ckpt_path, device)

    sample_shape = (
        int(model_cfg["in_channels"]),
        int(model_cfg["image_size"]),
        int(model_cfg["image_size"]),
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    chunks: list[torch.Tensor] = []

    for start in range(0, num_images, sample_batch_size):
        bsz = min(sample_batch_size, num_images - start)
        x_T = torch.randn((bsz, *sample_shape), generator=gen, dtype=torch.float32)
        latents = diffusion.sample_ddim(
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
        imgs = decode_scaled_latents(vae, latents, scale_factor)
        chunks.append(denormalize(imgs).cpu())

    return torch.cat(chunks, dim=0), ckpt, vae


def extract_vae_metrics(vae_eval_summary: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Map Task 5 VAE evaluation entries by model name."""
    if not vae_eval_summary:
        return {}
    by_name: dict[str, dict[str, Any]] = {}
    for entry in vae_eval_summary.get("results", []):
        name = entry.get("name")
        if name:
            by_name[str(name)] = entry
    return by_name


def describe_unet_architecture(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """Summarize running resolutions and downsampling stages for a UNet config."""
    img_size = int(model_cfg["image_size"])
    ch_mult = list(model_cfg["ch_mult"])
    num_downsamples = max(len(ch_mult) - 1, 0)
    resolutions = [img_size // (2 ** i) for i in range(len(ch_mult))]
    channels = [int(model_cfg["base_ch"]) * int(m) for m in ch_mult]
    return {
        "input_resolution": f"{img_size}x{img_size}x{int(model_cfg['in_channels'])}",
        "num_downsamples": num_downsamples,
        "resolutions": resolutions,
        "resolutions_str": " -> ".join(str(r) for r in resolutions),
        "channels": channels,
        "attn_resolutions": list(model_cfg.get("attn_resolutions", [])),
    }


def compute_matched_time_comparison(
    f2_records: list[dict[str, Any]],
    f4_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare checkpoints closest in cumulative training time between f2 and f4."""
    f2_final = f2_records[-1]
    f4_final = f4_records[-1]

    f2_near_f4_final = min(
        f2_records,
        key=lambda r: abs(float(r["cumulative_train_seconds"]) - float(f4_final["cumulative_train_seconds"])),
    )
    f4_near_f2_final = min(
        f4_records,
        key=lambda r: abs(float(r["cumulative_train_seconds"]) - float(f2_final["cumulative_train_seconds"])),
    )

    return {
        "f4_final_reference": f4_final,
        "f2_closest_to_f4_final_time": {
            **f2_near_f4_final,
            "time_diff_sec": float(f2_near_f4_final["cumulative_train_seconds"])
            - float(f4_final["cumulative_train_seconds"]),
            "fid_diff_vs_f4_final": float(f2_near_f4_final["fid"]) - float(f4_final["fid"]),
        },
        "f2_final_reference": f2_final,
        "f4_closest_to_f2_final_time": {
            **f4_near_f2_final,
            "time_diff_sec": float(f4_near_f2_final["cumulative_train_seconds"])
            - float(f2_final["cumulative_train_seconds"]),
            "fid_diff_vs_f2_final": float(f4_near_f2_final["fid"]) - float(f2_final["fid"]),
        },
    }


def plot_ablation_fid_curves(
    f2_records: list[dict[str, Any]],
    f4_records: list[dict[str, Any]],
    out_path: Path,
    pixel_final_fid: float | None = None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    f2_samples = [r["samples_seen"] / 1e6 for r in f2_records]
    f2_times = [r["cumulative_train_seconds"] for r in f2_records]
    f2_fids = [r["fid"] for r in f2_records]

    f4_samples = [r["samples_seen"] / 1e6 for r in f4_records]
    f4_times = [r["cumulative_train_seconds"] for r in f4_records]
    f4_fids = [r["fid"] for r in f4_records]

    for ax, x_f2, x_f4, title, xlabel in [
        (axes[0], f2_samples, f4_samples, "FID vs Training Samples Seen", "Training Samples Seen (Millions)"),
        (axes[1], f2_times, f4_times, "FID vs Cumulative Training Time", "Cumulative Training Time (s)"),
    ]:
        ax.plot(x_f2, f2_fids, marker="o", linewidth=2.0, label="LDM f=2 (16x16x4)", color="#2ca02c")
        ax.plot(x_f4, f4_fids, marker="s", linewidth=2.0, label="LDM f=4 (8x8x4)", color="#d95f02")
        if pixel_final_fid is not None:
            ax.axhline(
                pixel_final_fid,
                linestyle="--",
                linewidth=1.4,
                color="#1f77b4",
                alpha=0.85,
                label=f"Pixel DDPM 30k Ref ({pixel_final_fid:.2f})",
            )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("FID (lower is better)")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def save_five_way_comparison(
    data_dir: str | Path | None,
    vae_f2: torch.nn.Module,
    vae_f4: torch.nn.Module,
    f2_samples_01: torch.Tensor,
    f4_samples_01: torch.Tensor,
    device: torch.device,
    out_path: Path,
    num_cols: int = 8,
) -> None:
    """Save 5-row labeled grid: Real | VAE f2 Recon | LDM f2 | VAE f4 Recon | LDM f4."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    norm_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    test_ds = datasets.CIFAR10(root=str(root), train=False, transform=norm_transform, download=False)
    real_norm = torch.stack([Subset(test_ds, range(num_cols))[i][0] for i in range(num_cols)], dim=0).to(device)

    vae_f2.eval()
    vae_f4.eval()
    mu_f2, _ = vae_f2.encode(real_norm)
    recon_f2_norm = vae_f2.decode(mu_f2)
    mu_f4, _ = vae_f4.encode(real_norm)
    recon_f4_norm = vae_f4.decode(mu_f4)

    rows = [
        ("Real CIFAR-10", denormalize(real_norm).cpu()),
        ("VAE f=2 Recon (16x16x4)", denormalize(recon_f2_norm).cpu()),
        ("LDM f=2 (16x16x4)", f2_samples_01[:num_cols].cpu()),
        ("VAE f=4 Recon (8x8x4)", denormalize(recon_f4_norm).cpu()),
        ("LDM f=4 (8x8x4)", f4_samples_01[:num_cols].cpu()),
    ]

    fig, axes = plt.subplots(5, num_cols, figsize=(num_cols * 1.45, 7.6))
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
                ax.set_ylabel(row_label, fontsize=9.5, fontweight="bold", rotation=0, labelpad=76, va="center")

    fig.suptitle("CIFAR-10 Latent Ablation: Real vs VAE Reconstruction vs LDM Samples", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0.08, 0.0, 1.0, 0.96])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _fmt_float(val: Any, decimals: int = 2, fallback: str = "N/A") -> str:
    if val is None:
        return fallback
    return f"{float(val):.{decimals}f}"


def write_ablation_markdown(summary: dict[str, Any], out_path: Path) -> None:
    proto = summary["protocol"]
    f2_meta = summary["f2_train_meta"]
    f4_meta = summary["f4_train_meta"]
    f2_speed = summary["f2_sampling_speed"]
    f4_speed = summary["f4_sampling_speed"]
    f2_arch = summary["f2_arch"]
    f4_arch = summary["f4_arch"]
    vae_metrics = summary.get("vae_metrics", {})
    f2_vae = vae_metrics.get("vae_f2_16x16x4", {})
    f4_vae = vae_metrics.get("vae_f4_8x8x4", {})
    matched = summary["matched_time_comparison"]

    lines = [
        "# Task 7 Evaluation Summary (Latent Ablation: 16x16x4 vs 8x8x4)",
        "",
        "## Protocol",
        f"- **Device / AMP**: `{proto['device']}` / `{proto['amp']}`",
        f"- **FID Feature Extractor**: `torchvision Inception-v3` (`pretrained={proto['pretrained_inception']}`, 2048-D pool3, resized to `299x299`)",
        f"- **Real Reference**: CIFAR-10 test set (`{proto['num_real_images']}` images)",
        f"- **Generated Samples per Checkpoint**: `{proto['num_gen_samples']}` (`DDIM {proto['sample_steps']} steps, eta=0.0, seed={proto['seed']}`)",
        f"- **f=4 Source**: `{proto['f4_source']}`",
        "",
        "## Unified Comparison (Reconstruction, Generation & Compute)",
        "| Variant | Latent Shape (Ratio) | VAE PSNR (dB) | VAE SSIM | VAE KL/dim | UNet Params | Downsamples (Resolutions) | Train Time (s) | Throughput (img/s) | Peak VRAM (MB) | Final FID | Sampling Latency (ms/img) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| `ldm_f2_16x16x4` | `16x16x4` (`3.0x`) | "
            f"{_fmt_float(f2_vae.get('psnr_mean'), 2)} | {_fmt_float(f2_vae.get('ssim_mean'), 4)} | {_fmt_float(f2_vae.get('kl_per_dim'), 4)} | "
            f"{f2_meta.get('param_count', 0):,} | {f2_arch['num_downsamples']} (`{f2_arch['resolutions_str']}`) | "
            f"{f2_meta.get('cumulative_train_seconds', 0.0):.2f} | {f2_meta.get('images_per_sec', 0.0):.1f} | "
            f"{f2_meta.get('peak_vram_mb', 0.0):.1f} | {summary['f2_checkpoints'][-1]['fid']:.4f} | "
            f"{f2_speed['ms_per_image']:.2f} |"
        ),
        (
            f"| `ldm_f4_8x8x4` | `8x8x4` (`12.0x`) | "
            f"{_fmt_float(f4_vae.get('psnr_mean'), 2)} | {_fmt_float(f4_vae.get('ssim_mean'), 4)} | {_fmt_float(f4_vae.get('kl_per_dim'), 4)} | "
            f"{f4_meta.get('param_count', 0):,} | {f4_arch['num_downsamples']} (`{f4_arch['resolutions_str']}`) | "
            f"{f4_meta.get('cumulative_train_seconds', 0.0):.2f} | {f4_meta.get('images_per_sec', 0.0):.1f} | "
            f"{f4_meta.get('peak_vram_mb', 0.0):.1f} | {summary['f4_checkpoints'][-1]['fid']:.4f} | "
            f"{f4_speed['ms_per_image']:.2f} |"
        ),
        "",
        "## End-to-End Sampling Speed Breakdown (Median)",
        "| Variant | Batch Size | DDIM Steps | DDIM Time (s) | VAE Decode Time (s) | Total Time (s) | Latency (ms/img) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| `ldm_f2_16x16x4` (incl. VAE decode) | {int(f2_speed['batch_size'])} | {int(f2_speed['sample_steps'])} | "
            f"{f2_speed['ddim_median_sec']:.4f} | {f2_speed['vae_decode_median_sec']:.4f} | "
            f"{f2_speed['total_median_sec']:.4f} | {f2_speed['ms_per_image']:.2f} |"
        ),
        (
            f"| `ldm_f4_8x8x4` (incl. VAE decode) | {int(f4_speed['batch_size'])} | {int(f4_speed['sample_steps'])} | "
            f"{f4_speed['ddim_median_sec']:.4f} | {f4_speed['vae_decode_median_sec']:.4f} | "
            f"{f4_speed['total_median_sec']:.4f} | {f4_speed['ms_per_image']:.2f} |"
        ),
        "",
        "## Matched-Time Comparison",
        "| Comparison Pair | Step | Cumulative Train Time (s) | FID |",
        "| :--- | ---: | ---: | ---: |",
        (
            f"| `ldm_f4_8x8x4` (final) | {matched['f4_final_reference']['step']} | "
            f"{matched['f4_final_reference']['cumulative_train_seconds']:.2f} | {matched['f4_final_reference']['fid']:.4f} |"
        ),
        (
            f"| `ldm_f2_16x16x4` (closest to f4 final time) | {matched['f2_closest_to_f4_final_time']['step']} | "
            f"{matched['f2_closest_to_f4_final_time']['cumulative_train_seconds']:.2f} | "
            f"{matched['f2_closest_to_f4_final_time']['fid']:.4f} |"
        ),
        (
            f"| `ldm_f2_16x16x4` (final) | {matched['f2_final_reference']['step']} | "
            f"{matched['f2_final_reference']['cumulative_train_seconds']:.2f} | {matched['f2_final_reference']['fid']:.4f} |"
        ),
        (
            f"| `ldm_f4_8x8x4` (closest to f2 final time) | {matched['f4_closest_to_f2_final_time']['step']} | "
            f"{matched['f4_closest_to_f2_final_time']['cumulative_train_seconds']:.2f} | "
            f"{matched['f4_closest_to_f2_final_time']['fid']:.4f} |"
        ),
        "",
        "## Checkpoint FID Trajectory",
        "| Model | Step | Samples Seen | Cumulative Train Time (s) | FID |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in summary["f2_checkpoints"]:
        lines.append(
            f"| LDM f=2 (`16x16x4`) | {r['step']} | {r['samples_seen']:,} | {r['cumulative_train_seconds']:.2f} | {r['fid']:.4f} |"
        )
    for r in summary["f4_checkpoints"]:
        lines.append(
            f"| LDM f=4 (`8x8x4`) | {r['step']} | {r['samples_seen']:,} | {r['cumulative_train_seconds']:.2f} | {r['fid']:.4f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    f2_dir = resolve_path(
        args.f2_dir if args.f2_dir else ("runs/ldm_f2_16x16x4_smoke" if args.smoke else "runs/ldm_f2_16x16x4")
    )
    f4_dir = resolve_path(
        args.f4_dir if args.f4_dir else ("runs/ldm_f4_8x8x4_smoke" if args.smoke else "runs/ldm_f4_8x8x4")
    )
    f4_eval_summary_path = resolve_path(
        args.f4_eval_summary
        if args.f4_eval_summary
        else ("runs/eval_t6_ldm_smoke/eval_summary.json" if args.smoke else "runs/eval_t6_ldm/eval_summary.json")
    )
    vae_eval_summary_path = resolve_path(args.vae_eval_summary)
    out_dir = resolve_path(
        args.output_dir if args.output_dir else ("runs/eval_t7_ablation_smoke" if args.smoke else "runs/eval_t7_ablation")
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

    print(
        f"=== Task 7 Latent Ablation | device={device} | smoke={args.smoke} | "
        f"gen={num_gen_samples} | steps={sample_steps} ==="
    )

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

    print("Evaluating LDM f=2 (16x16x4) checkpoints...")
    f2_records, f2_grid, f2_meta, f2_model, f2_diff, f2_ckpt, vae_f2 = evaluate_run_checkpoints(
        run_dir=f2_dir,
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
    print("Benchmarking LDM f=2 end-to-end sampling speed...")
    f2_speed = benchmark_sampling_speed(
        model=f2_model,
        diffusion=f2_diff,
        ckpt=f2_ckpt,
        batch_size=timing_batch_size,
        sample_steps=sample_steps,
        repeats=timing_repeats,
        device=device,
        use_amp=use_amp,
        vae=vae_f2,
    )
    print(
        f"  LDM f=2: ddim={f2_speed['ddim_median_sec']:.4f}s + vae={f2_speed['vae_decode_median_sec']:.4f}s "
        f"= total={f2_speed['total_median_sec']:.4f}s ({f2_speed['ms_per_image']:.2f} ms/img)"
    )

    t6_summary = None if args.recompute_f4 else load_json_if_exists(f4_eval_summary_path)
    pixel_final_fid: float | None = None
    if t6_summary is not None:
        print(f"Reusing Task 6 LDM f=4 evaluation results from {f4_eval_summary_path}...")
        f4_records = t6_summary["ldm_checkpoints"]
        f4_meta = t6_summary["ldm_train_meta"]
        f4_speed = t6_summary["ldm_sampling_speed"]
        f4_encode_meta = t6_summary.get("latent_encode_meta")
        if t6_summary.get("pixel_checkpoints"):
            pixel_final_fid = float(t6_summary["pixel_checkpoints"][-1]["fid"])
        f4_final_ckpt_path = find_final_checkpoint(f4_dir)
        f4_grid, f4_ckpt, vae_f4 = sample_uncurated_grid(
            ckpt_path=f4_final_ckpt_path,
            num_images=keep_grid_n,
            sample_steps=sample_steps,
            sample_batch_size=sample_batch_size,
            seed=args.seed,
            device=device,
            use_amp=use_amp,
        )
        f4_source = f"reused:{f4_eval_summary_path}"
    else:
        print("Evaluating LDM f=4 (8x8x4) checkpoints...")
        f4_records, f4_grid, f4_meta, f4_model, f4_diff, f4_ckpt, vae_f4 = evaluate_run_checkpoints(
            run_dir=f4_dir,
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
        print("Benchmarking LDM f=4 end-to-end sampling speed...")
        f4_speed = benchmark_sampling_speed(
            model=f4_model,
            diffusion=f4_diff,
            ckpt=f4_ckpt,
            batch_size=timing_batch_size,
            sample_steps=sample_steps,
            repeats=timing_repeats,
            device=device,
            use_amp=use_amp,
            vae=vae_f4,
        )
        f4_encode_meta = load_json_if_exists(
            PROJECT_ROOT / "runs" / ("latents_vae_f4_8x8x4_smoke_meta.json" if args.smoke else "latents_vae_f4_8x8x4_train_meta.json")
        )
        f4_source = f"recomputed:{f4_dir}"

    assert f2_grid is not None and f4_grid is not None and vae_f2 is not None and vae_f4 is not None

    plot_ablation_fid_curves(f2_records, f4_records, out_dir / "fid_ablation_curves.png", pixel_final_fid=pixel_final_fid)
    save_sample_grid(f2_grid, out_dir / "ldm_f2_samples_grid.png")
    save_sample_grid(f4_grid, out_dir / "ldm_f4_samples_grid.png")
    save_five_way_comparison(
        data_dir=args.data_dir,
        vae_f2=vae_f2,
        vae_f4=vae_f4,
        f2_samples_01=f2_grid,
        f4_samples_01=f4_grid,
        device=device,
        out_path=out_dir / "comparison_5way.png",
        num_cols=8,
    )

    f2_encode_meta = load_json_if_exists(
        PROJECT_ROOT / "runs" / ("latents_vae_f2_16x16x4_smoke_meta.json" if args.smoke else "latents_vae_f2_16x16x4_train_meta.json")
    )
    vae_metrics = extract_vae_metrics(load_json_if_exists(vae_eval_summary_path))
    matched_time = compute_matched_time_comparison(f2_records, f4_records)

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
            "f4_source": f4_source,
            "pixel_final_fid_ref": pixel_final_fid,
        },
        "vae_metrics": vae_metrics,
        "f2_arch": describe_unet_architecture(f2_ckpt["config"]["model"]),
        "f4_arch": describe_unet_architecture(f4_ckpt["config"]["model"]),
        "f2_train_meta": f2_meta,
        "f4_train_meta": f4_meta,
        "f2_encode_meta": f2_encode_meta,
        "f4_encode_meta": f4_encode_meta,
        "f2_checkpoints": f2_records,
        "f4_checkpoints": f4_records,
        "f2_sampling_speed": f2_speed,
        "f4_sampling_speed": f4_speed,
        "matched_time_comparison": matched_time,
    }
    with (out_dir / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    write_ablation_markdown(summary, out_dir / "eval_summary.md")

    print(f"=== Task 7 Evaluation complete. Artifacts written to {out_dir} ===")


if __name__ == "__main__":
    main()
