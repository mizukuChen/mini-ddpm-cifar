from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets
from torchvision.utils import make_grid, save_image

from src.data import (
    DEFAULT_DATA_DIR,
    decode_scaled_latents,
    denormalize,
    load_frozen_vae,
)
from src.diffusion import EMA, GaussianDiffusion
from src.models import UNet

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CSV_FIELDS = [
    "step",
    "samples_seen",
    "lr",
    "loss",
    "ema_decay",
    "cumulative_train_seconds",
    "steps_per_sec",
    "peak_vram_mb",
]


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_amp_context(device: torch.device, use_amp: bool):
    if use_amp and device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dtype), dtype
    return nullcontext(), None


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def compute_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Step-wise linear warmup followed by cosine decay to min_lr."""
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (step / warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / denom, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def build_pixel_batch_iterator(
    data_dir: str | Path | None,
    batch_size: int,
    horizontal_flip: bool,
    device: torch.device,
) -> Iterator[tuple[torch.Tensor, None]]:
    """Vectorized in-memory CIFAR-10 batch iterator (keeps dataset in CPU RAM)."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    ds = datasets.CIFAR10(root=str(root), train=True, download=True)
    x_u8 = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
    if device.type == "cuda":
        x_u8 = x_u8.pin_memory()
    n = int(x_u8.shape[0])
    drop_last = n >= batch_size
    non_blocking = device.type == "cuda"

    def _iter() -> Iterator[tuple[torch.Tensor, None]]:
        while True:
            perm = torch.randperm(n)
            limit = (n // batch_size) * batch_size if drop_last else n
            for pos in range(0, limit, batch_size):
                idx = perm[pos : pos + batch_size]
                x = x_u8[idx].to(device, non_blocking=non_blocking)
                x_0 = x.float().mul_(2.0 / 255.0).sub_(1.0)
                if horizontal_flip:
                    flip_mask = torch.rand((x_0.shape[0], 1, 1, 1), device=device) < 0.5
                    x_0 = torch.where(flip_mask, torch.flip(x_0, dims=[3]), x_0)
                yield x_0, None

    return _iter()


def build_latent_batch_iterator(
    cache_path: Path,
    batch_size: int,
    horizontal_flip: bool,
    posterior_mode: str,
    device: torch.device,
    conditional: bool = False,
) -> tuple[Iterator[tuple[torch.Tensor, torch.Tensor | None]], float]:
    """Vectorized in-memory latent batch iterator (keeps float16 cache in CPU RAM)."""
    if posterior_mode not in ("sample", "mean"):
        raise ValueError(f"Unsupported posterior_mode: {posterior_mode!r}")

    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    mu_orig: torch.Tensor = cache["mu_orig"].contiguous()
    logvar_orig: torch.Tensor = cache["logvar_orig"].contiguous()
    mu_flip: torch.Tensor = cache["mu_flip"].contiguous()
    logvar_flip: torch.Tensor = cache["logvar_flip"].contiguous()
    scale_factor = float(cache["scale_factor"])
    labels = cache["labels"] if conditional else None

    n = int(mu_orig.shape[0])
    drop_last = n >= batch_size
    non_blocking = device.type == "cuda"

    def _iter() -> Iterator[tuple[torch.Tensor, torch.Tensor | None]]:
        while True:
            perm = torch.randperm(n)
            limit = (n // batch_size) * batch_size if drop_last else n
            for pos in range(0, limit, batch_size):
                idx = perm[pos : pos + batch_size]
                if horizontal_flip:
                    flip_mask = (torch.rand(len(idx)) < 0.5).view(-1, 1, 1, 1)
                    mu_cpu = torch.where(flip_mask, mu_flip[idx], mu_orig[idx])
                    logvar_cpu = torch.where(flip_mask, logvar_flip[idx], logvar_orig[idx])
                else:
                    mu_cpu = mu_orig[idx]
                    logvar_cpu = logvar_orig[idx]

                mu = mu_cpu.to(device, non_blocking=non_blocking).float()
                if posterior_mode == "sample":
                    logvar = logvar_cpu.to(device, non_blocking=non_blocking).float()
                    z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
                else:
                    z = mu
                y = labels[idx].to(device, non_blocking=non_blocking) if labels is not None else None
                yield z * scale_factor, y

    return _iter(), scale_factor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Pixel DDPM or Latent Diffusion on CIFAR-10.")
    parser.add_argument("--config", type=str, required=True, help="Path to JSON config file.")
    parser.add_argument("--data-dir", type=str, default=None, help="CIFAR-10 root directory.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for runs.")
    parser.add_argument("--latent-cache", type=str, default=None, help="Override latent .pt cache path.")
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp", action="store_true", help="Enable CUDA AMP.")
    parser.add_argument("--smoke", action="store_true", help="Fast 6-step smoke test.")
    parser.add_argument("--no-preview", action="store_true", help="Skip preview sampling at checkpoints.")
    return parser.parse_args()


def load_resolved_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg_path = resolve_path(args.config)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = copy.deepcopy(json.load(f))

    train_cfg = cfg.setdefault("train", {})
    if args.total_steps is not None:
        train_cfg["total_steps"] = args.total_steps
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        train_cfg["lr"] = args.lr
    if args.num_workers is not None:
        train_cfg["num_workers"] = args.num_workers
    if args.seed is not None:
        train_cfg["seed"] = args.seed

    if args.smoke:
        cfg["name"] = f"{cfg['name']}_smoke"
        train_cfg["total_steps"] = 6
        train_cfg["batch_size"] = 8
        train_cfg["num_workers"] = 0
        train_cfg["log_every"] = 2
        train_cfg["warmup_steps"] = 2
        train_cfg["checkpoint_steps"] = [3, 6]
        train_cfg["sample_num_steps"] = 5
        train_cfg["sample_grid_size"] = 4

    return cfg


def plot_loss_curve(history: list[dict[str, Any]], out_path: Path, title: str) -> None:
    if not history:
        return
    steps = [row["step"] for row in history]
    times = [row["cumulative_train_seconds"] for row in history]
    losses = [row["loss"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(steps, losses, linewidth=1.6, color="#1f77b4")
    axes[0].set_title(f"{title} — Loss vs Step")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Noise MSE Loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(times, losses, linewidth=1.6, color="#d95f02")
    axes[1].set_title(f"{title} — Loss vs Cumulative Train Time")
    axes[1].set_xlabel("Cumulative Train Time (s)")
    axes[1].set_ylabel("Noise MSE Loss")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def save_preview_grid(
    diffusion: GaussianDiffusion,
    ema_model: torch.nn.Module,
    x_T_preview: torch.Tensor,
    num_steps: int,
    clip_x0: bool,
    mode: str,
    vae_cpu: torch.nn.Module | None,
    scale_factor: float | None,
    device: torch.device,
    use_amp: bool,
    out_path: Path,
    y: torch.Tensor | None = None,
) -> None:
    """Sample a small preview grid using EMA weights without polluting GPU training peak VRAM."""
    sample_shape = tuple(x_T_preview.shape[1:])
    samples = diffusion.sample_ddim(
        model=ema_model,
        device=device,
        x_T=x_T_preview,
        y=y,
        num_steps=num_steps,
        eta=0.0,
        sample_shape=sample_shape,  # type: ignore[arg-type]
        clip_x0=clip_x0,
        amp=use_amp,
        show_progress=False,
    )
    if mode == "latent":
        assert vae_cpu is not None and scale_factor is not None
        imgs = decode_scaled_latents(vae_cpu, samples.cpu(), scale_factor)
    else:
        imgs = samples.cpu()

    imgs_01 = denormalize(imgs)
    nrow = max(1, int(math.isqrt(imgs_01.shape[0])))
    grid = make_grid(imgs_01, nrow=nrow, padding=2)
    save_image(grid, out_path)


def main() -> None:
    args = parse_args()
    cfg = load_resolved_config(args)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    diff_cfg = cfg["diffusion"]
    mode = cfg["mode"]
    num_classes = model_cfg.get("num_classes")
    p_uncond = float(train_cfg.get("p_uncond", 0.0))
    if num_classes is not None and (mode != "latent" or num_classes != 10):
        raise ValueError("Conditional training requires CIFAR-10 latent mode and num_classes=10.")
    if not 0.0 <= p_uncond <= 1.0 or (num_classes is None and p_uncond != 0.0):
        raise ValueError("Nonzero p_uncond requires conditional training and must be at most 1.")

    set_seed(int(train_cfg["seed"]))

    out_dir = resolve_path(args.output_dir) if args.output_dir else PROJECT_ROOT / "runs" / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_size = int(train_cfg["batch_size"])
    total_steps = int(train_cfg["total_steps"])

    # Build vectorized in-memory batch iterator
    scale_factor: float | None = None
    vae_ckpt_str: str | None = None
    vae_cpu: torch.nn.Module | None = None

    if mode == "pixel":
        data_iter = build_pixel_batch_iterator(
            data_dir=args.data_dir,
            batch_size=batch_size,
            horizontal_flip=bool(train_cfg.get("horizontal_flip", True)),
            device=device,
        )
    elif mode == "latent":
        vae_cfg = cfg["vae"]
        vae_ckpt_str = str(vae_cfg["ckpt"])
        if args.latent_cache is not None:
            cache_path = resolve_path(args.latent_cache)
        elif args.smoke:
            cache_path = resolve_path(vae_cfg["smoke_latent_cache"])
        else:
            cache_path = resolve_path(vae_cfg["latent_cache"])

        data_iter, scale_factor = build_latent_batch_iterator(
            cache_path=cache_path,
            batch_size=batch_size,
            horizontal_flip=bool(train_cfg.get("horizontal_flip", True)),
            posterior_mode=str(vae_cfg.get("posterior_mode", "sample")),
            device=device,
            conditional=num_classes is not None,
        )
        if not args.no_preview:
            vae_cpu, _ = load_frozen_vae(resolve_path(vae_ckpt_str), torch.device("cpu"))
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    model = UNet.from_config(model_cfg).to(device)
    param_count = model.count_parameters()
    diffusion = GaussianDiffusion(
        timesteps=int(diff_cfg["timesteps"]),
        beta_start=float(diff_cfg["beta_start"]),
        beta_end=float(diff_cfg["beta_end"]),
        schedule=str(diff_cfg.get("schedule", "linear")),
    ).to(device)
    ema = EMA(model, decay=float(train_cfg.get("ema_decay", 0.9999)), warmup=True)

    base_lr = float(train_cfg["lr"])
    min_lr = float(train_cfg.get("min_lr", 1e-5))
    warmup_steps = int(train_cfg.get("warmup_steps", 1000))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    _, amp_dtype = get_amp_context(device, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    checkpoint_steps = sorted(set(int(s) for s in train_cfg["checkpoint_steps"] if 1 <= int(s) <= total_steps))
    if total_steps not in checkpoint_steps:
        checkpoint_steps.append(total_steps)
    ckpt_step_set = set(checkpoint_steps)

    sample_shape = (
        int(model_cfg["in_channels"]),
        int(model_cfg["image_size"]),
        int(model_cfg["image_size"]),
    )
    preview_gen = torch.Generator().manual_seed(int(train_cfg["seed"]) + 1000)
    x_T_preview = torch.randn(
        (int(train_cfg.get("sample_grid_size", 16)), *sample_shape),
        generator=preview_gen,
        dtype=torch.float32,
    )
    preview_labels = (
        torch.arange(x_T_preview.shape[0]) % num_classes if num_classes is not None else None
    )

    csv_path = out_dir / "history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, Any]] = []
    checkpoint_records: list[dict[str, Any]] = []
    cumulative_train_seconds = 0.0
    train_peak_vram_mb = 0.0
    loss_accum_tensor = torch.zeros((), device=device, dtype=torch.float32)
    loss_count = 0
    log_every = int(train_cfg.get("log_every", 200))

    print(
        f"=== Starting {cfg['name']} | mode={mode} | params={param_count:,} | "
        f"steps={total_steps} | bsz={batch_size} | device={device} | amp={use_amp} ==="
    )

    sync_if_cuda(device)
    t_block_start = time.perf_counter()

    for step in range(1, total_steps + 1):
        x_0, y = next(data_iter)

        lr_now = compute_lr(step, total_steps, base_lr, min_lr, warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        model.train()
        optimizer.zero_grad(set_to_none=True)
        amp_ctx, _ = get_amp_context(device, use_amp)
        with amp_ctx:
            loss = diffusion.p_losses(model, x_0, y=y, p_uncond=p_uncond)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        ema_decay_now = ema.update(model)
        loss_accum_tensor = loss_accum_tensor + loss.detach().float()
        loss_count += 1

        should_log = (step % log_every == 0) or (step in ckpt_step_set) or (step == total_steps)
        if should_log:
            sync_if_cuda(device)
            cumulative_train_seconds += time.perf_counter() - t_block_start

            if device.type == "cuda":
                cur_peak = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
                train_peak_vram_mb = max(train_peak_vram_mb, cur_peak)

            avg_loss = float((loss_accum_tensor / max(loss_count, 1)).item())
            loss_accum_tensor.zero_()
            loss_count = 0

            samples_seen = step * batch_size
            steps_per_sec = step / max(cumulative_train_seconds, 1e-8)

            row = {
                "step": step,
                "samples_seen": samples_seen,
                "lr": round(lr_now, 8),
                "loss": round(avg_loss, 6),
                "ema_decay": round(ema_decay_now, 6),
                "cumulative_train_seconds": round(cumulative_train_seconds, 4),
                "steps_per_sec": round(steps_per_sec, 4),
                "peak_vram_mb": round(train_peak_vram_mb, 2),
            }
            history.append(row)
            with csv_path.open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)

            print(
                f"[{step:>6}/{total_steps}] loss={avg_loss:.5f} lr={lr_now:.2e} "
                f"train_s={cumulative_train_seconds:.2f}s ({steps_per_sec:.2f} it/s) "
                f"peak_vram={train_peak_vram_mb:.1f}MB"
            )

            if step in ckpt_step_set:
                ckpt_name = f"ckpt_step_{step:06d}.pt"
                ckpt_path = out_dir / ckpt_name
                ckpt_payload: dict[str, Any] = {
                    "step": step,
                    "samples_seen": samples_seen,
                    "cumulative_train_seconds": cumulative_train_seconds,
                    "peak_vram_mb": train_peak_vram_mb,
                    "config": cfg,
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema.state_dict(),
                    "scale_factor": scale_factor,
                    "vae_ckpt": vae_ckpt_str,
                }
                torch.save(ckpt_payload, ckpt_path)
                checkpoint_records.append(
                    {
                        "step": step,
                        "samples_seen": samples_seen,
                        "cumulative_train_seconds": cumulative_train_seconds,
                        "file": ckpt_name,
                    }
                )

                if not args.no_preview:
                    preview_path = out_dir / f"samples_step_{step:06d}.png"
                    save_preview_grid(
                        diffusion=diffusion,
                        ema_model=ema.ema_model,
                        x_T_preview=x_T_preview,
                        num_steps=int(train_cfg.get("sample_num_steps", 50)),
                        clip_x0=bool(diff_cfg.get("clip_x0", False)),
                        mode=mode,
                        vae_cpu=vae_cpu,
                        scale_factor=scale_factor,
                        device=device,
                        use_amp=use_amp,
                        out_path=preview_path,
                        y=preview_labels,
                    )

            sync_if_cuda(device)
            t_block_start = time.perf_counter()

    # Save last.pt matching final checkpoint payload
    last_path = out_dir / "last.pt"
    torch.save(
        {
            "step": total_steps,
            "samples_seen": total_steps * batch_size,
            "cumulative_train_seconds": cumulative_train_seconds,
            "peak_vram_mb": train_peak_vram_mb,
            "config": cfg,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "scale_factor": scale_factor,
            "vae_ckpt": vae_ckpt_str,
        },
        last_path,
    )

    plot_loss_curve(history, out_dir / "loss_curve.png", cfg["name"])

    samples_seen_total = total_steps * batch_size
    train_meta = {
        "name": cfg["name"],
        "mode": mode,
        "device": str(device),
        "amp": use_amp,
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else None,
        "param_count": param_count,
        "total_steps": total_steps,
        "batch_size": batch_size,
        "p_uncond": p_uncond,
        "samples_seen": samples_seen_total,
        "cumulative_train_seconds": cumulative_train_seconds,
        "steps_per_sec": total_steps / max(cumulative_train_seconds, 1e-8),
        "images_per_sec": samples_seen_total / max(cumulative_train_seconds, 1e-8),
        "peak_vram_mb": train_peak_vram_mb,
        "scale_factor": scale_factor,
        "vae_ckpt": vae_ckpt_str,
        "checkpoints": checkpoint_records,
        "final_loss": history[-1]["loss"] if history else None,
    }
    with (out_dir / "train_meta.json").open("w", encoding="utf-8") as f:
        json.dump(train_meta, f, indent=2, ensure_ascii=False)

    print(
        f"=== Finished {cfg['name']} | train_time={cumulative_train_seconds:.2f}s | "
        f"throughput={train_meta['images_per_sec']:.1f} img/s | out={out_dir} ==="
    )


if __name__ == "__main__":
    main()
