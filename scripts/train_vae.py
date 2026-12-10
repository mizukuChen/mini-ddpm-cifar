from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import make_grid, save_image

from src.data import DEFAULT_DATA_DIR, denormalize, get_cifar10_dataloaders
from src.models import ConvVAE, vae_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CSV_FIELDS = [
    "epoch",
    "lr",
    "kl_weight_eff",
    "train_total",
    "train_recon",
    "train_kl",
    "train_mse_px",
    "train_kl_dim",
    "val_total",
    "val_recon",
    "val_kl",
    "val_mse_px",
    "val_kl_dim",
    "epoch_sec",
]


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' into a torch.device."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def get_amp_context(device: torch.device, use_amp: bool):
    """Return an autocast context manager on CUDA when --amp is enabled."""
    if use_amp and device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dtype), dtype
    return nullcontext(), None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a pure-convolutional VAE on CIFAR-10.")
    parser.add_argument("--config", type=str, required=True, help="Path to JSON config file.")
    parser.add_argument("--data-dir", type=str, default=None, help="CIFAR-10 root directory.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for logs and checkpoints.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--kl-weight", type=float, default=None)
    parser.add_argument("--kl-warmup-epochs", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sample-every", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp", action="store_true", help="Enable AMP (bf16/fp16) on CUDA.")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (2 epochs, few batches).")
    return parser.parse_args()


def load_resolved_config(args: argparse.Namespace) -> dict[str, Any]:
    """Load JSON config and apply CLI / --smoke overrides."""
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    cfg = copy.deepcopy(cfg)
    loss_cfg = cfg.setdefault("loss", {})
    train_cfg = cfg.setdefault("train", {})

    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        train_cfg["lr"] = args.lr
    if args.kl_weight is not None:
        loss_cfg["kl_weight"] = args.kl_weight
    if args.kl_warmup_epochs is not None:
        loss_cfg["kl_warmup_epochs"] = args.kl_warmup_epochs
    if args.seed is not None:
        train_cfg["seed"] = args.seed
    if args.sample_every is not None:
        train_cfg["sample_every"] = args.sample_every

    train_cfg.setdefault("min_lr", 1e-5)
    train_cfg.setdefault("weight_decay", 0.0)
    train_cfg.setdefault("grad_clip", 1.0)
    train_cfg.setdefault("horizontal_flip", True)
    train_cfg.setdefault("sample_every", 10)
    train_cfg.setdefault("num_workers", 2 if args.num_workers is None else args.num_workers)
    if args.num_workers is not None:
        train_cfg["num_workers"] = args.num_workers
    loss_cfg.setdefault("kl_warmup_epochs", 5)

    if args.smoke:
        train_cfg["epochs"] = 2
        train_cfg["batch_size"] = 16
        train_cfg["num_workers"] = 0
        train_cfg["sample_every"] = 1
        train_cfg["max_train_batches"] = 5
        train_cfg["max_val_batches"] = 2
        loss_cfg["kl_warmup_epochs"] = 1

    return cfg


def train_one_epoch(
    model: ConvVAE,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    kl_weight_eff: float,
    grad_clip: float,
    use_amp: bool,
    scaler: torch.amp.GradScaler | None,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Run one training epoch with stochastic reparameterization."""
    model.train()
    totals = {"total": 0.0, "recon": 0.0, "kl": 0.0, "mse_px": 0.0, "kl_dim": 0.0}
    total_samples = 0

    for step, (x, _) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(device, non_blocking=(device.type == "cuda"))
        bsz = x.shape[0]
        optimizer.zero_grad(set_to_none=True)

        amp_ctx, _ = get_amp_context(device, use_amp)
        with amp_ctx:
            x_recon, mu, logvar, _ = model(x, deterministic=False)
            losses = vae_loss(x, x_recon, mu, logvar, kl_weight=kl_weight_eff)

        loss = losses["total_loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss detected at step {step}: {loss.item()}")

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        totals["total"] += losses["total_loss"].item() * bsz
        totals["recon"] += losses["recon_loss"].item() * bsz
        totals["kl"] += losses["kl_loss"].item() * bsz
        totals["mse_px"] += losses["recon_mse_per_pixel"].item() * bsz
        totals["kl_dim"] += losses["kl_per_dim"].item() * bsz
        total_samples += bsz

    return {k: v / max(total_samples, 1) for k, v in totals.items()}


@torch.no_grad()
def evaluate_one_epoch(
    model: ConvVAE,
    loader,
    device: torch.device,
    target_kl_weight: float,
    use_amp: bool,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate deterministic reconstructions using the target KL weight."""
    model.eval()
    totals = {"total": 0.0, "recon": 0.0, "kl": 0.0, "mse_px": 0.0, "kl_dim": 0.0}
    total_samples = 0

    for step, (x, _) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(device, non_blocking=(device.type == "cuda"))
        bsz = x.shape[0]
        amp_ctx, _ = get_amp_context(device, use_amp)
        with amp_ctx:
            x_recon, mu, logvar, _ = model(x, deterministic=True)
            losses = vae_loss(x, x_recon, mu, logvar, kl_weight=target_kl_weight)

        totals["total"] += losses["total_loss"].item() * bsz
        totals["recon"] += losses["recon_loss"].item() * bsz
        totals["kl"] += losses["kl_loss"].item() * bsz
        totals["mse_px"] += losses["recon_mse_per_pixel"].item() * bsz
        totals["kl_dim"] += losses["kl_per_dim"].item() * bsz
        total_samples += bsz

    return {k: v / max(total_samples, 1) for k, v in totals.items()}


@torch.no_grad()
def save_epoch_visuals(
    model: ConvVAE,
    fixed_images: torch.Tensor,
    fixed_z: torch.Tensor,
    output_dir: Path,
    epoch: int,
    device: torch.device,
) -> None:
    """Save deterministic reconstruction pairs and prior samples for an epoch."""
    model.eval()
    x = fixed_images.to(device)
    x_recon, _, _, _ = model(x, deterministic=True)
    pair = torch.cat([denormalize(x.cpu()), denormalize(x_recon.cpu())], dim=0)
    recon_grid = make_grid(pair, nrow=fixed_images.shape[0], padding=2)
    save_image(recon_grid, output_dir / f"recon_epoch_{epoch:03d}.png")

    prior_imgs = model.decode(fixed_z.to(device)).cpu()
    prior_grid = make_grid(denormalize(prior_imgs), nrow=4, padding=2)
    save_image(prior_grid, output_dir / f"prior_epoch_{epoch:03d}.png")


def save_loss_curve(history: list[dict[str, float]], output_dir: Path, title: str) -> None:
    """Plot per-pixel MSE and per-dim KL curves for train and validation."""
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, [row["train_mse_px"] for row in history], label="Train MSE/px", marker="o", markersize=3)
    axes[0].plot(epochs, [row["val_mse_px"] for row in history], label="Val MSE/px", marker="s", markersize=3)
    axes[0].set_title("Reconstruction (MSE per pixel)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE per pixel")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [row["train_kl_dim"] for row in history], label="Train KL/dim", marker="o", markersize=3)
    axes[1].plot(epochs, [row["val_kl_dim"] for row in history], label="Val KL/dim", marker="s", markersize=3)
    axes[1].set_title("KL Divergence (per latent dim)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("KL per dim (nats)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curve.png", dpi=150)
    plt.close(fig)


def save_checkpoint(
    path: Path,
    model: ConvVAE,
    cfg: dict[str, Any],
    epoch: int,
    metrics: dict[str, float],
    param_counts: dict[str, int],
) -> None:
    """Save self-describing model checkpoint."""
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "epoch": epoch,
            "metrics": metrics,
            "param_counts": param_counts,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    cfg = load_resolved_config(args)
    train_cfg = cfg["train"]
    loss_cfg = cfg["loss"]

    set_seed(train_cfg["seed"])
    device = resolve_device(args.device)

    run_name = cfg["name"] + ("_smoke" if args.smoke else "")
    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "runs" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_DIR
    train_loader, test_loader = get_cifar10_dataloaders(
        data_dir=data_dir,
        batch_size=train_cfg["batch_size"],
        num_workers=train_cfg["num_workers"],
        horizontal_flip=train_cfg["horizontal_flip"],
        download=True,
        pin_memory=(device.type == "cuda"),
    )

    model = ConvVAE.from_config(cfg["model"]).to(device)
    param_counts = model.count_parameters()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )
    epochs = train_cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=train_cfg["min_lr"]
    )

    _, amp_dtype = get_amp_context(device, args.amp)
    scaler = torch.amp.GradScaler("cuda") if (args.amp and amp_dtype == torch.float16) else None

    fixed_batch, _ = next(iter(test_loader))
    fixed_images = fixed_batch[:8].clone()

    latent_h = 32 // model.downsample_factor
    gen = torch.Generator().manual_seed(train_cfg["seed"])
    fixed_z = torch.randn(16, model.latent_channels, latent_h, latent_h, generator=gen)

    target_kl_weight = float(loss_cfg["kl_weight"])
    kl_warmup_epochs = int(loss_cfg["kl_warmup_epochs"])
    max_train_batches = train_cfg.get("max_train_batches")
    max_val_batches = train_cfg.get("max_val_batches")

    print(
        f"[{run_name}] device={device} params={param_counts['total']:,} "
        f"(enc={param_counts['encoder']:,}, dec={param_counts['decoder']:,}) "
        f"latent=({model.latent_channels}, {latent_h}, {latent_h}) epochs={epochs}"
    )

    history: list[dict[str, float]] = []
    best_val_total = float("inf")
    best_epoch = 0
    total_start = time.perf_counter()

    csv_path = output_dir / "history.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        if kl_warmup_epochs > 0:
            kl_weight_eff = target_kl_weight * min(1.0, epoch / kl_warmup_epochs)
        else:
            kl_weight_eff = target_kl_weight

        cur_lr = optimizer.param_groups[0]["lr"]
        train_m = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            kl_weight_eff=kl_weight_eff,
            grad_clip=train_cfg["grad_clip"],
            use_amp=args.amp,
            scaler=scaler,
            max_batches=max_train_batches,
        )
        val_m = evaluate_one_epoch(
            model=model,
            loader=test_loader,
            device=device,
            target_kl_weight=target_kl_weight,
            use_amp=args.amp,
            max_batches=max_val_batches,
        )
        scheduler.step()
        ep_sec = time.perf_counter() - ep_start

        row = {
            "epoch": epoch,
            "lr": cur_lr,
            "kl_weight_eff": kl_weight_eff,
            "train_total": train_m["total"],
            "train_recon": train_m["recon"],
            "train_kl": train_m["kl"],
            "train_mse_px": train_m["mse_px"],
            "train_kl_dim": train_m["kl_dim"],
            "val_total": val_m["total"],
            "val_recon": val_m["recon"],
            "val_kl": val_m["kl"],
            "val_mse_px": val_m["mse_px"],
            "val_kl_dim": val_m["kl_dim"],
            "epoch_sec": ep_sec,
        }
        history.append(row)

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writerow(row)

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | lr={cur_lr:.2e} kl_w={kl_weight_eff:.2e} | "
            f"train(mse_px={train_m['mse_px']:.4f}, kl_dim={train_m['kl_dim']:.3f}) | "
            f"val(total={val_m['total']:.2f}, mse_px={val_m['mse_px']:.4f}, kl_dim={val_m['kl_dim']:.3f}) | "
            f"{ep_sec:.1f}s"
        )

        save_checkpoint(output_dir / "last.pt", model, cfg, epoch, row, param_counts)
        if val_m["total"] < best_val_total:
            best_val_total = val_m["total"]
            best_epoch = epoch
            save_checkpoint(output_dir / "best.pt", model, cfg, epoch, row, param_counts)

        if epoch % train_cfg["sample_every"] == 0 or epoch == epochs:
            save_epoch_visuals(model, fixed_images, fixed_z, output_dir, epoch, device)

    total_time_sec = time.perf_counter() - total_start
    save_loss_curve(history, output_dir, title=f"{run_name} (kl_weight={target_kl_weight})")

    meta = {
        "name": run_name,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "amp": bool(args.amp and device.type == "cuda"),
        "smoke": bool(args.smoke),
        "param_counts": param_counts,
        "latent_shape": [model.latent_channels, latent_h, latent_h],
        "best_epoch": best_epoch,
        "best_val_total": best_val_total,
        "total_time_sec": total_time_sec,
        "config": cfg,
    }
    with open(output_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[{run_name}] Done in {total_time_sec:.2f}s. Best epoch={best_epoch}, val_total={best_val_total:.2f}")


if __name__ == "__main__":
    main()
