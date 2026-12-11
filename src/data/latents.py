from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from src.data.cifar10 import DEFAULT_DATA_DIR
from src.models.vae import ConvVAE


def load_frozen_vae(ckpt_path: str | Path, device: torch.device) -> tuple[ConvVAE, dict[str, Any]]:
    """Load a trained ConvVAE checkpoint in eval mode with all parameters frozen."""
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = ConvVAE.from_config(cfg["model"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, ckpt


def decode_scaled_latents(vae: ConvVAE, z_scaled: torch.Tensor, scale_factor: float) -> torch.Tensor:
    """Inverse-scale diffusion latents back to VAE scale and decode to [-1, 1] RGB."""
    z = z_scaled / float(scale_factor)
    return vae.decode(z)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def encode_cifar10_train_latents(
    vae: ConvVAE,
    vae_ckpt_path: str | Path,
    output_path: str | Path,
    data_dir: str | Path | None = None,
    batch_size: int = 256,
    num_workers: int = 2,
    device: torch.device = torch.device("cpu"),
    amp: bool = False,
    seed: int = 42,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Encode CIFAR-10 training images (original and horizontally flipped) into a float16 latent cache."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    dataset: Dataset[Any] = datasets.CIFAR10(
        root=str(root), train=True, transform=transform, download=True
    )
    if max_samples is not None:
        dataset = Subset(dataset, range(min(max_samples, len(dataset))))

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    vae.eval()
    use_amp = bool(amp and device.type == "cuda")

    mu_orig_list: list[torch.Tensor] = []
    logvar_orig_list: list[torch.Tensor] = []
    mu_flip_list: list[torch.Tensor] = []
    logvar_flip_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []

    _sync_if_cuda(device)
    t_start = time.perf_counter()

    for images, labels in loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        images_flip = torch.flip(images, dims=[3])

        with torch.amp.autocast("cuda", enabled=use_amp):
            mu_o, logvar_o = vae.encode(images)
            mu_f, logvar_f = vae.encode(images_flip)

        mu_orig_list.append(mu_o.detach().to(device="cpu", dtype=torch.float16))
        logvar_orig_list.append(logvar_o.detach().to(device="cpu", dtype=torch.float16))
        mu_flip_list.append(mu_f.detach().to(device="cpu", dtype=torch.float16))
        logvar_flip_list.append(logvar_f.detach().to(device="cpu", dtype=torch.float16))
        labels_list.append(labels.to(device="cpu", dtype=torch.long))

    _sync_if_cuda(device)
    encode_time_seconds = time.perf_counter() - t_start

    mu_orig = torch.cat(mu_orig_list, dim=0)
    logvar_orig = torch.cat(logvar_orig_list, dim=0)
    mu_flip = torch.cat(mu_flip_list, dim=0)
    logvar_flip = torch.cat(logvar_flip_list, dim=0)
    labels_all = torch.cat(labels_list, dim=0)

    # Estimate training-set latent statistics and scale_factor in float32.
    mu_f32 = mu_orig.float()
    std_post = torch.exp(0.5 * logvar_orig.float())
    gen = torch.Generator().manual_seed(seed)
    eps = torch.randn(mu_f32.shape, generator=gen, dtype=torch.float32)
    z_sample = mu_f32 + std_post * eps

    z_std = float(z_sample.std(unbiased=False).item())
    scale_factor = float(1.0 / z_std)
    scaled_z_std = float((z_sample * scale_factor).std(unbiased=False).item())

    meta: dict[str, Any] = {
        "vae_ckpt": str(vae_ckpt_path),
        "device": str(device),
        "amp": use_amp,
        "num_samples": int(mu_orig.shape[0]),
        "latent_shape": [int(d) for d in mu_orig.shape[1:]],
        "posterior_mode": "sample",
        "seed": int(seed),
        "encode_time_seconds": float(encode_time_seconds),
        "mu_mean": float(mu_f32.mean().item()),
        "mu_std": float(mu_f32.std(unbiased=False).item()),
        "sigma_mean": float(std_post.mean().item()),
        "z_mean": float(z_sample.mean().item()),
        "z_std": z_std,
        "scale_factor": scale_factor,
        "scaled_z_std": scaled_z_std,
    }

    cache_payload: dict[str, Any] = {
        "mu_orig": mu_orig,
        "logvar_orig": logvar_orig,
        "mu_flip": mu_flip,
        "logvar_flip": logvar_flip,
        "labels": labels_all,
        **meta,
    }
    torch.save(cache_payload, out_path)

    meta_path = out_path.with_name(f"{out_path.stem}_meta.json")
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return meta


class LatentDataset(Dataset[tuple[torch.Tensor, int]]):
    """Dataset serving scaled VAE latents with optional per-access horizontal flip and posterior sampling."""

    def __init__(
        self,
        cache_path: str | Path,
        horizontal_flip: bool = True,
        posterior_mode: str = "sample",
        scale_factor: float | None = None,
    ) -> None:
        if posterior_mode not in ("sample", "mean"):
            raise ValueError(f"Unsupported posterior_mode: {posterior_mode!r}")

        cache = torch.load(Path(cache_path), map_location="cpu", weights_only=False)
        self.mu_orig: torch.Tensor = cache["mu_orig"]
        self.logvar_orig: torch.Tensor = cache["logvar_orig"]
        self.mu_flip: torch.Tensor = cache["mu_flip"]
        self.logvar_flip: torch.Tensor = cache["logvar_flip"]
        self.labels: torch.Tensor = cache["labels"]
        self.scale_factor: float = (
            float(scale_factor) if scale_factor is not None else float(cache["scale_factor"])
        )
        self.horizontal_flip = horizontal_flip
        self.posterior_mode = posterior_mode
        self.latent_shape: list[int] = list(cache["latent_shape"])

    def __len__(self) -> int:
        return int(self.mu_orig.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self.horizontal_flip and torch.rand(()).item() < 0.5:
            mu = self.mu_flip[idx].float()
            logvar = self.logvar_flip[idx].float()
        else:
            mu = self.mu_orig[idx].float()
            logvar = self.logvar_orig[idx].float()

        if self.posterior_mode == "sample":
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(mu)
        else:
            z = mu

        return z * self.scale_factor, int(self.labels[idx].item())
