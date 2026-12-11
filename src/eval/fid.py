from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.models import Inception_V3_Weights, inception_v3

from src.data.cifar10 import DEFAULT_DATA_DIR


def compute_feature_stats(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute sample mean (D,) and covariance (D, D) in float64."""
    feats = np.asarray(features, dtype=np.float64)
    if feats.ndim != 2:
        raise ValueError(f"Expected 2D feature array (N, D), got shape {feats.shape}")
    mu = np.mean(feats, axis=0)
    sigma = np.cov(feats, rowvar=False)
    return mu, sigma


def frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Frechet Inception Distance purely in NumPy float64 via symmetric eigendecomposition."""
    mu1_f = np.asarray(mu1, dtype=np.float64)
    mu2_f = np.asarray(mu2, dtype=np.float64)
    s1 = np.asarray(sigma1, dtype=np.float64)
    s2 = np.asarray(sigma2, dtype=np.float64)

    s1 = 0.5 * (s1 + s1.T)
    s2 = 0.5 * (s2 + s2.T)

    if eps > 0.0:
        eye = np.eye(s1.shape[0], dtype=np.float64)
        s1_reg = s1 + eps * eye
        s2_reg = s2 + eps * eye
    else:
        s1_reg = s1
        s2_reg = s2

    vals1, vecs1 = np.linalg.eigh(s1_reg)
    vals1 = np.maximum(vals1, 0.0)
    sqrt_s1 = (vecs1 * np.sqrt(vals1)) @ vecs1.T

    m = sqrt_s1 @ s2_reg @ sqrt_s1
    m = 0.5 * (m + m.T)
    vals_m = np.maximum(np.linalg.eigvalsh(m), 0.0)
    tr_covmean = float(np.sum(np.sqrt(vals_m)))

    diff = mu1_f - mu2_f
    fid = float(diff @ diff + np.trace(s1_reg) + np.trace(s2_reg) - 2.0 * tr_covmean)
    return max(0.0, fid)


class InceptionFeatureExtractor(nn.Module):
    """Frozen Inception-v3 2048-D pool3 feature extractor for [0, 1] RGB images."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        if pretrained:
            self.net = inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
        else:
            self.net = inception_v3(weights=None, aux_logits=False, init_weights=False)

        self.net.fc = nn.Identity()
        self.net.eval()
        for param in self.net.parameters():
            param.requires_grad_(False)

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    @torch.no_grad()
    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        x = x_01.float()
        if x.shape[-2:] != (299, 299):
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        out = self.net(x)
        if hasattr(out, "logits"):
            out = out.logits
        return out.float()


@torch.no_grad()
def get_or_compute_cifar10_real_stats(
    extractor: InceptionFeatureExtractor,
    data_dir: str | Path | None = None,
    cache_path: str | Path | None = None,
    batch_size: int = 128,
    num_workers: int = 2,
    device: torch.device = torch.device("cpu"),
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Load cached CIFAR-10 test-set Inception stats or compute and optionally cache them."""
    cache_file = Path(cache_path) if cache_path is not None else None
    if cache_file is not None and cache_file.exists() and max_samples is None:
        data = np.load(cache_file)
        return data["mu"], data["sigma"], int(data["num_images"])

    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    dataset: Dataset[Any] = datasets.CIFAR10(
        root=str(root),
        train=False,
        transform=transforms.ToTensor(),
        download=True,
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

    extractor.eval()
    feats_list: list[np.ndarray] = []
    for imgs_01, _ in loader:
        imgs_01 = imgs_01.to(device, non_blocking=(device.type == "cuda"))
        feats = extractor(imgs_01)
        feats_list.append(feats.cpu().numpy())

    all_feats = np.concatenate(feats_list, axis=0)
    mu, sigma = compute_feature_stats(all_feats)
    num_images = int(all_feats.shape[0])

    if cache_file is not None and max_samples is None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, mu=mu, sigma=sigma, num_images=np.array(num_images, dtype=np.int64))

    return mu, sigma, num_images
