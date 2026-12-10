from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_psnr(
    img_true: torch.Tensor,
    img_pred: torch.Tensor,
    data_range: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute per-image PSNR in dB for BCHW tensors in [0, data_range]."""
    img_true = img_true.float()
    img_pred = img_pred.float()
    mse = ((img_true - img_pred) ** 2).mean(dim=(1, 2, 3))
    return 10.0 * torch.log10((data_range ** 2) / (mse + eps))


def _gaussian_window(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a normalized 2D Gaussian convolution kernel for grouped SSIM."""
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    gauss_1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    gauss_1d = gauss_1d / gauss_1d.sum()
    window_2d = torch.outer(gauss_1d, gauss_1d)
    window = window_2d.view(1, 1, window_size, window_size).expand(channels, 1, -1, -1).contiguous()
    return window


def compute_ssim(
    img_true: torch.Tensor,
    img_pred: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Compute per-image SSIM for BCHW tensors in [0, data_range]."""
    img_true = img_true.float()
    img_pred = img_pred.float()
    channels = img_true.shape[1]
    pad = window_size // 2
    window = _gaussian_window(window_size, sigma, channels, img_true.device, img_true.dtype)

    mu1 = F.conv2d(img_true, window, padding=pad, groups=channels)
    mu2 = F.conv2d(img_pred, window, padding=pad, groups=channels)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (F.conv2d(img_true * img_true, window, padding=pad, groups=channels) - mu1_sq).clamp(min=0.0)
    sigma2_sq = (F.conv2d(img_pred * img_pred, window, padding=pad, groups=channels) - mu2_sq).clamp(min=0.0)
    sigma12 = F.conv2d(img_true * img_pred, window, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / den
    return ssim_map.mean(dim=(1, 2, 3))
