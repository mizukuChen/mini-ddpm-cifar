from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_norm(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    """Create a GroupNorm layer using the largest valid group count <= max_groups."""
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return nn.GroupNorm(num_groups=groups, num_channels=channels, eps=1e-6, affine=True)
    return nn.GroupNorm(num_groups=1, num_channels=channels, eps=1e-6, affine=True)


class ResBlock(nn.Module):
    """Pure-convolutional residual block with GroupNorm and SiLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.norm1 = group_norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = group_norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Downsample(nn.Module):
    """2x spatial downsampling via stride-2 3x3 convolution."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """2x spatial upsampling via nearest-neighbor interpolation followed by 3x3 conv."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class Encoder(nn.Module):
    """Convolutional VAE encoder mapping images to Gaussian posterior (mu, logvar)."""

    def __init__(
        self,
        in_channels: int = 3,
        base_ch: int = 64,
        ch_mult: Sequence[int] = (1, 2),
        num_res_blocks: int = 2,
        latent_channels: int = 4,
    ) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, base_ch, kernel_size=3, padding=1)

        stages: list[nn.Module] = []
        cur_ch = base_ch
        for i, mult in enumerate(ch_mult):
            out_ch = base_ch * mult
            for _ in range(num_res_blocks):
                stages.append(ResBlock(cur_ch, out_ch))
                cur_ch = out_ch
            if i < len(ch_mult) - 1:
                stages.append(Downsample(cur_ch))
        self.down_stages = nn.ModuleList(stages)

        self.mid = nn.Sequential(
            ResBlock(cur_ch, cur_ch),
            ResBlock(cur_ch, cur_ch),
        )
        self.norm_out = group_norm(cur_ch)
        self.conv_out = nn.Conv2d(cur_ch, 2 * latent_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv_in(x)
        for layer in self.down_stages:
            h = layer(h)
        h = self.mid(h)
        h = self.conv_out(F.silu(self.norm_out(h)))
        mu, logvar = torch.chunk(h, 2, dim=1)
        logvar = torch.clamp(logvar, min=-30.0, max=20.0)
        return mu, logvar


class Decoder(nn.Module):
    """Symmetric convolutional VAE decoder with linear RGB output (no Tanh)."""

    def __init__(
        self,
        out_channels: int = 3,
        base_ch: int = 64,
        ch_mult: Sequence[int] = (1, 2),
        num_res_blocks: int = 2,
        latent_channels: int = 4,
    ) -> None:
        super().__init__()
        cur_ch = base_ch * ch_mult[-1]
        self.conv_in = nn.Conv2d(latent_channels, cur_ch, kernel_size=3, padding=1)
        self.mid = nn.Sequential(
            ResBlock(cur_ch, cur_ch),
            ResBlock(cur_ch, cur_ch),
        )

        stages: list[nn.Module] = []
        for i, mult in enumerate(reversed(ch_mult)):
            out_ch = base_ch * mult
            for _ in range(num_res_blocks):
                stages.append(ResBlock(cur_ch, out_ch))
                cur_ch = out_ch
            if i < len(ch_mult) - 1:
                stages.append(Upsample(cur_ch))
        self.up_stages = nn.ModuleList(stages)

        self.norm_out = group_norm(cur_ch)
        self.conv_out = nn.Conv2d(cur_ch, out_channels, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        h = self.mid(h)
        for layer in self.up_stages:
            h = layer(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class ConvVAE(nn.Module):
    """Pure-convolutional Variational Autoencoder configurable for f=2 or f=4 latents."""

    def __init__(
        self,
        in_channels: int = 3,
        base_ch: int = 64,
        ch_mult: Sequence[int] = (1, 2),
        num_res_blocks: int = 2,
        latent_channels: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_ch = base_ch
        self.ch_mult = tuple(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.latent_channels = latent_channels
        self.downsample_factor = 2 ** (len(self.ch_mult) - 1)

        self.encoder = Encoder(
            in_channels=in_channels,
            base_ch=base_ch,
            ch_mult=self.ch_mult,
            num_res_blocks=num_res_blocks,
            latent_channels=latent_channels,
        )
        self.decoder = Decoder(
            out_channels=in_channels,
            base_ch=base_ch,
            ch_mult=self.ch_mult,
            num_res_blocks=num_res_blocks,
            latent_channels=latent_channels,
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input images into posterior mean and clamped log-variance."""
        return self.encoder(x)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z = mu + sigma * eps using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent tensors back to image space."""
        return self.decoder(z)

    def forward(
        self, x: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode, sample (or take mu when deterministic=True), and decode."""
        mu, logvar = self.encode(x)
        z = mu if deterministic else self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar, z

    def count_parameters(self) -> dict[str, int]:
        """Return trainable parameter counts for total, encoder, and decoder."""
        enc_params = sum(p.numel() for p in self.encoder.parameters())
        dec_params = sum(p.numel() for p in self.decoder.parameters())
        return {
            "total": enc_params + dec_params,
            "encoder": enc_params,
            "decoder": dec_params,
        }

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "ConvVAE":
        """Instantiate ConvVAE from a model config dictionary."""
        return cls(
            in_channels=cfg.get("in_channels", 3),
            base_ch=cfg.get("base_ch", 64),
            ch_mult=cfg.get("ch_mult", (1, 2)),
            num_res_blocks=cfg.get("num_res_blocks", 2),
            latent_channels=cfg.get("latent_channels", 4),
        )


def vae_loss(
    x: torch.Tensor,
    x_recon: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_weight: float = 1e-3,
) -> dict[str, torch.Tensor]:
    """Compute VAE loss with per-sample spatial/channel sum and batch mean (Option A)."""
    recon_loss = ((x_recon - x) ** 2).sum(dim=(1, 2, 3)).mean()
    kl_loss = (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())).sum(dim=(1, 2, 3)).mean()
    total_loss = recon_loss + kl_weight * kl_loss

    recon_mse_per_pixel = ((x_recon - x) ** 2).mean()
    latent_dims = mu.shape[1] * mu.shape[2] * mu.shape[3]
    kl_per_dim = kl_loss / latent_dims

    return {
        "total_loss": total_loss,
        "recon_loss": recon_loss,
        "kl_loss": kl_loss,
        "recon_mse_per_pixel": recon_mse_per_pixel,
        "kl_per_dim": kl_per_dim,
    }
