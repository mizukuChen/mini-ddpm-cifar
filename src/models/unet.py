from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.vae import Downsample, Upsample, group_norm


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for integer diffusion timesteps."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        emb_scale = math.log(10000.0) / max(half_dim - 1, 1)
        freqs = torch.exp(
            torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb_scale
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class TimeResBlock(nn.Module):
    """Pre-activation ResBlock with GroupNorm, SiLU, and additive condition injection."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = group_norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, out_ch),
        )
        self.norm2 = group_norm(out_ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.cond_proj(cond_emb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """Lightweight multi-head 2D self-attention residual block."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = group_norm(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
        k = k.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
        v = v.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)

        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(2, 3).contiguous().view(b, c, h, w)
        return x + self.proj(attn)


class _ResAttnBlock(nn.Module):
    """Container pairing a TimeResBlock with an optional SelfAttention2d."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int,
        dropout: float = 0.0,
        use_attn: bool = False,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.res = TimeResBlock(in_ch, out_ch, cond_dim=cond_dim, dropout=dropout)
        self.attn = SelfAttention2d(out_ch, num_heads=num_heads) if use_attn else nn.Identity()

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        h = self.res(x, cond_emb)
        return self.attn(h)


class UNet(nn.Module):
    """Configurable DDPM U-Net supporting pixel (32x32) and latent (16x16 / 8x8) inputs plus optional CFG."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        image_size: int = 32,
        base_ch: int = 64,
        ch_mult: Sequence[int] = (1, 2, 2, 3),
        num_res_blocks: int = 2,
        attn_resolutions: Sequence[int] = (8, 4),
        num_heads: int = 4,
        dropout: float = 0.0,
        time_dim: int | None = None,
        num_classes: int | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.image_size = image_size
        self.base_ch = base_ch
        self.ch_mult = tuple(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_resolutions = set(attn_resolutions)
        self.num_heads = num_heads
        self.dropout = dropout
        self.time_dim = time_dim if time_dim is not None else base_ch * 4
        self.num_classes = num_classes
        self.null_class_id = num_classes

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base_ch),
            nn.Linear(base_ch, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )

        if num_classes is not None:
            self.class_emb: nn.Embedding | None = nn.Embedding(num_classes + 1, self.time_dim)
            self.class_proj: nn.Linear | None = nn.Linear(self.time_dim, self.time_dim)
        else:
            self.class_emb = None
            self.class_proj = None

        self.conv_in = nn.Conv2d(in_channels, base_ch, kernel_size=3, padding=1)

        # Encoder
        self.down_blocks = nn.ModuleList()
        skip_channels: list[int] = [base_ch]
        cur_ch = base_ch
        cur_res = image_size

        for i, mult in enumerate(self.ch_mult):
            out_ch = base_ch * mult
            for _ in range(num_res_blocks):
                self.down_blocks.append(
                    _ResAttnBlock(
                        cur_ch,
                        out_ch,
                        cond_dim=self.time_dim,
                        dropout=dropout,
                        use_attn=(cur_res in self.attn_resolutions),
                        num_heads=num_heads,
                    )
                )
                cur_ch = out_ch
                skip_channels.append(cur_ch)
            if i < len(self.ch_mult) - 1:
                self.down_blocks.append(Downsample(cur_ch))
                skip_channels.append(cur_ch)
                cur_res //= 2

        # Bottleneck
        self.mid_block1 = TimeResBlock(cur_ch, cur_ch, cond_dim=self.time_dim, dropout=dropout)
        self.mid_attn = SelfAttention2d(cur_ch, num_heads=num_heads)
        self.mid_block2 = TimeResBlock(cur_ch, cur_ch, cond_dim=self.time_dim, dropout=dropout)

        # Decoder
        self.up_blocks = nn.ModuleList()
        for i, mult in enumerate(reversed(self.ch_mult)):
            out_ch = base_ch * mult
            for _ in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                self.up_blocks.append(
                    _ResAttnBlock(
                        cur_ch + skip_ch,
                        out_ch,
                        cond_dim=self.time_dim,
                        dropout=dropout,
                        use_attn=(cur_res in self.attn_resolutions),
                        num_heads=num_heads,
                    )
                )
                cur_ch = out_ch
            if i < len(self.ch_mult) - 1:
                self.up_blocks.append(Upsample(cur_ch))
                cur_res *= 2

        if skip_channels:
            raise RuntimeError(f"Unconsumed skip channels remaining: {skip_channels}")

        self.out_norm = group_norm(cur_ch)
        self.out_conv = nn.Conv2d(cur_ch, out_channels, kernel_size=3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cond = self.time_mlp(t)
        if self.num_classes is not None:
            if y is None:
                raise ValueError("Class labels `y` must be provided when num_classes is set.")
            if y.dim() != 1 or y.shape[0] != x.shape[0]:
                raise ValueError(f"Expected labels y of shape ({x.shape[0]},), got {tuple(y.shape)}")
            y_long = y.long()
            if not ((y_long >= 0).all() and (y_long <= self.num_classes).all()):
                raise ValueError(
                    f"Class labels y must be in [0, {self.num_classes}], "
                    f"got [{int(y_long.min().item())}, {int(y_long.max().item())}]"
                )
            assert self.class_emb is not None and self.class_proj is not None
            cond = cond + self.class_proj(self.class_emb(y_long))

        h = self.conv_in(x)
        hs: list[torch.Tensor] = [h]

        for module in self.down_blocks:
            if isinstance(module, _ResAttnBlock):
                h = module(h, cond)
            else:
                h = module(h)
            hs.append(h)

        h = self.mid_block1(h, cond)
        h = self.mid_attn(h)
        h = self.mid_block2(h, cond)

        for module in self.up_blocks:
            if isinstance(module, _ResAttnBlock):
                h = torch.cat([h, hs.pop()], dim=1)
                h = module(h, cond)
            else:
                h = module(h)

        return self.out_conv(F.silu(self.out_norm(h)))

    def count_parameters(self) -> int:
        """Return total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "UNet":
        """Instantiate UNet from a model config dictionary."""
        return cls(
            in_channels=cfg.get("in_channels", 3),
            out_channels=cfg.get("out_channels", cfg.get("in_channels", 3)),
            image_size=cfg.get("image_size", 32),
            base_ch=cfg.get("base_ch", 64),
            ch_mult=cfg.get("ch_mult", (1, 2, 2, 3)),
            num_res_blocks=cfg.get("num_res_blocks", 2),
            attn_resolutions=cfg.get("attn_resolutions", (8, 4)),
            num_heads=cfg.get("num_heads", 4),
            dropout=cfg.get("dropout", 0.0),
            time_dim=cfg.get("time_dim", None),
            num_classes=cfg.get("num_classes", None),
        )
