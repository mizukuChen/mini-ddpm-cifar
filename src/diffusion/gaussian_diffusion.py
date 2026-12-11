from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable: Any, **_: Any) -> Any:
        return iterable


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple[int, ...]) -> torch.Tensor:
    """Gather values from 1D buffer `a` at indices `t` (B,) and reshape for broadcasting."""
    batch_size = t.shape[0]
    out = a.gather(0, t)
    return out.view(batch_size, *((1,) * (len(x_shape) - 1)))


def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Nichol & Dhariwal cosine noise schedule returning float32 betas."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, min=1e-5, max=0.999).float()


class GaussianDiffusion(nn.Module):
    """Unified DDPM training and DDIM sampling for unconditional and CFG models."""

    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: str = "linear",
    ) -> None:
        super().__init__()
        self.timesteps = int(timesteps)
        self.schedule = schedule

        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, self.timesteps, dtype=torch.float32)
        elif schedule == "cosine":
            betas = _cosine_beta_schedule(self.timesteps)
        else:
            raise ValueError(f"Unsupported noise schedule: {schedule!r}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", sqrt_alphas_cumprod)
        self.register_buffer("sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod)
        self.register_buffer("sqrt_recip_alphas", sqrt_recip_alphas)
        self.register_buffer("posterior_variance", posterior_variance)

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample x_t ~ q(x_t | x_0) = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps."""
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_alpha_bar_t = extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alpha_bar_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise

    @staticmethod
    def _call_model(
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None,
    ) -> torch.Tensor:
        if y is None:
            return model(x_t, t)
        return model(x_t, t, y)

    def p_losses(
        self,
        model: nn.Module,
        x_0: torch.Tensor,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        y: torch.Tensor | None = None,
        p_uncond: float = 0.0,
        null_class_id: int = 10,
    ) -> torch.Tensor:
        """Compute epsilon-prediction MSE loss for unconditional or class-conditional/CFG training."""
        if not (0.0 <= p_uncond <= 1.0):
            raise ValueError(f"p_uncond must be in [0.0, 1.0], got {p_uncond}")

        if t is None:
            t = torch.randint(0, self.timesteps, (x_0.shape[0],), device=x_0.device, dtype=torch.long)
        if noise is None:
            noise = torch.randn_like(x_0)

        y_in: torch.Tensor | None = None
        if y is not None:
            if p_uncond > 0.0:
                drop_mask = torch.rand(y.shape[0], device=y.device) < p_uncond
                y_in = torch.where(drop_mask, torch.full_like(y, null_class_id), y)
            else:
                y_in = y

        x_t = self.q_sample(x_0, t, noise=noise)
        pred_noise = self._call_model(model, x_t, t, y_in)
        return F.mse_loss(pred_noise, noise)

    def get_ddim_timesteps(self, num_steps: int, one_indexed: bool = False) -> list[int]:
        """Build descending DDIM timestep subsequence (0-indexed internally, 1-indexed for reporting)."""
        if not (1 <= num_steps <= self.timesteps):
            raise ValueError(f"num_steps must be in [1, {self.timesteps}], got {num_steps}")

        if num_steps == self.timesteps:
            seq_asc = list(range(self.timesteps))
        else:
            seq_asc = torch.linspace(0, self.timesteps - 1, num_steps).round().long().tolist()
        seq_desc = list(reversed(seq_asc))
        if one_indexed:
            return [t + 1 for t in seq_desc]
        return seq_desc

    @torch.no_grad()
    def _sample_ddim_batch(
        self,
        model: nn.Module,
        x: torch.Tensor,
        seq_desc: list[int],
        y: torch.Tensor | None = None,
        eta: float = 0.0,
        clip_x0: bool = False,
        amp: bool = False,
        show_progress: bool = False,
        cfg_scale: float = 1.0,
        null_class_id: int = 10,
    ) -> torch.Tensor:
        """Run DDIM denoising on one batch with float32 DDIM updates."""
        device = x.device
        batch_size = x.shape[0]
        use_amp = bool(amp and device.type == "cuda")

        y_null = torch.full_like(y, null_class_id) if (y is not None and cfg_scale != 1.0) else None
        prev_desc = seq_desc[1:] + [-1]
        pairs: Any = list(zip(seq_desc, prev_desc))
        if show_progress:
            desc = f"DDIM ({len(seq_desc)} steps)" if y is None else f"DDIM ({len(seq_desc)} steps, s={cfg_scale:g})"
            pairs = tqdm(pairs, total=len(pairs), desc=desc)

        x = x.float()
        for t_curr, t_prev in pairs:
            t_tensor = torch.full((batch_size,), t_curr, device=device, dtype=torch.long)

            with torch.amp.autocast("cuda", enabled=use_amp):
                if y is None:
                    pred_noise = self._call_model(model, x, t_tensor, None)
                elif cfg_scale == 0.0:
                    pred_noise = self._call_model(model, x, t_tensor, y_null)
                elif cfg_scale == 1.0:
                    pred_noise = self._call_model(model, x, t_tensor, y)
                else:
                    eps_uncond = self._call_model(model, x, t_tensor, y_null)
                    eps_cond = self._call_model(model, x, t_tensor, y)
                    pred_noise = eps_uncond + cfg_scale * (eps_cond - eps_uncond)

            pred_noise = pred_noise.float()
            alpha_bar_curr = self.alphas_cumprod[t_curr]
            alpha_bar_prev = (
                self.alphas_cumprod[t_prev]
                if t_prev >= 0
                else torch.tensor(1.0, device=device, dtype=alpha_bar_curr.dtype)
            )

            pred_x0 = (x - torch.sqrt(1.0 - alpha_bar_curr) * pred_noise) / torch.sqrt(alpha_bar_curr)
            if clip_x0:
                pred_x0 = pred_x0.clamp(-1.0, 1.0)

            if t_prev < 0:
                x = pred_x0
                continue

            sigma = eta * torch.sqrt(
                (1.0 - alpha_bar_prev)
                / (1.0 - alpha_bar_curr)
                * (1.0 - alpha_bar_curr / alpha_bar_prev)
            )
            dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma ** 2, min=0.0)) * pred_noise
            noise = torch.randn_like(x) if eta > 0.0 else 0.0
            x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma * noise

        return x

    @torch.no_grad()
    def sample_ddim(
        self,
        model: nn.Module,
        device: torch.device,
        num_samples: int | None = None,
        y: torch.Tensor | None = None,
        num_steps: int = 50,
        eta: float = 0.0,
        x_T: torch.Tensor | None = None,
        sample_shape: tuple[int, int, int] = (4, 8, 8),
        batch_size: int | None = None,
        clip_x0: bool = False,
        amp: bool = False,
        show_progress: bool = False,
        return_timesteps: bool = False,
        cfg_scale: float = 1.0,
        null_class_id: int = 10,
    ) -> torch.Tensor | tuple[torch.Tensor, list[int]]:
        """Sample images or latents via DDIM, optionally chunked by batch_size."""
        if y is not None and y.dim() != 1:
            raise ValueError(f"Expected 1D label tensor y, got shape {tuple(y.shape)}")

        if x_T is not None:
            total = int(x_T.shape[0])
            if y is not None and int(y.shape[0]) != total:
                raise ValueError(f"x_T batch size ({total}) must match y length ({y.shape[0]})")
            if num_samples is not None and num_samples != total:
                raise ValueError(f"num_samples ({num_samples}) must match x_T batch size ({total})")
            x_init = x_T
        elif y is not None:
            total = int(y.shape[0])
            if num_samples is not None and num_samples != total:
                raise ValueError(f"num_samples ({num_samples}) must match y length ({total})")
            x_init = torch.randn((total, *sample_shape), device=device, dtype=torch.float32)
        elif num_samples is not None:
            total = int(num_samples)
            x_init = torch.randn((total, *sample_shape), device=device, dtype=torch.float32)
        else:
            raise ValueError("Provide at least one of x_T, y, or num_samples.")

        seq_desc = self.get_ddim_timesteps(num_steps)

        if batch_size is None or batch_size >= total:
            samples = self._sample_ddim_batch(
                model=model,
                x=x_init.clone().to(device=device, dtype=torch.float32),
                seq_desc=seq_desc,
                y=y.to(device).long() if y is not None else None,
                eta=eta,
                clip_x0=clip_x0,
                amp=amp,
                show_progress=show_progress,
                cfg_scale=cfg_scale,
                null_class_id=null_class_id,
            )
        else:
            chunks: list[torch.Tensor] = []
            num_chunks = (total + batch_size - 1) // batch_size
            chunk_iter: Any = range(0, total, batch_size)
            if show_progress:
                desc = (
                    f"DDIM ({num_steps} steps, bs={batch_size})"
                    if y is None
                    else f"DDIM ({num_steps} steps, s={cfg_scale:g}, bs={batch_size})"
                )
                chunk_iter = tqdm(chunk_iter, total=num_chunks, desc=desc)

            for start in chunk_iter:
                end = min(start + batch_size, total)
                chunk_out = self._sample_ddim_batch(
                    model=model,
                    x=x_init[start:end].clone().to(device=device, dtype=torch.float32),
                    seq_desc=seq_desc,
                    y=y[start:end].to(device).long() if y is not None else None,
                    eta=eta,
                    clip_x0=clip_x0,
                    amp=amp,
                    show_progress=False,
                    cfg_scale=cfg_scale,
                    null_class_id=null_class_id,
                )
                chunks.append(chunk_out)
            samples = torch.cat(chunks, dim=0)

        if return_timesteps:
            return samples, [t + 1 for t in seq_desc]
        return samples
