from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn


class EMA:
    """Exponential Moving Average (EMA) wrapper for stabilizing diffusion model sampling."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        warmup: bool = True,
    ) -> None:
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0

        self.ema_model = copy.deepcopy(model).eval()
        for param in self.ema_model.parameters():
            param.requires_grad_(False)

    def current_decay(self) -> float:
        """Compute current decay rate, optionally warmed up from early steps."""
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        """Update shadow EMA weights and buffers from the active training model."""
        self.num_updates += 1
        d = self.current_decay()

        for ema_param, param in zip(self.ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(d).add_(param.data, alpha=1.0 - d)

        for ema_buf, buf in zip(self.ema_model.buffers(), model.buffers()):
            ema_buf.copy_(buf)

        return d

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "ema_model": self.ema_model.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.warmup = bool(state["warmup"])
        self.num_updates = int(state["num_updates"])
        self.ema_model.load_state_dict(state["ema_model"])
