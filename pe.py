from __future__ import annotations

import math

import torch

def build_rope_cache(seq_len: int,
                     d_head: int,
                     device: torch.device | str = "cpu",
                     base: float = 10000.0,
                     dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    if d_head % 2 != 0:
        raise ValueError(f"RoPE requires an even d_head, got {d_head}")
    half = d_head // 2
    theta = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=dtype) / half))
    positions = torch.arange(seq_len, device=device, dtype=dtype)
    freqs = torch.outer(positions, theta)
    return freqs.cos(), freqs.sin()

def apply_rope(x: torch.Tensor,
               cos: torch.Tensor,
               sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]

    L = x.shape[-2]
    cos_b = cos[:L]
    sin_b = sin[:L]
    while cos_b.ndim < x1.ndim:
        cos_b = cos_b.unsqueeze(0)
        sin_b = sin_b.unsqueeze(0)

    y1 = x1 * cos_b - x2 * sin_b
    y2 = x1 * sin_b + x2 * cos_b

    y = torch.stack((y1, y2), dim=-1).flatten(-2)
    return y.to(x.dtype)
