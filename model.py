from __future__ import annotations

import math

import torch

import torch.nn as nn

import torch.nn.functional as F

from transformers import logging as _hf_logging

_hf_logging.set_verbosity_error()

from pe import apply_rope, build_rope_cache

def ordinal_loss(logits: torch.Tensor,
                 targets: torch.Tensor,
                 threshold_weights: torch.Tensor | None = None,
                 mask: torch.Tensor | None = None,
                 reduction: str = "mean") -> torch.Tensor:
    per = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if threshold_weights is not None:
        per = per * threshold_weights.to(dtype=per.dtype, device=per.device)
    per = per.sum(dim=-1)
    if mask is not None:
        if mask.ndim < per.ndim:
            mask = mask.view(*mask.shape, *([1] * (per.ndim - mask.ndim)))
        per = per * mask
        if reduction == "mean":
            return per.sum() / mask.sum().clamp(min=1)
        if reduction == "sum":
            return per.sum()
        return per
    if reduction == "mean":
        return per.mean()
    if reduction == "sum":
        return per.sum()
    return per

def inverse_frequency_threshold_weights(
    train_targets: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    t = train_targets.reshape(-1, train_targets.shape[-1]).float()
    pos_freq = t.mean(dim=0)
    w = 1.0 / (pos_freq + eps)
    return w / w.sum().clamp(min=eps)

def ordinal_to_class_probs(logits: torch.Tensor) -> torch.Tensor:
    q = torch.sigmoid(logits)
    K_minus_1 = q.size(-1)
    K = K_minus_1 + 1
    q_pad = torch.cat(
        [torch.ones_like(q[..., :1]), q, torch.zeros_like(q[..., :1])],
        dim=-1,
    )
    probs = q_pad[..., :-1] - q_pad[..., 1:]
    return probs.clamp(min=0.0)

class RoPEAttention(nn.Module):

    def __init__(self, hidden: int, heads: int, dropout: float = 0.1,
                 gated: bool = False):
        super().__init__()
        if hidden % heads != 0:
            raise ValueError(f"hidden={hidden} not divisible by heads={heads}")
        self.heads = heads
        self.d_head = hidden // heads
        if self.d_head % 2 != 0:
            raise ValueError(f"RoPE needs an even head dim, got {self.d_head}")
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(hidden, hidden)
        self.v_proj = nn.Linear(hidden, hidden)
        self.o_proj = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.gated = bool(gated)
        if self.gated:
            self.g_proj = nn.Linear(hidden, hidden)

    def forward(self, query, key, value, key_padding_mask=None,
                need_attn: bool = False):
        B, Sq, H = query.shape
        Sk = key.shape[1]
        dh = self.d_head
        def split(t, S):
            return t.view(B, S, self.heads, dh).transpose(1, 2)
        q = split(self.q_proj(query), Sq)
        k = split(self.k_proj(key), Sk)
        v = split(self.v_proj(value), Sk)
        cos_q, sin_q = build_rope_cache(Sq, dh, device=q.device, dtype=q.dtype)
        cos_k, sin_k = build_rope_cache(Sk, dh, device=k.device, dtype=k.dtype)
        q = apply_rope(q, cos_q, sin_q)
        k = apply_rope(k, cos_k, sin_k)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, Sq, H)
        if self.gated:
            out = out * torch.sigmoid(self.g_proj(query))
        out = self.o_proj(out)
        attn_full = attn if need_attn else None
        return out, attn_full

class DecoderBlock(nn.Module):

    def __init__(self, hidden: int, heads: int, ffn_factor: int,
                 dropout: float = 0.1, cross: bool = True,
                 gated_attention: bool = False):
        super().__init__()
        self.norm_self = nn.LayerNorm(hidden)
        self.self_attn = RoPEAttention(hidden, heads, dropout=dropout,
                                       gated=gated_attention)
        self.cross = cross
        if cross:
            self.norm_cross = nn.LayerNorm(hidden)
            self.cross_attn = RoPEAttention(hidden, heads, dropout=dropout,
                                            gated=gated_attention)
        self.norm_ffn = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * ffn_factor),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * ffn_factor, hidden),
            nn.Dropout(dropout),
        )

    def forward(self, x, x_kpm, memory=None, memory_kpm=None,
                need_self: bool = False, need_cross: bool = False):
        h = self.norm_self(x)
        sa, self_full = self.self_attn(h, h, h, key_padding_mask=x_kpm,
                                       need_attn=need_self)
        x = x + sa
        cross_full = None
        if self.cross:
            h = self.norm_cross(x)
            ca, cross_full = self.cross_attn(h, memory, memory,
                                             key_padding_mask=memory_kpm,
                                             need_attn=need_cross)
            x = x + ca
        x = x + self.ffn(self.norm_ffn(x))
        return x, self_full, cross_full
