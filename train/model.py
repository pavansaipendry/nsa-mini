"""A small GPT with a pluggable attention block, for NSA training validation.

The transformer is fixed (learned token + position embeddings, pre-LN blocks,
weight-tied head); only the attention module swaps, so any bits-per-char
difference is attributable to attention, not the rest of the net:

  * full   — dense causal GQA attention via SDPA (FlashAttention-2 backend on
             CUDA). The quality ceiling NSA is compared against.
  * gated   — `full` + a per-head input-dependent sigmoid gate on the attention
             output (the gated-attention baseline; mirrors the sibling project).
  * nsa     — the NSAttention module (compression + selection + window).

Positions are handled by the LM's learned positional embedding for all variants
(NSA itself adds none), keeping the comparison purely about token mixing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from nsa.module import NSAttention
from nsa.reference import NSAConfig


@dataclass
class LMConfig:
    attn: str = "nsa"               # "full" | "gated" | "nsa"
    vocab_size: int = 256
    block_size: int = 512
    n_layer: int = 6
    dim: int = 384
    n_heads: int = 6
    n_kv_heads: int = 2
    dropout: float = 0.0
    bias: bool = False
    # NSA-only knobs (ignored by full/gated)
    cmp_block: int = 32
    cmp_stride: int = 16
    sel_block: int = 64
    top_n: int = 16
    window: int = 512

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


class DenseAttention(nn.Module):
    """Causal GQA attention via SDPA, with an optional gated-attention gate."""

    def __init__(self, cfg: LMConfig, gated: bool):
        super().__init__()
        self.cfg, self.gated = cfg, gated
        D, H, G = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
        self.q_proj = nn.Linear(cfg.dim, H * D, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.dim, G * D, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.dim, G * D, bias=cfg.bias)
        self.o_proj = nn.Linear(H * D, cfg.dim, bias=cfg.bias)
        if gated:
            self.gate = nn.Linear(cfg.dim, H * D, bias=cfg.bias)

    def forward(self, x):
        cfg = self.cfg
        B, T, _ = x.shape
        H, G, D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, G, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, G, D).transpose(1, 2)
        rep = H // G
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B,H,T,D)
        y = y.transpose(1, 2).reshape(B, T, H * D)
        if self.gated:
            y = y * torch.sigmoid(self.gate(x))
        return self.o_proj(y)


def build_attention(cfg: LMConfig) -> nn.Module:
    if cfg.attn == "nsa":
        return NSAttention(NSAConfig(
            dim=cfg.dim, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
            cmp_block=cfg.cmp_block, cmp_stride=cfg.cmp_stride,
            sel_block=cfg.sel_block, top_n=cfg.top_n, window=cfg.window,
            bias=cfg.bias,
        ))
    if cfg.attn in ("full", "gated"):
        return DenseAttention(cfg, gated=(cfg.attn == "gated"))
    raise ValueError(f"unknown attn: {cfg.attn}")


class MLP(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.dim, 4 * cfg.dim, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.dim, cfg.dim, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.dim, bias=cfg.bias)
        self.attn = build_attention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.dim, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.wpe = nn.Embedding(cfg.block_size, cfg.dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.dim, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight  # tie
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-1)
        return logits, loss
