"""Production NSA module: Triton kernels for the window and selection branches,
PyTorch for the (short) compression branch.

Mirrors NSAReferenceAttention exactly — same parameters, same _common math —
except the two linear-complexity branches dispatch to Triton on CUDA. On CPU it
transparently runs the reference path, so a model built with NSAttention trains
and tests anywhere; the kernels only change *how* the window/selection branches
are computed, not the result (up to floating-point).

Why compression stays in PyTorch: its sequence length is T/cmp_stride (short),
so it is not the bottleneck, and it produces the per-group importance scores
that drive block selection — keeping it here keeps that data-dependency simple.
A fused compression kernel is possible future work.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from nsa import _common as C
from nsa.kernels.selection import selection_attention as _sel_attn
from nsa.kernels.sliding_window import window_attention as _win_attn
from nsa.reference import NSAConfig


class NSAttention(nn.Module):
    """Drop-in causal self-attention. forward(x): (B, T, dim) -> (B, T, dim)."""

    def __init__(self, config: NSAConfig):
        super().__init__()
        self.cfg = c = config
        D, H, G = c.head_dim, c.n_heads, c.n_kv_heads

        self.q_proj = nn.Linear(c.dim, H * D, bias=c.bias)
        self.k_proj = nn.Linear(c.dim, G * D, bias=c.bias)
        self.v_proj = nn.Linear(c.dim, G * D, bias=c.bias)
        self.o_proj = nn.Linear(H * D, c.dim, bias=c.bias)

        self.k_compress = nn.Linear(c.cmp_block * D, D, bias=c.bias)
        self.v_compress = nn.Linear(c.cmp_block * D, D, bias=c.bias)

        self.gate_proj = nn.Linear(c.dim, 3 * H, bias=c.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        B, T, _ = x.shape
        H, G, D = c.n_heads, c.n_kv_heads, c.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, G, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, G, D).transpose(1, 2)

        # compression branch (PyTorch) — also yields importance for selection
        k_cmp = C.compress(k, self.k_compress, c.cmp_block, c.cmp_stride)
        v_cmp = C.compress(v, self.v_compress, c.cmp_block, c.cmp_stride)
        out_cmp, p_group = C.compression_attention(
            q, k_cmp, v_cmp, G, c.cmp_block, c.cmp_stride
        )

        sel_idx = C.select_blocks_full(
            p_group.detach(), T, c.cmp_block, c.cmp_stride, c.sel_block, c.top_n
        )

        # the two kernel branches
        out_sel = _sel_attn(q, k, v, sel_idx, G, c.sel_block)
        out_win = _win_attn(q, k, v, G, c.window)

        gates = torch.sigmoid(self.gate_proj(x))
        g = gates.view(B, T, 3, H).permute(2, 0, 3, 1).unsqueeze(-1)
        y = g[0] * out_cmp + g[1] * out_sel + g[2] * out_win
        y = y.transpose(1, 2).reshape(B, T, H * D)
        return self.o_proj(y)

    @torch.no_grad()
    def load_reference_weights(self, ref: nn.Module) -> "NSAttention":
        """Copy weights from an NSAReferenceAttention (same shapes) for parity tests."""
        self.load_state_dict(ref.state_dict())
        return self
