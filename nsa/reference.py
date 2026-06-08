"""
Pure-PyTorch reference implementation of Native Sparse Attention (NSA).

Paper: "Native Sparse Attention: Hardware-Aligned and Natively Trainable
Sparse Attention" (DeepSeek, arXiv:2502.11089).

Slow-but-obvious ground truth that the Triton kernels in nsa/kernels/ are
validated against. The branch math lives in nsa/_common.py so the reference,
the kernels' backward pass, and the production module all share one definition.

For every query token t, three parallel branches over the causal prefix:

  1. Compression  — coarse tokens pooled from overlapping KV blocks
                    (block cmp_block, stride cmp_stride).
  2. Selection    — raw tokens of the top_n most important blocks (size
                    sel_block); importance is read from the compression
                    branch's attention probs and shared across each GQA group.
  3. Window       — plain causal attention over the last `window` tokens.

combined with learned per-head sigmoid gates.

Documented deviations from the paper:
  * compression map phi = single Linear over the flattened block (paper: MLP
    with intra-block position encoding).
  * force-included selection blocks: block 0 (sink) + the block containing t
    (paper: initial + 2 local blocks).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from nsa import _common as C


@dataclass
class NSAConfig:
    dim: int = 128          # model width
    n_heads: int = 4        # query heads
    n_kv_heads: int = 2     # KV heads (GQA groups); n_heads % n_kv_heads == 0
    # paper defaults: cmp_block=32, cmp_stride=16, sel_block=64, top_n=16, window=512
    cmp_block: int = 32     # l  — compression block length
    cmp_stride: int = 16    # d  — compression block stride (d | l required)
    sel_block: int = 64     # l' — selection block size
    top_n: int = 16         # number of selected blocks (incl. forced blocks)
    window: int = 512       # sliding window size
    bias: bool = False

    def __post_init__(self):
        assert self.dim % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0
        assert self.cmp_block % self.cmp_stride == 0, "cmp_stride must divide cmp_block"
        assert self.top_n >= 2, "need room for the 2 force-included blocks"

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


class NSAReferenceAttention(nn.Module):
    """Drop-in causal self-attention computing NSA the slow way.

    forward(x): (B, T, dim) -> (B, T, dim)
    """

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

    # branch wrappers (exposed so tests can probe each one) -------------- #

    def compression_branch(self, q, k, v):
        c = self.cfg
        k_cmp = C.compress(k, self.k_compress, c.cmp_block, c.cmp_stride)
        v_cmp = C.compress(v, self.v_compress, c.cmp_block, c.cmp_stride)
        return C.compression_attention(q, k_cmp, v_cmp, c.n_kv_heads,
                                       c.cmp_block, c.cmp_stride)

    def select_blocks(self, p_group, T):
        c = self.cfg
        return C.select_blocks_full(p_group, T, c.cmp_block, c.cmp_stride,
                                    c.sel_block, c.top_n)

    def selection_branch(self, q, k, v, sel_idx):
        return C.selection_attention(q, k, v, sel_idx, self.cfg.n_kv_heads,
                                     self.cfg.sel_block)

    def window_branch(self, q, k, v):
        return C.window_attention(q, k, v, self.cfg.n_kv_heads, self.cfg.window)

    # ------------------------------------------------------------------- #

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        B, T, _ = x.shape
        H, G, D = c.n_heads, c.n_kv_heads, c.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, G, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, G, D).transpose(1, 2)

        out_cmp, p_group = self.compression_branch(q, k, v)
        sel_idx = self.select_blocks(p_group.detach(), T)   # indices: no grad
        out_sel = self.selection_branch(q, k, v, sel_idx)
        out_win = self.window_branch(q, k, v)

        gates = torch.sigmoid(self.gate_proj(x))            # (B,T,3H)
        g = gates.view(B, T, 3, H).permute(2, 0, 3, 1).unsqueeze(-1)  # (3,B,H,T,1)

        y = g[0] * out_cmp + g[1] * out_sel + g[2] * out_win
        y = y.transpose(1, 2).reshape(B, T, H * D)
        return self.o_proj(y)
