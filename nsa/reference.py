"""
Pure-PyTorch reference implementation of Native Sparse Attention (NSA).

Paper: "Native Sparse Attention: Hardware-Aligned and Natively Trainable
Sparse Attention" (DeepSeek, arXiv:2502.11089).

This file is deliberately slow-but-obvious. It is the ground truth that the
Triton kernels in `nsa/kernels/` are validated against. Do not optimize it.

NSA computes, for every query token t, three parallel attention branches over
the (causal) KV prefix and combines them with learned per-head sigmoid gates:

  1. Compression  — attend to coarse "compressed" tokens, one per overlapping
                    block of `cmp_block` keys taken every `cmp_stride` tokens.
                    A block is visible to query t only if it lies entirely in
                    the past (no information leak from the partial block; the
                    recent tokens are covered by the sliding window branch).
  2. Selection    — attend to the raw tokens of the `top_n` most important
                    selection blocks (size `sel_block`). Importance is *free*:
                    it is derived from the compression branch's attention
                    probabilities (summed over the heads of a GQA group, so
                    every query head in a group selects the same blocks — this
                    sharing is what makes the Triton kernel hardware-friendly).
  3. Window       — plain causal attention over the last `window` tokens.

Reference simplifications (documented deviations from the paper):
  * The compression map phi is a single Linear over the flattened block
    (the paper uses an MLP with intra-block position encoding). Equivalent
    capacity class for our scale; swap in an MLP later if quality work needs it.
  * Force-included selection blocks: block 0 (attention sink) and the block
    containing t. The paper force-includes the initial and 2 local blocks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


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


def _masked_softmax(scores: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    """Softmax over the last dim where `visible` is True.

    Rows with no visible entries return all-zero probabilities (the branch
    contributes nothing there). Uses a large finite negative instead of -inf
    so fully-masked rows never produce NaNs (keeps gradcheck clean).
    """
    neg = torch.finfo(scores.dtype).min / 2
    probs = torch.softmax(scores.masked_fill(~visible, neg), dim=-1)
    any_visible = visible.any(dim=-1, keepdim=True)
    return probs * any_visible.to(probs.dtype)


class NSAReferenceAttention(nn.Module):
    """Drop-in causal self-attention module computing NSA the slow way.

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

        # phi: flattened block (l * D) -> one compressed token (D)
        self.k_compress = nn.Linear(c.cmp_block * D, D, bias=c.bias)
        self.v_compress = nn.Linear(c.cmp_block * D, D, bias=c.bias)

        # per-head, per-branch sigmoid gates from the layer input
        self.gate_proj = nn.Linear(c.dim, 3 * H, bias=c.bias)

    # ------------------------------------------------------------------ #
    # branch helpers (exposed individually so tests can probe each one)  #
    # ------------------------------------------------------------------ #

    def _compress(self, kv: torch.Tensor, proj: nn.Linear) -> torch.Tensor:
        """(B, G, T, D) -> (B, G, n_cmp, D) compressed tokens.

        Block j covers tokens [j*d, j*d + l); only complete blocks exist.
        """
        c = self.cfg
        B, G, T, D = kv.shape
        if T < c.cmp_block:
            return kv.new_zeros(B, G, 0, D)
        # (B, G, n_cmp, l, D): one window of length l every d tokens
        blocks = kv.unfold(2, c.cmp_block, c.cmp_stride)        # (B,G,n_cmp,D,l)
        blocks = blocks.transpose(-1, -2).contiguous()          # (B,G,n_cmp,l,D)
        return proj(blocks.flatten(-2))                         # (B,G,n_cmp,D)

    def compression_branch(self, q, k, v):
        """Returns (out, p_cmp_group).

        out:          (B, H, T, D)
        p_cmp_group:  (B, G, T, n_cmp) — attention probs summed over the query
                      heads of each GQA group; feeds block selection for free.
        """
        c = self.cfg
        B, H, T, D = q.shape
        G = c.n_kv_heads
        k_cmp = self._compress(k, self.k_compress)              # (B,G,Nc,D)
        v_cmp = self._compress(v, self.v_compress)
        n_cmp = k_cmp.shape[2]
        if n_cmp == 0:
            return q.new_zeros(B, H, T, D), q.new_zeros(B, G, T, 0)

        qg = q.view(B, G, H // G, T, D)
        scores = torch.einsum("bghtd,bgnd->bghtn", qg, k_cmp) / math.sqrt(D)

        # block j visible to query t iff its last token j*d + l - 1 <= t - 1,
        # i.e. the block lies strictly in the past of t's own position
        t_idx = torch.arange(T, device=q.device)
        block_end = torch.arange(n_cmp, device=q.device) * c.cmp_stride + c.cmp_block - 1
        visible = block_end[None, :] < t_idx[:, None]           # (T, n_cmp)
        visible = visible.view(1, 1, 1, T, n_cmp)

        probs = _masked_softmax(scores, visible)                # (B,G,h,T,Nc)
        out = torch.einsum("bghtn,bgnd->bghtd", probs, v_cmp)
        return out.reshape(B, H, T, D), probs.sum(dim=2)        # sum heads in group

    def select_blocks(self, p_cmp_group: torch.Tensor, T: int) -> torch.Tensor:
        """Map compression-block scores to selection-block scores, take top-n.

        Returns selected block indices (B, G, T, top_n), shared across the
        query heads of each group. Block 0 and the block containing t are
        always included (their scores are forced to +inf before top-k).
        """
        c = self.cfg
        B, G, _, n_cmp = p_cmp_group.shape
        n_sel = (T + c.sel_block - 1) // c.sel_block
        device = p_cmp_group.device

        # overlap matrix M[j, j']: cmp block j (tokens [j*d, j*d+l)) overlaps
        # selection block j' (tokens [j'*l', (j'+1)*l'))
        p_slc = p_cmp_group.new_zeros(B, G, T, n_sel)
        if n_cmp > 0:
            j = torch.arange(n_cmp, device=device)
            start, end = j * c.cmp_stride, j * c.cmp_stride + c.cmp_block - 1
            jp = torch.arange(n_sel, device=device)
            M = (start[:, None] <= (jp[None, :] + 1) * c.sel_block - 1) & (
                end[:, None] >= jp[None, :] * c.sel_block
            )
            p_slc = p_cmp_group @ M.to(p_cmp_group.dtype)       # (B,G,T,n_sel)

        # force-include block 0 and the current block, then top-n overall
        t_idx = torch.arange(T, device=device)
        cur_block = t_idx // c.sel_block                        # (T,)
        forced = torch.zeros(T, n_sel, dtype=torch.bool, device=device)
        forced[:, 0] = True
        forced[t_idx, cur_block] = True
        p_slc = p_slc.masked_fill(forced.view(1, 1, T, n_sel), float("inf"))

        n_take = min(c.top_n, n_sel)
        idx = p_slc.topk(n_take, dim=-1).indices                # (B,G,T,n_take)
        return idx

    def selection_branch(self, q, k, v, sel_idx):
        """Gather the selected blocks' raw KV per query and attend.

        sel_idx: (B, G, T, n) block indices. O(T * n * l') memory — reference
        only; the Triton kernel never materializes the gather.
        """
        c = self.cfg
        B, H, T, D = q.shape
        G = c.n_kv_heads
        n = sel_idx.shape[-1]
        device = q.device

        # token indices for every selected block: (B, G, T, n*l')
        tok = sel_idx.unsqueeze(-1) * c.sel_block + torch.arange(
            c.sel_block, device=device
        )
        tok = tok.flatten(-2)                                   # (B,G,T,S) S=n*l'
        in_range = tok < T
        tok_safe = tok.clamp(max=T - 1)

        # gather KV: (B, G, T, S, D)
        gather_idx = tok_safe.unsqueeze(-1).expand(-1, -1, -1, -1, D)
        k_sel = torch.gather(k.unsqueeze(2).expand(B, G, T, T, D), 3, gather_idx)
        v_sel = torch.gather(v.unsqueeze(2).expand(B, G, T, T, D), 3, gather_idx)

        qg = q.view(B, G, H // G, T, D)
        scores = torch.einsum("bghtd,bgtsd->bghts", qg, k_sel) / math.sqrt(D)

        t_idx = torch.arange(T, device=device).view(1, 1, T, 1)
        visible = in_range & (tok_safe <= t_idx)                # causal within block
        probs = _masked_softmax(scores, visible.unsqueeze(2))
        out = torch.einsum("bghts,bgtsd->bghtd", probs, v_sel)
        return out.reshape(B, H, T, D)

    def window_branch(self, q, k, v):
        """Causal attention restricted to the last `window` tokens."""
        c = self.cfg
        B, H, T, D = q.shape
        G = c.n_kv_heads
        qg = q.view(B, G, H // G, T, D)
        scores = torch.einsum("bghtd,bgsd->bghts", qg, k) / math.sqrt(D)
        t_idx = torch.arange(T, device=q.device)
        s_idx = t_idx
        visible = (s_idx[None, :] <= t_idx[:, None]) & (
            s_idx[None, :] > t_idx[:, None] - c.window
        )
        probs = _masked_softmax(scores, visible.view(1, 1, 1, T, T))
        out = torch.einsum("bghts,bgsd->bghtd", probs, v)
        return out.reshape(B, H, T, D)

    # ------------------------------------------------------------------ #

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        B, T, _ = x.shape
        H, G, D = c.n_heads, c.n_kv_heads, c.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)     # (B,H,T,D)
        k = self.k_proj(x).view(B, T, G, D).transpose(1, 2)     # (B,G,T,D)
        v = self.v_proj(x).view(B, T, G, D).transpose(1, 2)

        out_cmp, p_cmp_group = self.compression_branch(q, k, v)
        sel_idx = self.select_blocks(p_cmp_group.detach(), T)   # indices: no grad
        out_sel = self.selection_branch(q, k, v, sel_idx)
        out_win = self.window_branch(q, k, v)

        gates = torch.sigmoid(self.gate_proj(x))                # (B,T,3H)
        g = gates.view(B, T, 3, H).permute(2, 0, 3, 1).unsqueeze(-1)  # (3,B,H,T,1)

        y = g[0] * out_cmp + g[1] * out_sel + g[2] * out_win    # (B,H,T,D)
        y = y.transpose(1, 2).reshape(B, T, H * D)
        return self.o_proj(y)
