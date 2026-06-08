"""Shared, pure-functional NSA branch math.

Single source of truth used by three places:
  * nsa/reference.py        — the slow ground-truth module
  * nsa/kernels/*.py         — recomputation backward + CPU fallback
  * nsa/module.py            — the production module (Triton fwd + these for compression)

Keeping the math here (not duplicated) means the Triton kernels are validated
against exactly the same semantics the reference is tested on.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def masked_softmax(scores: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    """Softmax over the last dim where `visible` is True.

    Rows with no visible entry return all-zeros (that branch contributes
    nothing there). A large finite negative — not -inf — keeps fully-masked
    rows NaN-free so gradcheck stays clean.
    """
    neg = torch.finfo(scores.dtype).min / 2
    probs = torch.softmax(scores.masked_fill(~visible, neg), dim=-1)
    return probs * visible.any(dim=-1, keepdim=True).to(probs.dtype)


# --------------------------------------------------------------------- #
# compression branch                                                     #
# --------------------------------------------------------------------- #

def compress(kv: torch.Tensor, proj: nn.Linear, block: int, stride: int) -> torch.Tensor:
    """(B, G, T, D) -> (B, G, n_cmp, D). Block j covers [j*stride, j*stride+block)."""
    B, G, T, D = kv.shape
    if T < block:
        return kv.new_zeros(B, G, 0, D)
    blocks = kv.unfold(2, block, stride)              # (B,G,n_cmp,D,block)
    blocks = blocks.transpose(-1, -2).contiguous()    # (B,G,n_cmp,block,D)
    return proj(blocks.flatten(-2))                   # (B,G,n_cmp,D)


def compression_attention(q, k_cmp, v_cmp, n_kv_heads, cmp_block, cmp_stride):
    """Attend queries to compressed tokens.

    Returns (out (B,H,T,D), p_group (B,G,T,n_cmp)) where p_group sums the
    attention probs over the query heads of each GQA group — the free
    importance signal that drives block selection.
    """
    B, H, T, D = q.shape
    G = n_kv_heads
    n_cmp = k_cmp.shape[2]
    if n_cmp == 0:
        return q.new_zeros(B, H, T, D), q.new_zeros(B, G, T, 0)

    qg = q.view(B, G, H // G, T, D)
    scores = torch.einsum("bghtd,bgnd->bghtn", qg, k_cmp) / math.sqrt(D)

    # block j visible to query t iff its last token lies strictly before t
    t_idx = torch.arange(T, device=q.device)
    block_end = torch.arange(n_cmp, device=q.device) * cmp_stride + cmp_block - 1
    visible = (block_end[None, :] < t_idx[:, None]).view(1, 1, 1, T, n_cmp)

    probs = masked_softmax(scores, visible)
    out = torch.einsum("bghtn,bgnd->bghtd", probs, v_cmp)
    return out.reshape(B, H, T, D), probs.sum(dim=2)


def select_blocks_full(p_group, T, cmp_block, cmp_stride, sel_block, top_n):
    """Full block selection including the cmp->sel overlap remap.

    Returns (B, G, T, n_take) selected block indices.
    """
    B, G, _, n_cmp = p_group.shape
    device = p_group.device
    n_sel = (T + sel_block - 1) // sel_block

    p_slc = p_group.new_zeros(B, G, T, n_sel)
    if n_cmp > 0:
        j = torch.arange(n_cmp, device=device)
        start, end = j * cmp_stride, j * cmp_stride + cmp_block - 1
        jp = torch.arange(n_sel, device=device)
        overlap = (start[:, None] <= (jp[None, :] + 1) * sel_block - 1) & (
            end[:, None] >= jp[None, :] * sel_block
        )
        p_slc = p_group @ overlap.to(p_group.dtype)        # (B,G,T,n_sel)

    t_idx = torch.arange(T, device=device)
    cur_block = t_idx // sel_block
    forced = torch.zeros(T, n_sel, dtype=torch.bool, device=device)
    forced[:, 0] = True
    forced[t_idx, cur_block] = True
    p_slc = p_slc.masked_fill(forced.view(1, 1, T, n_sel), float("inf"))

    n_take = min(top_n, n_sel)
    return p_slc.topk(n_take, dim=-1).indices              # (B,G,T,n_take)


# --------------------------------------------------------------------- #
# selection branch (reference / CPU fallback / recomputation backward)   #
# --------------------------------------------------------------------- #

def selection_attention(q, k, v, sel_idx, n_kv_heads, sel_block):
    """Attend each query to the raw tokens of its selected blocks.

    q (B,H,T,D); k,v (B,G,T,D); sel_idx (B,G,T,n). O(T*n*sel_block) memory —
    reference/fallback only; the Triton kernel never materializes the gather.
    """
    B, H, T, D = q.shape
    G = n_kv_heads
    device = q.device

    tok = sel_idx.unsqueeze(-1) * sel_block + torch.arange(sel_block, device=device)
    tok = tok.flatten(-2)                                  # (B,G,T,S)
    in_range = tok < T
    tok_safe = tok.clamp(max=T - 1)

    # gather the selected tokens' KV. Index along the token axis per (B,G)
    # WITHOUT the (B,G,T,T,D) expand — that O(T^2) tensor OOMs at long context;
    # this stays O(T * S * D).
    S = tok_safe.shape[-1]
    ix = tok_safe.reshape(B * G, T * S, 1).expand(-1, -1, D)
    k_sel = torch.gather(k.reshape(B * G, T, D), 1, ix).reshape(B, G, T, S, D)
    v_sel = torch.gather(v.reshape(B * G, T, D), 1, ix).reshape(B, G, T, S, D)

    qg = q.view(B, G, H // G, T, D)
    scores = torch.einsum("bghtd,bgtsd->bghts", qg, k_sel) / math.sqrt(D)
    t_idx = torch.arange(T, device=device).view(1, 1, T, 1)
    visible = (in_range & (tok_safe <= t_idx)).unsqueeze(2)
    probs = masked_softmax(scores, visible)
    out = torch.einsum("bghts,bgtsd->bghtd", probs, v_sel)
    return out.reshape(B, H, T, D)


# --------------------------------------------------------------------- #
# window branch (reference / CPU fallback / recomputation backward)      #
# --------------------------------------------------------------------- #

def window_attention(q, k, v, n_kv_heads, window):
    """Causal attention restricted to the last `window` tokens."""
    B, H, T, D = q.shape
    G = n_kv_heads
    qg = q.view(B, G, H // G, T, D)
    scores = torch.einsum("bghtd,bgsd->bghts", qg, k) / math.sqrt(D)
    t = torch.arange(T, device=q.device)
    visible = ((t[None, :] <= t[:, None]) & (t[None, :] > t[:, None] - window))
    probs = masked_softmax(scores, visible.view(1, 1, 1, T, T))
    out = torch.einsum("bghts,bgsd->bghtd", probs, v)
    return out.reshape(B, H, T, D)
