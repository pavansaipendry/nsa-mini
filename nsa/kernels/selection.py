"""Selection attention — the NSA core. Triton forward + autograd wrapper.

For each query position t, the model has already chosen `n` selection blocks
(size sel_block), shared by every query head in the GQA group. This kernel,
per (batch, group, t):

  * loads the group's query heads at position t           -> q  (Hpg, D)
  * loops over the n selected blocks; for each, loads its raw K/V
    (sel_block, D) and does online-softmax attention
  * masks tokens that are out of range or not causal (> t)
  * writes the group's outputs at t                       -> (Hpg, D)

The group-shared block choice is the whole point: all heads in the group read
the *same* KV blocks, so the gather is contiguous and coalesced — the
"hardware-aligned" claim. One program per query position matches NSA's design
(it is also exactly the decode-time access pattern).

Backward = recomputation through nsa._common.selection_attention (Phase 2a);
fused Triton backward is Phase 2b. CPU / no-Triton falls back to the reference.
"""

from __future__ import annotations

import math

import torch

from nsa import _common as C

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _selection_fwd_kernel(
        Q, K, V, Idx, Out,
        sm_scale,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_ib, stride_ig, stride_it, stride_in,
        stride_ob, stride_oh, stride_ot, stride_od,
        T,
        H: tl.constexpr, G: tl.constexpr, N_SEL: tl.constexpr,
        SEL_BLOCK: tl.constexpr, HPG: tl.constexpr, D: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        # T is on the x-axis: CUDA caps grid y/z at 65535, and T can exceed that
        t = tl.program_id(0)                # query position
        bg = tl.program_id(1)               # flattened (batch, group)
        b = bg // G
        g = bg % G
        if t >= T:
            return

        # heads are padded up to BLOCK_H (>=16) so tl.dot has a legal M dim;
        # the padded rows are masked on load and never stored
        offs_h = tl.arange(0, BLOCK_H)
        h_mask = offs_h < HPG
        offs_d = tl.arange(0, D)
        offs_s = tl.arange(0, SEL_BLOCK)    # token offset inside a block

        # this group's first query head = g * HPG
        q_ptr = Q + b * stride_qb + (g * HPG) * stride_qh + t * stride_qt
        q = tl.load(q_ptr + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd,
                    mask=h_mask[:, None], other=0.0)        # (BLOCK_H, D)

        k_ptr = K + b * stride_kb + g * stride_kh
        v_ptr = V + b * stride_vb + g * stride_vh
        idx_ptr = Idx + b * stride_ib + g * stride_ig + t * stride_it

        m_i = tl.full([BLOCK_H], -float("inf"), tl.float32)
        l_i = tl.zeros([BLOCK_H], tl.float32)
        acc = tl.zeros([BLOCK_H, D], tl.float32)

        for n in range(N_SEL):
            blk = tl.load(idx_ptr + n * stride_in)          # selected block id
            tok = blk * SEL_BLOCK + offs_s                  # (SEL_BLOCK,) token ids
            valid = (tok < T) & (tok <= t)

            k = tl.load(
                k_ptr + tok[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                mask=valid[:, None], other=0.0,
            )
            qk = tl.dot(q, tl.trans(k)) * sm_scale          # (BLOCK_H, SEL_BLOCK)
            qk = tl.where(valid[None, :], qk, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(qk, 1))
            # a selected block fully out of range/causal leaves m_new=-inf; guard
            # the exp(-inf - -inf)=NaN that would otherwise poison acc/l_i
            alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m_i - m_new))
            p = tl.exp(qk - m_new[:, None])
            p = tl.where(valid[None, :], p, 0.0)

            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(
                v_ptr + tok[:, None] * stride_vt + offs_d[None, :] * stride_vd,
                mask=valid[:, None], other=0.0,
            )
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_new

        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        acc = acc / l_safe[:, None]
        o_ptr = Out + b * stride_ob + (g * HPG) * stride_oh + t * stride_ot
        tl.store(
            o_ptr + offs_h[:, None] * stride_oh + offs_d[None, :] * stride_od,
            acc.to(Out.dtype.element_ty),
            mask=h_mask[:, None],
        )


def _selection_triton_forward(q, k, v, sel_idx, sel_block):
    """q (B,H,T,D); k,v (B,G,T,D); sel_idx (B,G,T,N) -> (B,H,T,D). CUDA only."""
    B, H, T, D = q.shape
    G = k.shape[1]
    N = sel_idx.shape[-1]
    HPG = H // G
    sel_idx = sel_idx.to(torch.int32).contiguous()
    out = torch.empty_like(q)
    block_h = max(16, triton.next_power_of_2(HPG))   # tl.dot needs M >= 16
    grid = (T, B * G)                                 # T on x-axis (y/z cap 65535)
    _selection_fwd_kernel[grid](
        q, k, v, sel_idx, out,
        1.0 / math.sqrt(D),
        *q.stride(), *k.stride(), *v.stride(), *sel_idx.stride(), *out.stride(),
        T,
        H=H, G=G, N_SEL=N, SEL_BLOCK=sel_block, HPG=HPG, D=D, BLOCK_H=block_h,
    )
    return out


class _SelectionAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sel_idx, n_kv_heads, sel_block):
        ctx.save_for_backward(q, k, v, sel_idx)
        ctx.n_kv_heads = n_kv_heads
        ctx.sel_block = sel_block
        if _HAS_TRITON and q.is_cuda:
            return _selection_triton_forward(q, k, v, sel_idx, sel_block)
        return C.selection_attention(q, k, v, sel_idx, n_kv_heads, sel_block)

    @staticmethod
    def backward(ctx, dout):
        q, k, v, sel_idx = ctx.saved_tensors
        with torch.enable_grad():
            q_, k_, v_ = (t.detach().requires_grad_() for t in (q, k, v))
            out = C.selection_attention(q_, k_, v_, sel_idx,
                                        ctx.n_kv_heads, ctx.sel_block)
            dq, dk, dv = torch.autograd.grad(out, (q_, k_, v_), dout)
        return dq, dk, dv, None, None, None


def selection_attention(q, k, v, sel_idx, n_kv_heads, sel_block):
    """Selected-block attention with Triton forward where available.

    sel_idx (B, G, T, N): block indices, integer, shared across a group's heads.
    """
    return _SelectionAttention.apply(q, k, v, sel_idx, n_kv_heads, sel_block)
