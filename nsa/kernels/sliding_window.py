"""Sliding-window causal attention — Triton forward + autograd wrapper.

This is the gentlest of the two NSA kernels: it is the standard FlashAttention-2
forward (online softmax, no T x T score matrix) with the key-block iteration
range clamped to the causal window [t - window + 1, t]. GQA is handled by
mapping each query head to its KV head (q_head // heads_per_group).

Backward uses recomputation through the validated PyTorch reference
(nsa._common.window_attention) — Phase 2a. A fused Triton backward is Phase 2b
(future work); at our training scale the recompute backward is correct and the
forward speedup is what the benchmark measures.

On CPU / when Triton is unavailable, `window_attention` falls back to the
reference so the whole stack runs and is testable without a GPU.
"""

from __future__ import annotations

import math

import torch

from nsa import _common as C

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # CPU-only dev box (e.g. the Mac)
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _window_fwd_kernel(
        Q, K, V, Out,
        sm_scale,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_ob, stride_oh, stride_ot, stride_od,
        T, WINDOW,
        H: tl.constexpr, G: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
    ):
        start_m = tl.program_id(0)          # query block index
        bh = tl.program_id(1)               # flattened (batch, query-head)
        b = bh // H
        h = bh % H
        kv_h = h // (H // G)                # GQA: which KV head this query uses

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)

        q_ptr = Q + b * stride_qb + h * stride_qh
        k_ptr = K + b * stride_kb + kv_h * stride_kh
        v_ptr = V + b * stride_vb + kv_h * stride_vh

        q = tl.load(
            q_ptr + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            mask=offs_m[:, None] < T, other=0.0,
        )

        m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)

        # only key blocks overlapping [t - WINDOW + 1, t] can contribute
        lo = tl.maximum(0, (start_m * BLOCK_M - WINDOW + 1))
        lo = (lo // BLOCK_N) * BLOCK_N
        hi = (start_m + 1) * BLOCK_M

        for start_n in range(lo, hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k = tl.load(
                k_ptr + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                mask=offs_n[:, None] < T, other=0.0,
            )
            qk = tl.dot(q, tl.trans(k)) * sm_scale          # (BLOCK_M, BLOCK_N)

            # visible iff  offs_n <= offs_m  and  offs_n > offs_m - WINDOW
            causal = offs_n[None, :] <= offs_m[:, None]
            inwin = offs_n[None, :] > offs_m[:, None] - WINDOW
            valid = causal & inwin & (offs_n[None, :] < T)
            qk = tl.where(valid, qk, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(qk, 1))
            # a key block fully outside the window leaves m_new=-inf; guard the
            # exp(m_i - m_new) = exp(-inf - -inf) = NaN that would poison acc/l_i
            alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m_i - m_new))
            p = tl.exp(qk - m_new[:, None])
            p = tl.where(valid, p, 0.0)

            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(
                v_ptr + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd,
                mask=offs_n[:, None] < T, other=0.0,
            )
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_new

        l_safe = tl.where(l_i == 0.0, 1.0, l_i)             # masked rows -> 0
        acc = acc / l_safe[:, None]
        o_ptr = Out + b * stride_ob + h * stride_oh
        tl.store(
            o_ptr + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od,
            acc.to(Out.dtype.element_ty),
            mask=offs_m[:, None] < T,
        )


def _window_triton_forward(q, k, v, window):
    """q (B,H,T,D); k,v (B,G,T,D) -> (B,H,T,D). CUDA only."""
    B, H, T, D = q.shape
    G = k.shape[1]
    out = torch.empty_like(q)
    BLOCK_M = BLOCK_N = 64
    grid = (triton.cdiv(T, BLOCK_M), B * H)
    _window_fwd_kernel[grid](
        q, k, v, out,
        1.0 / math.sqrt(D),
        *q.stride(), *k.stride(), *v.stride(), *out.stride(),
        T, window,
        H=H, G=G, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, D=D,
    )
    return out


class _WindowAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, n_kv_heads, window):
        ctx.save_for_backward(q, k, v)
        ctx.n_kv_heads = n_kv_heads
        ctx.window = window
        use_triton = _HAS_TRITON and q.is_cuda
        if use_triton:
            return _window_triton_forward(q, k, v, window)
        return C.window_attention(q, k, v, n_kv_heads, window)

    @staticmethod
    def backward(ctx, dout):
        q, k, v = ctx.saved_tensors
        with torch.enable_grad():
            q_, k_, v_ = (t.detach().requires_grad_() for t in (q, k, v))
            out = C.window_attention(q_, k_, v_, ctx.n_kv_heads, ctx.window)
            dq, dk, dv = torch.autograd.grad(out, (q_, k_, v_), dout)
        return dq, dk, dv, None, None


def window_attention(q, k, v, n_kv_heads, window):
    """Sliding-window causal attention with Triton forward where available."""
    return _WindowAttention.apply(q, k, v, n_kv_heads, window)
