"""Correctness gates for the pure-PyTorch NSA reference (Phase 1).

All tests run on CPU at tiny sizes. The Triton kernels (Phase 2) are tested
against this reference in test_kernels.py, so these tests are the foundation
of the whole project: if they are wrong, everything downstream is wrong.
"""

import math

import pytest
import torch

from nsa import NSAConfig, NSAReferenceAttention

# tiny config: every branch active, blocks don't divide T evenly in some tests
TINY = dict(
    dim=16, n_heads=4, n_kv_heads=2,
    cmp_block=4, cmp_stride=2, sel_block=4, top_n=2, window=4,
)


def make(dtype=torch.float64, **overrides):
    cfg = NSAConfig(**{**TINY, **overrides})
    torch.manual_seed(0)
    m = NSAReferenceAttention(cfg).to(dtype).eval()
    return cfg, m


def full_causal_attention(q, k, v, n_kv_heads):
    """Plain GQA causal attention — oracle for degenerate-case tests."""
    B, H, T, D = q.shape
    G = n_kv_heads
    qg = q.view(B, G, H // G, T, D)
    scores = torch.einsum("bghtd,bgsd->bghts", qg, k) / math.sqrt(D)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min / 2)
    return torch.einsum("bghts,bgsd->bghtd", scores.softmax(-1), v).reshape(B, H, T, D)


def qkv(cfg, B=2, T=12, dtype=torch.float64, seed=1):
    torch.manual_seed(seed)
    D, H, G = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
    return (
        torch.randn(B, H, T, D, dtype=dtype),
        torch.randn(B, G, T, D, dtype=dtype),
        torch.randn(B, G, T, D, dtype=dtype),
    )


# --------------------------------------------------------------------- #
# causality                                                              #
# --------------------------------------------------------------------- #

def test_causality_full_module():
    """Output at position <= t must not change when tokens > t change."""
    cfg, m = make()
    B, T = 2, 13
    torch.manual_seed(1)
    x = torch.randn(B, T, cfg.dim, dtype=torch.float64)
    y = m(x)
    for t in [0, 3, 7, T - 2]:
        x2 = x.clone()
        x2[:, t + 1 :] = torch.randn_like(x2[:, t + 1 :])
        y2 = m(x2)
        torch.testing.assert_close(y[:, : t + 1], y2[:, : t + 1])


# --------------------------------------------------------------------- #
# degenerate cases: each branch must reduce to full causal attention     #
# --------------------------------------------------------------------- #

def test_window_branch_covers_all_equals_full_attention():
    cfg, m = make(window=64)  # window >= T
    q, k, v = qkv(cfg, T=12)
    torch.testing.assert_close(
        m.window_branch(q, k, v), full_causal_attention(q, k, v, cfg.n_kv_heads)
    )


def test_selection_branch_all_blocks_equals_full_attention():
    """top_n >= n_blocks selects everything -> plain causal attention."""
    cfg, m = make(top_n=8)  # 8 blocks of 4 cover T=12 with margin
    T = 12
    q, k, v = qkv(cfg, T=T)
    n_sel = (T + cfg.sel_block - 1) // cfg.sel_block
    idx = (
        torch.arange(n_sel)
        .view(1, 1, 1, n_sel)
        .expand(q.shape[0], cfg.n_kv_heads, T, n_sel)
    )
    torch.testing.assert_close(
        m.selection_branch(q, k, v, idx),
        full_causal_attention(q, k, v, cfg.n_kv_heads),
    )


def test_compression_branch_only_sees_complete_past_blocks():
    """Queries before the first complete block get exactly zero output."""
    cfg, m = make()
    q, k, v = qkv(cfg, T=12)
    out, p = m.compression_branch(q, k, v)
    # block 0 covers tokens [0, cmp_block); first query that can see it is
    # t = cmp_block (strictly after the block ends)
    assert out[:, :, : cfg.cmp_block].abs().max() == 0
    assert p[:, :, : cfg.cmp_block].abs().max() == 0
    assert out[:, :, cfg.cmp_block :].abs().max() > 0


# --------------------------------------------------------------------- #
# block selection semantics                                              #
# --------------------------------------------------------------------- #

def test_select_blocks_forces_block0_and_current():
    cfg, m = make()
    T = 14
    p = torch.rand(2, cfg.n_kv_heads, T, 0)  # n_cmp = 0: importance all zero
    idx = m.select_blocks(p, T)
    for t in range(T):
        chosen = set(idx[0, 0, t].tolist())
        assert 0 in chosen
        assert t // cfg.sel_block in chosen


def test_select_blocks_picks_highest_scoring():
    cfg, m = make(top_n=3, cmp_block=4, cmp_stride=4, sel_block=4)
    # aligned blocks (l == d == l'): overlap matrix is identity
    T, n_cmp = 16, 4
    p = torch.zeros(1, cfg.n_kv_heads, T, n_cmp)
    p[..., 2] = 10.0  # cmp block 2 dominates -> sel block 2 must be chosen
    idx = m.select_blocks(p, T)
    t = 15  # current block = 3, forced: {0, 3}, free pick must be 2
    assert set(idx[0, 0, t].tolist()) == {0, 2, 3}


# --------------------------------------------------------------------- #
# robustness + gradients                                                 #
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("T", [1, 2, 3, 5, 11, 17, 32])
def test_ragged_lengths_finite(T):
    """Any sequence length runs and produces finite outputs/grads."""
    cfg, m = make(dtype=torch.float32)
    x = torch.randn(2, T, cfg.dim, requires_grad=True)
    y = m(x)
    assert y.shape == (2, T, cfg.dim)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_gradcheck():
    cfg, m = make(dim=8, n_heads=2, n_kv_heads=1)
    x = torch.randn(1, 9, cfg.dim, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(m, (x,), eps=1e-6, atol=1e-4)


def test_gates_modulate_branches():
    """Driving every gate's pre-activation to -inf (sigmoid -> 0) zeroes output."""
    cfg, m = make(bias=True)
    x = torch.randn(2, 12, cfg.dim, dtype=torch.float64)
    y = m(x)
    with torch.no_grad():
        m.gate_proj.weight.zero_()      # output depends only on the bias now
        m.gate_proj.bias.fill_(-1e9)    # sigmoid(-1e9) -> 0 for all branches
        m.o_proj.bias.zero_()           # o_proj(0) must be exactly 0
    y_gated = m(x)
    assert y_gated.abs().max() < 1e-12
    assert y.abs().max() > 0
