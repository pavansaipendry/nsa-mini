"""Correctness matrix for the Triton kernels (Phase 2).

Two layers:
  * CPU parity — the autograd Functions fall back to nsa._common on CPU, so we
    verify the full NSAttention module matches NSAReferenceAttention exactly
    (same weights) for forward AND gradients. Runs on the Mac.
  * GPU parity — `@pytest.mark.gpu` tests compare the Triton forward against the
    reference branch on CUDA across shapes incl. ragged lengths and bf16. Run
    on RunPod with `pytest -m gpu`.
"""

import math

import pytest
import torch

from nsa import NSAConfig, NSAReferenceAttention, NSAttention
from nsa import _common as C
from nsa.kernels.selection import _selection_triton_forward, _HAS_TRITON
from nsa.kernels.sliding_window import _window_triton_forward

TINY = dict(
    dim=16, n_heads=4, n_kv_heads=2,
    cmp_block=4, cmp_stride=2, sel_block=4, top_n=2, window=4,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
gpu = pytest.mark.gpu


def _qkv(cfg, B, T, dtype, device, seed=0):
    torch.manual_seed(seed)
    D, H, G = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
    mk = lambda h: torch.randn(B, h, T, D, dtype=dtype, device=device)
    return mk(H), mk(G), mk(G)


# --------------------------------------------------------------------- #
# CPU parity: NSAttention (kernel module, fallback path) == reference     #
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("T", [3, 8, 17, 33])
def test_module_matches_reference_forward_cpu(T):
    cfg = NSAConfig(**TINY)
    torch.manual_seed(0)
    ref = NSAReferenceAttention(cfg).double().eval()
    mod = NSAttention(cfg).double().eval().load_reference_weights(ref)
    x = torch.randn(2, T, cfg.dim, dtype=torch.float64)
    torch.testing.assert_close(mod(x), ref(x))


def test_module_matches_reference_grads_cpu():
    cfg = NSAConfig(**TINY)
    torch.manual_seed(0)
    ref = NSAReferenceAttention(cfg).double()
    mod = NSAttention(cfg).double().load_reference_weights(ref)
    x = torch.randn(2, 19, cfg.dim, dtype=torch.float64)

    xr = x.clone().requires_grad_()
    xm = x.clone().requires_grad_()
    ref(xr).sum().backward()
    mod(xm).sum().backward()
    torch.testing.assert_close(xm.grad, xr.grad)
    for (n, pr), (_, pm) in zip(ref.named_parameters(), mod.named_parameters()):
        torch.testing.assert_close(pm.grad, pr.grad, msg=f"grad mismatch: {n}")


# --------------------------------------------------------------------- #
# GPU parity: Triton forward == reference branch                         #
# --------------------------------------------------------------------- #

@gpu
@cuda
@pytest.mark.parametrize("T", [16, 64, 65, 200])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_window_kernel_matches_reference(T, dtype):
    cfg = NSAConfig(dim=64, n_heads=4, n_kv_heads=2, window=32, sel_block=16)
    q, k, v = _qkv(cfg, B=2, T=T, dtype=dtype, device="cuda")
    got = _window_triton_forward(q, k, v, cfg.window)
    exp = C.window_attention(q.float(), k.float(), v.float(), cfg.n_kv_heads, cfg.window)
    # fp32 online-softmax accumulates in a different order than the reference,
    # so a few-ulp reassociation gap is expected (not a kernel bug); bf16 is looser
    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (3e-3, 1e-2)
    torch.testing.assert_close(got.float(), exp, atol=atol, rtol=rtol)


@gpu
@cuda
@pytest.mark.parametrize("T", [16, 64, 65, 200])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_selection_kernel_matches_reference(T, dtype):
    cfg = NSAConfig(dim=64, n_heads=4, n_kv_heads=2, sel_block=16, top_n=3,
                    cmp_block=16, cmp_stride=8)
    q, k, v = _qkv(cfg, B=2, T=T, dtype=dtype, device="cuda")
    n_sel = (T + cfg.sel_block - 1) // cfg.sel_block
    n_take = min(cfg.top_n, n_sel)
    torch.manual_seed(1)
    # random *valid* block ids per (B,G,T) — duplicates allowed, kernel must
    # still match the reference which gathers the same blocks
    idx = torch.randint(0, n_sel, (2, cfg.n_kv_heads, T, n_take), device="cuda")
    got = _selection_triton_forward(q, k, v, idx, cfg.sel_block)
    exp = C.selection_attention(q.float(), k.float(), v.float(), idx,
                                cfg.n_kv_heads, cfg.sel_block)
    # fp32 online-softmax accumulates in a different order than the reference,
    # so a few-ulp reassociation gap is expected (not a kernel bug); bf16 is looser
    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (3e-3, 1e-2)
    torch.testing.assert_close(got.float(), exp, atol=atol, rtol=rtol)


@gpu
@cuda
def test_full_module_cuda_matches_reference():
    cfg = NSAConfig(dim=64, n_heads=4, n_kv_heads=2, cmp_block=16, cmp_stride=8,
                    sel_block=16, top_n=4, window=32)
    torch.manual_seed(0)
    ref = NSAReferenceAttention(cfg).cuda()
    mod = NSAttention(cfg).cuda().load_reference_weights(ref)
    x = torch.randn(2, 128, cfg.dim, device="cuda")
    torch.testing.assert_close(mod(x), ref(x), atol=1e-3, rtol=1e-3)


def test_triton_availability_reported():
    """Documents the environment: Triton present iff we expect kernel speedups."""
    if torch.cuda.is_available():
        assert _HAS_TRITON, "CUDA present but Triton missing — install triton"
