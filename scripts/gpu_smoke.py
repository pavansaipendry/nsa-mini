"""Quick RunPod sanity check: are the Triton kernels correct and faster?

Run on the A100 box after `pip install -e ".[dev,kernels]"`:

    python scripts/gpu_smoke.py

Prints kernel-vs-reference max error per branch and a rough forward-latency
comparison against PyTorch SDPA at a long sequence length. For the full
correctness matrix use `pytest -m gpu`.
"""

import time

import torch

from nsa import NSAConfig, NSAReferenceAttention, NSAttention
from nsa import _common as C
from nsa.kernels.selection import _selection_triton_forward
from nsa.kernels.sliding_window import _window_triton_forward


def _err(a, b):
    return (a.float() - b.float()).abs().max().item()


def main():
    assert torch.cuda.is_available(), "no CUDA device"
    dev = "cuda"
    torch.manual_seed(0)

    cfg = NSAConfig(dim=128, n_heads=8, n_kv_heads=2, cmp_block=32, cmp_stride=16,
                    sel_block=64, top_n=16, window=512)
    B, T, D, G = 1, 4096, cfg.head_dim, cfg.n_kv_heads
    q = torch.randn(B, cfg.n_heads, T, D, device=dev)
    k = torch.randn(B, G, T, D, device=dev)
    v = torch.randn(B, G, T, D, device=dev)

    # --- correctness vs reference ---
    win = _window_triton_forward(q, k, v, cfg.window)
    win_ref = C.window_attention(q, k, v, G, cfg.window)
    print(f"window   max|triton-ref| = {_err(win, win_ref):.2e}")

    n_sel = (T + cfg.sel_block - 1) // cfg.sel_block
    idx = torch.randint(0, n_sel, (B, G, T, cfg.top_n), device=dev)
    sel = _selection_triton_forward(q, k, v, idx, cfg.sel_block)
    sel_ref = C.selection_attention(q, k, v, idx, G, cfg.sel_block)
    print(f"selection max|triton-ref| = {_err(sel, sel_ref):.2e}")

    # --- full module parity ---
    ref = NSAReferenceAttention(cfg).to(dev)
    mod = NSAttention(cfg).to(dev).load_reference_weights(ref)
    x = torch.randn(B, T, cfg.dim, device=dev)
    print(f"module   max|triton-ref| = {_err(mod(x), ref(x)):.2e}")

    # --- rough forward latency: window kernel vs full SDPA ---
    def bench(fn, iters=20):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1e3  # ms

    kq = k.repeat_interleave(cfg.n_heads // G, dim=1)
    sdpa = lambda: torch.nn.functional.scaled_dot_product_attention(
        q, kq, v.repeat_interleave(cfg.n_heads // G, dim=1), is_causal=True
    )
    t_win = bench(lambda: _window_triton_forward(q, k, v, cfg.window))
    t_sdpa = bench(sdpa)
    print(f"\nT={T}: window-kernel {t_win:.3f} ms vs full SDPA {t_sdpa:.3f} ms "
          f"({t_sdpa / t_win:.2f}x)")


if __name__ == "__main__":
    main()
