"""Phase 3 microbenchmarks: NSA vs full attention (FlashAttention-2 / SDPA).

Sweeps sequence length and records forward (and optionally forward+backward)
latency and peak memory for:

  * full      — dense causal attention. Uses flash_attn if installed, else
                torch SDPA (which dispatches to the FlashAttention-2 backend on
                CUDA). This is the baseline NSA must beat at long context.
  * nsa       — the full NSAttention module (compression + selection + window).
  * nsa_win   — the sliding-window kernel alone (isolates one linear branch).
  * nsa_sel   — the selection kernel alone (isolates the NSA core).

Writes a tidy CSV (one row per method x seq_len x direction) for bench/plot.py.

Methodology: CUDA-event timing, warmup iters discarded, median of `--iters`
runs, `torch.cuda.synchronize` around the timed region, peak memory via
`torch.cuda.max_memory_allocated`. On CPU it falls back to perf_counter / zero
memory so the harness is runnable (small sizes) without a GPU — for plumbing
checks only; real numbers come from the A100.

Usage (RunPod):
    python bench/benchmark.py --seq-lens 1024 2048 4096 8192 16384 32768 65536 \
        --dtype bf16 --backward --out bench/results/a100.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nsa import NSAConfig, NSAttention
from nsa.kernels.selection import selection_attention as sel_attn
from nsa.kernels.sliding_window import window_attention as win_attn
from nsa import _common as C

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


# --------------------------------------------------------------------- #
# timing + memory helpers                                                #
# --------------------------------------------------------------------- #

def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_ms(fn, iters: int, warmup: int) -> float:
    """Median wall-clock ms over `iters` runs (CUDA events on GPU)."""
    for _ in range(warmup):
        fn()
    _sync()
    if torch.cuda.is_available():
        times = []
        for _ in range(iters):
            s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        return statistics.median(times)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def peak_mem_mb(fn) -> float:
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    _sync()
    return torch.cuda.max_memory_allocated() / 1024**2


# --------------------------------------------------------------------- #
# methods under test                                                     #
# --------------------------------------------------------------------- #

try:
    from flash_attn import flash_attn_func

    _HAS_FLASH = True
except ImportError:
    _HAS_FLASH = False


def _full_attention(q, k, v, n_kv_heads):
    """Dense causal attention; FlashAttention-2 if available, else SDPA."""
    B, H, T, D = q.shape
    rep = H // n_kv_heads
    kf = k.repeat_interleave(rep, dim=1)
    vf = v.repeat_interleave(rep, dim=1)
    if _HAS_FLASH and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        # flash_attn wants (B, T, H, D)
        out = flash_attn_func(
            q.transpose(1, 2), kf.transpose(1, 2), vf.transpose(1, 2), causal=True
        )
        return out.transpose(1, 2)
    return F.scaled_dot_product_attention(q, kf, v.repeat_interleave(rep, dim=1),
                                          is_causal=True)


def build_methods(cfg, q, k, v, x, model):
    """Return {name: callable} closures, each computing one forward."""
    G = cfg.n_kv_heads
    n_sel = (q.shape[2] + cfg.sel_block - 1) // cfg.sel_block
    n_take = min(cfg.top_n, n_sel)
    idx = torch.randint(0, n_sel, (q.shape[0], G, q.shape[2], n_take),
                        device=q.device)
    return {
        "full": lambda: _full_attention(q, k, v, G),
        "nsa": lambda: model(x),
        "nsa_win": lambda: win_attn(q, k, v, G, cfg.window),
        "nsa_sel": lambda: sel_attn(q, k, v, idx, G, cfg.sel_block),
    }


# --------------------------------------------------------------------- #

def run(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = DTYPES[args.dtype]
    cfg = NSAConfig(
        dim=args.dim, n_heads=args.heads, n_kv_heads=args.kv_heads,
        cmp_block=32, cmp_stride=16, sel_block=64, top_n=16, window=512,
    )
    print(f"device={dev} dtype={args.dtype} flash={_HAS_FLASH} "
          f"dim={cfg.dim} H={cfg.n_heads} G={cfg.n_kv_heads} D={cfg.head_dim}")

    rows = []
    model = NSAttention(cfg).to(dev).to(dtype).eval()
    for T in args.seq_lens:
        torch.manual_seed(0)
        D = cfg.head_dim
        q = torch.randn(args.batch, cfg.n_heads, T, D, device=dev, dtype=dtype)
        k = torch.randn(args.batch, cfg.n_kv_heads, T, D, device=dev, dtype=dtype)
        v = torch.randn(args.batch, cfg.n_kv_heads, T, D, device=dev, dtype=dtype)
        x = torch.randn(args.batch, T, cfg.dim, device=dev, dtype=dtype)
        methods = build_methods(cfg, q, k, v, x, model)

        for name, fn in methods.items():
            try:
                with torch.no_grad():
                    lat = time_ms(fn, args.iters, args.warmup)
                    mem = peak_mem_mb(fn)
                rows.append(dict(method=name, seq_len=T, direction="fwd",
                                 latency_ms=round(lat, 4), peak_mem_mb=round(mem, 2)))
                print(f"  T={T:>6} {name:<8} fwd  {lat:8.3f} ms  {mem:8.1f} MB")
            except RuntimeError as ex:  # OOM at long T for the dense baseline
                print(f"  T={T:>6} {name:<8} fwd  FAILED: {str(ex)[:60]}")
                rows.append(dict(method=name, seq_len=T, direction="fwd",
                                 latency_ms="", peak_mem_mb="OOM"))

            if args.backward and name in ("full", "nsa"):
                # enable grad on exactly the inputs this method's forward reads
                if name == "full":
                    for t in (q, k, v):
                        t.requires_grad_(True)
                else:
                    x.requires_grad_(True)

                def fwd_bwd(fn=fn):
                    out = fn()
                    out.sum().backward()

                try:
                    lat = time_ms(fwd_bwd, args.iters, args.warmup)
                    rows.append(dict(method=name, seq_len=T, direction="fwdbwd",
                                     latency_ms=round(lat, 4), peak_mem_mb=""))
                    print(f"  T={T:>6} {name:<8} bwd  {lat:8.3f} ms")
                except RuntimeError as ex:
                    print(f"  T={T:>6} {name:<8} bwd  FAILED: {str(ex)[:60]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "seq_len", "direction",
                                          "latency_ms", "peak_mem_mb"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} rows -> {out}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-lens", type=int, nargs="+",
                   default=[512, 1024, 2048, 4096, 8192])
    p.add_argument("--dtype", choices=DTYPES, default="bf16")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--backward", action="store_true")
    p.add_argument("--out", default="bench/results/bench.csv")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
