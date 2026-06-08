# nsa-mini

Implementation of **Native Sparse Attention** (DeepSeek, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089), ACL 2025 best paper) — a pure-PyTorch reference, Triton kernels, and honest benchmarks against FlashAttention-2.

📝 **[Read the write-up →](WRITEUP.md)** — the story, the kernels, the five bugs, and the results.

**Validated on an A100:** window kernel **22× faster than full attention at 64k**, selection scales linearly, and an NSA model reaches **quality parity on enwik8** (2.164 vs 2.163 bpc).

## Status

- [x] Phase 0 — repo + paper notes ([NOTES.md](NOTES.md))
- [x] Phase 1 — pure-PyTorch reference (`nsa/reference.py`) + correctness tests
- [x] Phase 2 — Triton kernels (`nsa/kernels/`): sliding window + selection (forward), recompute backward; CPU parity proven, GPU validation pending RunPod
- [x] Phase 3 — benchmark harness (`bench/`): latency + peak-memory sweep vs FlashAttention-2/SDPA, plots with crossover annotation; plumbing CPU-tested, real numbers pending RunPod
- [x] Phase 4 — training harness (`train/`): matched 3-way {full, gated, nsa} on enwik8. **Validated on A100** — NSA reaches 2.164 bpc vs full's 2.163 (quality parity); recompute backward makes training ~115x slower (motivates Phase 2b)
- [x] Phase 5 — packaging + write-up ([WRITEUP.md](WRITEUP.md), figures, installable package)

## Validated results (A100 80GB)

**Kernels (forward, bf16, vs FlashAttention-2 backend):**
| seq len | full attn | NSA window kernel | NSA selection kernel |
|--------:|----------:|------------------:|---------------------:|
|   8192  |  0.63 ms  |    0.20 ms        |     1.34 ms          |
|  65536  | 28.5 ms   |  **1.30 ms (22x)**|    10.1 ms (linear)  |

**Training (enwik8, 2000 iters, matched):** full 2.1627 bpc · gated 2.1633 · nsa **2.1640** (+0.06%, parity).

Honest scope: the per-branch kernels are fast and correct; the full module is
still bottlenecked by the un-kerneled PyTorch compression branch (forward) and
the recompute backward (training). Next: a compression Triton kernel + a fused
selection backward. See [NOTES.md](NOTES.md) for the full results and the five
bugs found on first hardware run.

## What NSA is (one paragraph)

For every query token, NSA runs three attention branches over the causal prefix — (1) **compression**: coarse tokens pooled from overlapping KV blocks, (2) **selection**: the raw tokens of the top-n most important blocks, where importance is read off the compression branch's attention scores for free and shared across each GQA group, and (3) a **sliding window** — then combines them with learned per-head sigmoid gates. The GQA-shared block selection is what makes the sparse gather hardware-friendly, and the whole thing is differentiable, so the model *trains* sparse instead of having sparsity bolted on after.

## Layout

```
nsa/reference.py   slow-but-obvious ground truth (do not optimize)
nsa/kernels/       Triton kernels, validated against the reference
tests/             correctness gates (CPU, tiny sizes; GPU tests marked `gpu`)
bench/             FA2 comparison benchmarks (Phase 3)
train/             enwik8 training harness wiring (Phase 4)
```

## Dev setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"          # CPU dev (Mac)
python -m pytest -m "not gpu"        # CPU correctness + module/kernel parity

# on RunPod A100:
pip install -e ".[dev,kernels]"
python -m pytest -m gpu              # Triton-vs-reference correctness matrix
python scripts/gpu_smoke.py          # quick correctness + latency sanity check
```

> The kernels run Triton on CUDA and transparently fall back to the PyTorch
> reference on CPU, so `NSAttention` trains and tests anywhere. The CPU parity
> tests prove the module matches `NSAReferenceAttention` bitwise for forward and
> gradients; the GPU tests prove the Triton inner loops match the reference.

## Benchmarks (Phase 3)

```bash
# on RunPod A100, after pip install -e ".[dev,kernels,bench]"
python -m bench.benchmark --seq-lens 1024 2048 4096 8192 16384 32768 65536 \
    --dtype bf16 --backward --out bench/results/a100.csv
python -m bench.plot --csv bench/results/a100.csv --out figures/
```

Compares the full NSA module and each kernel branch against dense causal
attention (FlashAttention-2 if `flash-attn` is installed, else the SDPA flash
backend). NSA is *expected to lose below a crossover sequence length* and win
above it — `bench/plot.py` annotates that crossover rather than hiding it.

## Training validation (Phase 4)

Same GPT, same seed, same hyperparameters — only the attention block swaps —
so any bits-per-char gap is attributable to attention.

```bash
# matched 3-way comparison at the standard context length (RunPod A100)
python -m train.train --attn full  --dataset enwik8 --out_dir train/out/full
python -m train.train --attn gated --dataset enwik8 --out_dir train/out/gated
python -m train.train --attn nsa   --dataset enwik8 --out_dir train/out/nsa
python -m train.compare --runs train/out/full train/out/gated train/out/nsa --out figures/

# long-context throughput run (NSA's home turf)
python -m train.train --attn nsa  --dataset enwik8 --block_size 8192
python -m train.train --attn full --dataset enwik8 --block_size 8192
```

At this scale expect NSA bpc ≈ full attention, with its throughput/memory edge
showing at long `--block_size`. The `synthetic` dataset runs offline for a quick
pipeline check (`--dataset synthetic`).
