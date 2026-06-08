# nsa-mini

Implementation of **Native Sparse Attention** (DeepSeek, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089), ACL 2025 best paper) — a pure-PyTorch reference, Triton kernels, and honest benchmarks against FlashAttention-2.

## Status

- [x] Phase 0 — repo + paper notes ([NOTES.md](NOTES.md))
- [x] Phase 1 — pure-PyTorch reference (`nsa/reference.py`) + correctness tests
- [ ] Phase 2 — Triton kernels (`nsa/kernels/`): sliding window → compression → selection
- [ ] Phase 3 — microbenchmarks vs FlashAttention-2 (latency/memory vs seq len, crossover analysis)
- [ ] Phase 4 — training validation on enwik8 (vs full attention + gated attention baselines)
- [ ] Phase 5 — packaging + write-up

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
uv pip install -e ".[dev]"
pytest                      # CPU correctness suite
pytest -m gpu               # kernel tests (CUDA box, e.g. RunPod A100)
```
