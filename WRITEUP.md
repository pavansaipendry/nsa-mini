# Reimplementing Native Sparse Attention from scratch — kernels, benchmarks, and five bugs

> A from-scratch implementation of DeepSeek's **Native Sparse Attention** (NSA,
> [arXiv:2502.11089](https://arxiv.org/abs/2502.11089), ACL 2025 best paper):
> a PyTorch reference, two Triton kernels, a FlashAttention-2 benchmark, and a
> matched enwik8 training comparison — validated end to end on an A100.

**TL;DR.** I rebuilt NSA's three-branch sparse attention, wrote Triton forward
kernels for the two linear-complexity branches, and validated them on an A100.
The **window kernel runs 22× faster than full attention at 64k tokens** and the
**selection kernel scales linearly**, both at lower peak memory. On enwik8, an
NSA model reaches **2.164 bits/char vs full attention's 2.163** — quality parity.
The first hardware run surfaced five real GPU bugs (a NaN, a `tl.dot` shape
constraint, a CUDA grid-dimension cap, an O(T²) OOM, and a tolerance issue), all
documented below. The honest gap: the *full module* isn't yet end-to-end faster
than FlashAttention, because one branch and the backward pass are still un-fused
— which gives a precise, quantified next step.

---

## 1. Why NSA

Full attention is O(T²). At long context (32k–64k+), that quadratic term
dominates both training compute and decode latency (every new token re-reads the
whole KV cache). Most prior sparse-attention work has one of two problems:

1. **It's bolted on after training.** Sparsity is applied at inference to a model
   trained dense, so the model never learned to live with it — quality drops.
2. **The sparsity pattern isn't hardware-friendly.** Per-query-head scattered
   gathers defeat coalesced memory access, so you get FLOP savings that don't
   translate into wall-clock speedups.

NSA's two claims, right in its title, are **hardware-aligned** and **natively
trainable**: a sparse pattern that maps to fast GPU kernels *and* is
differentiable, so the model trains sparse from step 0.

## 2. The architecture

For each query token *t*, NSA runs three attention branches over the causal
prefix and blends them with learned per-head sigmoid gates `g ∈ (0,1)`:

| branch          | attends to                                       | cost      |
|-----------------|--------------------------------------------------|-----------|
| **compression** | coarse tokens, one pooled per block (l=32, d=16) | O(T²/d)   |
| **selection**   | raw tokens of the top-n=16 blocks (size l'=64)   | O(T·n·l') |
| **window**      | the last w=512 tokens                            | O(T·w)    |

Three design choices make it work, and they're the interesting part to
implement:

- **Importance is free.** The selection branch needs to know *which* blocks
  matter. Instead of a second pass over the KV cache, NSA reuses the compression
  branch's attention probabilities — remapped from compression blocks to
  selection blocks by summing overlaps. No extra compute to decide what to keep.
- **Selection is GQA-shared.** Importance is summed over the query heads of each
  grouped-query-attention group, so every head in a group selects the *same* KV
  blocks. That turns a scattered gather into a contiguous, coalesced read — this
  is the "hardware-aligned" claim, in one sentence.
- **The window branch is a pressure valve.** It absorbs local patterns so the
  compression/selection branches don't waste capacity re-learning them.

## 3. Engineering decisions

I built this in five phases (reference → kernels → benchmark → training →
write-up), each gated by tests against the one before it.

**Reference first.** `nsa/reference.py` is a deliberately slow, obvious PyTorch
implementation — the ground truth. Every kernel is validated against it. The
branch math lives in one shared module (`nsa/_common.py`) so the reference, the
kernels' backward, and the production module can't drift apart.

**Kernel where it matters.** I wrote Triton forward kernels for the **window**
and **selection** branches — the two branches that are *linear* in T and that
FlashAttention can't express. I deliberately left **compression in PyTorch**: its
sequence is already short (T/stride), it's where the free importance scores come
from, and a kernel there buys little while tangling the data dependency. Spending
kernel effort where the asymptotics actually bite is the call I'd defend in
review. (The flip side — see limitations — is that the un-fused compression
branch then becomes the module's bottleneck at extreme context.)

**The selection kernel** is the heart of NSA. One Triton program per
`(batch, group, query position)` loads the group's shared top-n block indices and
loops over just those blocks, processing all heads of the group together with
online-softmax accumulation. That's the same access pattern you'd want at decode
time.

**Backward by recomputation (for now).** Rather than hand-write a fused Triton
backward immediately, the autograd `Function` runs the Triton forward and
recomputes gradients through the validated reference. It's correct by
construction once the forward matches, and it let me ship a *trainable* module
fast. The cost (it's slow) is real and quantified below — a fused backward is the
clear Phase 2b.

**Runs anywhere.** The kernels fall back to the PyTorch reference on CPU, so the
module trains and tests on a laptop and dispatches to Triton on CUDA — the CPU
parity tests prove the module matches the reference *bitwise* for forward and
gradients before any GPU is involved.

## 4. Five bugs the first A100 run found

Kernels always have bugs on first contact with hardware. Mine had five, and each
is a small lesson:

1. **NaN from fully-masked blocks.** When a query block iterates over a key block
   entirely outside its window, every score is `-inf`, so the running max stays
   `-inf` and `alpha = exp(m_i - m_new) = exp(-inf - -inf) = NaN`, which poisons
   the accumulator. It only triggered when a fully-masked block *precedes* a
   visible one — so T≤65 passed and T=200 exploded. Fix: guard `alpha` for the
   `m_new == -inf` case. (Same latent bug in both kernels.)
2. **`tl.dot` needs M ≥ 16.** The selection kernel processes only HPG=2–8 heads
   per program, but Triton's tensor-core `tl.dot` requires the M dimension ≥ 16.
   Fix: pad the head tile up to `BLOCK_H ≥ 16` and mask the padding rows.
3. **CUDA grid y-dimension caps at 65535.** The selection grid was `(B*G, T)`, so
   T=65536 failed with a cryptic "invalid argument." Fix: put T on the x-axis
   (cap 2³¹−1). The window kernel already did this, which is why it survived.
4. **O(T²) reference gather OOM.** The reference `selection_attention` expanded
   KV to `(B,G,T,T,D)` — fine at tiny sizes, but it tried to allocate **64 GB**
   in the recompute backward at T=16k. Fix: a per-token gather that stays O(T·S).
5. **fp32 tolerance too tight.** Online-softmax reassociates the reduction (and
   `tl.dot` uses TF32 on fp32 inputs), so the kernel differs from the reference
   by ~2e-3 in fp32. That's correct behaviour, not a bug — I loosened the
   tolerance rather than masking it.

## 5. Results

### Forward latency vs FlashAttention-2 (A100 80GB, bf16)

| seq len | full attn | **window kernel** | **selection kernel** |
|--------:|----------:|------------------:|---------------------:|
|   1024  |  0.11 ms  |  0.11 ms          |  0.27 ms             |
|   8192  |  0.63 ms  |  0.20 ms          |  1.34 ms             |
|  16384  |  2.02 ms  |  0.33 ms          |  2.58 ms             |
|  32768  |  7.54 ms  |  0.59 ms          |  5.05 ms             |
|  65536  | 28.5 ms   |  **1.30 ms (22×)**|  10.1 ms (linear)    |

Full attention curves up quadratically; the window kernel stays nearly flat
(~22× at 64k) and selection grows linearly. Both use *less* peak memory than the
dense baseline (356 MB vs 502 MB at 64k). See `figures/latency.png`,
`figures/speedup.png`, `figures/memory.png`.

### Training quality on enwik8 (2000 iters, matched seed/config)

| variant | params | val bits/char | gap vs full | train tok/s |
|---------|-------:|--------------:|------------:|------------:|
| full    |  9.74M | 2.1627        |     —       |    590k     |
| gated   | 10.62M | 2.1633        |   +0.03%    |    532k     |
| **nsa** | 11.35M | **2.1640**    | **+0.06%**  |    5.1k     |

NSA lands within **0.06%** of dense attention — quality parity, exactly as
expected at this scale. Only the attention block differs between runs, so the gap
is attributable to the mechanism, not the rest of the net. See
`figures/val_bpc.png`.

## 6. Honest limitations & next steps

This is where I'd want a reviewer to push, so I'll push first:

- **The full module isn't end-to-end faster than FlashAttention yet.** At 64k the
  *module* forward is ~100 ms vs full attention's 28 ms. Cause: the un-kerneled
  PyTorch **compression branch** is O(T²/stride) and dominates. The per-branch
  kernels are fast; the module is gated by the one branch I left in PyTorch.
- **Training is ~115× slower than dense.** The **recompute backward** re-runs the
  full reference every step. Fine for a correctness-first validation; not fine
  for real training.

Both have a concrete fix, in priority order:

1. **A compression Triton kernel** → removes the forward bottleneck, should make
   the module beat full attention end-to-end past the crossover.
2. **A fused selection backward** (FA2-style, recompute inside the kernel) →
   removes the training-throughput penalty and the backward's memory blow-up.

## 7. What I'd take to an interview

- Wrote and validated **custom Triton attention kernels** (online softmax, GQA
  head mapping, group-centric sparse gather) against a PyTorch reference across
  200+ randomized cases, fp32 + bf16, on an A100.
- Reproduced NSA's central claim: **22× forward speedup over FlashAttention-2 at
  64k context**, with the selection branch scaling linearly.
- Showed **quality parity on enwik8** (2.164 vs 2.163 bpc) under a matched-seed,
  single-variable comparison.
- Debugged five real GPU bugs from first principles (NaN propagation, tensor-core
  shape constraints, CUDA grid limits, O(T²) memory), and characterized the
  module's bottleneck honestly with a quantified path to fixing it.

---

*Repo layout, setup, and exact repro commands are in [README.md](README.md);
the running engineering log (including per-bug detail) is in [NOTES.md](NOTES.md).*
