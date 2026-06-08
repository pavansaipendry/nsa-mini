# NSA paper notes — arXiv:2502.11089

Working notes for the write-up. Sections marked TODO get filled as phases land.

## The problem

Full attention is O(T²); at 64k context it dominates both training compute and
decode latency (KV cache reads). Prior sparse attention mostly (a) applies
sparsity only at inference on a model trained dense, so the model never learns
to live with it, and/or (b) chooses sparsity patterns that don't map to fast
GPU kernels (per-query-head scattered gathers defeat coalesced memory access).

NSA's two claims, in the title: **hardware-aligned** and **natively trainable**.

## Architecture

Per query token t, three branches over the causal prefix, combined with
learned per-head sigmoid gates g ∈ (0,1):

| branch       | what it attends to                                   | params (paper)        |
|--------------|------------------------------------------------------|-----------------------|
| compression  | pooled tokens, one per block of l=32, stride d=16    | MLP phi w/ pos enc    |
| selection    | raw tokens of top-n=16 blocks of size l'=64          | none (reuses cmp)     |
| window       | last w=512 tokens                                    | none                  |

Key tricks:

1. **Free importance scores.** Selection-block importance = compression-branch
   attention probabilities, remapped from (l=32, d=16) blocks to l'=64 blocks
   by summing overlaps. No extra pass over the KV cache to decide what to keep.
2. **GQA-shared selection.** Importance is summed over the query heads of a
   group, so all heads in a group load the *same* KV blocks → contiguous,
   shared memory reads → a kernel that's actually fast, not just FLOP-sparse.
3. **Branch isolation via gates.** Window branch absorbs local patterns so the
   compression/selection branches aren't forced to learn them ("shortcut
   learning" prevention); gates let each head mix branches per position.

Causality detail that matters for implementation: a compression block is
visible to query t only when it lies *entirely* in the past (block_end < t).
Recent/partial-block tokens are the window branch's job. The selection branch
masks within the current block (tokens > t invisible).

## Reference-implementation deviations (ours)

- phi = single Linear over the flattened block, no intra-block pos encoding.
- Force-included blocks: {block 0, block containing t} (paper: initial + 2 local).
- Selection indices computed from detached compression probs (selection is
  discrete top-k either way; gradients flow to compression via its own branch
  output, matching the paper's trainability story).

## Results to reproduce (scaled down)

- Speedup vs FA2 grows with sequence length; there is a crossover below which
  NSA is *slower* (paper benches at 8k–64k). Report our A100 crossover honestly.
- Quality: at our 50–125M / enwik8 scale, expect parity with full attention,
  not the paper's wins (those needed 27B-scale pretraining). Throughput and
  memory at 8k–16k context are where our wins should show.

## Kernel design log (Phase 2)

Decision: write Triton forward kernels for the two **linear-in-T** branches
(window, selection) and keep compression in PyTorch. Compression's sequence is
T/stride (short) so it isn't the bottleneck, and it produces the importance
scores for selection — fusing it would tangle that data dependency for little
gain. Honest framing, not a gap; compression-kernel fusion = future work.

**Sliding window** — the FA2 tutorial forward with the key-block loop clamped to
[t-window+1, t]. GQA via kv_head = q_head // (H//G). Online softmax, fp32
accumulate, boundary-masked `tl.load`. Clamping the loop *is* the speedup.

**Selection** — grid = (B*G, T): one program per query position, processing all
HPG heads of the group together. Loads the group's shared top-n block indices,
loops those blocks (sel_block raw tokens each), online-softmax accumulate, masks
out-of-range + non-causal (tok > t) tokens. Group-shared indices => contiguous
KV reads (the "hardware-aligned" claim) and matches the decode access pattern.

**Backward (both)** — recomputation through nsa._common (Phase 2a): forward runs
Triton, backward re-derives grads via the validated reference under enable_grad.
Correct by construction once the Triton forward matches the reference (which the
GPU tests check). Fused Triton backward = Phase 2b. At our training scale the
recompute backward is fine; it costs a forward recompute, not correctness.

Validation: CPU parity tests (tests/test_kernels.py) prove NSAttention ==
NSAReferenceAttention bitwise (fwd + grads) via the fallback path; GPU tests
(`-m gpu`) prove Triton fwd == reference across T (incl. 65, 200 — ragged),
fp32 + bf16. GPU run pending RunPod.

## Benchmark methodology (Phase 3)

Harness: bench/benchmark.py sweeps seq len, records forward (and fwd+bwd)
latency + peak memory for {full, nsa, nsa_win, nsa_sel}. CUDA-event timing,
warmup discarded, median of N iters, synchronize around the timed region,
peak memory via reset_peak_memory_stats + max_memory_allocated. Baseline `full`
uses flash_attn_func when installed (fp16/bf16), else SDPA flash backend. OOM at
long T for the dense baseline is caught and recorded (that's a result, not a
crash). bench/plot.py emits latency (log-log), speedup-vs-full (with crossover
annotated), and memory plots from the CSV.

What to expect / report honestly: NSA is slower than FA2 below a crossover seq
len (fixed sparse-branch overhead dominates when T is short); the win shows up
at long context where full attention is O(T²). Report the A100 crossover, don't
bury it. nsa_win / nsa_sel isolate each kernel so we can attribute cost. The
recompute backward means nsa fwd+bwd won't show NSA's true training-memory
advantage yet — note this; Phase 2b (Triton backward) is where that lands.

## Benchmark results (Phase 3) — TODO (fill from A100 run)

## Training methodology (Phase 4)

train/ harness: one GPT (learned token+pos embeddings, pre-LN, weight-tied head)
with a pluggable attention block — {full, gated, nsa}. Only attention swaps, so
bpc differences are the mechanism, not the net. Same seed + hyperparameters
across variants. enwik8 byte-level, report bits-per-char = CE/ln2. Logs val bpc,
tokens/s, peak memory; AdamW, grad clip, bf16 autocast, early stopping.
train/compare.py prints the table (params/bpc/tput/mem/gap-vs-full) + loss plot.

Two runs:
  1. matched context (block_size 512): expect nsa bpc ≈ full ± noise, gated a
     hair better than full (the sibling project's result). The point is parity,
     not a win — quality wins need the paper's 27B scale.
  2. long context (block_size 8192): where nsa's throughput/memory edge appears
     vs full. Caveat: the recompute backward (Phase 2a) inflates nsa's training
     memory, so the *training-memory* win is understated until Phase 2b; the
     forward/inference numbers (Phase 3) are the clean story for now.

nsa has slightly more params (compression linears + gates) — report counts so
the comparison is honest rather than pretending they're identical.

## Training results (Phase 4) — TODO (fill from A100 run)
