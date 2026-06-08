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

## Kernel design log (Phase 2) — TODO

## Benchmark methodology (Phase 3) — TODO

## Training results (Phase 4) — TODO
