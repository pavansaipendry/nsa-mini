"""Triton kernels for NSA (Phase 2).

Implementation order (easiest -> hardest):
  1. sliding_window.py — FA2 tutorial kernel + window mask
  2. compression.py    — vanilla attention over the (short) compressed sequence
  3. selection.py      — group-centric gathered-block attention (the NSA core)

Every kernel must pass the correctness matrix in tests/test_kernels.py
against nsa.reference before it is benchmarked.
"""
