"""Datasets for NSA training validation (Phase 4).

Mirrors the gated-attention harness so results are directly comparable:
  * enwik8     — byte-level first 100MB of Wikipedia; 90M/5M train/val split.
                 The standard char/byte-level LM benchmark (report bits-per-char).
  * shakespeare— char-level TinyShakespeare (~1MB); fast sanity dataset.
  * synthetic  — offline, no download: a deterministic pseudo-random byte stream.
                 For plumbing smoke tests only (loss won't meaningfully drop).

All expose:  train, val, meta = prepare(name)   with meta = {vocab_size, ...}
and the shared get_batch(...).
"""

from __future__ import annotations

import os
import urllib.request
import zipfile

import numpy as np
import torch

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)
ENWIK8_URLS = [
    "http://mattmahoney.net/dc/enwik8.zip",
    "https://data.deepai.org/enwik8.zip",
]


def _prepare_enwik8():
    os.makedirs(DATA_DIR, exist_ok=True)
    raw_path = os.path.join(DATA_DIR, "enwik8")
    if not os.path.exists(raw_path):
        zip_path = os.path.join(DATA_DIR, "enwik8.zip")
        if not os.path.exists(zip_path):
            last_err = None
            for url in ENWIK8_URLS:
                try:
                    print(f"Downloading enwik8 (~36MB) from {url}")
                    urllib.request.urlretrieve(url, zip_path)
                    last_err = None
                    break
                except Exception as e:
                    print(f"  failed: {e}")
                    last_err = e
            if last_err is not None:
                raise last_err
        print("Extracting enwik8 ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extract("enwik8", DATA_DIR)

    raw = open(raw_path, "rb").read()
    data = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
    n_train, n_val = 90_000_000, 5_000_000
    meta = dict(vocab_size=256)
    return data[:n_train], data[n_train : n_train + n_val], meta


def _prepare_shakespeare():
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, "input.txt")
    if not os.path.exists(path):
        print(f"Downloading TinyShakespeare -> {path}")
        urllib.request.urlretrieve(SHAKESPEARE_URL, path)
    text = open(path, "r", encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    n = int(len(data) * 0.9)
    return data[:n], data[n:], dict(vocab_size=len(chars))


def _prepare_synthetic(n=2_000_000, vocab_size=256, seed=0):
    """Deterministic offline stream with mild local structure (for smoke tests)."""
    rng = np.random.default_rng(seed)
    data = (np.cumsum(rng.integers(0, 7, size=n)) % vocab_size).astype(np.int64)
    n_train = int(n * 0.9)
    return data[:n_train], data[n_train:], dict(vocab_size=vocab_size)


def prepare(dataset="enwik8"):
    return {
        "enwik8": _prepare_enwik8,
        "shakespeare": _prepare_shakespeare,
        "synthetic": _prepare_synthetic,
    }[dataset]()


def get_batch(split_data, block_size, batch_size, device):
    ix = torch.randint(len(split_data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(split_data[i : i + block_size]) for i in ix])
    y = torch.stack([torch.from_numpy(split_data[i + 1 : i + 1 + block_size]) for i in ix])
    return x.to(device), y.to(device)
