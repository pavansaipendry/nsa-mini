"""Aggregate train/out/*/history.json into one comparison table + a loss-curve plot.

    python -m train.compare --runs train/out/full train/out/gated train/out/nsa \
        --out figures/

Prints best bits-per-char, throughput and peak memory per variant and, when
`full` is present, the bpc gap of each variant vs full attention. Writes
figures/val_bpc.png (val bpc vs iter).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(run_dir):
    with open(Path(run_dir) / "history.json") as f:
        d = json.load(f)
    d["name"] = d["args"]["attn"]
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", default="figures/")
    args = p.parse_args()
    runs = [load(r) for r in args.runs]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'variant':<8} {'params':>9} {'best bpc':>9} {'tok/s':>10} "
          f"{'peak MB':>9} {'best@iter':>10}")
    print("-" * 60)
    full_bpc = next((r["best_val_bpc"] for r in runs if r["name"] == "full"), None)
    for r in runs:
        last_tput = r["history"][-1]["tok_per_s"] if r["history"] else 0
        peak = max((h["peak_mem_mb"] for h in r["history"]), default=0)
        line = (f"{r['name']:<8} {r['params']/1e6:>8.2f}M {r['best_val_bpc']:>9.4f} "
                f"{last_tput/1e3:>9.1f}k {peak:>9.0f} {r['best_iter']:>10}")
        if full_bpc and r["name"] != "full":
            gap = 100 * (r["best_val_bpc"] - full_bpc) / full_bpc
            line += f"   ({gap:+.2f}% vs full)"
        print(line)
    print("-" * 60)

    plt.figure(figsize=(7, 5))
    for r in runs:
        its = [h["iter"] for h in r["history"]]
        bpc = [h["val_bpc"] for h in r["history"]]
        plt.plot(its, bpc, "o-", label=r["name"])
    plt.xlabel("iteration")
    plt.ylabel("val bits-per-char")
    plt.title("Attention variants on enwik8")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "val_bpc.png", dpi=150)
    plt.close()
    print(f"wrote val_bpc.png -> {out}")


if __name__ == "__main__":
    main()
