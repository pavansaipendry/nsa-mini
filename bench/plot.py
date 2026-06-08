"""Turn a benchmark CSV into the three headline plots.

    python bench/plot.py --csv bench/results/a100.csv --out figures/

Produces:
  latency.png   — forward latency vs seq len (log-log), one line per method
  speedup.png   — full-attention latency / NSA latency vs seq len; the
                  crossover (speedup crosses 1.0) is annotated honestly
  memory.png    — peak memory vs seq len (log-log)

No pandas dependency — stdlib csv is enough.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "full": "full attention (FA2/SDPA)",
    "nsa": "NSA (full module)",
    "nsa_win": "NSA window kernel",
    "nsa_sel": "NSA selection kernel",
}


def load(csv_path, direction="fwd"):
    """-> {method: {"T": [...], "lat": [...], "mem": [...]}} for one direction."""
    data = defaultdict(lambda: {"T": [], "lat": [], "mem": []})
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r["direction"] != direction:
                continue
            if r["latency_ms"] in ("", None):  # OOM / failed
                continue
            d = data[r["method"]]
            d["T"].append(int(r["seq_len"]))
            d["lat"].append(float(r["latency_ms"]))
            mem = r["peak_mem_mb"]
            d["mem"].append(float(mem) if mem not in ("", "OOM") else float("nan"))
    return data


def plot_latency(data, out):
    plt.figure(figsize=(7, 5))
    for m, d in data.items():
        if d["T"]:
            plt.loglog(d["T"], d["lat"], "o-", label=LABELS.get(m, m))
    plt.xlabel("sequence length")
    plt.ylabel("forward latency (ms)")
    plt.title("NSA vs full attention — forward latency")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "latency.png", dpi=150)
    plt.close()


def plot_speedup(data, out):
    if "full" not in data or "nsa" not in data:
        return
    full = dict(zip(data["full"]["T"], data["full"]["lat"]))
    nsa = dict(zip(data["nsa"]["T"], data["nsa"]["lat"]))
    Ts = sorted(set(full) & set(nsa))
    if not Ts:
        return
    speed = [full[t] / nsa[t] for t in Ts]
    plt.figure(figsize=(7, 5))
    plt.semilogx(Ts, speed, "o-", color="tab:green")
    plt.axhline(1.0, color="gray", ls="--", lw=1)
    # annotate the crossover (first T where NSA becomes faster)
    cross = next((t for t, s in zip(Ts, speed) if s >= 1.0), None)
    if cross is not None:
        plt.axvline(cross, color="tab:red", ls=":", lw=1)
        plt.annotate(f"crossover ~{cross}", (cross, 1.0),
                     textcoords="offset points", xytext=(8, 8), color="tab:red")
    plt.xlabel("sequence length")
    plt.ylabel("speedup over full attention (x)")
    plt.title("NSA forward speedup vs full attention")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "speedup.png", dpi=150)
    plt.close()


def plot_memory(data, out):
    plt.figure(figsize=(7, 5))
    any_mem = False
    for m, d in data.items():
        # keep only points with a real positive memory reading (drops CPU 0s/NaN)
        pts = [(t, y) for t, y in zip(d["T"], d["mem"]) if y == y and y > 0]
        if pts:
            ts, ys = zip(*pts)
            plt.loglog(ts, ys, "o-", label=LABELS.get(m, m))
            any_mem = True
    if not any_mem:
        plt.close()
        return
    plt.xlabel("sequence length")
    plt.ylabel("peak memory (MB)")
    plt.title("NSA vs full attention — peak memory")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "memory.png", dpi=150)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", default="figures/")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = load(args.csv, "fwd")
    plot_latency(data, out)
    plot_speedup(data, out)
    plot_memory(data, out)
    print(f"wrote latency.png, speedup.png, memory.png -> {out}")


if __name__ == "__main__":
    main()
