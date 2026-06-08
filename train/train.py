"""Train and compare attention variants under identical settings (Phase 4).

Trains a small GPT with one of {full, gated, nsa} attention on enwik8 (or
shakespeare / synthetic) and logs bits-per-char, throughput (tokens/s) and peak
memory. Same seed + same hyperparameters across variants => any bpc gap is the
attention mechanism.

Examples (RunPod A100):
    # matched 3-way comparison at the standard context length
    python -m train.train --attn full  --dataset enwik8 --out_dir train/out/full
    python -m train.train --attn gated --dataset enwik8 --out_dir train/out/gated
    python -m train.train --attn nsa   --dataset enwik8 --out_dir train/out/nsa

    # long-context throughput run (NSA's home turf)
    python -m train.train --attn nsa  --dataset enwik8 --block_size 8192 --window 512
    python -m train.train --attn full --dataset enwik8 --block_size 8192

Bits-per-char = cross_entropy / ln(2)  (loss is natural-log nats per byte).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from train.data import get_batch, prepare
from train.model import GPT, LMConfig

LN2 = math.log(2)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def estimate_loss(model, splits, block_size, batch_size, device, eval_iters):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(data, block_size, batch_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attn", choices=["full", "gated", "nsa"], default="nsa")
    p.add_argument("--dataset", choices=["enwik8", "shakespeare", "synthetic"],
                   default="enwik8")
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--eval_interval", type=int, default=500)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--block_size", type=int, default=512)
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--n_heads", type=int, default=6)
    p.add_argument("--n_kv_heads", type=int, default=2)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--sel_block", type=int, default=64)
    p.add_argument("--top_n", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out_dir", default="train/out/run")
    args = p.parse_args()

    device = pick_device()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)

    train_data, val_data, meta = prepare(args.dataset)
    cfg = LMConfig(
        attn=args.attn, vocab_size=meta["vocab_size"], block_size=args.block_size,
        n_layer=args.n_layer, dim=args.dim, n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads, window=args.window, sel_block=args.sel_block,
        top_n=args.top_n,
    )
    model = GPT(cfg).to(device)
    if args.compile and device == "cuda":
        model = torch.compile(model)
    print(f"device={device} attn={args.attn} params={model.num_params()/1e6:.2f}M "
          f"block_size={args.block_size} dataset={args.dataset}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.1)
    amp = (device == "cuda" and args.dtype == "bf16")
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if amp
           else torch.autocast("cpu", enabled=False))

    splits = {"train": train_data, "val": val_data}
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = os.path.join(args.out_dir, "model.pt")
    history, best_val, best_iter, bad = [], float("inf"), 0, 0
    tok_per_iter = args.batch_size * args.block_size
    t0, train_t, train_toks = time.time(), 0.0, 0

    for it in range(args.iters + 1):
        if it % args.eval_interval == 0 or it == args.iters:
            losses = estimate_loss(model, splits, args.block_size,
                                   args.batch_size, device, args.eval_iters)
            tput = train_toks / train_t if train_t > 0 else 0.0
            mem = (torch.cuda.max_memory_allocated() / 1024**2
                   if device == "cuda" else 0.0)
            improved = losses["val"] < best_val - 1e-4
            print(f"[{args.attn}] iter {it:5d} | train {losses['train']:.4f} "
                  f"({losses['train']/LN2:.4f} bpc) | val {losses['val']:.4f} "
                  f"({losses['val']/LN2:.4f} bpc) | {tput/1e3:.1f}k tok/s | "
                  f"{mem:.0f}MB" + ("  * best" if improved else ""))
            history.append(dict(iter=it, train=losses["train"], val=losses["val"],
                                train_bpc=losses["train"] / LN2,
                                val_bpc=losses["val"] / LN2,
                                tok_per_s=tput, peak_mem_mb=mem))
            if improved:
                best_val, best_iter, bad = losses["val"], it, 0
                torch.save(dict(model=model.state_dict(), cfg=cfg.__dict__,
                                best_val=best_val, best_iter=it), ckpt)
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"[{args.attn}] early stop @ {it} "
                          f"(best {best_val/LN2:.4f} bpc @ {best_iter})")
                    break

        xb, yb = get_batch(train_data, args.block_size, args.batch_size, device)
        ts = time.time()
        with ctx:
            _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        train_t += time.time() - ts
        train_toks += tok_per_iter

    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump(dict(args=vars(args), history=history,
                       best_val=best_val, best_val_bpc=best_val / LN2,
                       best_iter=best_iter, params=model.num_params()), f, indent=2)
    print(f"[{args.attn}] done. best val {best_val/LN2:.4f} bpc @ {best_iter} "
          f"-> {ckpt}")


if __name__ == "__main__":
    main()
