"""Train one arm of the card-native MoE experiment on TinyStories.

    uv run python -m research.cardmoe.train --arm next --stick 0.1 --vocab 4096 --seed 0

Run from the repository root. Data, batching, the learning-rate schedule and run records
follow research/tinystories/train.py. Writes runs/cardmoe-<arm>[-<tag>]-s<seed>.pt and .json.
"""
import argparse
import hashlib
import json
import math
import os
import time

import torch

from research.cardmoe.model import ARMS, Config, MoeLM
from research.tinystories.train import RUNS, Batcher, get_device, lr_at, variant_dir


@torch.no_grad()
def evaluate(model, batcher, iters):
    """Mean language-model loss (no auxiliary terms) on the fixed validation batches."""
    model.eval()
    batcher.rng = __import__("numpy").random.default_rng(1234)
    out = sum(model(*batcher())[2]["lm"].item() for _ in range(iters)) / iters
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--stick", type=float, default=0.0)
    ap.add_argument("--balance", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2, help="micro-batches per optimiser step")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-iters", type=int, default=40)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=512)
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument("--loop-blocks", type=int, default=2)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    dataset = variant_dir(args.vocab)
    tok_path = dataset / "tokenizer.json"
    if not os.path.exists(tok_path):
        raise SystemExit(f"{tok_path} missing. Run: uv run python -m research.tinystories.prepare --vocab {args.vocab}")
    tok_sha = hashlib.sha256(open(tok_path, "rb").read()).hexdigest()

    torch.manual_seed(args.seed)
    device = get_device()
    os.makedirs(RUNS, exist_ok=True)
    cfg = Config(arm=args.arm, vocab_size=args.vocab, d_model=args.d_model, n_layers=args.n_layers,
                 ffn=args.ffn, n_experts=args.n_experts, seq_len=args.seq_len,
                 balance=args.balance, stick=args.stick, loop_blocks=args.loop_blocks)
    model = MoeLM(cfg).to(device)
    budget = model.budget()
    print(f"[{args.arm}] {budget}")

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "emb" in n else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
    train_b = Batcher("train", args.batch_size, args.seq_len, device, dataset, seed=args.seed)
    val_b = Batcher("val", args.batch_size, args.seq_len, device, dataset)

    name = f"cardmoe-{args.arm}{'-' + args.tag if args.tag else ''}-s{args.seed}"
    history, best, t0 = [], float("inf"), time.time()
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):   # batch_size x accum sequences a step, in less memory
            _, loss, aux = model(*train_b())
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps - 1:
            vl = evaluate(model, val_b, args.eval_iters)
            best = min(best, vl)
            tok = (step + 1) * args.batch_size * args.accum * args.seq_len
            extra = {k: round(v.item(), 4) for k, v in aux.items()}
            history.append({"step": step, "tokens": tok, "val": vl, **extra})
            print(f"{name} step {step:5d} | tok {tok / 1e6:6.1f}M | val {vl:.4f} | {extra} | "
                  f"{time.time() - t0:5.0f}s", flush=True)

    result = {"arm": args.arm, "seed": args.seed, "tag": args.tag, "config": cfg.__dict__,
              "training": {k: getattr(args, k) for k in ("batch_size", "accum", "steps", "lr", "warmup", "eval_iters",
                                                         "seq_len", "vocab")},
              "tokenizer_sha256": tok_sha, "params": budget, "final_val": history[-1]["val"],
              "best_val": best, "final_ppl": math.exp(history[-1]["val"]),
              "wall_seconds": time.time() - t0, "history": history}
    with open(os.path.join(RUNS, f"{name}.json"), "w") as f:
        json.dump(result, f, indent=2)
    torch.save({"cfg": cfg.__dict__, "state": model.state_dict(), "tokenizer_sha256": tok_sha,
                "name": name, "training": result["training"]}, os.path.join(RUNS, f"{name}.pt"))
    print(f"{name} DONE val={result['final_val']:.4f}")


if __name__ == "__main__":
    main()
