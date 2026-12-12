"""Score trained card-native MoE arms: quality and simulated speed on the CoreS3.

    uv run python -m research.cardmoe.evaluate --tag p1 [--tokens 4096]

For each runs/cardmoe-*-<tag>-s*.pt: validation loss as trained and with the board's
skipping of weak second experts, then each token's experts on the validation text, read
ahead the way the arm allows, through research/cardmoe/sim.py:

  gpu, fine   the board's guess: the next layer's router on this layer's state, top 1
  now         every layer's experts known at the start of the token
  next        the next token's experts known during this one, read from its last layer on
  loop        all its experts fit in the flash and PSRAM below, so once they are loaded it
              reads nothing: compute only, from the experts each token uses

Memory is matched to TinyMoE on the board in proportion: flash holds 12/80 of the gpu arm's
routed expert weights (a fine arm's shared experts come out of that first) and PSRAM caches
18/80 of them.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from research.cardmoe.model import Config, MoeLM
from research.cardmoe.model import run_swiglu
from research.cardmoe.sim import NS_PER_WEIGHT, Board, simulate
from research.tinystories.train import Batcher, get_device, variant_dir

SKIP = 0.2
FLASH_SHARE, CACHE_SHARE = 12 / 80, 18 / 80


@torch.no_grad()
def val_loss(model, batcher, iters):
    batcher.rng = np.random.default_rng(1234)
    return sum(model(*batcher())[2]["lm"].item() for _ in range(iters)) / iters


@torch.no_grad()
def trace(model, ids, window):
    """One token dict per position of ids, in windows of `window`, as sim.Sim.token reads them."""
    cfg, L = model.cfg, model.cfg.n_layers
    out = []
    for s in range(0, len(ids), window):
        idx = torch.tensor(ids[s:s + window], device=model.cos.device)[None]
        T = idx.shape[1]
        x = model.tok_emb(idx)
        rl = model.token_router(idx) if model.token_router is not None else None
        need = [[None] * L for _ in range(T)]
        guess = [[] for _ in range(T)]
        for l, blk in enumerate(model.blocks):
            x = x + blk.attn(blk.attn_norm(x), model.cos, model.sin)
            h = blk.ffn_norm(x)
            logits = rl[:, :, l] if rl is not None else blk.router(h)
            wts, sel = logits.float().softmax(-1).topk(2, -1)
            wts = wts / wts.sum(-1, keepdim=True)
            weak = (wts[..., 1] < SKIP)[0].tolist()
            sel = sel[0].tolist()
            for t in range(T):
                need[t][l] = sel[t][:1] if weak[t] else sel[t]
            if rl is None and l + 1 < L:     # the board's guess at the next layer, top 1
                nb = model.blocks[l + 1]
                g = nb.router(nb.ffn_norm(x)).argmax(-1)[0].tolist()
                for t in range(T):
                    guess[t].append((l, l + 1, [g[t]]))
            wts = torch.where(torch.tensor(weak, device=wts.device)[None, :, None],
                              torch.tensor([1.0, 0.0], device=wts.device), wts).to(h.dtype)
            B, _, D = h.shape
            y = blk.experts(h.reshape(-1, D), torch.tensor(sel, device=h.device), wts.reshape(-1, 2)).view(B, T, D)
            if cfg.shared_ffn:
                y = y + run_swiglu(blk.shared, h)
            x = x + y
        for t in range(T):
            out.append(dict(need=need[t], pref=guess[t]))
    if cfg.arm == "now":
        for tok in out:
            tok["pref"] = [(-1, l, tok["need"][l]) for l in range(L)]
    if cfg.arm == "next":
        for i, tok in enumerate(out):
            tok["pref"] = []
            if i + 1 < len(out):
                tok["next"] = [(L - 1, l, out[i + 1]["need"][l]) for l in range(L)]
    return out


def board_for(model):
    cfg, b = model.cfg, model.budget()
    gpu_expert = 3 * cfg.d_model * cfg.ffn
    routed_total = cfg.n_layers * cfg.n_experts * gpu_expert       # the gpu arm's, for every arm
    flash = FLASH_SHARE * routed_total - (cfg.n_layers * b["shared_weights"] if cfg.fine else 0)
    n_pinned = max(0, int(flash // b["expert_weights"]))
    n_bufs = int(CACHE_SHARE * routed_total // b["expert_weights"])
    board = Board(n_layers=cfg.n_layers, n_experts=b["n_experts"], expert_weights=b["expert_weights"],
                  attn_weights=b["attn_weights"], shared_weights=b["shared_weights"],
                  head_weights=b["head_weights"], n_bufs=n_bufs)
    return board, n_pinned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tokens", type=int, default=4096, help="tokens simulated after the 4,096 used to pin")
    ap.add_argument("--eval-iters", type=int, default=40)
    a = ap.parse_args()

    device = get_device()
    rows = []
    for path in sorted(glob.glob(f"runs/cardmoe-*-{a.tag}*-s*.pt")):
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = Config(**ck["cfg"])
        model = MoeLM(cfg).to(device).eval()
        model.load_state_dict(ck["state"])
        val_b = Batcher("val", 16, cfg.seq_len, device, variant_dir(cfg.vocab_size))
        full = val_loss(model, val_b, a.eval_iters)
        model.set_skip(SKIP)
        board_loss = val_loss(model, val_b, a.eval_iters)
        ids = np.asarray(val_b.data[: 4096 + a.tokens], dtype=np.int64).tolist()
        row = dict(run=ck["name"], arm=cfg.arm, stick=cfg.stick, loss=full, board_loss=board_loss)
        if cfg.arm == "dense":
            b = model.budget()
            s = (b["attn_weights"] + b["shared_weights"]) * cfg.n_layers + b["head_weights"]
            row.update(s_per_token=s * NS_PER_WEIGHT, reads_per_token=0.0, wait_per_token=0.0)
        elif cfg.arm == "loop":
            board, n_pinned = board_for(model)
            b, unique = model.budget(), cfg.loop_blocks * cfg.n_experts
            assert unique <= n_pinned + board.n_bufs, f"{unique} experts, room for {n_pinned + board.n_bufs}"
            tr = trace(model, ids[4096:], cfg.seq_len)
            uses = sum(len(x) for t in tr for x in t["need"]) / len(tr)
            s = b["attn_weights"] * cfg.n_layers + uses * b["expert_weights"] + b["head_weights"]
            row.update(s_per_token=s * NS_PER_WEIGHT, reads_per_token=0.0, wait_per_token=0.0,
                       uses_per_token=uses, unique_experts=unique, pinned=n_pinned, bufs=board.n_bufs)
        else:
            board, n_pinned = board_for(model)
            r = simulate(board, trace(model, ids, cfg.seq_len), n_pinned)
            row.update(r, pinned=n_pinned, bufs=board.n_bufs)
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    print(f"\n{'run':34s} {'loss':>6s} {'board':>6s} {'s/tok':>6s} {'wait':>6s} {'reads':>6s}")
    for r in rows:
        print(f"{r['run']:34s} {r['loss']:6.3f} {r['board_loss']:6.3f} {r['s_per_token']:6.3f} "
              f"{r['wait_per_token']:6.3f} {r['reads_per_token']:6.2f}")
    with open(f"runs/cardmoe-eval-{a.tag}.json", "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
