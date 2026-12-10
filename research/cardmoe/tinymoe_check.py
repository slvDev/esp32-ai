"""Check research/cardmoe/sim.py against TinyMoE on the board.

    python -I research/cardmoe/tinymoe_check.py artifacts/tinymoe [--hf hf_ft] [--tokens 4096]

Runs TinyMoE (board rounding, weak second experts skipped) over the WikiText slice, records
each token's experts and the board's guess (the next layer's router on this layer's state
after attention, top 1), pins the 12 most used experts on the first 4,096 tokens as
export.py does, and simulates the rest. The board measured 1.96 s a token, the card busy
1.17 s of it, compute waiting 0.79 s, and 5.5 expert reads a token.
"""
import argparse
import math
import os
import sys

import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tinymoe"))
sys.path.insert(0, HERE)
from mixtral import Model, clean_wikitext, kv8  # noqa: E402
from sim import Board, simulate  # noqa: E402


def trace_window(m, ids):
    """One token dict per position, as sim.Sim.token reads them."""
    W, T, Dh, H, KV, L, E = m.W, len(ids), m.Dh, m.H, m.KV, m.L, m.E
    x = W["model.embed_tokens.weight"][torch.tensor(ids)]
    pos = torch.arange(T)
    mask = torch.full((T, T), float("-inf")).triu(1)
    need = [[None] * L for _ in range(T)]
    pref = [[] for _ in range(T)]
    for l in range(L):
        p = f"model.layers.{l}."
        h = m.rms(x, W[p + "input_layernorm.weight"])
        q = m.mv(h, W[p + "self_attn.q_proj.weight"]).view(T, H, Dh)
        k = m.mv(h, W[p + "self_attn.k_proj.weight"]).view(T, KV, Dh)
        v = m.mv(h, W[p + "self_attn.v_proj.weight"]).view(T, KV, Dh)
        q, k = m.rope(q, pos), m.rope(k, pos)
        k, v = kv8(k), kv8(v)
        k, v = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
        a = torch.einsum("thd,shd->hts", q, k) / math.sqrt(Dh) + mask
        o = torch.einsum("hts,shd->thd", a.softmax(-1), v).reshape(T, m.D)
        x = x + m.mv(o, W[p + "self_attn.o_proj.weight"])
        h = m.rms(x, W[p + "post_attention_layernorm.weight"])
        wts, sel = (h @ W[p + "block_sparse_moe.gate.weight"].T).softmax(-1).topk(m.TOPK, -1)
        wts = wts / wts.sum(-1, keepdim=True)
        weak = wts[:, 1] < m.skip
        wts = torch.where(weak[:, None], torch.tensor([1.0, 0.0]), wts)
        if l + 1 < L:
            pn = f"model.layers.{l + 1}."
            g = m.rms(x, W[pn + "post_attention_layernorm.weight"]) @ W[pn + "block_sparse_moe.gate.weight"].T
            guess = g.argmax(-1)
        for t in range(T):
            need[t][l] = [int(sel[t, 0])] + ([] if weak[t] else [int(sel[t, 1])])
            if l + 1 < L:
                pref[t].append((l, l + 1, [int(guess[t])]))
        y = torch.zeros_like(h)
        for e in range(E):
            rows, slot = ((sel == e) & (wts > 0)).nonzero(as_tuple=True)
            if len(rows) == 0:
                continue
            pe = p + f"block_sparse_moe.experts.{e}."
            he = h[rows]
            gg = torch.nn.functional.silu(m.mv(he, W[pe + "w1.weight"])) * m.mv(he, W[pe + "w3.weight"])
            y[rows] += wts[rows, slot, None] * m.mv(gg, W[pe + "w2.weight"])
        x = x + y
    return [dict(need=need[t], pref=pref[t]) for t in range(T)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--hf", default="hf_ft")
    ap.add_argument("--tokens", type=int, default=4096, help="tokens scored after the 4,096 used to pin")
    ap.add_argument("--bufs", type=int, default=18)
    ap.add_argument("--pinned", type=int, default=12)
    a = ap.parse_args()

    m = Model(f"{a.art}/{a.hf}").quantised()
    m.act8 = True
    tok = Tokenizer.from_file(f"{a.art}/{a.hf}/tokenizer.json")
    tok.no_truncation()
    ids = tok.encode(clean_wikitext(open(f"{a.art}/wiki.txt").read()), add_special_tokens=False).ids
    trace = []
    for s0 in range(0, 4096 + a.tokens, 1023):
        trace += trace_window(m, [1] + ids[s0:s0 + 1023])[1:]
    trace = trace[:4096 + a.tokens]

    D, F = m.D, m.F
    kvd = m.KV * m.Dh
    board = Board(n_layers=m.L, n_experts=m.E, expert_weights=3 * D * F,
                  attn_weights=D * (D + 2 * kvd) + D * D, head_weights=m.V * D, n_bufs=a.bufs)
    report("simulated", simulate(board, trace, a.pinned))
    print("board:     1.96 s/token, card busy 1.17 s, compute waiting 0.79 s, 5.5 reads/token")
    # What exact routing known A layers early would buy, with TinyMoE's experts as they are.
    for ahead in (1, 2, 3, 10):
        report(f"oracle {ahead:2d} ahead", simulate(board, oracle(trace, ahead, m.L), a.pinned))
    # And a token's experts known from the one before, read while it finishes.
    for after in (m.L - 1, m.L // 2, 0):
        report(f"oracle next after layer {after}", simulate(board, oracle_next(trace, after, m.L), a.pinned))


def oracle(trace, ahead, L):
    """The same experts, each layer's known `ahead` layers early (from the token's start if
    that is before layer 0), as a router trained to route ahead would know them."""
    return [dict(need=t["need"], pref=[(l - ahead if l >= ahead else -1, l, t["need"][l]) for l in range(L)])
            for t in trace]


def oracle_next(trace, after, L):
    """Each token's experts known after layer `after` of the token before."""
    return [dict(need=t["need"], pref=[],
                 next=[(after, l, trace[i + 1]["need"][l]) for l in range(L)] if i + 1 < len(trace) else [])
            for i, t in enumerate(trace)]


def report(name, r):
    print(f"{name}: {r['s_per_token']:.2f} s/token, card busy {r['card_busy_per_token']:.2f} s, "
          f"compute waiting {r['wait_per_token']:.2f} s, {r['reads_per_token']:.1f} reads/token, "
          f"pinned share of uses {r['pinned_share']:.0%}")


if __name__ == "__main__":
    main()
