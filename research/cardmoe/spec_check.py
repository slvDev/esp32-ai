"""Speculative decoding for TinyMoE on the CoreS3, scored with research/cardmoe/sim.py.

    python -I research/cardmoe/spec_check.py artifacts/tinymoe [--hf hf_ft] [--prompts 12] [--new 120]

Generates from WikiText prompts with the board's sampler (temperature 0.7, top 40) and the
board's rounding, three ways: one token at a time as now, and speculatively with each draft.
A draft proposes up to k tokens; one batched pass of the full model checks them with
speculative sampling (draft token d kept with probability p(d), else a token from p with d
removed), so the output has the board's distribution. The batched pass needs the union of its
positions' experts, each read once.

Drafts:
  ngram       the continuation of the latest earlier match of the last 3 (else 2) tokens; free
  pinned      the model routed only among the 12 experts in flash; never reads the card
  cached      the same, among the flash experts and those in the PSRAM pool at the time
Each self-draft also runs with an output head cut to the 2,048 most common tokens ("-2k").

Board time: sim.py's calibration, 34.5 ns a weight per position. That treats every kernel as
compute-bound, so a batch costs its positions' sum. --f also replays each run with a batch of n
costing 1 + f (n - 1) times one position, for kernels that are partly bound by memory reads.
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tinymoe"))
sys.path.insert(0, HERE)
from mixtral import Model, clean_wikitext, kv8  # noqa: E402
from sim import NS_PER_WEIGHT, READY, Board, Sim, pick_pinned  # noqa: E402
from tinymoe_check import trace_window  # noqa: E402

TEMPERATURE, TOP_K, CTX = 0.7, 40, 160      # firmware/esp32_tinymoe/src/main.cpp


def run(m, ids, allowed=None):
    """Forward over ids: [T, V] logits, each position's experts and next-layer guesses.
    allowed: per layer the experts the router may pick (a draft), or None."""
    W, T, Dh, H, KV, L, E = m.W, len(ids), m.Dh, m.H, m.KV, m.L, m.E
    x = W["model.embed_tokens.weight"][torch.tensor(ids)]
    pos = torch.arange(T)
    mask = torch.full((T, T), float("-inf")).triu(1)
    need = [[[] for _ in range(L)] for _ in range(T)]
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
        g = h @ W[p + "block_sparse_moe.gate.weight"].T
        topk = m.TOPK
        if allowed is not None:
            ok = torch.zeros(E, dtype=torch.bool)
            ok[list(allowed[l])] = True
            g = g.masked_fill(~ok, float("-inf"))
            topk = min(topk, int(ok.sum()))
        if topk == 0:
            continue
        wts, sel = g.softmax(-1).topk(topk, -1)
        wts = wts / wts.sum(-1, keepdim=True)
        if topk == 2:
            weak = wts[:, 1] < m.skip
            wts = torch.where(weak[:, None], torch.tensor([1.0, 0.0]), wts)
        if allowed is None and l + 1 < L:
            pn = f"model.layers.{l + 1}."
            guess = (m.rms(x, W[pn + "post_attention_layernorm.weight"])
                     @ W[pn + "block_sparse_moe.gate.weight"].T).argmax(-1)
        for t in range(T):
            need[t][l] = [int(sel[t, j]) for j in range(topk) if wts[t, j] > 0]
            if allowed is None and l + 1 < L:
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
    return m.mv(m.rms(x, W["model.norm.weight"]), W["lm_head.weight"]), need, pref


def probs(logits):
    """The board's sampling distribution: top 40, temperature 0.7."""
    v, i = logits.topk(TOP_K)
    p = torch.zeros_like(logits)
    p[i] = ((v - v[0]) / TEMPERATURE).exp()
    return p / p.sum()


class SpecSim(Sim):
    def batch(self, toks, t, f):
        """One pass over n positions: each layer's experts are the union of the positions',
        read once; compute costs 1 + f (n - 1) positions, an expert's by the rows using it."""
        B, n = self.b, len(toks)
        sc = 1 + f * (n - 1)
        t_attn, t_exp = B.attn_weights * NS_PER_WEIGHT, B.expert_weights * NS_PER_WEIGHT
        pref = {}
        for tok in toks:
            for after, l, ex in tok["pref"]:
                lst = pref.setdefault(after, {}).setdefault(l, [])
                lst += [e for e in ex if e not in lst]

        def issue(after, t):
            for l, ex in pref.get(after, {}).items():
                ex = [e for e in ex if (l, e) not in B.pinned]
                if ex:
                    self.prefetch(l, ex, t)

        issue(-1, t)
        for l in range(B.n_layers):
            t += t_attn * sc
            rows = {}
            for tok in toks:
                for e in tok["need"][l]:
                    rows[e] = rows.get(e, 0) + 1
            need = sorted(rows, key=lambda e: -rows[e])
            off = [e for e in need if (l, e) not in B.pinned]
            if off:
                self.need(l, off, t)
            issue(l, t)
            ready = [e for e in need if (l, e) in B.pinned or
                     ((b := self.find((l, e))) is not None and b.state == READY)]
            for e in ready + [e for e in need if e not in ready]:
                self.stats["uses"] += 1
                if (l, e) in B.pinned:
                    self.stats["pinned_uses"] += 1
                else:
                    t2 = self.wait_ready((l, e), t)
                    self.stats["wait_s"] += t2 - t
                    t = t2
                t += t_exp * (1 + f * (rows[e] - 1))
                if (l, e) not in B.pinned:
                    self.release(l, e)
        t += B.head_weights * NS_PER_WEIGHT * sc
        return self.wait_idle(t)

    def resident(self, L):
        """Per layer, the experts in flash or ready in the PSRAM pool."""
        out = [set() for _ in range(L)]
        for l, e in self.b.pinned:
            out[l].add(e)
        for b in self.bufs:
            if b.state == READY and b.key is not None:
                out[b.key[0]].add(b.key[1])
        return out


def ngram_draft(seq, k):
    for n in (3, 2):
        if len(seq) <= n:
            continue
        pat = seq[-n:]
        for i in range(len(seq) - n - 1, -1, -1):
            if seq[i:i + n] == pat:
                return seq[i + n:i + n + k]
    return []


def generate(m, board, prompts, new, k, kind, vocab_mask, gen, f=1.0):
    """Returns the steps (positions checked, draft seconds, tokens out) and acceptance counts."""
    sim = SpecSim(board)
    t_attn = board.attn_weights * NS_PER_WEIGHT * board.n_layers
    t_exp = board.expert_weights * NS_PER_WEIGHT
    head_w = (int(vocab_mask.sum()) if vocab_mask is not None else m.V) * m.D
    steps, proposed, accepted = [], 0, 0
    t = 0.0
    for prompt in prompts:
        seq = [1] + prompt
        end = min(len(seq) + new, CTX)
        while len(seq) < end:
            kk = max(0, min(k, end - len(seq) - 1))
            drafts, dt = [], 0.0
            if kk and kind == "ngram":
                drafts = ngram_draft(seq, kk)
            elif kk:
                allowed = ([{e for (l2, e) in board.pinned if l2 == l} for l in range(m.L)]
                           if kind == "pinned" else sim.resident(m.L))
                for _ in range(kk):
                    lg, nd, _ = run(m, seq + drafts, allowed)
                    lg = lg[-1]
                    if vocab_mask is not None:
                        lg = lg.masked_fill(~vocab_mask, float("-inf"))
                    drafts.append(int(lg.argmax()))
                    dt += t_attn + sum(len(x) for x in nd[-1]) * t_exp + head_w * NS_PER_WEIGHT
            logits, need, pref = run(m, seq + drafts)
            base = len(seq) - 1
            out, kept = [], 0
            for j, d in enumerate(drafts):
                p = probs(logits[base + j])
                if torch.rand(1, generator=gen).item() < p[d]:
                    out.append(d)
                    kept += 1
                    continue
                p[d] = 0
                out.append(int(torch.multinomial(p / p.sum(), 1, generator=gen)))
                break
            else:
                out.append(int(torch.multinomial(probs(logits[base + len(drafts)]), 1, generator=gen)))
            proposed += len(drafts)
            accepted += kept
            toks = [dict(need=need[base + j], pref=pref[base + j]) for j in range(len(drafts) + 1)]
            t += dt
            t = sim.batch(toks, t, f)
            steps.append((toks, dt, len(out)))
            seq += out
    return steps, proposed, accepted


def replay(board, steps, f):
    sim = SpecSim(board)
    t, n = 0.0, 0
    for toks, dt, out in steps:
        t = sim.batch(toks, t + dt, f)
        n += out
    s = sim.stats
    return dict(s=t / n, reads=s["reads"] / n, wait=s["wait_s"] / n, draft=sum(d for _, d, _ in steps) / n,
                per_step=n / len(steps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--hf", default="hf_ft")
    ap.add_argument("--prompts", type=int, default=12)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--new", type=int, default=120)
    ap.add_argument("--ks", default="1,2,3,4")
    ap.add_argument("--drafts", default="ngram,pinned,pinned-2k,cached,cached-2k")
    ap.add_argument("--f", default="1,0.5", help="batch cost factors to report")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    m = Model(f"{a.art}/{a.hf}").quantised()
    m.act8 = True
    tok = Tokenizer.from_file(f"{a.art}/{a.hf}/tokenizer.json")
    tok.no_truncation()
    ids = tok.encode(clean_wikitext(open(f"{a.art}/wiki.txt").read()), add_special_tokens=False).ids

    # Pin as export.py does: the 12 most used experts on the first 4,096 WikiText tokens.
    wtrace = []
    for s0 in range(0, 4096, 1023):
        wtrace += trace_window(m, [1] + ids[s0:s0 + 1023])[1:]
    kvd = m.KV * m.Dh
    board = Board(n_layers=m.L, n_experts=m.E, expert_weights=3 * m.D * m.F,
                  attn_weights=m.D * (m.D + 2 * kvd) + m.D * m.D, head_weights=m.V * m.D, n_bufs=18)
    board.pinned = pick_pinned(wtrace, 12, 4096)
    print("pinned per layer:", [sum(1 for l2, _ in board.pinned if l2 == l) for l in range(m.L)])

    span = (len(ids) - 4096 - a.prompt_len) // a.prompts
    prompts = [ids[4096 + i * span:4096 + i * span + a.prompt_len] for i in range(a.prompts)]

    common = torch.bincount(torch.from_numpy(np.load(f"{a.art}/ft_texts_128x256.npy")).flatten(),
                            minlength=m.V).topk(2048).indices
    mask2k = torch.zeros(m.V, dtype=torch.bool)
    mask2k[common] = True

    fs = [float(x) for x in a.f.split(",")]
    hdr = "  ".join(f"s/tok f={f:g}" for f in fs)
    print(f"{'run':<14} {'accept':>7} {'tok/step':>8} {'draft s':>7} {'reads':>6}  {hdr}", flush=True)

    def show(name, steps, prop, acc):
        r = [replay(board, steps, f) for f in fs]
        rate = f"{acc / prop:.0%}" if prop else "-"
        print(f"{name:<14} {rate:>7} {r[0]['per_step']:>8.2f} {r[0]['draft']:>7.2f} {r[0]['reads']:>6.1f}  "
              + "  ".join(f"{x['s']:>11.2f}" for x in r), flush=True)

    gen = torch.Generator().manual_seed(a.seed)
    show("baseline", *generate(m, board, prompts, a.new, 0, "ngram", None, gen))
    for d in a.drafts.split(","):
        kind, mask = (d[:-3], mask2k) if d.endswith("-2k") else (d, None)
        for k in [int(x) for x in a.ks.split(",")]:
            gen = torch.Generator().manual_seed(a.seed)
            show(f"{d} k={k}", *generate(m, board, prompts, a.new, k, kind, mask, gen))


if __name__ == "__main__":
    main()
