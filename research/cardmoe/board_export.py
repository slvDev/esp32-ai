"""Export a trained cardmoe arm for the CoreS3, in the format research/tinymoe/export.py
writes, so firmware/esp32_tinymoe runs it unchanged:

    uv run python -m research.cardmoe.board_export runs/cardmoe-gpu-lp1-s0.pt artifacts/cardmoe/gpu-all
    uv run python -m research.cardmoe.board_export runs/cardmoe-gpu-lp1-s0.pt artifacts/cardmoe/gpu-sim --pinned 9 --bufs 14

  gpu    8 experts a layer, top 2, as TinyMoE
  dense  one expert a layer 2F wide, always chosen (top 1 of 1)
  fine   a shared expert a layer, 3-bit and always in flash, and 14 half-width experts
  now    fine, with a separate router that picks from the tokens, so all of a token's experts
         are asked for at its start
  next   the same, a token earlier: asked for while the token before finishes
  loop   the 2 weight-holding blocks stored once; every layer's attention and experts point
         at its block's copy in flash, so the board shares them as the model does

--pinned keeps only the most used experts in flash (default: all of them); --bufs caps the
PSRAM expert cache. --pinned 9 --bufs 14 is evaluate.py's memory for the gpu arm (12/80 and
18/80 of its 64 experts), for checking the simulator. For fine, now and next that is
--pinned 3 --bufs 28.

The tokeniser is byte-level BPE (GPT-2 style), not TinyMoE's SentencePiece-style one. Its
pieces are stored as their bytes with spaces as U+2581, every ASCII character is in the
character table (space as U+2581), and the header's flag 1 tells the board not to put a
space in front. Non-ASCII prompts are not supported: there are no byte-fallback tokens.

Writes core.bin, sd/experts.bin, sd/embed.bin, golden.bin, golden_s3.bin and tok_golden.bin,
which runtime/host_verify/moe_verify.c checks.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from research.cardmoe.model import Config, MoeLM
from research.tinystories.train import variant_dir

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tinymoe"))
from mixtral import Model, SKIP_SHARE, EXPERT_BITS, GROUP, quant, pack_embed  # noqa: E402
from export import (Blob, HEADER, PARTITION, SD_EMBED_STRIDE, MAX_PINNED, align, f32, mat,  # noqa: E402
                    expert_bytes)

OPTS = 768                     # the board options block in core.bin's header
EPS = 1e-6                     # src/model.py's RMSNorm
DEMO = "Once upon a time, there was a little"


def hf_weights(sd, cfg):
    """The checkpoint under mixtral.py's names, and for each layer which block's attention
    and experts it uses (itself, or l mod loop_blocks for the loop arm)."""
    D, L = cfg.d_model, cfg.n_layers
    kv = cfg.n_kv_heads * (D // cfg.n_heads)
    W = {"model.embed_tokens.weight": sd["tok_emb.weight"], "lm_head.weight": sd["head.weight"],
         "model.norm.weight": sd["out_norm.weight"]}
    src = [l % cfg.loop_blocks if cfg.arm == "loop" else l for l in range(L)]
    for l in range(L):
        p, b = f"model.layers.{l}.", f"blocks.{l}."
        W[p + "input_layernorm.weight"] = sd[b + "attn_norm.weight"]
        W[p + "post_attention_layernorm.weight"] = sd[b + "ffn_norm.weight"]
        q, k, v = sd[b + "attn.qkv.weight"].split([D, kv, kv], 0)
        W[p + "self_attn.q_proj.weight"], W[p + "self_attn.k_proj.weight"] = q, k
        W[p + "self_attn.v_proj.weight"], W[p + "self_attn.o_proj.weight"] = v, sd[b + "attn.proj.weight"]
        m = p + "block_sparse_moe."
        if cfg.arm == "dense":
            W[m + "gate.weight"] = torch.zeros(1, D)
            W[m + "experts.0.w1.weight"] = sd[b + "dense.gate.weight"]
            W[m + "experts.0.w3.weight"] = sd[b + "dense.up.weight"]
            W[m + "experts.0.w2.weight"] = sd[b + "dense.down.weight"]
        else:
            E, _ = cfg.routed
            W[m + "gate.weight"] = sd[b + "router.weight"] if b + "router.weight" in sd else torch.zeros(E, D)
            if cfg.fine:
                for w, name in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
                    W[m + f"experts.shared.{w}.weight"] = sd[b + f"shared.{name}.weight"]
            for e in range(E):
                W[m + f"experts.{e}.w1.weight"] = sd[b + "experts.w1"][e].T.contiguous()
                W[m + f"experts.{e}.w3.weight"] = sd[b + "experts.w3"][e].T.contiguous()
                W[m + f"experts.{e}.w2.weight"] = sd[b + "experts.w2"][e].T.contiguous()
    W = {k: v.float().contiguous() for k, v in W.items()}
    return W, src


class ArmModel(Model):
    """mixtral.py's model with the fine arms' shared expert and the now and next arms' router."""

    def routing(self, l, h, ids):
        if self.router is None:
            return super().routing(l, h, ids)
        with torch.no_grad():
            return self.router(torch.tensor([ids]))[0, :, l]

    def always(self, l, h):
        p = f"model.layers.{l}.block_sparse_moe.experts.shared."
        if p + "w1.weight" not in self.W:
            return super().always(l, h)
        g = torch.nn.functional.silu(self.mv(h, self.W[p + "w1.weight"])) * self.mv(h, self.W[p + "w3.weight"])
        return self.mv(g, self.W[p + "w2.weight"])


def mixtral_model(W, cfg):
    m = ArmModel.__new__(ArmModel)
    m.router = None
    m.D, m.L, m.H, m.KV = cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads
    m.E, m.TOPK = (1, 1) if cfg.arm == "dense" else (cfg.routed[0], cfg.top_k)
    m.F = 2 * cfg.ffn if cfg.arm == "dense" else cfg.routed[1]
    m.V, m.EPS, m.THETA, m.Dh = cfg.vocab_size, EPS, cfg.rope_theta, cfg.d_model // cfg.n_heads
    m.W, m.act8, m.skip, m.kv8 = W, False, SKIP_SHARE, True
    return m


def byte_decoder():
    """GPT-2's map from the byte-level alphabet back to bytes."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def tokeniser(tok_json):
    """TTK1 for a byte-level BPE vocabulary; see the module docstring."""
    t = json.load(open(tok_json))
    m = t["model"]
    assert m["type"] == "BPE" and t["pre_tokenizer"]["type"] == "ByteLevel"
    assert not t["pre_tokenizer"]["add_prefix_space"] and t["normalizer"] is None
    dec = byte_decoder()
    vocab = m["vocab"]
    n = len(vocab)
    pieces = [None] * n
    for s, i in vocab.items():
        if s.startswith("<|") and s.endswith("|>"):
            pieces[i] = b""
        else:
            pieces[i] = bytes(dec[c] for c in s).replace(b" ", "▁".encode())
    merges = []
    for rank, mg in enumerate(m["merges"]):
        a, b = mg if isinstance(mg, list) else mg.split(" ")
        merges.append(((vocab[a] << 16) | vocab[b], rank, vocab[a + b]))
    merges.sort()
    assert all(merges[i][0] < merges[i + 1][0] for i in range(len(merges) - 1))
    byte_char = {b: c for c, b in dec.items()}
    chars = sorted((0x2581 if b == 32 else b, vocab[byte_char[b]]) for b in range(128) if byte_char[b] in vocab)
    eot = vocab["<|endoftext|>"]
    offs, blob = [0], b""
    for p in pieces:
        blob += p
        offs.append(len(blob))
    o_offs = 64
    o_pieces = o_offs + 4 * (n + 1)
    o_merges = align(o_pieces + len(blob), 4)
    o_chars = o_merges + 8 * len(merges)
    # byte0 = n: no byte-fallback tokens. Flag 1: no space put in front.
    out = struct.pack("<4s15I", b"TTK1", n, len(merges), len(chars), o_offs, o_pieces, o_merges, o_chars,
                      n, eot, eot, eot, 1, 0, 0, 0)
    out += struct.pack(f"<{n + 1}I", *offs) + blob
    out += bytes(o_merges - len(out))
    out += b"".join(struct.pack("<IHH", k, r, res) for k, r, res in merges)
    out += b"".join(struct.pack("<II", c, i) for c, i in chars)
    return out, eot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--pinned", type=int, default=-1, help="experts kept in flash (default all)")
    ap.add_argument("--bufs", type=int, default=0, help="cap on PSRAM expert buffers (0: as many as fit)")
    ap.add_argument("--sd-dir", default=None, help="folder on the card (default cm-<arm>)")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    W, src = hf_weights(ck["state"], cfg)
    model = mixtral_model(W, cfg)
    L, E = model.L, model.E
    tok_json = str(variant_dir(cfg.vocab_size) / "tokenizer.json")
    tok = Tokenizer.from_file(tok_json)
    val = np.memmap(variant_dir(cfg.vocab_size) / "val.bin", dtype=np.uint16, mode="r")

    # The conversion is exact: mixtral.py's forward (float, no skipping, float cache) must
    # give MoeLM's logits.
    ids = [int(i) for i in val[:256]]
    net = MoeLM(cfg)
    net.load_state_dict(ck["state"])
    net.eval()
    model.router = net.token_router
    with torch.no_grad():
        want = net(torch.tensor([ids]))[0][0]
    model.skip, model.kv8 = 0, False
    got = model.forward(ids)
    model.skip, model.kv8 = SKIP_SHARE, True
    diff = (got - want).abs().max().item()
    print(f"conversion: max |logit diff| against MoeLM {diff:.2e}")
    assert diff < 2e-3, diff

    # Expert use on the first 4,096 validation tokens, for choosing what to pin.
    trace = [[] for _ in range(L)]
    for s0 in range(0, 4096, 512):
        t = []
        model.forward([int(i) for i in val[s0:s0 + 512]], t)
        for l in range(L):
            trace[l].append(t[l])
    use = {}
    for l in range(L):
        for e in range(E):
            k = (src[l], e)                      # a loop layer's experts are its block's
            use[k] = use.get(k, 0) + int((torch.cat(trace[l]) == e).sum())
    order = sorted(use, key=lambda k: -use[k])

    core = Blob(HEADER)
    shared = {}

    def put(key, data, al=16):
        if key not in shared:
            shared[key] = core.put(data, al)
        return shared[key]

    layers = []
    for l in range(L):
        p, s = f"model.layers.{l}.", f"model.layers.{src[l]}."
        layers.append([
            core.put(f32(W[p + "input_layernorm.weight"])),
            core.put(f32(W[p + "post_attention_layernorm.weight"])),
            put(("q", src[l]), mat(W[s + "self_attn.q_proj.weight"])),
            put(("k", src[l]), mat(W[s + "self_attn.k_proj.weight"])),
            put(("v", src[l]), mat(W[s + "self_attn.v_proj.weight"])),
            put(("o", src[l]), mat(W[s + "self_attn.o_proj.weight"])),
            core.put(f32(W[p + "block_sparse_moe.gate.weight"])),
        ])
    off_layers = core.put(b"".join(struct.pack("<7I", *r) for r in layers))
    off_norm = core.put(f32(W["model.norm.weight"]))
    off_head = core.put(mat(W["lm_head.weight"]))
    tok_blob, eot = tokeniser(tok_json)
    off_tok = core.put(tok_blob)
    off_shared = off_route = 0
    if cfg.fine:                                 # the shared experts
        offs = [core.put(expert_bytes(W, l, "shared")) for l in range(L)]
        off_shared = core.put(struct.pack(f"<{L + 1}I", cfg.shared_ffn, *offs))
    if net.token_router is not None:             # the router that sees only tokens, float
        tr = net.token_router
        offs = [core.put(f32(t.detach().contiguous())) for t in (tr.emb.weight, tr.mix, tr.norm.weight, tr.out.weight)]
        off_route = core.put(struct.pack("<3I4I", tr.shift, tr.window, cfg.router_dim, *offs))
    one = len(expert_bytes(W, 0, 0))
    stride = align(one, 4096)
    n_keep = len(order) if a.pinned < 0 else a.pinned
    pinned, kept = [], []
    for k in order[:n_keep]:
        if align(len(core.b), 4096) + one > PARTITION:
            break
        off = put(("x",) + k, expert_bytes(W, *k), 4096)
        kept.append(k)
        for l in range(L):
            if src[l] == k[0]:
                pinned.append((l * E + k[1], off, use[k]))
    assert len(pinned) <= MAX_PINNED
    hdr = struct.pack("<4s10I2f12I", b"TMOE", 4, model.D, L, model.H, model.KV, E, model.TOPK, model.F,
                      model.V, GROUP, model.THETA, model.EPS, len(pinned), off_layers, off_norm, off_head,
                      off_tok, len(tok_blob), one, stride, SD_EMBED_STRIDE, eot, eot, EXPERT_BITS)
    hdr += struct.pack("<f", SKIP_SHARE)
    hdr += bytes(120 - len(hdr)) + struct.pack("<2I", off_shared, off_route)
    hdr += b"".join(struct.pack("<II", i, o) for i, o, _ in pinned)
    assert len(hdr) <= OPTS
    sd_dir = a.sd_dir or f"cm-{cfg.arm}"
    opts = struct.pack("<4sI32s128s", b"OPTS", a.bufs, sd_dir.encode(), DEMO.encode())
    assert OPTS + len(opts) <= HEADER
    core.b[:len(hdr)] = hdr
    core.b[OPTS:OPTS + len(opts)] = opts
    assert len(core.b) <= PARTITION
    os.makedirs(f"{a.out}/sd", exist_ok=True)
    open(f"{a.out}/core.bin", "wb").write(core.b)

    with open(f"{a.out}/sd/experts.bin", "wb") as f:
        for l in range(L):
            for e in range(E):
                b = expert_bytes(W, l, e)
                f.write(b + bytes(stride - len(b)))
    with open(f"{a.out}/sd/embed.bin", "wb") as f:
        q, s = quant(W["model.embed_tokens.weight"])
        for r in range(model.V):
            b = pack_embed(q[r:r + 1], s[r:r + 1])
            f.write(b + bytes(SD_EMBED_STRIDE - len(b)))

    # Golden: 48 validation tokens through the rounded model, as export.py does.
    qm = model.quantised()
    g_ids = [eot] + [int(i) for i in val[5000:5047]]

    def golden(path, act8):
        qm.act8 = act8
        t = []
        logits = qm.forward(g_ids, t)
        sel = torch.stack(t, 1).to(torch.int32)
        with open(path, "wb") as f:
            f.write(struct.pack("<3I", len(g_ids), model.V, model.TOPK))
            f.write(np.array(g_ids, "<i4").tobytes())
            f.write(logits.numpy().astype("<f4").tobytes())
            f.write(sel.numpy().astype("<i4").tobytes())
    golden(f"{a.out}/golden.bin", False)
    golden(f"{a.out}/golden_s3.bin", True)
    tests = [DEMO, "Hello world", "  two  spaces\nand a line", "Tom said, \"Let's go!\" 3.14 and 2026",
             "x", "", "The little dog was very happy. He ran to the park.",
             tok.decode([int(i) for i in val[:400]])]
    with open(f"{a.out}/tok_golden.bin", "wb") as fb:
        for s in tests:
            assert s.isascii()
            ids_s = tok.encode(s).ids
            raw = s.encode()
            fb.write(struct.pack("<I", len(raw)) + raw + struct.pack(f"<I{len(ids_s)}i", len(ids_s), *ids_s))

    uses = sum(use[k] for k in kept) / sum(use.values())
    print(f"{cfg.arm}: core.bin {len(core.b):,} bytes; {len(pinned)} of {L * E} layer experts pinned "
          f"({len(set(o for _, o, _ in pinned))} stored), {uses:.0%} of expert uses; PSRAM buffers "
          f"{a.bufs or 'as many as fit'}; card folder /{sd_dir}")
    print(f"sd/experts.bin {L * E * stride:,} bytes, sd/embed.bin {model.V * SD_EMBED_STRIDE:,} bytes")


if __name__ == "__main__":
    main()
