"""Export TinyMoE-100m-2x8 for the ESP32-S3, with its experts on a microSD card.

    python -I research/tinymoe/export.py artifacts/tinymoe [--hf hf_ft]

Reads artifacts/tinymoe/hf/ (or the folder --hf names, such as finetune.py's hf_ft/) (config.json, tokenizer.json, model.safetensors from
huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained) and writes:

  core.bin          flashed to the "model" partition and memory-mapped: everything read for
                    every token (attention, routers, norms, output head), the tokeniser, and
                    as many of the most used experts as still fit ("pinned")
  sd/experts.bin    all 80 experts, one every SD_EXPERT_STRIDE bytes, layer by layer
  sd/embed.bin      the input embedding, one row every SD_EMBED_STRIDE bytes (a row never
                    crosses a 512-byte sector, so it costs one read)
  With --lowrank R, core.bin also holds a rank-R copy of the output head (A [vocab x R],
  4-bit, and B [R x dim], float, with A B close to the head): the board scores every token
  with it, then only the --keep best with the full head.
  golden.bin        token ids, every position's logits and the chosen experts, from the
                    PyTorch model with exactly these rounded weights, for runtime/host_verify
  golden_s3.bin     the same with the board's int8 activation rounding (runtime/moe_s3.h)
  tok_golden.txt    strings and the Hugging Face tokeniser's ids for them (and .bin, the same
                    for the C test)

Every matrix is 4-bit with one fp16 scale per 32 weights (mixtral.pack; the embedding,
mixtral.pack_embed), except the
experts, which are 3-bit (mixtral.pack3) or 2-bit (mixtral.pack2) when mixtral.EXPERT_BITS
(TINYMOE_EXPERT_BITS) is 3 or 2; the routers and
norms stay float. The layout is documented in runtime/moe.h, which reads it.
"""
import json
import struct
import sys
import os

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mixtral import (Model, quant, dequant, quant2, quant3, pack, pack2, pack3, pack_embed, clean_wikitext, GROUP,  # noqa: E402
                     EXPERT_BITS, SKIP_SHARE)

PARTITION = 0xE60000           # the "model" partition in firmware/esp32_tinymoe/partitions.csv
SD_EMBED_STRIDE = 256
HEADER = 1024
MAX_PINNED = 64


def align(n, a):
    return (n + a - 1) // a * a


class Blob:
    def __init__(self, start):
        self.b = bytearray(start)

    def put(self, data, a=16):
        self.b += bytes(align(len(self.b), a) - len(self.b))
        off = len(self.b)
        self.b += data
        return off


def f32(t):
    return t.numpy().astype("<f4").tobytes()


def mat(t):
    return pack(*quant(t))


def expert_mat(t):
    if EXPERT_BITS == 2:
        return pack2(*quant2(t))
    return pack3(*quant3(t)) if EXPERT_BITS == 3 else mat(t)


def expert_bytes(W, l, e):
    p = f"model.layers.{l}.block_sparse_moe.experts.{e}."
    return expert_mat(W[p + "w1.weight"]) + expert_mat(W[p + "w3.weight"]) + expert_mat(W[p + "w2.weight"])


def tokeniser(tok_json):
    """TTK1: the vocabulary's pieces, the merges and the single-character pieces, so the
    board can run the same byte-fallback BPE as Hugging Face's tokenizers."""
    t = json.load(open(tok_json))
    m = t["model"]
    assert m["type"] == "BPE" and m["byte_fallback"] and not m["ignore_merges"]
    pre = t["pre_tokenizer"]
    assert pre["type"] == "Metaspace" and pre["replacement"] == "▁" and not pre["split"]
    assert pre["prepend_scheme"] == "first" and t["normalizer"] is None
    vocab = m["vocab"]
    n = len(vocab)
    pieces = [None] * n
    for s, i in vocab.items():
        pieces[i] = s.encode("utf-8")
    byte0 = vocab["<0x00>"]
    assert all(vocab[f"<0x{b:02X}>"] == byte0 + b for b in range(256))
    merges = []
    for rank, mg in enumerate(m["merges"]):
        a, b = mg if isinstance(mg, list) else mg.split(" ")
        merges.append(((vocab[a] << 16) | vocab[b], rank, vocab[a + b]))
    merges.sort()
    assert all(merges[i][0] < merges[i + 1][0] for i in range(len(merges) - 1))
    chars = sorted((ord(s), i) for s, i in vocab.items() if len(s) == 1)
    offs, blob = [0], b""
    for p in pieces:
        blob += p
        offs.append(len(blob))
    hdr_len = 64
    o_offs = hdr_len
    o_pieces = o_offs + 4 * (n + 1)
    o_merges = align(o_pieces + len(blob), 4)
    o_chars = o_merges + 8 * len(merges)
    out = struct.pack("<4s15I", b"TTK1", n, len(merges), len(chars), o_offs, o_pieces, o_merges, o_chars,
                      byte0, vocab["<unk>"], vocab["<s>"], vocab["</s>"], 0, 0, 0, 0)
    out += struct.pack(f"<{n + 1}I", *offs) + blob
    out += bytes(o_merges - len(out))
    out += b"".join(struct.pack("<IHH", k, r, res) for k, r, res in merges)
    out += b"".join(struct.pack("<II", c, i) for c, i in chars)
    return out, vocab["<s>"], vocab["</s>"]


def main(art, hf="hf", out=None, sd_dir=None, lowrank=0, keep=512):
    dst = f"{art}/{out}" if out else art      # where core.bin, sd/ and the goldens go
    os.makedirs(dst, exist_ok=True)
    model = Model(f"{art}/{hf}")
    W, L, E = model.W, model.L, model.E
    tok = Tokenizer.from_file(f"{art}/{hf}/tokenizer.json")
    tok.no_truncation()

    # Which experts to pin: the most used on the first 4,096 tokens of the WikiText slice.
    text = clean_wikitext(open(f"{art}/wiki.txt").read())
    ids = tok.encode(text, add_special_tokens=False).ids
    trace = [[] for _ in range(L)]
    for s0 in range(0, 4096, 1024):
        t = []
        model.forward([1] + ids[s0:s0 + 1023], t)
        for l in range(L):
            trace[l].append(t[l])
    use = sorted(((int((torch.cat(trace[l]) == e).sum()), l, e) for l in range(L) for e in range(E)),
                 reverse=True)

    core = Blob(HEADER)
    layers = []
    for l in range(L):
        p = f"model.layers.{l}."
        layers.append([
            core.put(f32(W[p + "input_layernorm.weight"])),
            core.put(f32(W[p + "post_attention_layernorm.weight"])),
            core.put(mat(W[p + "self_attn.q_proj.weight"])),
            core.put(mat(W[p + "self_attn.k_proj.weight"])),
            core.put(mat(W[p + "self_attn.v_proj.weight"])),
            core.put(mat(W[p + "self_attn.o_proj.weight"])),
            core.put(f32(W[p + "block_sparse_moe.gate.weight"])),
        ])
    off_layers = core.put(b"".join(struct.pack("<7I", *r) for r in layers))
    off_norm = core.put(f32(W["model.norm.weight"]))
    off_head = core.put(mat(W["lm_head.weight"]))
    off_a = off_b = 0
    if lowrank:                                 # from the head the board reads, rounded
        U, S, Vt = torch.linalg.svd(dequant(*quant(W["lm_head.weight"])), full_matrices=False)
        off_a = core.put(mat(U[:, :lowrank] * S[:lowrank]))
        off_b = core.put(f32(Vt[:lowrank].contiguous()))
    tok_blob, bos, eos = tokeniser(f"{art}/{hf}/tokenizer.json")
    off_tok = core.put(tok_blob)
    one = len(expert_bytes(W, 0, 0))
    SD_EXPERT_STRIDE = align(one, 4096)          # every expert starts on a 4 KB boundary
    pinned = []
    for count, l, e in use:
        if len(pinned) == MAX_PINNED or align(len(core.b), 4096) + one > PARTITION:
            break
        pinned.append((l * E + e, core.put(expert_bytes(W, l, e), 4096), count))
    hdr = struct.pack("<4s10I2f12I",b"TMOE", 4, model.D, L, model.H, model.KV, E, model.TOPK, model.F,
                      model.V, GROUP, model.THETA, model.EPS, len(pinned), off_layers, off_norm, off_head,
                      off_tok, len(tok_blob), one, SD_EXPERT_STRIDE, SD_EMBED_STRIDE, bos, eos, EXPERT_BITS)
    hdr += struct.pack("<f4I", SKIP_SHARE, lowrank, keep if lowrank else 0, off_a, off_b)
    hdr += bytes(128 - len(hdr))
    hdr += b"".join(struct.pack("<II", i, o) for i, o, _ in pinned)
    assert len(hdr) <= HEADER
    core.b[:len(hdr)] = hdr
    if sd_dir:                                  # the board options block (firmware main.cpp)
        core.b[768:768 + 168] = struct.pack("<4sI32s128s", b"OPTS", 0, sd_dir.encode(), b"")
    assert len(core.b) <= PARTITION
    open(f"{dst}/core.bin", "wb").write(core.b)

    os.makedirs(f"{dst}/sd", exist_ok=True)
    assert one <= SD_EXPERT_STRIDE
    with open(f"{dst}/sd/experts.bin", "wb") as f:
        for l in range(L):
            for e in range(E):
                b = expert_bytes(W, l, e)
                f.write(b + bytes(SD_EXPERT_STRIDE - len(b)))
    with open(f"{dst}/sd/embed.bin", "wb") as f:
        q, s = quant(W["model.embed_tokens.weight"])
        for r in range(model.V):
            b = pack_embed(q[r:r + 1], s[r:r + 1])
            f.write(b + bytes(SD_EMBED_STRIDE - len(b)))

    # Golden: 48 tokens of WikiText through the rounded model.
    qm = model.quantised()
    g_ids = [bos] + ids[5000:5047]
    t = []
    logits = qm.forward(g_ids, t)
    sel = torch.stack(t, 1).to(torch.int32)              # [T, L, TOPK]
    def golden(path, logits, sel):
        with open(path, "wb") as f:
            f.write(struct.pack("<3I", len(g_ids), model.V, model.TOPK))
            f.write(np.array(g_ids, "<i4").tobytes())
            f.write(logits.numpy().astype("<f4").tobytes())
            f.write(sel.numpy().astype("<i4").tobytes())
    golden(f"{dst}/golden.bin", logits, sel)
    # The same with matvec inputs rounded to int8 as the board's vector path does
    # (runtime/moe_s3.h), for the host check built with -DMOE_VERIFY_S3.
    qm.act8 = True
    t = []
    logits8 = qm.forward(g_ids, t)
    golden(f"{dst}/golden_s3.bin", logits8, torch.stack(t, 1).to(torch.int32))
    qm.act8 = False
    tests = ["The best way to learn a new language is", "Hello world", "  two  spaces\nand a line",
             "café, naïve, 3.14159 and 2026", "emoji 🙂 and 日本語", "Photosynthesis", "", "x",
             "▁already", "tab\there \x01 control", text[:2000]]
    with open(f"{dst}/tok_golden.txt", "w") as f, open(f"{dst}/tok_golden.bin", "wb") as fb:
        for s in tests:
            ids_s = tok.encode(s, add_special_tokens=False).ids
            f.write(json.dumps({"text": s, "ids": ids_s}) + "\n")
            raw = s.encode("utf-8")
            fb.write(struct.pack("<I", len(raw)) + raw + struct.pack(f"<I{len(ids_s)}i", len(ids_s), *ids_s))

    print(f"core.bin {len(core.b):,} of {PARTITION:,} bytes; {len(pinned)} pinned experts "
          f"({sum(c for *_, c in pinned) / (4096 * L * model.TOPK):.0%} of expert uses on the pin text)")
    print(f"sd/experts.bin {L * E * SD_EXPERT_STRIDE:,} bytes, sd/embed.bin {model.V * SD_EMBED_STRIDE:,} bytes")
    print("pinned:", " ".join(f"L{i // E}e{i % E}" for i, *_ in pinned))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--hf", default="hf", help="folder under art with the weights (hf_ft: finetune.py's)")
    ap.add_argument("--out", help="folder under art to write to (default: art itself)")
    ap.add_argument("--sd-dir", help="card folder the board reads (default /tinymoe)")
    ap.add_argument("--lowrank", type=int, default=0, help="rank of the output head's prefilter (0: none)")
    ap.add_argument("--keep", type=int, default=512, help="tokens the prefilter passes to the full head")
    a = ap.parse_args()
    assert a.lowrank % 32 == 0
    main(a.art, a.hf, a.out, a.sd_dir, a.lowrank, a.keep)
