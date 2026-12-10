"""Bits per byte for every model that runs on the CoreS3, on the same text, so models with
different tokenisers can be compared.

    uv run python -m research.cardmoe.bpb [--bytes 40000]

Two texts: TinyStories validation stories, and held-out WikiText (TinyMoE's fine-tune never
saw it: it trains on text the model writes itself). Each document is scored on its own,
starting from the model's start token, in windows of CTX tokens as on the board (each window
repeats the last token of the one before as its first, so every token is predicted once).
bits per byte = total -log2 p over all predicted tokens / UTF-8 bytes of the text.

Models, each with the board's rounding and, for reference, in float:
  cardmoe gpu / dense / loop   runs/cardmoe-*-lp1-s0.pt (board: board_export.py's rounding)
  TinyMoE                      artifacts/tinymoe/hf_ft (board: 3-bit experts, skipping)
  TinyStories release          artifacts/tinystories-release/model.bin, through
                               research/cardmoe/bpb_llm.c (runtime/llm.h, the board's C)
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from research.cardmoe.board_export import hf_weights, mixtral_model
from research.cardmoe.model import Config
from research.tinystories.train import variant_dir


def load_tok(path):
    t = Tokenizer.from_file(str(path))
    t.no_truncation()                # TinyMoE's file cuts at 1,024 tokens otherwise
    return t

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "research", "tinymoe"))
from mixtral import Model, clean_wikitext  # noqa: E402

CTX = 160
OUT = os.path.join(ROOT, "artifacts", "bpb")
SCRATCH = os.environ.get("TMPDIR", "/tmp")


def texts(n_bytes):
    """Lists of documents: TinyStories validation stories, and a WikiText slice."""
    tok = load_tok(variant_dir(4096) / "tokenizer.json")
    eot = tok.token_to_id("<|endoftext|>")
    val = np.memmap(variant_dir(4096) / "val.bin", dtype=np.uint16, mode="r")
    stories, cur, total = [], [], 0
    for t in val[100000:]:                      # skip the part evaluate.py and the exports use
        if t == eot:
            if cur:
                s = tok.decode([int(i) for i in cur]).strip()
                if s:
                    stories.append(s)
                    total += len(s.encode())
                cur = []
                if total >= n_bytes:
                    break
        else:
            cur.append(t)
    wiki = clean_wikitext(open(os.path.join(ROOT, "artifacts", "tinymoe", "wiki.txt")).read())
    start = wiki.index("\n", 100000) + 1        # after the text export.py pins and checks on
    end = wiki.index("\n", start + n_bytes)
    return {"tinystories": stories, "wikitext": [wiki[start:end].strip()]}


def windows(ids):
    """[start] + ids cut into CTX-token windows overlapping by one token."""
    out, i = [], 0
    while i < len(ids) - 1:
        out.append(ids[i:i + CTX])
        i += CTX - 1
    return out


def bits_mixtral(m, docs, encode, start):
    total = 0.0
    for d in docs:
        for w in windows([start] + encode(d)):
            logits = m.forward(w)
            lp = torch.log_softmax(logits[:-1].double(), -1)
            total -= lp[torch.arange(len(w) - 1), torch.tensor(w[1:])].sum().item()
    return total / math.log(2)


def score_mixtral(name, m, tok, start, docs_by_set, board):
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    out = {}
    for k, docs in docs_by_set.items():
        out[k] = bits_mixtral(m, docs, enc, start)
    return out


def score_llm(model_bin, tok, start, docs_by_set, int8):
    exe = os.path.join(SCRATCH, "bpb_llm" + ("_int8" if int8 else ""))
    src = os.path.join(ROOT, "research", "cardmoe", "bpb_llm.c")
    subprocess.run(["cc", "-O3", "-o", exe, src, "-lm"] + (["-DLLM_INT8_ACT=1"] if int8 else []), check=True)
    out = {}
    for k, docs in docs_by_set.items():
        path = os.path.join(SCRATCH, f"bpb_{k}.bin")
        with open(path, "wb") as f:
            for d in docs:
                ids = [start] + tok.encode(d, add_special_tokens=False).ids
                f.write(struct.pack(f"<I{len(ids)}i", len(ids), *ids))
        r = subprocess.run([exe, model_bin, path, str(CTX)], check=True, capture_output=True, text=True)
        out[k] = float(r.stdout.split()[0]) / math.log(2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bytes", type=int, default=40000)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    docs = texts(a.bytes)
    n_bytes = {k: sum(len(d.encode()) for d in v) for k, v in docs.items()}
    print("bytes:", n_bytes, " documents:", {k: len(v) for k, v in docs.items()}, flush=True)
    rows = []

    def add(name, board, bits):
        rows.append({"model": name, "weights": board, **{k: bits[k] / n_bytes[k] for k in bits}})
        r = rows[-1]
        print(f"{name:22s} {board:6s} tinystories {r['tinystories']:.3f}  wikitext {r['wikitext']:.3f}", flush=True)

    ts_tok = load_tok(variant_dir(4096) / "tokenizer.json")
    for arm in ("gpu", "dense", "loop"):
        ck = torch.load(os.path.join(ROOT, "runs", f"cardmoe-{arm}-lp1-s0.pt"), map_location="cpu", weights_only=False)
        cfg = Config(**ck["cfg"])
        W, _ = hf_weights(ck["state"], cfg)
        m = mixtral_model(W, cfg)
        eot = ts_tok.token_to_id("<|endoftext|>")
        m.skip, m.kv8 = 0, False
        add(f"cardmoe {arm}", "float", score_mixtral(arm, m, ts_tok, eot, docs, False))
        q = m.quantised()
        q.skip, q.kv8, q.act8 = 0.2, True, True
        add(f"cardmoe {arm}", "board", score_mixtral(arm, q, ts_tok, eot, docs, True))

    hf = os.path.join(ROOT, "artifacts", "tinymoe", "hf_ft")
    m = Model(hf)
    tm_tok = load_tok(os.path.join(hf, "tokenizer.json"))
    bos = tm_tok.token_to_id("<s>")
    m.skip, m.kv8 = 0, False
    add("TinyMoE", "float", score_mixtral("tinymoe", m, tm_tok, bos, docs, False))
    q = m.quantised()
    q.skip, q.kv8, q.act8 = 0.2, True, True
    add("TinyMoE", "board", score_mixtral("tinymoe", q, tm_tok, bos, docs, True))

    rel = os.path.join(ROOT, "artifacts", "tinystories-release")
    rel_tok = load_tok(os.path.join(rel, "tokenizer.json"))
    eot = rel_tok.token_to_id("<|endoftext|>")
    add("TinyStories release", "int4", score_llm(os.path.join(rel, "model.bin"), rel_tok, eot, docs, False))
    add("TinyStories release", "board", score_llm(os.path.join(rel, "model.bin"), rel_tok, eot, docs, True))

    os.makedirs(OUT, exist_ok=True)
    json.dump({"ctx": CTX, "bytes": n_bytes, "rows": rows}, open(os.path.join(OUT, "bpb.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
