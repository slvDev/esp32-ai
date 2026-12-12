"""A short fine-tune that teaches TinyMoE to work with the board's rounding.

    python -I research/tinymoe/finetune.py artifacts/tinymoe [--steps 1000]

The board runs 3-bit experts, 4-bit everything else, an int8 attention cache, and skips a
second expert whose share of the routing weight is under mixtral.SKIP_SHARE. Together these
cost about +0.04 WikiText loss. This trains through exactly that rounding and skipping
(straight-through estimates for the rounding), with the original full-precision model as the
teacher: the loss is the KL divergence from the teacher's next-token predictions.

No dataset is needed (as in LLM-QAT, Liu and others, 2023): the teacher writes its own
training text first, sampled from the start-of-text token, so the text matches what the model
was trained on, and WikiText stays unseen for measuring. Writes artifacts/tinymoe/hf_ft/
(config, tokenizer and the final fine-tuned weights), which export.py takes with --hf hf_ft.
The held-out WikiText loss with the board's rounding is printed before and during training,
for information only: it does not pick which weights are kept.
"""
import argparse
import json
import math
import os
import shutil
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mixtral import (load_safetensors, quant, dequant, quant3, dequant3, quant2, dequant2, quantt, dequantt,  # noqa: E402
                     clean_wikitext, SKIP_SHARE, EXPERT_BITS)

torch.set_grad_enabled(True)   # mixtral.py turns gradients off for the whole program
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def ste(w, q):
    """w in the forward pass rounded to q, with w's gradient passed straight through."""
    return w + (q - w).detach()


def fq4(w):
    return ste(w, dequant(*quant(w.detach())))


def fq3(w):
    return ste(w, dequant3(*quant3(w.detach())))


def fq2(w):
    return ste(w, dequant2(*quant2(w.detach())))


def fqt(w):
    return ste(w, dequantt(*quantt(w.detach())))


def kv8(t):
    """The board's int8 attention cache (mixtral.kv8), straight-through."""
    s = t.detach().abs().amax(-1, keepdim=True)
    s = torch.where(s == 0, torch.ones_like(s), s) / 127
    return ste(t, torch.round(t.detach() / s) * s)


class Net:
    """TinyMoE on batches, for training: as the board has it (board=True) or full precision."""

    def __init__(self, W, cfg, board):
        self.W, self.board = W, board
        self.D, self.L = cfg["hidden_size"], cfg["num_hidden_layers"]
        self.H, self.KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.E, self.Dh = cfg["num_local_experts"], cfg["hidden_size"] // cfg["num_attention_heads"]
        self.eps, self.theta = cfg["rms_norm_eps"], cfg["rope_theta"]

    def w(self, name, bits=4):
        v = self.W[name]
        if not self.board:
            return v
        return fq3(v) if bits == 3 else fq2(v) if bits == 2 else fqt(v) if bits == 1 else fq4(v)

    def rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def rope_tables(self, T, start=0):
        inv = 1.0 / (self.theta ** (torch.arange(0, self.Dh, 2, device=DEV).float() / self.Dh))
        a = torch.arange(start, start + T, device=DEV).float()[:, None] * inv[None]
        a = torch.cat([a, a], -1)
        return a.cos(), a.sin()

    @staticmethod
    def rope(x, cos, sin):                      # x [B, heads, T, Dh], HF rotate_half
        h = x.shape[-1] // 2
        return x * cos + torch.cat([-x[..., h:], x[..., :h]], -1) * sin

    def experts(self, l, h):
        """Router, the board's skipping, and the chosen experts, for h [N, D]."""
        p = f"model.layers.{l}.block_sparse_moe."
        wts, sel = (h @ self.W[p + "gate.weight"].T).softmax(-1).topk(2, -1)
        wts = wts / wts.sum(-1, keepdim=True)
        if self.board and SKIP_SHARE:
            weak = wts[:, 1] < SKIP_SHARE
            wts = torch.where(weak[:, None], torch.tensor([1.0, 0.0], device=DEV), wts)
        y = torch.zeros_like(h)
        bits = EXPERT_BITS
        for e in range(self.E):
            rows, slot = ((sel == e) & (wts > 0)).nonzero(as_tuple=True)
            if len(rows) == 0:
                continue
            pe = p + f"experts.{e}."
            he = h[rows]
            g = F.silu(he @ self.w(pe + "w1.weight", bits).T) * (he @ self.w(pe + "w3.weight", bits).T)
            y = y.index_add(0, rows, wts[rows, slot, None] * (g @ self.w(pe + "w2.weight", bits).T))
        return y

    def forward(self, ids):                     # ids [B, T] -> logits [B, T, V]
        B, T = ids.shape
        H, KV, Dh, D = self.H, self.KV, self.Dh, self.D
        x = self.w("model.embed_tokens.weight")[ids]
        cos, sin = self.rope_tables(T)
        for l in range(self.L):
            p = f"model.layers.{l}."
            h = self.rms(x, self.W[p + "input_layernorm.weight"])
            q = (h @ self.w(p + "self_attn.q_proj.weight").T).view(B, T, H, Dh).transpose(1, 2)
            k = (h @ self.w(p + "self_attn.k_proj.weight").T).view(B, T, KV, Dh).transpose(1, 2)
            v = (h @ self.w(p + "self_attn.v_proj.weight").T).view(B, T, KV, Dh).transpose(1, 2)
            q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
            if self.board:
                k, v = kv8(k), kv8(v)
            k, v = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
            x = x + o @ self.w(p + "self_attn.o_proj.weight").T
            h = self.rms(x, self.W[p + "post_attention_layernorm.weight"])
            x = x + self.experts(l, h.reshape(B * T, D)).view(B, T, D)
        return self.rms(x, self.W["model.norm.weight"]) @ self.w("lm_head.weight").T

    @torch.no_grad()
    def sample(self, B, T, temperature=1.0, bos=1):
        """B texts of T tokens from the start-of-text token, with an attention cache."""
        H, KV, Dh, D = self.H, self.KV, self.Dh, self.D
        ids = torch.full((B, 1), bos, dtype=torch.long, device=DEV)
        # Allocated once and filled in place: growing it with torch.cat each step leaves the
        # GPU allocator holding every old copy, tens of GB for a large batch.
        kc = torch.zeros(self.L, B, KV, T, Dh, device=DEV)
        vc = torch.zeros(self.L, B, KV, T, Dh, device=DEV)
        for t in range(T):
            x = self.W["model.embed_tokens.weight"][ids[:, -1]][:, None]          # [B, 1, D]
            cos, sin = self.rope_tables(1, t)
            for l in range(self.L):
                p = f"model.layers.{l}."
                h = self.rms(x, self.W[p + "input_layernorm.weight"])
                q = (h @ self.W[p + "self_attn.q_proj.weight"].T).view(B, 1, H, Dh).transpose(1, 2)
                k = (h @ self.W[p + "self_attn.k_proj.weight"].T).view(B, 1, KV, Dh).transpose(1, 2)
                v = (h @ self.W[p + "self_attn.v_proj.weight"].T).view(B, 1, KV, Dh).transpose(1, 2)
                q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
                kc[l, :, :, t] = k[:, :, 0]
                vc[l, :, :, t] = v[:, :, 0]
                kk = kc[l, :, :, :t + 1].repeat_interleave(H // KV, 1)
                vv = vc[l, :, :, :t + 1].repeat_interleave(H // KV, 1)
                o = F.scaled_dot_product_attention(q, kk, vv).transpose(1, 2).reshape(B, 1, D)
                x = x + o @ self.W[p + "self_attn.o_proj.weight"].T
                h = self.rms(x, self.W[p + "post_attention_layernorm.weight"])
                x = x + self.experts(l, h.reshape(B, D)).view(B, 1, D)
            logits = self.rms(x[:, 0], self.W["model.norm.weight"]) @ self.W["lm_head.weight"].T
            nxt = torch.multinomial((logits / temperature).softmax(-1), 1)
            ids = torch.cat([ids, nxt], 1)
        return ids


def save_safetensors(path, W):
    hdr, off, blobs = {}, 0, []
    for k, v in W.items():
        b = v.detach().float().cpu().contiguous().numpy().astype("<f4").tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--texts", type=int, default=4096, help="teacher-written texts to train on")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--eval-every", type=int, default=250)
    args = ap.parse_args()
    torch.manual_seed(0)
    cfg = json.load(open(f"{args.art}/hf/config.json"))
    W0 = {k: v.to(DEV) for k, v in load_safetensors(f"{args.art}/hf/model.safetensors").items()}
    teacher = Net(W0, cfg, board=False)

    # Held-out WikiText, the same windows as the other measurements (24 x 512 tokens).
    tok = Tokenizer.from_file(f"{args.art}/hf/tokenizer.json")
    tok.no_truncation()
    wiki = tok.encode(clean_wikitext(open(f"{args.art}/wiki.txt").read()), add_special_tokens=False).ids
    wins = torch.tensor([[1] + wiki[i * 512:(i + 1) * 512] for i in range(24)], device=DEV)

    @torch.no_grad()
    def wiki_loss(net):
        tot = 0.0
        for i in range(0, 24, 4):
            w = wins[i:i + 4]
            lg = net.forward(w[:, :-1])
            tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), w[:, 1:].reshape(-1), reduction="sum").item()
        return tot / (24 * 512)

    # The teacher's texts, written once and kept.
    data_path = f"{args.art}/ft_texts_{args.texts}x{args.seq}.npy"
    if os.path.exists(data_path):
        data = torch.from_numpy(np.load(data_path)).to(DEV)
    else:
        # In batches of 512, each saved as it is written, so a stopped run resumes.
        t0, parts = time.time(), []
        for b, i in enumerate(range(0, args.texts, 512)):
            part_path = f"{data_path}.part{b}.npy"
            if os.path.exists(part_path):
                parts.append(torch.from_numpy(np.load(part_path)).to(DEV))
            else:
                parts.append(teacher.sample(min(512, args.texts - i), args.seq))
                np.save(part_path, parts[-1].cpu().numpy())
                torch.mps.empty_cache() if DEV == "mps" else None
            print(f"teacher texts: {i + len(parts[-1])} of {args.texts}, {time.time() - t0:.0f} s", flush=True)
        data = torch.cat(parts)[:, :args.seq + 1]
        np.save(data_path, data.cpu().numpy())
    print("a teacher text:", tok.decode(data[0, 1:60].tolist()).replace("\n", " "), flush=True)

    student_W = {k: v.clone().requires_grad_(True) for k, v in W0.items()}
    student = Net(student_W, cfg, board=True)
    print(f"held-out WikiText loss: full precision {wiki_loss(teacher):.4f}, "
          f"board before fine-tune {wiki_loss(student):.4f}", flush=True)

    opt = torch.optim.AdamW(student_W.values(), lr=args.lr, weight_decay=0.0)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / 50) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.randint(0, len(data), (args.batch,), device=DEV)
        x = data[idx, :-1]
        with torch.no_grad():
            t_logp = teacher.forward(x).log_softmax(-1)
        s_logp = student.forward(x).log_softmax(-1)
        loss = F.kl_div(s_logp, t_logp, log_target=True, reduction="sum") / x.numel()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student_W.values(), 1.0)
        opt.step()
        if step % 25 == 0:
            print(f"step {step}: KL {loss.item():.4f}, lr {lr:.1e}, {(time.time() - t0) / step:.2f} s a step", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            # Reported only: the final weights are kept whatever this says, so WikiText never
            # steers the result.
            wl = wiki_loss(student)
            print(f"step {step}: held-out WikiText loss on the board's rounding {wl:.4f}", flush=True)

    out = f"{args.art}/hf_ft"
    os.makedirs(out, exist_ok=True)
    for f in ("config.json", "tokenizer.json"):
        shutil.copy(f"{args.art}/hf/{f}", out)
    save_safetensors(f"{out}/model.safetensors", student_W)
    print(f"final held-out loss {wl:.4f}; weights in {out}/", flush=True)


if __name__ == "__main__":
    main()
