"""Plain PyTorch Mixtral forward pass for TinyMoE-100m-2x8, without transformers.

The reference the C runtime (runtime/moe.h) is checked against. Also holds the rounding
the export uses (4-bit, and 3-bit for the experts), so the golden outputs come from exactly
the weights the board runs.
"""
import json
import math
import os
import re
import struct

import numpy as np
import torch

torch.set_grad_enabled(False)
GROUP = 32                     # weights per scale
EXPERT_BITS = int(os.environ.get("TINYMOE_EXPERT_BITS", 3))  # the experts' width: 3, 2, or 1
                               # for ternary (-1, 0, +1); everything else is 4-bit. The board
                               # runs 3 and 2.
SKIP_SHARE = 0.2               # below this share of the routing weight, a 2nd expert is
                               # skipped: on WikiText +0.014 loss, 38% of 2nd experts unread


def kv8(t):
    """The board's int8 attention cache: per position and head, one float scale (max / 127)."""
    s = t.abs().amax(-1, keepdim=True)
    s = torch.where(s == 0, torch.ones_like(s), s) / 127
    return torch.round(t / s) * s


class Model:
    def __init__(self, hf_dir):
        cfg = json.load(open(f"{hf_dir}/config.json"))
        self.D, self.L = cfg["hidden_size"], cfg["num_hidden_layers"]
        self.H, self.KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.E, self.TOPK = cfg["num_local_experts"], cfg["num_experts_per_tok"]
        self.F, self.V = cfg["intermediate_size"], cfg["vocab_size"]
        self.EPS = cfg["rms_norm_eps"]
        self.THETA = cfg.get("rope_theta") or cfg["rope_parameters"]["rope_theta"]
        self.Dh = self.D // self.H
        self.W = load_safetensors(f"{hf_dir}/model.safetensors")
        self.act8 = False      # round matvec inputs to int8 as the board's vector path does
        self.skip = SKIP_SHARE  # skip the 2nd expert when its share of the weight is below this
        self.kv8 = True        # the attention cache as the board keeps it: int8 per head vector

    def mv(self, a, w):
        """a @ w.T, with a first rounded to int8 in groups of 32 when act8 (runtime/moe_s3.h)."""
        if self.act8:
            g = a.reshape(*a.shape[:-1], -1, 32)
            mx = g.abs().amax(-1, keepdim=True)
            safe = torch.where(mx == 0, torch.ones_like(mx), mx)
            a = (torch.round(g * (127 / safe)) * (safe / 127)).reshape(a.shape)
        return a @ w.T

    def quantised(self):
        """A copy whose every matrix (the embedding included) is rounded as the board has it."""
        m = type(self).__new__(type(self))
        m.__dict__.update(self.__dict__)
        m.W = {k: (v if v.dim() != 2 or k.endswith("gate.weight") else
                   dequant3(*quant3(v)) if ".experts." in k and EXPERT_BITS == 3 else
                   dequant2(*quant2(v)) if ".experts." in k and EXPERT_BITS == 2 else
                   dequantt(*quantt(v)) if ".experts." in k and EXPERT_BITS == 1 else dequant(*quant(v)))
               for k, v in self.W.items()}
        return m

    def routing(self, l, h, ids):
        """Layer l's score for each expert, before the softmax."""
        return h @ self.W[f"model.layers.{l}.block_sparse_moe.gate.weight"].T

    def always(self, l, h):
        """What layer l adds whichever experts are chosen: nothing, unless a subclass has some."""
        return torch.zeros_like(h)

    def forward(self, ids, trace=None):
        """Every position of a sequence at once, causal; returns [T, V] logits.
        trace: if a list, gets one [T, TOPK] tensor of chosen experts per layer."""
        W, T, Dh, H, KV = self.W, len(ids), self.Dh, self.H, self.KV
        x = W["model.embed_tokens.weight"][torch.tensor(ids)]
        pos = torch.arange(T)
        mask = torch.full((T, T), float("-inf")).triu(1)
        for l in range(self.L):
            p = f"model.layers.{l}."
            h = self.rms(x, W[p + "input_layernorm.weight"])
            q = self.mv(h, W[p + "self_attn.q_proj.weight"]).view(T, H, Dh)
            k = self.mv(h, W[p + "self_attn.k_proj.weight"]).view(T, KV, Dh)
            v = self.mv(h, W[p + "self_attn.v_proj.weight"]).view(T, KV, Dh)
            q, k = self.rope(q, pos), self.rope(k, pos)
            if self.kv8:
                k, v = kv8(k), kv8(v)
            k, v = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
            a = torch.einsum("thd,shd->hts", q, k) / math.sqrt(Dh) + mask
            o = torch.einsum("hts,shd->thd", a.softmax(-1), v).reshape(T, self.D)
            x = x + self.mv(o, W[p + "self_attn.o_proj.weight"])
            h = self.rms(x, W[p + "post_attention_layernorm.weight"])
            wts, sel = self.routing(l, h, ids).softmax(-1).topk(self.TOPK, -1)
            wts = wts / wts.sum(-1, keepdim=True)
            if self.skip and self.TOPK == 2:        # a weak 2nd expert: leave it out
                weak = wts[:, 1] < self.skip
                wts = torch.where(weak[:, None], torch.tensor([1.0, 0.0]), wts)
            if trace is not None:
                trace.append(sel.clone())
            y = self.always(l, h)
            for e in range(self.E):
                rows, slot = ((sel == e) & (wts > 0)).nonzero(as_tuple=True)
                if len(rows) == 0:
                    continue
                pe = p + f"block_sparse_moe.experts.{e}."
                he = h[rows]
                g = torch.nn.functional.silu(self.mv(he, W[pe + "w1.weight"])) * self.mv(he, W[pe + "w3.weight"])
                y[rows] += wts[rows, slot, None] * self.mv(g, W[pe + "w2.weight"])
            x = x + y
        return self.mv(self.rms(x, W["model.norm.weight"]), W["lm_head.weight"])

    def rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.EPS) * w

    def rope(self, x, pos):
        """Hugging Face's rotate_half layout: pairs are (i, i + Dh/2)."""
        Dh = self.Dh
        inv = 1.0 / self.THETA ** (torch.arange(0, Dh, 2).double() / Dh)
        f = (pos[:, None].double() * inv[None]).float()
        cos, sin = torch.cat([f.cos(), f.cos()], -1)[:, None], torch.cat([f.sin(), f.sin()], -1)[:, None]
        x1, x2 = x[..., : Dh // 2], x[..., Dh // 2:]
        return x * cos + torch.cat([-x2, x1], -1) * sin


def load_safetensors(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    raw = f.read()
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        assert v["dtype"] == "F32", (k, v["dtype"])
        a, b = v["data_offsets"]
        out[k] = torch.from_numpy(np.frombuffer(raw, np.float32, (b - a) // 4, a).reshape(v["shape"]).copy())
    return out


def quant(w):
    """Symmetric 4-bit, one fp16 scale per GROUP weights along each row.
    Returns codes [rows, cols] in -8..7 (int8) and scales [rows, cols/GROUP] (float16)."""
    r, c = w.shape
    assert c % GROUP == 0
    g = w.reshape(r, c // GROUP, GROUP)
    s = (g.abs().amax(-1) / 7).to(torch.float16)
    s[s == 0] = 1
    q = torch.clamp(torch.round(g / s.float()[..., None]), -8, 7).to(torch.int8)
    return q.reshape(r, c), s


def dequant(q, s):
    r, c = q.shape
    return (q.reshape(r, c // GROUP, GROUP).float() * s.float()[..., None]).reshape(r, c)


def pack(q, s):
    """The board's 4-bit layout, for the ESP32-S3's vector unit: per row, every 32 columns
    in 16 bytes, byte k holding column 32c + k in its low nibble and 32c + 16 + k in its high
    nibble, both two's-complement int4; then the fp16 scales, row by row."""
    u = q.numpy().astype(np.int16).reshape(q.shape[0], -1, 2, 16) & 15
    codes = (u[:, :, 0, :] | (u[:, :, 1, :] << 4)).astype(np.uint8)
    return codes.tobytes() + s.numpy().astype("<f2").tobytes()


def pack_embed(q, s):
    """The embedding's layout (read once per token, in plain C): two codes a byte, even
    column in the low nibble, stored + 8; then the fp16 scales."""
    u = (q.numpy().astype(np.int16) + 8).astype(np.uint8)
    codes = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)
    return codes.tobytes() + s.numpy().astype("<f2").tobytes()


CLIPS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)


def quant3(w):
    """Symmetric 3-bit, one fp16 scale per GROUP weights along each row. A weight is
    (code + 0.5) x scale, code -4..3, so the 8 levels are +-0.5 .. +-3.5 scales. Each group's
    scale is the one of a few clipping ratios that rounds it with the least squared error
    (on WikiText this costs +0.025 loss against 4-bit, where plain max scaling costs +0.035).
    Returns codes [rows, cols] (int8) and scales [rows, cols/GROUP] (float16)."""
    r, c = w.shape
    assert c % GROUP == 0
    g = w.reshape(r, c // GROUP, GROUP)
    amax = g.abs().amax(-1, keepdim=True)
    best_q = best_s = err = None
    for clip in CLIPS:
        s = (amax * clip / 3.5).to(torch.float16)
        s[s == 0] = 1
        sf = s.float()
        q = torch.clamp(torch.round(g / sf - 0.5), -4, 3)
        e = (((q + 0.5) * sf - g) ** 2).sum(-1, keepdim=True)
        if best_q is None:
            best_q, best_s, err = q, s, e
        else:
            take = e < err
            best_q = torch.where(take, q, best_q)
            best_s = torch.where(take, s, best_s)
            err = torch.minimum(e, err)
    return best_q.to(torch.int8).reshape(r, c), best_s[..., 0]


def dequant3(q, s):
    r, c = q.shape
    return ((q.reshape(r, c // GROUP, GROUP).float() + 0.5) * s.float()[..., None]).reshape(r, c)


CLIPS2 = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)


def quant2(w):
    """As quant3 with 2 bits: code -2..1, a weight is (code + 0.5) x scale, so the 4 levels
    are +-0.5 and +-1.5 scales. Clipping matters more with so few levels, so the ratios
    tried go lower. pack2 lays it out for the board."""
    r, c = w.shape
    assert c % GROUP == 0
    g = w.reshape(r, c // GROUP, GROUP)
    amax = g.abs().amax(-1, keepdim=True)
    best_q = best_s = err = None
    for clip in CLIPS2:
        s = (amax * clip / 1.5).to(torch.float16)
        s[s == 0] = 1
        sf = s.float()
        q = torch.clamp(torch.round(g / sf - 0.5), -2, 1)
        e = (((q + 0.5) * sf - g) ** 2).sum(-1, keepdim=True)
        if best_q is None:
            best_q, best_s, err = q, s, e
        else:
            take = e < err
            best_q = torch.where(take, q, best_q)
            best_s = torch.where(take, s, best_s)
            err = torch.minimum(e, err)
    return best_q.to(torch.int8).reshape(r, c), best_s[..., 0]


dequant2 = dequant3                    # the same (code + 0.5) x scale

CLIPST = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)


def quantt(w):
    """Ternary: code -1, 0 or 1, a weight is code x scale (about 1.6 bits). Weights under half
    a scale become 0. The scale is the best of several fractions of the group's largest
    weight. For measuring only: the board has no ternary kernel."""
    r, c = w.shape
    assert c % GROUP == 0
    g = w.reshape(r, c // GROUP, GROUP)
    amax = g.abs().amax(-1, keepdim=True)
    best_q = best_s = err = None
    for clip in CLIPST:
        s = (amax * clip).to(torch.float16)
        s[s == 0] = 1
        sf = s.float()
        q = torch.clamp(torch.round(g / sf), -1, 1)
        e = ((q * sf - g) ** 2).sum(-1, keepdim=True)
        if best_q is None:
            best_q, best_s, err = q, s, e
        else:
            take = e < err
            best_q = torch.where(take, q, best_q)
            best_s = torch.where(take, s, best_s)
            err = torch.minimum(e, err)
    return best_q.to(torch.int8).reshape(r, c), best_s[..., 0]


def dequantt(q, s):
    r, c = q.shape
    return (q.reshape(r, c // GROUP, GROUP).float() * s.float()[..., None]).reshape(r, c)


def pack3(q, s):
    """The board's 3-bit layout, for the ESP32-S3's vector unit. A code d (-4..3) is split
    as d = 2p + q, p = d >> 1 (-2..1, two's complement) and q = d & 1. Per row, every 128
    columns take 48 bytes, three 16-byte vectors P0, P1, Q: column 16i + k (i 0..7, k 0..15)
    has its p in byte k of P0 (i < 4) or P1 (i >= 4) at bits 2(i % 4) .. 2(i % 4) + 1, and its
    q in byte k of Q at bit i. Shifting and masking puts p at bits 7..6 and q at bit 5 of a
    byte, which read as int8 is 32 d. Then the fp16 scales, row by row."""
    r, c = q.shape
    assert c % 128 == 0
    d = q.numpy().astype(np.int16).reshape(r, c // 128, 8, 16)      # [row, block, i, k]
    p, b = (d >> 1) & 3, d & 1
    P0 = sum(p[:, :, i, :] << (2 * i) for i in range(4))
    P1 = sum(p[:, :, 4 + i, :] << (2 * i) for i in range(4))
    Q = sum(b[:, :, i, :] << i for i in range(8))
    out = np.stack([P0, P1, Q], 2).astype(np.uint8)                   # [row, block, 3, 16]
    return out.tobytes() + s.numpy().astype("<f2").tobytes()


def pack2(q, s):
    """The board's 2-bit layout: pack3's P0 and P1 without Q. A code p (-2..1, two's
    complement) for column 16i + k (i 0..7, k 0..15) of each 128 columns of a row sits in
    byte k of P0 (i < 4) or P1 (i >= 4) at bits 2(i % 4) .. 2(i % 4) + 1, so 128 columns take
    32 bytes. Then the fp16 scales, row by row."""
    r, c = q.shape
    assert c % 128 == 0
    p = q.numpy().astype(np.int16).reshape(r, c // 128, 8, 16) & 3   # [row, block, i, k]
    P0 = sum(p[:, :, i, :] << (2 * i) for i in range(4))
    P1 = sum(p[:, :, 4 + i, :] << (2 * i) for i in range(4))
    out = np.stack([P0, P1], 2).astype(np.uint8)                       # [row, block, 2, 16]
    return out.tobytes() + s.numpy().astype("<f2").tobytes()


def clean_wikitext(t):
    t = t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    return re.sub(r" ([,.;:!?)'])", r"\1", t).replace("( ", "(").replace(" 's", "'s")
