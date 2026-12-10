"""Mixture-of-experts language models for the card-native experiment.

Every arm shares the transformer in src/model.py (attention, RMSNorm, RoPE) and differs only
in the feed-forward half of each block and in how its experts are chosen:

  dense   one SwiGLU as wide as two routed experts: the same compute per token, no card
  gpu     8 experts of width F, 2 chosen per token by a router on the layer's hidden state,
          as TinyMoE (Mixtral) does it
  fine    a shared expert of width F always run (kept in flash on the board) and 14 experts
          of width F/2, 2 chosen per token, by the same kind of router. Same weights in all,
          the same per token, as gpu
  now     fine's experts, chosen by a separate small router that sees only the tokens up to
          and including this one, never the hidden state. Every layer's choice is known as
          soon as the token is, so the board reads them from the start of the token
  next    the same, but the router sees only the tokens before this one, so a token's
          experts are known while the token before it is still running and are read across
          its output head

  loop    the gpu arm's blocks, but only `loop_blocks` of them hold weights: pass l runs the
          attention and experts of block l mod loop_blocks, with its own norms and router.
          The same compute per token as gpu, with 1 / (n_layers / loop_blocks) of the
          experts, so they can all stay in flash and PSRAM

`stick` adds a penalty on the router's choice changing from one token to the next, so
consecutive tokens reuse experts already in the board's PSRAM cache.
"""
import math
import os
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from model import Attention, Config as AttnConfig, RMSNorm, build_rope  # noqa: E402

ARMS = ("dense", "gpu", "fine", "now", "next", "loop")


@dataclass
class Config:
    arm: str = "gpu"
    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 4
    n_kv_heads: int = 2
    ffn: int = 512                 # F: a gpu expert's width
    n_experts: int = 8             # gpu arm; fine arms have 2 * (n_experts - 1)
    top_k: int = 2
    seq_len: int = 512
    rope_theta: float = 10000.0
    router_dim: int = 64           # the separate router's embedding width
    router_window: int = 4         # how many tokens it looks at
    balance: float = 0.01          # load-balancing loss weight (Switch Transformer)
    stick: float = 0.0             # penalty on routing changing between consecutive tokens
    loop_blocks: int = 2           # loop arm: blocks holding attention and expert weights

    @property
    def fine(self):
        return self.arm in ("fine", "now", "next")

    @property
    def routed(self):
        """Experts a layer chooses from, and their width."""
        if self.arm == "dense":
            return 0, 0
        if self.fine:
            return 2 * (self.n_experts - 1), self.ffn // 2
        return self.n_experts, self.ffn

    @property
    def shared_ffn(self):
        return self.ffn if self.fine else 0

    def attn_cfg(self):
        return AttnConfig(d_model=self.d_model, n_layers=self.n_layers, n_heads=self.n_heads,
                          n_kv_heads=self.n_kv_heads, seq_len=self.seq_len, rope_theta=self.rope_theta)


class Experts(nn.Module):
    """n SwiGLU experts of width f, stored as stacked weights."""

    def __init__(self, n, d, f):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(n, d, f) * 0.02)
        self.w3 = nn.Parameter(torch.randn(n, d, f) * 0.02)
        self.w2 = nn.Parameter(torch.randn(n, f, d) * 0.02)

    BUCKET = 1024

    def forward(self, h, sel, wts):
        """h [N, d], sel / wts [N, k]: the weighted sum of each row's chosen experts.

        Rows are sorted by expert once, and each expert's run is padded to a multiple of
        BUCKET with a zero row at weight 0, so the GPU sees few distinct shapes (on Apple's
        MPS every new shape is compiled and kept, which slows training and grows memory)."""
        E, k, N = self.w1.shape[0], sel.shape[1], h.shape[0]
        flat = sel.reshape(-1)
        order = flat.argsort()
        counts = torch.bincount(flat, minlength=E)
        padded = (counts + self.BUCKET - 1) // self.BUCKET * self.BUCKET
        start = counts.cumsum(0) - counts
        pstart = padded.cumsum(0) - padded
        sizes = padded.tolist()                                   # the one sync
        pos = torch.arange(len(order), device=h.device) + (pstart - start)[flat[order]]
        rows = torch.full((sum(sizes),), N, dtype=torch.long, device=h.device)
        rows[pos] = order // k
        w = torch.zeros(sum(sizes), dtype=h.dtype, device=h.device)
        w[pos] = wts.reshape(-1)[order]
        x = torch.cat([h, h.new_zeros(1, h.shape[1])])[rows]
        outs = [(F.silu(xe @ self.w1[e]) * (xe @ self.w3[e])) @ self.w2[e]
                for e, xe in enumerate(x.split(sizes)) if sizes[e]]
        y = h.new_zeros(N + 1, h.shape[1]).index_add_(0, rows, torch.cat(outs) * w[:, None])
        return y[:N]


def swiglu(d, f):
    return nn.ModuleDict(dict(gate=nn.Linear(d, f, bias=False), up=nn.Linear(d, f, bias=False),
                              down=nn.Linear(f, d, bias=False)))


def run_swiglu(m, x):
    return m["down"](F.silu(m["gate"](x)) * m["up"](x))


class TokenRouter(nn.Module):
    """Chooses every layer's experts from the tokens alone: its own small embedding, a causal
    mix of the last `window` tokens, one linear map per layer. `shift` 1 leaves out the token
    itself, so the choice for a token is known before it is sampled."""

    def __init__(self, cfg: Config, shift):
        super().__init__()
        E, _ = cfg.routed
        self.shift, self.window, self.L, self.E = shift, cfg.router_window, cfg.n_layers, E
        self.emb = nn.Embedding(cfg.vocab_size + 1, cfg.router_dim)   # the last row: before the text
        self.mix = nn.Parameter(torch.zeros(cfg.router_window, cfg.router_dim))
        self.norm = RMSNorm(cfg.router_dim)
        self.out = nn.Linear(cfg.router_dim, cfg.n_layers * E, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        pad = torch.full((B, self.window - 1 + self.shift), self.emb.num_embeddings - 1,
                         dtype=idx.dtype, device=idx.device)
        e = self.emb(torch.cat([pad, idx], 1))                    # [B, pad + T, r]
        # position t sees tokens t - shift - j, j < window, each with a learned per-channel gain
        h = sum(e[:, self.window - 1 - j: self.window - 1 - j + T] * (1 + self.mix[j]) for j in range(self.window))
        return self.out(self.norm(h)).view(B, T, self.L, self.E)  # logits per layer


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.skip = 0.0      # set by MoeLM.set_skip for evaluation, never in training
        d = cfg.d_model
        self.attn_norm, self.ffn_norm = RMSNorm(d), RMSNorm(d)
        self.attn = Attention(cfg.attn_cfg())
        E, f = cfg.routed
        if cfg.arm == "dense":
            self.dense = swiglu(d, cfg.top_k * cfg.ffn)
        else:
            self.experts = Experts(E, d, f)
            if cfg.arm in ("gpu", "fine", "loop"):
                self.router = nn.Linear(d, E, bias=False)
        if cfg.shared_ffn:
            self.shared = swiglu(d, cfg.shared_ffn)

    def forward(self, x, cos, sin, logits=None):
        """logits: this layer's routing from the token router, else None. Returns x and the
        router's probabilities (None for dense)."""
        x = x + self.attn(self.attn_norm(x), cos, sin)
        h = self.ffn_norm(x)
        if self.cfg.arm == "dense":
            return x + run_swiglu(self.dense, h), None
        B, T, D = h.shape
        if logits is None:
            logits = self.router(h)
        probs = logits.float().softmax(-1)
        wts, sel = probs.topk(self.cfg.top_k, -1)
        wts = wts / wts.sum(-1, keepdim=True)
        if self.skip and self.cfg.top_k == 2:       # as the board does: drop a weak 2nd expert
            weak = wts[..., 1] < self.skip
            wts = torch.where(weak[..., None], torch.tensor([1.0, 0.0], device=wts.device), wts)
        wts = wts.to(h.dtype)
        y = self.experts(h.reshape(-1, D), sel.reshape(-1, self.cfg.top_k),
                         wts.reshape(-1, self.cfg.top_k)).view(B, T, D)
        if self.cfg.shared_ffn:
            y = y + run_swiglu(self.shared, h)
        return x + y, probs


class MoeLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.arm in ARMS, cfg.arm
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self.token_router = TokenRouter(cfg, 1 if cfg.arm == "next" else 0) if cfg.arm in ("now", "next") else None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        if cfg.arm == "loop":
            assert cfg.n_layers % cfg.loop_blocks == 0
            for l in range(cfg.loop_blocks, cfg.n_layers):
                src = self.blocks[l % cfg.loop_blocks]
                self.blocks[l].attn, self.blocks[l].experts = src.attn, src.experts
        self.out_norm = RMSNorm(cfg.d_model)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)) and m is not getattr(self.token_router, "emb", None):
                nn.init.normal_(m.weight, std=0.02)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("down.weight") or n.endswith(".w2"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))
        cos, sin = build_rope(cfg.seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def set_skip(self, share):
        """Leave out a 2nd expert with under `share` of the two's weight, as the board does."""
        for b in self.blocks:
            b.skip = share

    def forward(self, idx, targets=None, return_probs=False):
        cfg = self.cfg
        x = self.tok_emb(idx)
        rl = self.token_router(idx) if self.token_router is not None else None
        all_probs = []
        for i, block in enumerate(self.blocks):
            x, p = block(x, self.cos, self.sin, None if rl is None else rl[:, :, i])
            if p is not None:
                all_probs.append(p)
        logits = self.head(self.out_norm(x))
        loss = aux = None
        if targets is not None:
            lm = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1), ignore_index=-1)
            aux = {"lm": lm}
            loss = lm
            if all_probs:
                P = torch.stack(all_probs, 2)                       # [B, T, L, E]
                E = P.shape[-1]
                chosen = F.one_hot(P.topk(cfg.top_k, -1).indices, E).sum(-2).float()
                frac = chosen.mean((0, 1)) / cfg.top_k              # [L, E]
                bal = E * (frac * P.mean((0, 1))).sum(-1).mean()
                aux["balance"] = bal
                loss = loss + cfg.balance * bal
                if cfg.stick:
                    # total variation between consecutive tokens' routing, per layer
                    st = 0.5 * (P[:, 1:] - P[:, :-1]).abs().sum(-1).mean()
                    aux["stick"] = st
                    loss = loss + cfg.stick * st
        if return_probs:
            return logits, loss, aux, all_probs
        return logits, loss, aux

    def budget(self):
        """Weights by where the board keeps them, as sim.Board wants them."""
        cfg = self.cfg
        d, kvd = cfg.d_model, cfg.n_kv_heads * (cfg.d_model // cfg.n_heads)
        E, f = cfg.routed
        return dict(
            attn_weights=d * (d + 2 * kvd) + d * d,
            expert_weights=3 * d * f,
            n_experts=E,
            shared_weights=3 * d * cfg.shared_ffn if cfg.arm != "dense" else 3 * d * cfg.top_k * cfg.ffn,
            head_weights=cfg.vocab_size * d,
            total=sum(p.numel() for p in self.parameters()),
        )
