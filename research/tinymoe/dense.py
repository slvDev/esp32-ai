"""Turn TinyMoE into a dense model with the same compute per token, distilled from TinyMoE.

    python -I research/tinymoe/dense.py artifacts/tinymoe [--steps 3000]

Every layer's 8 experts (2 chosen per token) become one feed-forward block 2 x 768 = 1,536
wide, always run: the same work per token, no router, nothing to read off the SD card once
its weights are in flash and PSRAM. Each layer starts as its two most used experts side by
side, each scaled by its mean routing weight when chosen (on the teacher's texts), so the
block starts as TinyMoE with those two experts always picked.

Then it is trained through the board's rounding (3-bit feed-forward, 4-bit everything else,
int8 attention cache), with the full-precision TinyMoE as the teacher: the loss is the KL
divergence from the teacher's next-token predictions on the texts finetune.py had the
teacher write (artifacts/tinymoe/ft_texts_4096x256.npy; made here if missing). Attention,
norms, embedding and head start from hf_ft, the board-tuned TinyMoE, and train at a tenth
of the feed-forward's learning rate.

--width 1 keeps only each layer's most used expert, a block 768 wide: half the
feed-forward work, for less quality.

Held-out WikiText loss is printed for information only and never chooses the weights.
Writes artifacts/tinymoe/hf_dense/ in TinyMoE's format with one expert a layer, chosen
always, which export.py and the board read unchanged:

    python -I research/tinymoe/export.py artifacts/tinymoe --hf hf_dense --out dense --sd-dir tinymoe-dense
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune import DEV, Net, save_safetensors  # noqa: E402
from mixtral import load_safetensors, clean_wikitext, EXPERT_BITS  # noqa: E402

torch.set_grad_enabled(True)


class DenseNet(Net):
    """Net with one always-run feed-forward block a layer (the converted model). Its weights
    are rounded to EXPERT_BITS (3; 2 with TINYMOE_EXPERT_BITS=2; 1 for ternary)."""

    def experts(self, l, h):
        p = f"model.layers.{l}.block_sparse_moe.experts.0."
        b = EXPERT_BITS
        g = F.silu(h @ self.w(p + "w1.weight", b).T) * (h @ self.w(p + "w3.weight", b).T)
        return g @ self.w(p + "w2.weight", b).T


@torch.no_grad()
def expert_stats(W, cfg, data, n=256):
    """Per layer: how often each expert is chosen and its mean renormalised weight when
    chosen, from the full-precision teacher on n of the teacher's texts."""
    net = Net(W, cfg, board=False)
    L, E = cfg["num_hidden_layers"], cfg["num_local_experts"]
    count = torch.zeros(L, E, device=DEV)
    wsum = torch.zeros(L, E, device=DEV)
    orig = Net.experts

    def tap(self, l, h):
        p = f"model.layers.{l}.block_sparse_moe."
        wts, sel = (h @ self.W[p + "gate.weight"].T).softmax(-1).topk(2, -1)
        wts = wts / wts.sum(-1, keepdim=True)
        count[l].index_add_(0, sel.reshape(-1), torch.ones(sel.numel(), device=DEV))
        wsum[l].index_add_(0, sel.reshape(-1), wts.reshape(-1))
        return orig(self, l, h)

    Net.experts = tap
    try:
        for i in range(0, n, 8):
            net.forward(data[i:i + 8, :-1])
    finally:
        Net.experts = orig
    return count, wsum / count.clamp(min=1)


def convert(W, cfg, count, mean_w, width=2):
    """The dense model's weights: each layer's `width` most used experts side by side."""
    D, L, F_ = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["intermediate_size"]
    out = {k: v for k, v in W.items() if ".block_sparse_moe." not in k}
    picks = []
    for l in range(L):
        keep = count[l].topk(width).indices.tolist()
        picks.append(tuple(keep))
        p = f"model.layers.{l}.block_sparse_moe."
        e = lambda i, w: W[p + f"experts.{i}.{w}.weight"]  # noqa: E731
        out[p + "gate.weight"] = torch.zeros(1, D, device=DEV)
        out[p + "experts.0.w1.weight"] = torch.cat([e(a, "w1") for a in keep], 0)
        out[p + "experts.0.w3.weight"] = torch.cat([e(a, "w3") for a in keep], 0)
        out[p + "experts.0.w2.weight"] = torch.cat([e(a, "w2") * mean_w[l, a] for a in keep], 1)
    dcfg = dict(cfg, num_local_experts=1, num_experts_per_tok=1, intermediate_size=width * F_)
    return out, dcfg, picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--texts", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4, help="feed-forward; the rest gets a tenth")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--convert-only", action="store_true", help="write the converted model untrained")
    ap.add_argument("--width", type=int, default=2, help="experts kept a layer, side by side")
    ap.add_argument("--out", default="hf_dense", help="folder under art for the weights")
    args = ap.parse_args()
    torch.manual_seed(0)
    cfg = json.load(open(f"{args.art}/hf/config.json"))
    W0 = {k: v.to(DEV) for k, v in load_safetensors(f"{args.art}/hf/model.safetensors").items()}
    Wft = {k: v.to(DEV) for k, v in load_safetensors(f"{args.art}/hf_ft/model.safetensors").items()}
    teacher = Net(W0, cfg, board=False)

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

    data_path = f"{args.art}/ft_texts_{args.texts}x{args.seq}.npy"
    if os.path.exists(data_path):
        data = torch.from_numpy(np.load(data_path)).to(DEV)
    else:
        parts = []
        for i in range(0, args.texts, 512):
            parts.append(teacher.sample(min(512, args.texts - i), args.seq))
            print(f"teacher texts: {i + len(parts[-1])} of {args.texts}", flush=True)
        data = torch.cat(parts)[:, :args.seq + 1]
        np.save(data_path, data.cpu().numpy())

    count, mean_w = expert_stats(W0, cfg, data)
    Wd, dcfg, picks = convert(Wft, cfg, count, mean_w, args.width)
    share = sum(count[l, list(p)].sum().item() for l, p in enumerate(picks)) / count.sum().item()
    print("kept experts:", " ".join(f"L{l}:" + ",".join(map(str, p)) for l, p in enumerate(picks)),
          f"({share:.0%} of the teacher's choices)", flush=True)

    student_W = {k: v.clone().requires_grad_(True) for k, v in Wd.items()}
    student = DenseNet(student_W, dcfg, board=True)
    print(f"held-out WikiText loss: teacher {wiki_loss(teacher):.4f}, TinyMoE on the board "
          f"{wiki_loss(Net(Wft, cfg, board=True)):.4f}, dense before training {wiki_loss(student):.4f}", flush=True)

    if not args.convert_only:
        ffn = [v for k, v in student_W.items() if ".experts.0." in k]
        rest = [v for k, v in student_W.items() if ".experts.0." not in k and not k.endswith("gate.weight")]
        opt = torch.optim.AdamW([{"params": ffn, "scale": 1.0}, {"params": rest, "scale": 0.1}],
                                lr=args.lr, weight_decay=0.0)
        t0 = time.time()
        for step in range(1, args.steps + 1):
            lr = args.lr * min(1.0, step / 100) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
            for g in opt.param_groups:
                g["lr"] = lr * g["scale"]
            idx = torch.randint(0, len(data), (args.batch,), device=DEV)
            x = data[idx, :-1]
            with torch.no_grad():
                t_logp = teacher.forward(x).log_softmax(-1)
            s_logp = student.forward(x).log_softmax(-1)
            loss = F.kl_div(s_logp, t_logp, log_target=True, reduction="sum") / x.numel()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ffn + rest, 1.0)
            opt.step()
            if step % 25 == 0:
                print(f"step {step}: KL {loss.item():.4f}, lr {lr:.1e}, {(time.time() - t0) / step:.2f} s a step",
                      flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                print(f"step {step}: held-out WikiText loss on the board's rounding {wiki_loss(student):.4f}",
                      flush=True)

    out = f"{args.art}/{args.out}"
    os.makedirs(out, exist_ok=True)
    json.dump(dcfg, open(f"{out}/config.json", "w"), indent=1)
    shutil.copy(f"{args.art}/hf/tokenizer.json", out)
    save_safetensors(f"{out}/model.safetensors", student_W)
    print(f"weights in {out}/", flush=True)


if __name__ == "__main__":
    main()
