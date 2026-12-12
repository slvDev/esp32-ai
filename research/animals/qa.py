"""Fine-tune the one-expert dense TinyMoE to answer questions from a passage it is given, and
score it on animals it never saw. Trains through the board's rounding (DenseNet, board=True).

    python -I research/animals/qa.py artifacts/tinymoe --base hf_dense_w1_10k --out hf_qa_w1 \
        --data artifacts/animals [--steps 1000]

Each example is "<s>{title}: {passage}\nQuestion: {q}\nAnswer: {a}\n". The loss is on the answer
and its closing newline only. An answer counts as right when every one of its tokens, and the
newline after it, is the model's top choice: exactly what greedy decoding would write. Scored on
the held-out animals with the passage, and with no passage (does it answer from the passage, or
from memory?), before and after training. --score-only scores --base without training.
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tinymoe"))
from finetune import DEV, save_safetensors  # noqa: E402
from dense import DenseNet  # noqa: E402
from mixtral import load_safetensors  # noqa: E402


def encode(tok, ex, passage=True):
    """Token ids, and the index where the answer starts."""
    ctx = f"{ex['title']}: {ex['passage']}\n" if passage else ""
    head = tok.encode(f"{ctx}Question: {ex['question']}\nAnswer:", add_special_tokens=False).ids
    ans = tok.encode(f" {ex['answer']}\n", add_special_tokens=False).ids
    return [1] + head + ans, 1 + len(head)


def batch(tok, exs, passage=True):
    seqs = [encode(tok, e, passage) for e in exs]
    T = max(len(s) for s, _ in seqs)
    ids = torch.zeros(len(seqs), T, dtype=torch.long)
    mask = torch.zeros(len(seqs), T - 1)
    for i, (s, a) in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, a - 1:len(s) - 1] = 1          # predicting each answer token and the newline
    return ids.to(DEV), mask.to(DEV)


@torch.no_grad()
def score(net, tok, exs, passage=True, bs=16):
    right = nll = n = 0
    for i in range(0, len(exs), bs):
        ids, mask = batch(tok, exs[i:i + bs], passage)
        lg = net.forward(ids[:, :-1])
        tgt = ids[:, 1:]
        ok = ((lg.argmax(-1) == tgt) | (mask == 0)).all(-1)
        right += ok.sum().item()
        nll += (F.cross_entropy(lg.transpose(1, 2), tgt, reduction="none") * mask).sum().item()
        n += mask.sum().item()
    return right / len(exs), nll / n


NEWLINE = 13                                    # <0x0A>, which ends an answer


@torch.no_grad()
def answer(net, tok, ex, passage=True, limit=16, copy=False):
    """Greedy answer. With copy, every token must continue a run of tokens that appears in the
    title and passage, so the answer is always a span of them (the newline may end it any
    time after the first token)."""
    ids, a = encode(tok, ex, passage)
    ids = ids[:a]
    src = tok.encode(f"{ex['title']}: {ex['passage']}", add_special_tokens=False).ids
    live = None                                 # positions in src the answer so far ends at
    for _ in range(limit):
        lg = net.forward(torch.tensor([ids], device=DEV))[0, -1]
        if copy:
            nexts = set(src) if live is None else {src[i + 1] for i in live if i + 1 < len(src)}
            allowed = torch.full_like(lg, float("-inf"))
            allowed[list(nexts | ({NEWLINE} if live is not None else set()))] = 0
            lg = lg + allowed
        nxt = lg.argmax().item()
        if nxt == NEWLINE or "\n" in tok.decode([nxt]):
            break
        if copy:
            live = [i for i in (range(len(src)) if live is None else [j + 1 for j in live])
                    if i < len(src) and src[i] == nxt]
        ids.append(nxt)
    return tok.decode(ids[a:]).strip()


def report(tag, net, tok, test):
    a1, l1 = score(net, tok, test, True)
    a0, l0 = score(net, tok, test, False)
    print(f"{tag}: held-out animals, right {a1:.1%} with the passage (loss {l1:.3f}), "
          f"{a0:.1%} without (loss {l0:.3f})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--base", default="hf_dense_w1_10k")
    ap.add_argument("--out", default="hf_qa_w1")
    ap.add_argument("--data", default="artifacts/animals")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)

    qa = [json.loads(l) for l in open(f"{args.data}/qa.jsonl")]
    train = [e for e in qa if e["split"] == "train"]
    test = [e for e in qa if e["split"] == "test"]
    print(f"{len(train)} training questions, {len(test)} on {len({e['title'] for e in test})} held-out animals")

    base = f"{args.art}/{args.base}"
    cfg = json.load(open(f"{base}/config.json"))
    W = {k: v.to(DEV).float().requires_grad_(not args.score_only)
         for k, v in load_safetensors(f"{base}/model.safetensors").items()}
    tok = Tokenizer.from_file(f"{base}/tokenizer.json")
    tok.no_truncation()
    net = DenseNet(W, cfg, board=True)
    report("before training", net, tok, test)
    if args.score_only:
        for e in random.Random(0).sample(test, 8):
            print(f"  {e['title']} | {e['question']} | want {e['answer']!r} | got {answer(net, tok, e)!r}")
        return

    ffn = [v for k, v in W.items() if ".experts.0." in k]
    rest = [v for k, v in W.items() if ".experts.0." not in k and not k.endswith("gate.weight")]
    opt = torch.optim.AdamW([{"params": ffn, "scale": 1.0}, {"params": rest, "scale": 0.1}],
                            lr=args.lr, weight_decay=0.0)
    rnd = random.Random(0)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / 50) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr * g["scale"]
        ids, mask = batch(tok, rnd.sample(train, args.batch))
        lg = net.forward(ids[:, :-1])
        loss = (F.cross_entropy(lg.transpose(1, 2), ids[:, 1:], reduction="none") * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ffn + rest, 1.0)
        opt.step()
        if step % 25 == 0:
            print(f"step {step}: loss {loss.item():.4f}, lr {lr:.1e}, {(time.time() - t0) / step:.2f} s a step",
                  flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            report(f"step {step}", net, tok, test)

    for e in random.Random(0).sample(test, 12):
        print(f"  {e['title']} | {e['question']} | want {e['answer']!r} | with passage {answer(net, tok, e)!r}"
              f" | without {answer(net, tok, e, False)!r}")
    out = f"{args.art}/{args.out}"
    os.makedirs(out, exist_ok=True)
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)
    shutil.copy(f"{base}/tokenizer.json", out)
    save_safetensors(f"{out}/model.safetensors", W)
    print(f"weights in {out}/", flush=True)


if __name__ == "__main__":
    main()
