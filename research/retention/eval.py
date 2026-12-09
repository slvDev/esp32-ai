"""Score Sprite Maker checkpoints on their 4-bit weights: held-out loss, and how often
the classifier in esp32-sprite-maker/training/eval_sprites.py recognises each generated
sprite as the character asked for.

    PYTHONPATH=src .venv/bin/python research/retention/eval.py \
        ~/dev/esp32-sprite-maker/training runs/ple-sof-qat-s0.pt runs/ple-ret-qat-s0.pt ...

Sprites are drawn here in PyTorch, not with host/draw.c, because llm.h has no retention.
Both kinds of attention are drawn the same way, so they compare fairly with each other,
but not exactly with the device's published 76%.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import Config, TinyLM
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.tinystories.train import fake_int4, qat_params  # noqa: E402

DATA = Path("data/sprites32/vocab-64")
VAL = Path("data/sprites32-bal/vocab-64/val.bin")
PER_CHAR, TEMP, HIDE = 125, 0.8, ("monster",)


def load(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = TinyLM(Config(**ck["cfg"]))
    model.load_state_dict(ck["state"])
    with torch.no_grad():
        for p in qat_params(model):
            p.copy_(fake_int4(p))
    return model.to(device).eval()


@torch.no_grad()
def val_loss(model, device):
    seqs = torch.from_numpy(np.fromfile(VAL, dtype=np.uint16).reshape(-1, 258).astype(np.int64))
    total = n = 0
    for a in range(0, len(seqs), 256):
        b = seqs[a:a + 256].to(device)
        logits, _ = model(b[:, :-1])
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1),
                                 reduction="sum").item()
        n += b[:, 1:].numel()
    return total / n


@torch.no_grad()
def draw(model, lay, device, out):
    allowed = torch.zeros(lay["vocab"], dtype=torch.bool, device=device)
    allowed[: len(lay["palette"])] = True
    torch.manual_seed(11)
    rows = []
    for ci, (name, tid) in enumerate(lay["characters"].items()):
        if name in HIDE:
            continue
        idx = torch.full((PER_CHAR, 1), tid, dtype=torch.long, device=device)
        for _ in range(256):
            logits = model(idx)[0][:, -1, :] / TEMP
            logits[:, ~allowed] = -float("inf")
            idx = torch.cat([idx, torch.multinomial(torch.softmax(logits, -1), 1)], 1)
        px = idx[:, 1:].cpu().numpy().astype(np.uint8)
        rows.append(np.concatenate([np.full((PER_CHAR, 1), ci, np.uint8), px], 1))
    np.concatenate(rows).tofile(out)


def main():
    tools, runs = Path(sys.argv[1]), sys.argv[2:]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    lay = json.load(open(DATA / "tokenizer.json"))
    results = {}
    for run in runs:
        model = load(run, device)
        loss = val_loss(model, device)
        gen = Path(run).with_suffix(".gen.bin")
        draw(model, lay, device, gen)
        rep = subprocess.run([sys.executable, str(tools / "eval_sprites.py"), str(gen), str(DATA)],
                             capture_output=True, text=True, check=True).stdout
        shares = [int(m) for m in re.findall(r"looks like itself\s+(\d+)%", rep)]
        near = re.search(r"all: (\d+) exact and (\d+) near", rep)
        results[run] = dict(loss=loss, recognised=sum(shares) / len(shares),
                            exact=int(near[1]), near=int(near[2]))
        print(f"{run}: 4-bit loss {loss:.4f}, recognised {results[run]['recognised']:.1f}%, "
              f"copies {near[1]} exact / {near[2]} near", flush=True)
        Path(run).with_suffix(".eval.txt").write_text(rep)
    json.dump(results, open("runs/retention-eval.json", "w"), indent=2)


if __name__ == "__main__":
    main()
