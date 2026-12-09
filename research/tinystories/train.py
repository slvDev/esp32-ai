"""Train one ablation arm and report val loss at matched core-parameter budget."""

import argparse
import hashlib
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import Config, TinyLM, make_model

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# A vocabulary variant keeps its tokenizer and token bins together.
DATA = ROOT / "data" / "tinystories"
# ESP32AI_DATA points at another corpus prepared the same way (e.g. recipes).
DATA = Path(os.environ.get("ESP32AI_DATA", DATA))
RUNS = str(ROOT / "runs")


def variant_dir(vocab_size):
    return DATA / f"vocab-{vocab_size}"


def get_device():
    # ESP32AI_DEVICE=cpu: train a small model on the CPU while the GPU is busy with
    # another run (two GPU jobs at once can exhaust memory on a 16 GB Mac).
    if os.environ.get("ESP32AI_DEVICE"):
        return os.environ["ESP32AI_DEVICE"]
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Batcher:
    def __init__(self, split, batch_size, seq_len, device, dataset, seed=0):
        # The bins are uint16. Reading a wider vocabulary through that dtype
        # yields plausible token ids rather than an error, so check before
        # opening.
        self.data = np.memmap(dataset / f"{split}.bin", dtype=np.uint16, mode="r")
        self.bs, self.sl, self.device = batch_size, seq_len, device
        # Batch order is part of the run. Without the seed here, torch.manual_seed
        # fixes initialisation only and two runs at the same --seed still see
        # different data order. Validation keeps a fixed stream so every arm is
        # scored on identical batches.
        self.rng = np.random.default_rng(1234 if split == "val" else seed)
        # ESP32AI_ALIGN_EOT=<end-of-document id>: start every training window at the start
        # of a document, as generation on the device does, instead of at a random offset.
        # Validation stays at random offsets so its loss is comparable across runs.
        self.starts = None
        eot = os.environ.get("ESP32AI_ALIGN_EOT")
        if eot is not None and split == "train":
            s = np.flatnonzero(np.asarray(self.data) == int(eot)) + 1
            s = np.concatenate([[0], s])
            self.starts = s[s < len(self.data) - self.sl - 1]
            print(f"aligned windows: {len(self.starts):,} document starts")

    def __call__(self):
        if self.starts is not None:
            ix = self.starts[self.rng.integers(0, len(self.starts), self.bs)]
        else:
            ix = self.rng.integers(0, len(self.data) - self.sl - 1, self.bs)
        x = np.stack([self.data[i : i + self.sl] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + self.sl] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(self.device), torch.from_numpy(y).to(self.device)


@torch.no_grad()
def evaluate(model, batcher, iters):
    model.eval()
    batcher.rng = np.random.default_rng(1234)  # same val batches for every arm
    losses = [model(*batcher())[1].item() for _ in range(iters)]
    model.train()
    return sum(losses) / len(losses)


# Unlikelihood training (Welleck et al. 2019), restricted to recipe ingredient lists.
# ESP32AI_UL=<weight> turns it on. At every position inside an ingredient list, the model
# is penalised for probability it gives to ingredient words already listed above in the
# same list, so it learns not to copy an earlier line. Units, numbers and common
# describing words are left out because real lists repeat those all the time.
UL_STOP = set("""cup cups teaspoon teaspoons tablespoon tablespoons tsp tbsp can cans
package packages packet packets jar jars bottle and the for with into from about each
needed taste optional plus divided pieces piece chopped diced sliced minced fresh finely
large small medium whole ground dried green red white black yellow sweet hot cold warm
grated shredded melted softened beaten peeled crushed thinly coarsely roughly lightly
room temperature stick sticks pinch dash clove cloves slices slice bunch head heads
litre litres drained rinsed packed firmly extra cut halved quartered trimmed cubed
boneless skinless frozen thawed cooked uncooked raw low fat free reduced salted
unsalted light dark plain good quality more serve serving garnish""".split())


def ul_setup(tok_path, vocab, device):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    content = torch.zeros(vocab, dtype=torch.bool)
    for i in range(vocab):
        w = tok.decode([i]).strip().lower()
        content[i] = len(w) >= 3 and w.isalpha() and w not in UL_STOP
    ing, met = tok.token_to_id("Ingredients"), tok.token_to_id("Method")
    print(f"unlikelihood: {int(content.sum()):,} ingredient-word tokens, "
          f"markers {ing}/{met}")
    return content.to(device), ing, met


# ESP32AI_UL_LINES=<weight>: whole ingredient names, for lists that legitimately repeat
# words ("lemon juice" and "lemon twist"). In an ingredient list, while a line's name is
# being written, penalise the token that would continue it into the name of an earlier line
# ("lemon" then " juice" when lemon juice is listed), or end it as a copy (a newline after
# a complete earlier name). A new line may start with a one-token name only if no earlier
# line is exactly that name. The amount at the start of a line ("30 ml", "2 dashes") is
# not part of the name.
LINES_QTY = {"ml", "tsp", "tbsp", "dash", "dashes", "splash", "splashes", "drop", "drops", "of", "x"}
# First words that real lists often start two lines with (lemon juice, lemon twist; white
# rum, white creme de cacao). Any other first word of an earlier line is penalised at the
# start of a new name.
LINES_REPEATABLE = set("""lemon lime orange grapefruit pineapple mint apple cherry chocolate
coconut peach ginger raspberry strawberry cucumber coffee white dark dry sweet fresh chilled
creme maraschino sugar soda blood green red pink black vanilla cranberry passionfruit
blackberry blueberry banana mango cinnamon nutmeg salt cracked crushed ice egg extra
large small""".split())


def lines_setup(tok_path, vocab):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    qty = [False] * vocab
    rep = [""] * vocab   # each token's text, to find a name's first word
    nl = set()
    for i in range(vocab):
        w = tok.decode([i])
        qty[i] = bool(re.fullmatch(r"\s*[\d./]*\s*", w)) or w.strip().lower() in LINES_QTY
        rep[i] = w
        if "\n" in w:
            nl.add(i)
    ids = dict(ing=tok.token_to_id("Ingredients"), met=tok.token_to_id("Method"),
               dash=tok.token_to_id("-"), eot=tok.token_to_id("<|endoftext|>"),
               newline=tok.encode("\n").ids[0], title=tok.token_to_id("Title"))
    print(f"line unlikelihood: markers {ids}")
    return qty, rep, nl, ids


def lines_loss(logits, x, y, qty, rep, nl, ids):
    xs, ys = x.tolist(), y.tolist()
    bs, ts, toks = [], [], []
    for b, (row, gold) in enumerate(zip(xs, ys)):
        in_ing, names, cur, in_name = False, [], None, False
        for t, tok in enumerate(row):
            if tok == ids["eot"] or tok == ids["met"] or tok == ids["title"]:
                in_ing, cur = False, None
            elif tok == ids["ing"]:
                in_ing, names, cur = True, [], None
            elif in_ing:
                if tok == ids["dash"] and cur is None:
                    cur, in_name = [], False
                elif tok in nl:
                    if cur:
                        # Whether the name's first word is one real lists start two lines with.
                        word = rep[cur[0]]
                        for k in cur[1:]:
                            if rep[k].startswith(" "):
                                break
                            word += rep[k]
                        names.append((tuple(cur), word.strip().lower() in LINES_REPEATABLE))
                    cur = None
                elif cur is not None:
                    if in_name or not qty[tok]:
                        in_name = True
                        cur.append(tok)
            if not in_ing or cur is None or not names:
                continue
            p = tuple(cur) if in_name else ()
            banned = set()
            for name, repeatable in names:
                if len(name) > len(p) and name[:len(p)] == p and (p or len(name) == 1 or not repeatable):
                    banned.add(name[len(p)])
                if p and name == p:
                    banned.add(ids["newline"])
            banned.discard(gold[t])
            for k in banned:
                bs.append(b); ts.append(t); toks.append(k)
    if not toks:
        return logits.sum() * 0
    dev = logits.device
    bs, ts, toks = (torch.tensor(v, device=dev) for v in (bs, ts, toks))
    lp = torch.log_softmax(logits[bs, ts].float(), -1).gather(1, toks[:, None])[:, 0]
    return -torch.log1p(-lp.exp().clamp(max=1 - 1e-6)).mean()


# ESP32AI_QAT_STEPS=<n>: quantisation-aware training for the last n steps (default 300, or
# every step of a shorter run; 0 turns it off). Each step runs
# forward and backward with the weights rounded as export.py rounds them for the device
# (symmetric int4, -7..7, one fp16 scale per 128 weights along a row), and applies the
# update to the full-precision weights (a straight-through estimator). The model learns
# weights that keep working after the 4-bit export, and the drinks it writes for the
# sequence-level penalties come from the device-like model.
# ESP32AI_QAT_GROUP=<n> (default 128) must match export.py --group.
QAT_GROUP = int(os.environ.get("ESP32AI_QAT_GROUP", "128"))
QAT_NAMES = ("tok_emb.weight", "ple_model_proj.weight", "ple_table.weight", "attn.qkv.weight",
             "attn.proj.weight", "ffn.gate.weight", "ffn.up.weight", "ffn.down.weight",
             "ple_gate.weight", "ple_proj.weight")


@torch.no_grad()
def fake_int4(w):
    x = w.float().reshape(-1, w.shape[-1])
    out = torch.empty_like(x)
    for a in range(0, x.shape[1], QAT_GROUP):
        seg = x[:, a:a + QAT_GROUP]
        sc = (seg.abs().amax(dim=1, keepdim=True) / 7).clamp_min(1e-8).half().float()
        out[:, a:a + QAT_GROUP] = torch.clamp(torch.round(seg / sc), -7, 7) * sc
    return out.reshape(w.shape).to(w.dtype)


def qat_params(model):
    return [p for n, p in model.named_parameters() if n.endswith(QAT_NAMES)]


# ESP32AI_UL_SEQ=<weight>: unlikelihood on the model's own drinks (sequence-level, as in
# Welleck et al. 2020). Every ESP32AI_UL_SEQ_EVERY steps the model writes a drink from the
# header of each training window (temperature 0.7, top-k 40, as on the device). Any
# ingredient line whose name repeats an earlier line's, amounts aside ("1 dash orange
# bitters" then "2 dashes orange bitters"), has its name tokens penalised. This reaches
# the repeats the model actually makes, which a penalty on training text alone sees rarely.
def line_names(row, qty, nl, ids):
    """Ingredient lines of one token sequence: a list of (name tokens, name positions)."""
    out, in_ing, cur, pos, in_name = [], False, None, None, False
    for t, tok in enumerate(row):
        if tok == ids["eot"] or tok == ids["met"] or tok == ids["title"]:
            if in_ing and cur:
                out.append((tuple(cur), pos))
            in_ing, cur = False, None
            if tok != ids["met"]:
                break
        elif tok == ids["ing"]:
            in_ing, cur = True, None
        elif in_ing:
            if tok == ids["dash"] and cur is None:
                cur, pos, in_name = [], [], False
            elif tok in nl:
                if cur:
                    out.append((tuple(cur), pos))
                cur = None
            elif cur is not None and (in_name or not qty[tok]):
                in_name = True
                cur.append(tok)
                pos.append(t)
    return out


@torch.no_grad()
def write_drinks(model, prompts, max_new, stop, temperature=0.7, top_k=40):
    """Sample until every row has written the stop token (the Title line ends the list)."""
    idx = prompts
    done = torch.zeros(len(idx), dtype=torch.bool, device=idx.device)
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.cfg.seq_len:])
        logits = logits[:, -1, :] / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        idx = torch.cat([idx, nxt], 1)
        done |= nxt[:, 0] == stop
        if done.all():
            break
    return idx


# ESP32AI_UL_NAMES=<weight>: in the same drinks, now written on through the title, a title
# that names a classic drink the ingredients are not ("Negroni" with no Campari) has its
# tokens penalised. ESP32AI_CLASSICS=<folder> holds classics.py and classics.json.
NAMES = {}


def names_setup(tok_path):
    import importlib.util
    from tokenizers import Tokenizer
    folder = os.environ["ESP32AI_CLASSICS"]
    spec = importlib.util.spec_from_file_location("classics", os.path.join(folder, "classics.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    NAMES["borrowed"] = mod.borrowed
    NAMES["tok"] = Tokenizer.from_file(str(tok_path))
    print(f"name unlikelihood: {len(mod.CLASSICS)} classic drinks")


def seq_loss(model, x, qty, rep, nl, ids, max_new=110, names_w=0.0):
    """Write each window's ingredient list (and title, for the name check) from its header,
    and penalise the name tokens of repeated lines and of a borrowed classic name.
    Returns (loss, drinks, repeats, borrowed)."""
    rows = []
    for row in x.tolist():
        if ids["ing"] not in row:
            continue
        k = row.index(ids["ing"]) + 2     # "Ingredients" ":" -> the model writes the list
        rows.append(row[:k])
    if not rows:
        return x.new_zeros((), dtype=torch.float), 0, 0, 0
    # Batch the prompts of the most common length (no padding needed).
    from collections import Counter
    n = Counter(len(r) for r in rows).most_common(1)[0][0]
    prompts = torch.tensor([r for r in rows if len(r) == n], device=x.device)
    was = model.training
    model.eval()
    out = write_drinks(model, prompts, max_new, ids["met"] if names_w else ids["title"])
    model.train(was)
    bs, ts, ws = [], [], []
    drinks = repeats = borrowed = 0
    for b, row in enumerate(out.tolist()):
        drinks += 1
        seen, hit = set(), False
        for name, pos in line_names(row, qty, nl, ids):
            if name in seen:
                hit = True
                for t in pos:
                    bs.append(b); ts.append(t); ws.append(1.0)
            seen.add(name)
        repeats += hit
        if names_w and ids["title"] in row[n:]:
            ti = row.index(ids["title"], n)
            end = ti + 2
            while end < len(row) and row[end] not in nl and row[end] != ids["met"]:
                end += 1
            tok = NAMES["tok"]
            title, ings = tok.decode(row[ti + 2:end]).strip(), tok.decode(row[n:ti])
            if NAMES["borrowed"](title, ings):
                borrowed += 1
                for t in range(ti + 2, end):
                    bs.append(b); ts.append(t); ws.append(names_w)
    if not bs:
        return x.new_zeros((), dtype=torch.float), drinks, 0, borrowed
    logits, _ = model(out[:, :-1])
    bt = torch.tensor(bs, device=x.device)
    tt = torch.tensor(ts, device=x.device)
    lp = torch.log_softmax(logits[bt, tt - 1].float(), -1).gather(1, out[bt, tt][:, None])[:, 0]
    w = torch.tensor(ws, device=x.device)
    return (-torch.log1p(-lp.exp().clamp(max=1 - 1e-6)) * w).sum() / w.sum(), drinks, repeats, borrowed


def ul_loss(logits, x, y, content, ing, met):
    """Same penalty as ul_loss_full, without a (B, T, vocab) table: each position only
    looks back at the earlier tokens of its own list, a (B, T, T) gather."""
    B, T, V = logits.shape
    idx = torch.arange(T, device=x.device)
    pos = idx.expand(B, T)
    neg = torch.full_like(pos, -1)
    ing_pos = torch.where(x == ing, pos, neg).cummax(1).values
    met_pos = torch.where(x == met, pos, neg).cummax(1).values
    region = ing_pos > met_pos
    s = idx.view(1, 1, T)
    # Earlier token s is in position t's list: after its Ingredients marker, up to t.
    in_list = (s <= idx.view(1, T, 1)) & (s > ing_pos[..., None])
    # Count each word once: s is the first time x[s] appears in its list.
    same = x[:, :, None] == x[:, None, :]                      # (B, s, s')
    earlier = (s < idx.view(1, T, 1)) & (s > ing_pos[..., None])
    first = ~(same & earlier).any(-1)                          # (B, s)
    cand = in_list & (content[x] & first)[:, None, :] & region[..., None]
    cand &= x[:, None, :] != y[..., None]                      # never the true next token
    p = torch.softmax(logits.float(), -1).gather(2, x[:, None, :].expand(B, T, T))
    pen = -(torch.log1p(-p.clamp(max=1 - 1e-5)) * cand).sum()
    return pen / region.sum().clamp(min=1)


def ul_loss_full(logits, x, y, content, ing, met):
    B, T, V = logits.shape
    idx = torch.arange(T, device=x.device).expand(B, T)
    neg = torch.full_like(idx, -1)
    ing_pos = torch.where(x == ing, idx, neg).cummax(1).values
    met_pos = torch.where(x == met, idx, neg).cummax(1).values
    region = ing_pos > met_pos  # inside an ingredient list, predicting its next token
    # Running count of each ingredient word seen so far, minus the count before this
    # list began, gives the words already listed in this list.
    seen = torch.zeros(B, T, V, device=x.device)
    seen.scatter_(2, x[..., None], content[x][..., None].float())
    seen = seen.cumsum(1)
    start = ing_pos.clamp(min=0)[..., None].expand(B, T, V)
    cand = (seen - seen.gather(1, start)) > 0
    cand &= region[..., None]
    cand.scatter_(2, y[..., None], False)  # never penalise the true next token
    p = torch.softmax(logits.float(), -1)
    pen = -(torch.log1p(-p.clamp(max=1 - 1e-5)) * cand).sum()
    return pen / region.sum().clamp(min=1)


# ESP32AI_UL_METHOD=<weight>: the same idea for the method. At every position inside a
# method, penalise probability given to ingredient words this recipe's list never
# mentions, so the method sticks to its own ingredients. Words are grouped by stem, so
# "onions" in the list allows "onion" in the method.
METHOD_WORDS = """onion cheese butter garlic sugar egg milk flour potato tomato capsicum
parsley vinegar rice mushroom mustard bacon mayonnaise banana bean carrot celery chicken
basil cinnamon ginger paprika oregano prawn honey coriander wine margarine thyme vanilla
sausage cumin ham breadcrumb steak chocolate bread spinach lemon noodle nutmeg pea cornflour
corn yoghurt yogurt rosemary walnut lettuce pumpkin cocoa chilli chili cabbage beef almond
chive pecan oat tortilla salmon dill coconut zucchini raisin shallot avocado tuna cucumber
spaghetti sage apple lime broccoli peanut pineapple coffee tarragon pork leek buttermilk mint
lamb cauliflower eggplant kumara macaroni""".split()


def method_setup(tok_path, vocab, device):
    from tokenizers import Tokenizer
    global METHOD_WORDS
    # ESP32AI_METHOD_WORDS=<file>: a longer word list (one or more words per line, #
    # comments), shared with the pick test so both judge strays by the same words.
    path = os.environ.get("ESP32AI_METHOD_WORDS")
    if path:
        METHOD_WORDS = sorted({w for line in open(path) if not line.startswith("#")
                               for w in line.split()})
    tok = Tokenizer.from_file(str(tok_path))
    stem_id = {w: i for i, w in enumerate(METHOD_WORDS)}
    stem_of = torch.full((vocab,), -1, dtype=torch.long)
    for i in range(vocab):
        w = tok.decode([i]).strip().lower()
        # noodles -> noodle, berries -> berry, tomatoes -> tomato, peas -> pea
        for s in (w, w[:-3] + "y" if w.endswith("ies") else None,
                  w[:-2] if w.endswith("es") else None, w[:-1] if w.endswith("s") else None):
            if s in stem_id:
                stem_of[i] = stem_id[s]
                break
    toks = (stem_of >= 0).nonzero().flatten()
    eot = tok.token_to_id("<|endoftext|>")
    print(f"method unlikelihood: {len(toks)} tokens for {len(METHOD_WORDS)} ingredient words")
    return stem_of.to(device), toks.to(device), eot


def method_loss(logits, x, y, stem_of, toks, eot, ing, met):
    B, T, V = logits.shape
    S = len(METHOD_WORDS)
    idx = torch.arange(T, device=x.device).expand(B, T)
    neg = torch.full_like(idx, -1)
    ing_pos = torch.where(x == ing, idx, neg).cummax(1).values
    met_pos = torch.where(x == met, idx, neg).cummax(1).values
    eot_pos = torch.where(x == eot, idx, neg).cummax(1).values
    # In a method whose ingredient list is inside this window.
    region = (met_pos > ing_pos) & (ing_pos > eot_pos) & (ing_pos >= 0)
    st = stem_of[x]
    seen = torch.zeros(B, T, S + 1, device=x.device)
    seen.scatter_(2, (st.clamp(min=-1) + 1)[..., None], 1.0)  # slot 0 is "no stem"
    seen = seen.cumsum(1)
    g = lambda pos: seen.gather(1, pos.clamp(min=0)[..., None].expand(B, T, S + 1))
    listed = (g(met_pos) - g(ing_pos))[..., 1:] > 0          # stems in this recipe's list
    cand = ~listed.gather(2, stem_of[toks].expand(B, T, -1))  # (B, T, K) not listed
    cand &= region[..., None]
    cand &= toks.view(1, 1, -1) != y[..., None]               # never the true next token
    p = torch.softmax(logits.float(), -1)[..., toks]
    pen = -(torch.log1p(-p.clamp(max=1 - 1e-5)) * cand).sum()
    return pen / region.sum().clamp(min=1)


# ESP32AI_UL_LIST=<weight>: lists inside method steps. Right after a comma, "and" or
# "or" in a method (where a new list item starts), penalise ingredient words already
# used earlier in the same sentence, so "salt, allspice, and allspice" is unlikely.
# "caster sugar, brown sugar" is untouched: "brown" is a new word.
def list_setup(tok_path, vocab, device):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    sep = torch.zeros(vocab, dtype=torch.bool)
    bound = torch.zeros(vocab, dtype=torch.bool)
    for i in range(vocab):
        raw = tok.decode([i])
        sep[i] = raw.strip().lower() in (",", "and", "or", "&")
        bound[i] = any(c in raw for c in ".\n!?;:")
    eot = tok.token_to_id("<|endoftext|>")
    print(f"list unlikelihood: {int(sep.sum())} separator tokens, {int(bound.sum())} "
          f"sentence-end tokens")
    return sep.to(device), bound.to(device), eot


def list_loss(logits, x, y, sep, bound, eot, content, ing, met):
    B, T, V = logits.shape
    idx = torch.arange(T, device=x.device)
    pos = idx.expand(B, T)
    neg = torch.full_like(pos, -1)
    ing_pos = torch.where(x == ing, pos, neg).cummax(1).values
    met_pos = torch.where(x == met, pos, neg).cummax(1).values
    eot_pos = torch.where(x == eot, pos, neg).cummax(1).values
    bnd_pos = torch.where(bound[x], pos, neg).cummax(1).values
    in_method = (met_pos > ing_pos) & (met_pos > eot_pos)
    active = in_method & sep[x]                    # predicting the first word of a new item
    start = torch.maximum(bnd_pos, met_pos)        # this sentence began after start
    s = idx.view(1, 1, T)
    in_sent = (s <= idx.view(1, T, 1)) & (s > start[..., None])
    same = x[:, :, None] == x[:, None, :]
    earlier = (s < idx.view(1, T, 1)) & (s > start[..., None])
    first = ~(same & earlier).any(-1)
    cand = in_sent & (content[x] & first)[:, None, :] & active[..., None]
    cand &= x[:, None, :] != y[..., None]
    p = torch.softmax(logits.float(), -1).gather(2, x[:, None, :].expand(B, T, T))
    pen = -(torch.log1p(-p.clamp(max=1 - 1e-5)) * cand).sum()
    return pen / active.sum().clamp(min=1)


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.1 * peak + 0.9 * peak * 0.5 * (1 + math.cos(math.pi * p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arm",
        required=True,
        choices=["baseline", "ple", "ple_notable", "fatembed", "bigcore"],
    )
    ap.add_argument("--target-core", type=int, default=1_500_000)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-iters", type=int, default=40)
    ap.add_argument("--ple-dim", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=None,
                    help="key/value heads, each shared by n-heads / kv-heads query heads; "
                         "1 is multi-query attention. Default: one per query head")
    ap.add_argument("--attn", choices=["softmax", "retention"], default="softmax",
                    help="retention: linear attention with a per-head decay (see model.Config)")
    ap.add_argument("--fixed-ffn", type=int, default=None,
                    help="pin ffn_hidden and skip the core solver (table-scaling sweep)")
    # Published experiments always pass --vocab; the default is for ad-hoc runs.
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="dropout on attention weights and residual branches, training only")
    ap.add_argument("--distill-from", default=None,
                    help="teacher checkpoint (runs/*.pt) to distil from; it must use the "
                         "same tokenizer")
    ap.add_argument("--distill-alpha", type=float, default=0.5,
                    help="weight on the usual loss; the rest goes on matching the teacher")
    ap.add_argument("--distill-temp", type=float, default=2.0,
                    help="softmax temperature for matching the teacher")
    args = ap.parse_args()

    # Before anything expensive: the tokenizer that produced these bins. Its
    # hash is what lets the exporter and sampler refuse a mismatched tokenizer
    # later, and a checkpoint written without it cannot be tied to one. Failing
    # here costs nothing; failing after a 30-minute run costs the run.
    if not 0 < args.vocab <= 65536:
        raise SystemExit(f"--vocab must be 1..65536; the token bins are uint16 "
                         f"and are memmapped as uint16")

    dataset = variant_dir(args.vocab)
    tok_path = dataset / "tokenizer.json"
    if not os.path.exists(tok_path):
        raise SystemExit(
            f"{tok_path} missing. The bins this run trains on came from it, and "
            f"without its hash the checkpoint cannot be tied to a tokenizer. "
            f"Run: python -m research.tinystories.prepare --vocab {args.vocab}")
    tok_sha = hashlib.sha256(open(tok_path, "rb").read()).hexdigest()

    torch.manual_seed(args.seed)
    device = get_device()
    os.makedirs(RUNS, exist_ok=True)

    base = Config(seq_len=args.seq_len, ple_dim=args.ple_dim, vocab_size=args.vocab,
                  d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
                  n_kv_heads=args.kv_heads, attn=args.attn)
    model = make_model(args.arm, args.target_core, base, fixed_ffn=args.fixed_ffn).to(device)
    # ESP32AI_INIT=<checkpoint.pt>: fine-tune, starting from a trained model's weights
    # instead of random ones. The arguments must describe the same model shape.
    init = os.environ.get("ESP32AI_INIT")
    if init:
        ck0 = torch.load(init, map_location=device, weights_only=False)
        if Config(**ck0["cfg"]).__dict__ != model.cfg.__dict__:
            raise SystemExit(f"{init} has a different model shape:\n{ck0['cfg']}\n"
                             f"{model.cfg.__dict__}")
        model.load_state_dict(ck0["state"])
        print(f"starting from {init}")
    budget = model.param_budget()
    cfg = model.cfg
    if args.dropout:
        model.set_dropout(args.dropout)
        print(f"dropout {args.dropout}")

    # Knowledge distillation (Hinton et al. 2015), after matthewfcarlson/electronic-monk:
    # besides the right next token, the model learns to match a bigger trained teacher's
    # whole probability distribution, softened by the temperature.
    teacher = None
    if args.distill_from:
        tck = torch.load(args.distill_from, map_location=device, weights_only=False)
        if tck.get("tokenizer_sha256") != tok_sha:
            raise SystemExit(f"{args.distill_from} was trained with a different tokenizer")
        tcfg = Config(**tck["cfg"])
        if tcfg.resolved_out_vocab_size != cfg.resolved_out_vocab_size or tcfg.seq_len < args.seq_len:
            raise SystemExit(f"{args.distill_from} does not fit: output vocabulary "
                             f"{tcfg.resolved_out_vocab_size}, seq_len {tcfg.seq_len}")
        teacher = TinyLM(tcfg).to(device)
        teacher.load_state_dict(tck["state"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"distilling from {args.distill_from} (d_model {tcfg.d_model}, "
              f"ffn {tcfg.ffn_hidden}), alpha {args.distill_alpha}, temp {args.distill_temp}")

    # No weight decay on 1-D params (norms) or on lookup tables.
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "table" in n or "tok_emb" in n else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    train_b = Batcher("train", args.batch_size, args.seq_len, device, dataset,
                      seed=args.seed)
    val_b = Batcher("val", args.batch_size, args.seq_len, device, dataset)

    ul_w = float(os.environ.get("ESP32AI_UL", "0"))
    um_w = float(os.environ.get("ESP32AI_UL_METHOD", "0"))
    ls_w = float(os.environ.get("ESP32AI_UL_LIST", "0"))
    ul_args = ul_setup(tok_path, args.vocab, device) if ul_w or um_w or ls_w else None
    ls_args = list_setup(tok_path, args.vocab, device) if ls_w else None
    um_args = method_setup(tok_path, args.vocab, device) if um_w else None
    ln_w = float(os.environ.get("ESP32AI_UL_LINES", "0"))
    sq_w = float(os.environ.get("ESP32AI_UL_SEQ", "0"))
    sq_every = int(os.environ.get("ESP32AI_UL_SEQ_EVERY", "4"))
    ln_args = lines_setup(tok_path, args.vocab) if ln_w or sq_w else None
    sq_drinks = sq_repeats = sq_borrowed = 0
    qat_steps = min(int(os.environ.get("ESP32AI_QAT_STEPS", "300")), args.steps)
    qat_ps = qat_params(model) if qat_steps else []
    if qat_steps:
        print(f"quantisation-aware training: last {qat_steps} steps, {len(qat_ps)} tensors")
    nm_w = float(os.environ.get("ESP32AI_UL_NAMES", "0"))
    if nm_w:
        names_setup(tok_path)

    name = f"{args.arm}{'-' + args.tag if args.tag else ''}-s{args.seed}"
    history, best = [], float("inf")
    t0 = time.time()

    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = train_b()
        qat = qat_steps and step >= args.steps - qat_steps
        if qat:   # forward and backward on the 4-bit weights, update the full ones
            full = [p.data.clone() for p in qat_ps]
            for p in qat_ps:
                p.data.copy_(fake_int4(p.data))
        logits, loss = model(x, y)
        if teacher is not None:
            with torch.no_grad():
                t_logits, _ = teacher(x)
            T = args.distill_temp
            kd = F.kl_div(F.log_softmax(logits / T, dim=-1).flatten(0, -2),
                          F.log_softmax(t_logits / T, dim=-1).flatten(0, -2),
                          log_target=True, reduction="batchmean") * T * T
            loss = args.distill_alpha * loss + (1 - args.distill_alpha) * kd
        if ul_w:
            ul = ul_loss(logits, x, y, *ul_args)
            loss = loss + ul_w * ul
        if um_w:
            loss = loss + um_w * method_loss(logits, x, y, *um_args, *ul_args[1:])
        if ls_w:
            loss = loss + ls_w * list_loss(logits, x, y, *ls_args, *ul_args)
        if ln_w:
            loss = loss + ln_w * lines_loss(logits, x, y, *ln_args)
        if sq_w and step % sq_every == 0 and step >= args.warmup:
            sl, nd, nr, nb = seq_loss(model, x, *ln_args, names_w=nm_w)
            sq_drinks += nd; sq_repeats += nr; sq_borrowed += nb
            loss = loss + sq_w * sl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if qat:
            for p, f in zip(qat_ps, full):
                p.data.copy_(f)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps - 1:
            vl = evaluate(model, val_b, args.eval_iters)
            best = min(best, vl)
            tok = (step + 1) * args.batch_size * args.seq_len
            history.append({"step": step, "tokens": tok, "train": loss.item(), "val": vl})
            print(
                f"{name} step {step:5d} | tok {tok / 1e6:6.1f}M | train {loss.item():.4f} "
                f"| val {vl:.4f} | ppl {math.exp(vl):7.2f} | {time.time() - t0:5.0f}s"
                + (f" | own drinks repeating {100 * sq_repeats / max(1, sq_drinks):.0f}% of {sq_drinks}"
                   if sq_w else "")
                + (f", borrowing a name {100 * sq_borrowed / max(1, sq_drinks):.0f}%" if nm_w else ""),
                flush=True,
            )

    result = {
        "arm": args.arm,
        "seed": args.seed,
        "tag": args.tag,
        "config": {k: v for k, v in cfg.__dict__.items()},
        "training": {
            "batch_size": args.batch_size,
            "steps": args.steps,
            "lr": args.lr,
            "warmup": args.warmup,
            "eval_every": args.eval_every,
            "eval_iters": args.eval_iters,
            "target_core": args.target_core,
            "fixed_ffn": args.fixed_ffn,
            "seed": args.seed,
            "dropout": args.dropout,
            "distill_from": args.distill_from,
            "distill_alpha": args.distill_alpha if args.distill_from else None,
            "distill_temp": args.distill_temp if args.distill_from else None,
        },
        "tokenizer_sha256": tok_sha,
        "params": budget,
        "final_val": history[-1]["val"],
        "best_val": best,
        "final_ppl": math.exp(history[-1]["val"]),
        "tokens_seen": args.steps * args.batch_size * args.seq_len,
        "steps": args.steps,
        "wall_seconds": time.time() - t0,
        "history": history,
    }
    with open(os.path.join(RUNS, f"{name}.json"), "w") as f:
        json.dump(result, f, indent=2)
    # Identity and schedule live only in the filename and the sidecar JSON
    # otherwise, so a checkpoint copied over another name, or trained on a
    # different schedule, would pass every content check.
    # n_kv_heads and attn are saved only when not the default, so other checkpoints
    # stay readable by code that predates them.
    saved_cfg = {k: v for k, v in cfg.__dict__.items()
                 if not (k == "n_kv_heads" and v is None)
                 and not (k == "attn" and v == "softmax")}
    torch.save({"cfg": saved_cfg, "state": model.state_dict(),
                "tokenizer_sha256": tok_sha,
                "seed": args.seed, "tag": args.tag, "name": name,
                "training": result["training"]},
               os.path.join(RUNS, f"{name}.pt"))
    print(f"{name} DONE core={budget['core']:,} table={budget['table']:,} "
          f"val={result['final_val']:.4f} ppl={result['final_ppl']:.2f}")


if __name__ == "__main__":
    main()
