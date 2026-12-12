"""Animal passages from the Simple English Wikipedia dump, for testing whether the one-expert
model can answer from a passage it is given. Reads the dump from stdin, so it never needs
saving:

    curl -s https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2 \
        | bzcat | python -I research/animals/dump.py artifacts/animals artifacts/tinymoe/hf_dense_w1/tokenizer.json

An animal is an article in a category up to two levels below Mammals, Birds, Reptiles,
Amphibians, Fish or Insects. Its wikitext is cleaned to plain sentences (templates, tables,
references, files and the reference sections dropped, links reduced to their text), and whole
sentences are packed into passages of 60 to 110 tokens (TinyMoE's tokeniser), at most 4 an
animal. 600 animals are kept, 20% of them held out by name. Writes articles.jsonl and
passages.jsonl.
"""
import json
import os
import random
import re
import sys
import xml.etree.ElementTree as ET

from tokenizers import Tokenizer

ROOTS = ["Mammals", "Birds", "Reptiles", "Amphibians", "Fish", "Insects"]
TARGET, MIN_WORDS, MAX_PER, LO, HI = 600, 120, 4, 60, 110
SKIP_SECTIONS = {"references", "other websites", "related pages", "notes", "gallery", "sources",
                 "further reading", "external links", "references and notes", "bibliography"}
CAT = re.compile(r"\[\[\s*Category\s*:\s*([^\]|]+)", re.I)
BOX = re.compile(r"\{\{\s*(automatic taxobox|taxobox|speciesbox|subspeciesbox)", re.I)


def strip_nested(s, open_, close):
    out, depth, i = [], 0, 0
    while i < len(s):
        if s.startswith(open_, i):
            depth += 1
            i += len(open_)
        elif depth and s.startswith(close, i):
            depth -= 1
            i += len(close)
        else:
            if not depth:
                out.append(s[i])
            i += 1
    return "".join(out)


def clean(wt):
    """Wikitext to plain paragraphs, the reference sections dropped."""
    wt = re.sub(r"<!--.*?-->", "", wt, flags=re.S)
    wt = re.sub(r"<ref[^>/]*/>", "", wt)
    wt = re.sub(r"<ref[^>]*>.*?</ref>", "", wt, flags=re.S)
    wt = strip_nested(wt, "{{", "}}")
    wt = strip_nested(wt, "{|", "|}")
    wt = re.sub(r"\[\[\s*(File|Image|Category)\s*:[^\[\]]*(\[\[[^\]]*\]\][^\[\]]*)*\]\]", "", wt, flags=re.I)
    wt = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", wt)
    wt = re.sub(r"\[\[([^\]]*)\]\]", r"\1", wt)
    wt = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", wt)
    wt = re.sub(r"<[^>]+>", "", wt)
    wt = wt.replace("'''", "").replace("''", "").replace("&nbsp;", " ")
    keep, skip = [], False
    for line in wt.split("\n"):
        line = line.strip()
        h = re.match(r"^=+\s*(.*?)\s*=+$", line)
        if h:
            skip = h.group(1).lower() in SKIP_SECTIONS
            continue
        if skip or not line or line[0] in "*#:;|!_" or line.startswith("__"):
            continue
        line = re.sub(r"\s+", " ", re.sub(r"\(\s*[,;]?\s*\)", "", line)).strip()
        if len(line.split()) >= 4 and line[-1] in ".!?\"'":
            keep.append(line)
    return "\n".join(keep)


def passages(body, tok):
    """Whole sentences packed to LO..HI tokens, paragraph by paragraph."""
    sents = [s for para in body.split("\n") for s in re.split(r"(?<=[.!?])\s+", para) if s]
    out, cur, n = [], [], 0
    for s in sents:
        k = len(tok.encode(" " + s, add_special_tokens=False).ids)
        if cur and n + k > HI:
            if n >= LO:
                out.append(" ".join(cur))
            cur, n = [], 0
        if k > HI:
            continue
        cur.append(s)
        n += k
    if n >= LO:
        out.append(" ".join(cur))
    return out[:MAX_PER]


def read_dump(stream):
    """Category parents, and the categories and wikitext of every article with a taxobox."""
    parents, pages = {}, {}
    for _, el in ET.iterparse(stream, events=("end",)):
        if not el.tag.endswith("}page"):
            continue
        ns = el.find("{*}ns").text
        title = el.find("{*}title").text
        redirect = el.find("{*}redirect") is not None
        text = el.find("{*}revision/{*}text").text or ""
        cats = [c.strip().replace("_", " ") for c in CAT.findall(text)]
        if ns == "14":
            parents[title.split(":", 1)[1]] = cats
        elif (ns == "0" and not redirect and cats and not title.startswith("List of")
              and BOX.search(text)):          # only organisms: keeps memory small
            pages[title] = (cats, text)
        el.clear()
    return parents, pages


def main(out_dir, tok_path):
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer.from_file(tok_path)
    parents, pages = read_dump(sys.stdin.buffer)
    children = {}
    for c, ps in parents.items():
        for p in ps:
            children.setdefault(p, []).append(c)
    group = {}                                   # animal category -> root
    for root in ROOTS:
        frontier = [root]
        for depth in range(3):                   # the root and two levels below
            nxt = []
            for c in frontier:
                if c not in group:
                    group[c] = root
                    nxt += children.get(c, [])
            frontier = nxt
    animals = sorted(t for t, (cats, _) in pages.items() if any(c in group for c in cats))
    print(f"{len(pages)} articles, {len(group)} animal categories, {len(animals)} animal articles", flush=True)
    random.Random(0).shuffle(animals)
    arts = []
    with open(f"{out_dir}/articles.jsonl", "w") as f:
        for t in animals:
            if len(arts) >= TARGET:
                break
            cats, text = pages[t]
            body = clean(text)
            if len(body.split()) < MIN_WORDS:
                continue
            ps = passages(body, tok)
            if not ps:
                continue
            root = next(group[c] for c in cats if c in group)
            a = {"title": t, "group": root, "text": body, "passages": ps}
            arts.append(a)
            f.write(json.dumps(a) + "\n")
    held = set(random.Random(1).sample([a["title"] for a in arts], len(arts) // 5))
    n = 0
    with open(f"{out_dir}/passages.jsonl", "w") as f:
        for a in arts:
            for i, p in enumerate(a["passages"]):
                f.write(json.dumps({"id": f"{a['title']}#{i}", "title": a["title"], "group": a["group"],
                                    "split": "test" if a["title"] in held else "train",
                                    "tokens": len(tok.encode(" " + p, add_special_tokens=False).ids),
                                    "text": p}) + "\n")
                n += 1
    print(f"{len(arts)} articles, {n} passages, {len(held)} animals held out", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
