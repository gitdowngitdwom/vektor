"""What does the reader ask to see? From a run of glance.py: is the answer among the places it asked for, how often is it then right, and which kinds of words are they.

    python3 -I asked_for.py runs/glance-why asked:10
"""
import json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from glance import spots
from real import load, pieces, spread
from voice import kind
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
run, way = sys.argv[1], sys.argv[2]
asked = {r["id"]: r for r in map(json.loads, open(f"{run}/answers.jsonl")) if r["way"] == way}
had, cover, share, base, near = [], [], Counter(), Counter(), Counter()
about = json.loads(Path(f"{run}/config.json").read_text())   # the same texts as in the run
for e in spread(load("train" if about["practice"] else "dev", 3, 1000), about["test"], 5, random.Random(13 if about["practice"] else 6)):
    covers = pieces(tok, e["text"])[1]
    words = [(w.start(), w.end(), w[0]) for w in re.finditer(r"[^\W_]+(?:[.,'’-][^\W_]+)*|[^\w\s]", e["text"])]
    of = {}
    for a, b, w in words:
        first = a == 0 or e["text"][:a].rstrip()[-1:] in ".!?"
        for i, (s, t) in enumerate(covers):
            if s - 1 < b and t - 1 > a:
                of[i] = (w, kind(w, first))
    for qid, q, gold in e["qs"]:
        r = asked[qid]
        on, at = set(r["asked for"]), spots(e["text"], gold, covers)
        c = max((len(on & set(v)) / len(v) for v in at), default=None)
        if c is not None:
            had.append((c, r["right"]))
        mine = set(re.findall(r"\w+", q.lower()))
        answer = set().union(*at) if at else set()
        for i in range(len(covers)):
            if i in of:
                k = of[i][1]
                base[k] += 1
                share[k] += i in on
                what = "the answer" if i in answer else "a word of the question" if of[i][0].lower() in mine and k != "little words" else "something else"
                near[(what, i in on)] += 1
full, some, none = ([r for c, r in had if f(c)] for f in (lambda c: c == 1, lambda c: 0 < c < 1, lambda c: c == 0))
for name, v in (("all of the answer asked for", full), ("a part of it", some), ("none of it", none)):
    print(f"{name}: {len(v)} questions ({len(v) / len(had):.0%}), right {np.mean(v):.1%}")
print({k: f"{share[k] / base[k]:.1%} of {base[k]}" for k in base})
for w in ("the answer", "a word of the question", "something else"):
    print(w, f"asked for in {near[(w, True)] / (near[(w, True)] + near[(w, False)]):.1%} of the places; {near[(w, True)] / sum(v for (x, o), v in near.items() if o):.1%} of what is asked for")
