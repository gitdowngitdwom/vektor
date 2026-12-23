"""Why two memories side by side mix up who has what: they number their entries alike.

two.py --data people gives two lists of three people, each in an order of its own. Of the questions Qwen answers behind both lists, this
splits those where the person asked about stands at the same place in both lists from the others, and counts how often a wrong answer is
the entry that stands, in the list asked about, at the person's place in the *other* list.

    python3 -I clash.py runs/people-one-final
"""
import collections, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import norm
from two import people

has = lambda v, s: f" {norm(v)} " in f" {norm(s)} "
for run in map(Path, sys.argv[1:]):
    c = json.loads((run / "config.json").read_text())
    items = {e["id"]: e for e in people(c["n"] or (60 if c["split"] == "watch" else 200), c["seed"] + (21 if c["split"] == "watch" else 22), c["steps"])}
    right, wrong = collections.defaultdict(lambda: collections.defaultdict(list)), collections.defaultdict(collections.Counter)
    for r in map(json.loads, open(run / "answers.jsonl")):
        if not any(w in r["route"] for w in ("both", "memories")) or any(w in r["route"] for w in ("alone", "either", "step")):
            continue
        e = items[r["id"]]
        lists = [t.rstrip(".").split(". ") for t in e["texts"]]
        asked = int(has(e["a"], " ".join(lists[1])))   # the list that holds the answer
        i = next(j for j, x in enumerate(lists[asked]) if has(e["a"], x))
        j = [x.split()[0] for x in lists[1 - asked]].index(lists[asked][i].split()[0])   # the person's place in the other list
        right[r["route"]]["same place" if i == j else "another place"].append(r["right"])
        if i != j and not r["right"]:
            said = [k for k, x in enumerate(lists[asked]) if any(has(o, r["said"]) and has(o, x) for o in e["other"])]
            if said:
                wrong[r["route"]]["the clash" if said[0] == j else "the third entry"] += 1
    print(f"== {run.name}")
    for k, v in right.items():
        print(f"  {k:36s} " + ", ".join(f"{a} {100 * np.mean(b):.0f}% of {len(b)}" for a, b in sorted(v.items(), reverse=True))
              + (f" | wrong answers: the entry at the person's place in the other list {wrong[k]['the clash']} of {sum(wrong[k].values())}" if wrong[k] else ""))
