"""Two lists read in one go by one model: does its memory of both connect them?

two.py's made-up people (--data people, seed 1), 400 questions that need one list and 400 that need both. One model reads both lists as
one text, or each on its own; Qwen answers behind the memory. Read in one go the entries count on, so the clash of clash.py is gone.

    python3 -I joined.py
"""
import sys, json, torch, numpy as np
from types import SimpleNamespace
sys.path.insert(0, ".")
import vote
from vote import Reader, memories, patch, write, spans, Log
from two import layout, questions, judge
from real import NOTHING, norm
patch(); vote.DROP["below"] = 0.01
Q = Reader("Q", torch.float32, "one")
recall = memories("Q:Q:runs/real-qq2/maps-trained.pt,S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt,S:Q:" + sys.argv[1] if len(sys.argv) > 1 else "Q:Q:runs/real-qq2/maps-trained.pt,S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt", {"Q": Q})
Q.head = layout("chat", False)[0]
rows = {}
for steps in (1, 2):
    items = questions(SimpleNamespace(data="people", split="test", seed=1, n=400, kinds="bridge", steps=steps))
    for b in range(0, len(items), 8):
        part, jobs, ctx = items[b:b + 8], [], {}
        for name, m in recall.items():
            for how, groups in (("read in one go", [["\n".join(e["texts"])] for e in part]), ("read apart", [e["texts"] for e in part])):
                for i, p in enumerate(m.read(groups)):
                    ctx[("Q", (name, how, i))] = p
                    jobs.append({"route": f"{steps} step, {name}, {how}", "i": i, "q": part[i]["q"], "rule": "solo", "ask": layout("chat", False)[1].format(q=part[i]["q"]), "team": [(Q, ("Q", (name, how, i)))]})
            m.known.clear()
        for j in write(jobs, ctx, {}, 40, 300):
            e = part[j["i"]]
            right = judge(j["said"], e["a"])[0] and not any(f" {norm(o)} " in f" {norm(j['said'])} " for o in e["other"])
            rows.setdefault(j["route"], []).append({"group": b + j["i"], "right": right, "said": j["said"]})
        torch.mps.empty_cache()
for k in rows:
    m, lo, hi = spans(rows, k); print(f"{k:55s} {100*m:.1f} ({100*lo:.0f} to {100*hi:.0f})")
json.dump(rows, open("runs/joined.json", "w"))
