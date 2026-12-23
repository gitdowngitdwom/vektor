"""Paired difference between two routes of real.py runs, by article: pair.py runA routeA runB routeB"""
import json, sys, random
from collections import defaultdict
def load(run, route):
    return {r["id"]: r for r in map(json.loads, open(f"runs/{run}/answers.jsonl")) if r["route"] == route}
a, b = load(*sys.argv[1:3]), load(*sys.argv[3:5])
ids = [k for k in a if k in b]
for f in ("right", "em"):
    g = defaultdict(list)
    for k in ids: g[a[k]["title"]].append(a[k][f] - b[k][f])
    ks = list(g); rng = random.Random(0); out = []
    for _ in range(4000):
        s = [x for c in rng.choices(ks, k=len(ks)) for x in g[c]]; out.append(100*sum(s)/len(s))
    out.sort(); s = [x for v in g.values() for x in v]
    print(f"{f}: {100*sum(a[k][f] for k in ids)/len(ids):.1f} against {100*sum(b[k][f] for k in ids)/len(ids):.1f}: {100*sum(s)/len(s):+.1f} ({out[100]:.1f} to {out[3899]:.1f}), n {len(ids)}, {len(ks)} articles")
