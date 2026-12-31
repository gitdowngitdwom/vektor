"""SmolLM2 has skimmed the ten best passages of every single step, and points at the places where it is surest of its answer. Qwen looks there: how much does it have to see?

At the whole passage, or only at the title and some sentences around the place; at one place or at several, each by itself or all in one view. Nothing practises for this. What SmolLM2 offers comes from a run of threads.py (jobs/skim-mac.sh); how sure
either is, is learned on nine tenths of the 180 watched questions and tried on the rest, as in skim.py. Inside whole plans: threads.py --looks-up.

    python3 -I fingers.py runs/ten-knows --out runs/fingers        # some 25 minutes
"""
import argparse, json, os, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
from alone import lone
from quote import Quotes
from real import grade, norm
from reply import NOTHING, OWN
from skim import Tried, empty
from threads import several
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("skimmed", help="a run of threads.py --only-watched --passages 10")
p.add_argument("--reads", default="runs/alone")
p.add_argument("--cpu", action="store_true")
p.add_argument("--few", type=int, default=0)
p.add_argument("--ways", default="1:0,2:0,3:0,1:2,2:2,3:2,2:2:one,3:2:one,3:0:one,5:2:one,3:1:one,5:1:one")
p.add_argument("--first", type=int, default=10)
p.add_argument("--out", default="")
args = p.parse_args()
rows = [json.loads(x) for x in open(f"{args.skimmed}/offers-names-and-signs.jsonl")][:args.few or None]
z, kept = torch.load("runs/converse-3/chains.pt"), torch.load("runs/converse-3/places.pt")
texts = [z["texts"][t] for t in kept["at"]]
turns = [(c, t) for c in z["watched"] for t in c["turns"]][:len(rows)]
assert all(r["q"] == c["q"] and r["known"] == t["known"] for r, (c, t) in zip(rows, turns))
from types import SimpleNamespace
from converse import NAMES, WAYS, Asker, beside, filled
# what the asker points at in this step of its plan, as threads.py has it
about = SimpleNamespace(**{**json.loads(open("runs/converse/config.json").read())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
A = Asker(about, torch.load("runs/converse-3/asker.pt"))
ahead = lambda n: [f"#{j}" for j in range(1, n + 1)]
looks = beside(NAMES, A.looks([(c["q"], ahead(len(t["known"]))) for c, t in turns]), True)
asks = [filled(g["words"], t["known"]) for g, (_, t) in zip(looks, turns)]
del A
C = lone(args.reads, args.cpu); C.quotes = Quotes(C.tok, C.eos, NOTHING)
T = Tried([r["q"] for r in rows])
chances, takes, spread = T.chances, T.takes, T.spread
first = [list(dict.fromkeys(p for p, *_ in r["offers"]))[:args.first] for r in rows]
mine = [[tuple(x) for x in r["offers"] if x[0] in f] for r, f in zip(rows, first)]
sure = chances(mine); alone = takes(mine, sure)
print(f"SmolLM2 by itself, the surest of {args.first} passages: {alone.mean():.1%}", flush=True)
def sentences(t, said, many):
    """The title, and the sentences in which these answers stand; if that is only one, the one before it, too."""
    title, _, rest = t.partition(": ")
    s = re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", rest)
    hit = [i for a in said for i in [next((i for i, x in enumerate(s) if norm(a) and f" {norm(a)} " in f" {norm(x)} "), 0)]]
    at = set(hit[:1])
    for i in hit + [hit[0] - 1, hit[0] + 1]:
        if len(at) < many and 0 <= i < len(s):
            at.add(i)
    return f"{title}: " + " ".join(s[i] for i in sorted(at))
res = {}
for way in args.ways.split(","):
    k, many, *one = way.split(":"); k, many = int(k), int(many)
    jobs, whose, t0 = [], [], time.time()
    for i, (r, c, (ch, t)) in enumerate(zip(mine, sure, turns)):
        best, said = {}, {}
        for (u, a, f, _), x in sorted(zip(r, c), key=lambda v: -v[1]):
            if u not in best and len(best) < k:
                best[u] = (x, f[0])
            if u in best and not empty(a):
                said.setdefault(u, []).append(a)
        parts = [(u, texts[u] if not many else sentences(texts[u], said.get(u, [""]), many), *best[u]) for u in best]
        for some in [parts] if one else [[x] for x in parts]:
            jobs.append((OWN, {"name": "", "q": "", "short": asks[i], "whole": ch["q"], "known": t["known"], "of": len(ch["turns"])}, "\n\n".join(x[1] for x in some))); whose.append((i, some))
    pieces = np.mean([len(C.cut(j[2])) + len(C.said(OWN, j[1], "test")) for j in jobs]) * len(jobs) / len(rows)
    got = [[] for _ in rows]
    for (i, some), said in zip(whose, several(C, jobs, 2)):
        for n, (a, silent, one_, each) in enumerate(said):
            if norm(a) in [norm(b) for b, *_ in said[:n]]:
                continue
            u, _, x, fit = next((s for s in some if f" {norm(a)} " in f" {norm(s[1])} "), some[0])
            again = f" {norm(a)} " in f" {norm(turns[i][0]['q'])} " or norm(a) in map(norm, turns[i][1]["known"])
            got[i].append((u, a, [fit, float(np.clip(np.log(max(1 - silent, 1e-9) / max(silent, 1e-9)), -8, 8)), max(one_, -8.0), max(each, -5.0), float(again), float(np.log(x / (1 - x)))], float(grade(a, [turns[i][1]["a"]])[0])))
    base = takes(got, chances(got))
    says = lambda a, others: float(not empty(a) and any(norm(a) == norm(b) for _, b, _, _ in others))
    two = [[(t, a, [*x[:5], *[0.0] * 6, 0.0, says(a, r2)], g) for t, a, x, g in r1] + [(t, a, [*[0.0] * 5, *x, 1.0, says(a, r1)], g) for t, a, x, g in r2] for r1, r2 in zip(mine, got)]
    both = takes(two, chances(two))
    name = f"looks at {k} places, " + ("the whole passage" if not many else f"{many} sentence{'s' * (many > 1)} there") + (", all in one view" if one else ", each by itself" if k > 1 else "")
    res[way] = {"name": name, "pieces": float(pieces), "what it reads": float(base.mean()), "the surer of the two": float(both.mean()), "each": base.tolist(), "each, both": both.tolist()}
    print(f"{name:66s} {pieces:4.0f} pieces: {base.mean():.1%} | the surer of the two {both.mean():.1%}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
if args.out:
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f"{args.out}/config.json", "w"), indent=1)
    json.dump(res, open(f"{args.out}/results.json", "w"), indent=1)
print("done")
