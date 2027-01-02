"""Does the one who asks know where its plan ends? For every question and every place in its plan: how sure it is there that it is done, and what it points at (--gather, some minutes a model). Then, without a model: how often a plan has the right length, how well its
signal tells the ends from the other places, and what it would bring to move the mark by what suits the watched questions.

    python3 -I plan_ends.py --out runs/plan-ends --gather
    python3 -I plan_ends.py --out runs/plan-ends
"""
import argparse, json, sys, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

SETS, MOST = {"watched": ("runs/converse-3", "watched"), "test": ("runs/converse-3", "test"), "people's questions": ("runs/converse-other", "test")}, 5


def gather(args, out, chains):
    import torch
    from converse import WAYS, Asker
    about, t0 = SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)}), time.time()
    for who in args.askers.split(","):
        A, got = Asker(about, torch.load(Path(who) / "asker.pt", weights_only=False)), {}
        for k, some in chains.items():
            looks = A.looks([(c["q"], [f"#{j}" for j in range(1, n + 1)]) for c in some for n in range(MOST + 1)])
            got[k] = [[{w: g[w] for w in ("names", "words", "done")} for g in looks[i:i + MOST + 1]] for i in range(0, len(looks), MOST + 1)]
            print(f"{who}, {k}: {len(some)} questions, {(time.time() - t0) / 60:.1f} minutes", flush=True)
        torch.save(got, out / f"{Path(who).name}.pt")
        del A
        if not args.cpu:
            torch.mps.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/plan-ends")
    p.add_argument("--askers", default="runs/one-look,runs/one-look-big")
    p.add_argument("--gather", action="store_true")
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chains = {k: torch.load(Path(r) / "chains.pt", weights_only=False)[side][:args.few or None] for k, (r, side) in SETS.items()}
    if args.gather:
        return gather(args, out, chains)
    due, res = {k: np.array([len(c["turns"]) for c in some]) for k, some in chains.items()}, {}
    logit = lambda v: float(np.log(max(v, 1e-6) / max(1 - v, 1e-6)))
    ends = lambda d, mark: next((n for n in range(1, MOST) if d[n] + mark.get(n, 0) > 0), MOST)
    fits = lambda d, mark, t: float(np.mean([ends(x, mark) == n for x, n in zip(d, t)]))
    above = lambda a, b: float(np.mean((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None])))
    for who in args.askers.split(","):
        got = torch.load(out / f"{Path(who).name}.pt", weights_only=False)
        d = {k: np.array([[logit(g["done"]) for g in x] for x in got[k]]) for k in chains}
        grid = np.linspace(-8, 8, 65)
        _, a, b = max(((fits(d["watched"], {2: a, 3: b}, due["watched"]), a, b) for a in grid for b in grid), key=lambda v: (v[0], -abs(v[1]) - abs(v[2])))
        r = res[Path(who).name] = {"mark moved by": [float(a), float(b)]}
        print(f"{who}: for the watched questions the mark would have to move by {a:+.2f} after the second step and by {b:+.2f} after the third")
        for k in chains:
            t, long = due[k], sorted(set(due[k].tolist()))
            r[k] = {"right length": fits(d[k], {}, t), "with the mark moved": fits(d[k], {2: a, 3: b}, t), "lengths": {n: dict(Counter(ends(x, {}) for x in d[k][t == n])) for n in long},
                    **({"after the second step, two against more": above(d[k][t == 2, 2], d[k][t > 2, 2]), "after the third, three against four": above(d[k][t == 3, 3], d[k][t == 4, 3])} if len(long) > 1 else {})}
            print(f"  {k}: right length {r[k]['right length']:.1%}, with the mark moved {r[k]['with the mark moved']:.1%}; " + "; ".join(f"{n} steps: plans of {', '.join(f'{m}: {v}' for m, v in sorted(c.items()))}" for n, c in r[k]["lengths"].items())
                  + (f"; in pairs it tells two steps from more in {r[k]['after the second step, two against more']:.1%}, three from four in {r[k]['after the third, three against four']:.1%}" if len(long) > 1 else ""))
    (out / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
