"""Skim many, read one.

The one that never reads (borrow.py) finds the right passage as well as the one that reads, but it is not as exact. So it could do what people do: remember where something stood, and look it up. It goes through many passages in mind, which costs
it next to nothing, and then reads only the one that it is surest of. What is that worth, and who should do the skimming: Qwen with SmolLM2's memory, SmolLM2 itself, or nobody (the search alone)?

This is worked out from what each of them has offered for the ten best passages of every single step of the watched questions (jobs/skim-mac.sh; threads.py --only-watched --passages 10). How sure an answer is, is learned on nine tenths of the
questions and tried on the rest, for every number of passages anew. Ranges: whole questions are drawn again and again.

    python3 -I skim.py --reads runs/ten-reads --others "Qwen remembers=runs/ten-borrowed;SmolLM2 answers=runs/ten-knows"
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def empty(a):
    from real import norm
    from reply import NOTHING
    return norm(a) in ("", NOTHING)


class Tried:
    """Single steps of whole questions: how sure an answer is, learned on nine tenths of the questions and tried on the rest; and how sure a difference is, with whole questions drawn again and again."""

    def __init__(self, questions):
        of = {q: i for i, q in enumerate(dict.fromkeys(questions))}
        self.group, self.many = np.array([of[q] for q in questions]), len(of)
        self.fold = np.random.default_rng(0).permutation(len(of))[self.group] % 10

    def spread(self, d):
        """A mean difference in points, and its range (95%)."""
        total, n = np.bincount(self.group, d), np.bincount(self.group)
        pick = np.random.default_rng(0).integers(0, len(n), (10000, len(n)))
        v = total[pick].sum(1) / n[pick].sum(1)
        return f"{100 * d.mean():+.1f} ({100 * np.quantile(v, 0.025):.1f} to {100 * np.quantile(v, 0.975):.1f})"

    def chances(self, offers):
        """For every offer how likely it is right. offers: for every step [(passage, answer, what is known about it, right)]."""
        from threads import odds
        X, y, w = np.array([f for r in offers for _, _, f, _ in r]), np.array([g for r in offers for *_, g in r]), np.array([self.fold[i] for i, r in enumerate(offers) for _ in r])
        ok, p = np.array([not empty(a) for r in offers for _, a, _, _ in r]), np.zeros(len(y))
        for n in range(10):
            c = odds(X[(w != n) & ok], y[(w != n) & ok])
            p[w == n] = 1 / (1 + np.exp(-(X[w == n] @ np.array(c[:-1]) + c[-1])))
        p[~ok] = 0.001
        cut = np.cumsum([0, *map(len, offers)])
        return [p[a:b] for a, b in zip(cut, cut[1:])]

    def takes(self, offers, p=None):
        """Is the surest answer right?"""
        return np.array([max(zip(c, [g for *_, g in r]), default=(0, 0.0))[1] for r, c in zip(offers, self.chances(offers) if p is None else p)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reads", required=True, help="what the one that reads offers")
    p.add_argument("--others", default="", help="NAME=RUN;NAME=RUN: those who could skim")
    p.add_argument("--way", default="names and signs")
    p.add_argument("--many", default="1,2,3,5,7,10", help="so many passages are skimmed")
    p.add_argument("--few", default="1,2,3", help="and so many are read")
    p.add_argument("--out", default="")
    args = p.parse_args()
    from real import norm
    runs = {"Qwen reads": args.reads, **dict(x.split("=", 1) for x in filter(None, args.others.split(";")))}
    rows = {k: [json.loads(x) for x in (Path(r) / f"offers-{args.way.replace(' ', '-')}.jsonl").read_text().splitlines()] for k, r in runs.items()}
    first = rows["Qwen reads"]
    order = [list(dict.fromkeys(p for p, *_ in r["offers"])) for r in first]   # the passages of every step, as the search ranks them
    for k, v in rows.items():
        assert [r["q"] for r in v] == [r["q"] for r in first] and [list(dict.fromkeys(p for p, *_ in r["offers"])) for r in v] == order, f"{k} had other passages"
    many, few = [int(n) for n in args.many.split(",")], [int(n) for n in args.few.split(",")]
    T = Tried([r["q"] for r in first])
    chances, takes, spread = T.chances, T.takes, T.spread
    out = {}
    print(f"{len(first)} steps of {T.many} questions; the answer stands in one of the first " + ", ".join(f"{n}: {np.mean([any(g for t, _, _, g in r['offers'] if t in o[:n]) for r, o in zip(first, order)]):.0%}" for n in many) + " (as far as the one that reads finds it there)\n")
    print(f"{'the surest answer from so many passages':44s}" + "".join(f"{n:>8d}" for n in many))
    kept = {}
    for k, v in rows.items():
        line = []
        for n in many:
            some = [[x for x in r["offers"] if x[0] in o[:n]] for r, o in zip(v, order)]
            c = chances(some)
            kept[k, n] = some, c, takes(some, c)
            line.append(kept[k, n][2].mean())
        out[k] = dict(zip(many, line))
        print(f"{k:44s}" + "".join(f"{x:8.1%}" for x in line))
    base = kept["Qwen reads", min(3, max(many))][2]
    print(f"\nskim so many, then Qwen reads the best of them (against Qwen that reads the first {min(3, max(many))} itself, {base.mean():.1%})")
    for k in ("the search", *[k for k in rows if k != "Qwen reads"]):
        for f in few:
            for n in [n for n in many if n >= f] if k != "the search" else [f]:
                if k == "the search":
                    best = [o[:f] for o in order]
                else:
                    some, c, _ = kept[k, n]
                    best = []
                    for r, q, o in zip(some, c, order):
                        top = {}
                        for (t, *_), x in zip(r, q):
                            top[t] = max(top.get(t, 0.0), x)
                        best.append(sorted(top, key=lambda t: (-top[t], o.index(t)))[:f])
                read = [[x for x in r["offers"] if x[0] in b] for r, b in zip(first, best)]
                got, both = takes(read, chances(read)), None
                if k != "the search":   # and what it had in mind counts, too: whoever is surer is believed; whether both say the same is known
                    says = lambda a, others: float(not empty(a) and any(norm(a) == norm(b) for _, b, _, _ in others))
                    two = [[(t, a, [*x, *[0.0] * len(x), 0.0, float(t in b), says(a, r2)], g) for t, a, x, g in r1] + [(t, a, [*[0.0] * len(x), *x, 1.0, 1.0, says(a, r1)], g) for t, a, x, g in r2] for r1, r2, b in zip(kept[k, n][0], read, best)]
                    both = takes(two, chances(two))
                name = f"{k} skims {n}" if k != "the search" else "the search alone"
                out[f"{name}, Qwen reads {f}"] = {"what it reads": got.mean(), **({"the surer of the two": both.mean()} if both is not None else {})}
                print(f"  {name:32s} Qwen reads {f}: {got.mean():.1%}  {spread(got - base):24s}" + (f" | the surer of the two {both.mean():.1%}  {spread(both - base)}" if both is not None else ""))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
