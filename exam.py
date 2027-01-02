"""The exam: 1,200 new questions, and the five things that we expected before any of them had run (NOTEBOOK.md, "The exam", 1 January 2027, 0:20). This script was written at 4:00 in the same night, when of all its runs only the words (both sets) and the signs (first set) had come in;
it says for every expectation whether it holds, by rules that stand here and not by taste:

  1  words and signs are ahead of the words, both know the question                 holds if the whole range of the difference is above 0
  2  SmolLM2 points, Qwen answers: level with the lone Qwen that reads five         holds if the difference is at most 3 points either way
  3  Qwen only nods: level with it, too                                             the same
  4  of the 60 surest answers of each set at least 80% are right, for these three   holds if all six shares are 80% or more; and nobody is clearly better: no range of a difference (all 120) leaves out 0
  5  two opinions, and the surer last step counts: ahead of the better one          holds if the whole range is above 0

and two more, written down at 7:50 on the same day, before any of these questions had met the tree (threads.py --at-end, which was found on the old ones) or four threads:

  6  the tree is ahead of the nod at every step                                     holds if the whole range is above 0
  7  the tree is level with the lone Qwen that follows four threads itself          holds if the difference is at most 3 points either way (that Qwen computes at most half as many pieces for it is measured elsewhere: pace_sure.py)

Ranges draw whole groups of questions that share a step (ranges.py), both sets together.

    python3 -I exam.py --old      # the same sums with the old questions, as a test of this script: they have to give what the notebook says
    python3 -I exam.py            # the new ones, as far as they have run
    python3 -I exam.py --big      # with the bigger Qwen in 2 to 5 (its expectations are not in the notebook of that night: it only shows)
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ranges

OLD = {"last-words": ("threads-knows-last-words", "threads-knows-other-last-words"), "last-names-and-signs": ("threads-knows-last-names-and-signs", "threads-knows-other-last-names-and-signs"),
       "points": ("threads-points", "threads-points-other"), "alone-five": ("threads-alone-five", "threads-alone-five-other"), "nods": ("threads-nods", "threads-nods-other"),
       "alone-a-sentence": ("threads-alone-a-sentence", "threads-alone-other-a-sentence"), "tree": ("threads-tree", "threads-tree-early-other"), "alone-four": ("threads-alone-four", "threads-alone-four-other"),
       "big-points": ("threads-big-points", "threads-big-points-other"), "big-alone": ("threads-big-alone", "threads-big-alone-other"), "big-nods": ("threads-big-nods", "threads-big-nods-other")}
NAMES = {"last-words": "both know the question: words", "last-names-and-signs": "both know the question: words and signs", "points": "SmolLM2 points, Qwen answers", "nods": "SmolLM2 answers, Qwen nods", "alone-five": "Qwen by itself, five passages",
         "tree": "a tree of four threads, one nod at the end", "alone-four": "Qwen by itself, three passages, four threads",
         "alone-a-sentence": "Qwen by itself, with sentences", "big-points": "SmolLM2 points, the bigger Qwen answers", "big-nods": "SmolLM2 answers, the bigger Qwen nods", "big-alone": "the bigger Qwen by itself, three passages"}


def last(x):
    return x["log"][-1]["sure"] if x["log"] else 0.


class Run:
    def __init__(self, name, old):
        self.name, self.ok = name, False
        self.dirs = [Path("runs") / d for d in (OLD[name] if old else (f"threads-fresh-{name}", f"threads-fresh-{name}-other"))]
        rows = []
        for d in self.dirs:
            f = list(d.glob("test-*.jsonl")) if (d / "results.json").exists() else []
            if len(f) != 1:
                return
            rows.append([json.loads(x) for x in f[0].read_text().splitlines()])
        self.ok, self.rows = True, rows[0] + rows[1]
        self.first = len(rows[0])
        self.right = np.array([x["right"] for x in self.rows], float)
        self.sure = np.array([last(x) for x in self.rows])
        ranges.HALF = True
        self.half = np.concatenate([ranges.each(str(d)) for d in self.dirs])
        ranges.HALF = False

    def best(self, n=60):
        """Of the n surest answers of either set: right or wrong."""
        a = np.argsort(-self.sure[:self.first], kind="stable")[:n]
        b = self.first + np.argsort(-self.sure[self.first:], kind="stable")[:n]
        return self.right[a], self.right[b]


def main():
    import torch
    old, big = "--old" in sys.argv, "--big" in sys.argv
    sets = [torch.load(f"runs/{d}/chains.pt", weights_only=False)["test"] for d in (("converse-3", "converse-other") if old else ("converse-fresh", "converse-fresh-other"))]
    g = [np.asarray(ranges.groups(c)) for c in sets]
    group = np.concatenate([g[0], 10 ** 6 + g[1]])
    print(f"{'the old questions, a test of this script' if old else 'the exam'}: {len(g[0])} questions put together from single ones in {len(set(g[0].tolist()))} groups, {len(g[1])} written by people in {len(set(g[1].tolist()))}")
    two, lone = ("big-points", "big-alone") if big else ("points", "alone-five")
    nod = "big-nods" if big else "nods"
    R = {k: Run(k, old) for k in ("last-words", "last-names-and-signs", two, nod, lone, "alone-a-sentence", *(() if big else ("tree", "alone-four")))}
    for a in R.values():
        for b in R.values():
            assert not (a.ok and b.ok) or [x["q"] for x in a.rows] == [x["q"] for x in b.rows], (a.name, b.name)
    n = len(g[0])
    for k, r in R.items():
        print(f"  {NAMES[k]:48s}", f"{100 * r.right[:n].mean():.1f} | {100 * r.right[n:].mean():.1f} | both {100 * r.right.mean():.1f}%; half right counts half: {100 * r.half[:n].mean():.1f} | {100 * r.half[n:].mean():.1f} | both {100 * r.half.mean():.1f}" if r.ok else "not there yet")

    def differ(x, y, of="right"):
        d = getattr(x, of) - getattr(y, of)
        return [ranges.spread(d[:n], group[:n]), ranges.spread(d[n:], group[n:]), ranges.spread(d, group)]
    say = lambda s: "%+.1f (%.1f to %.1f)" % s
    show = lambda s: f"{say(s[0])} | {say(s[1])} | both {say(s[2])}"

    def verdict(k, text, yes):
        print(f"{k}. {text}\n   -> {'HOLDS' if yes else 'DOES NOT HOLD'}")
    a, b = R["last-names-and-signs"], R["last-words"]
    if a.ok and b.ok:
        s = differ(a, b)
        verdict(1, f"signs ahead of words: {show(s)}; half right counts half: {show(differ(a, b, 'half'))}", s[2][1] > 0)
    for k, name, what in ((2, two, "SmolLM2 points, Qwen answers"), (3, nod, "Qwen nods")):
        if R[name].ok and R[lone].ok:
            s = differ(R[name], R[lone])
            verdict(k, f"{what}, against the lone Qwen: {show(s)}; half right counts half: {show(differ(R[name], R[lone], 'half'))}", abs(s[2][0]) <= 3)
    three = [k for k in (two, nod, lone) if R[k].ok]
    if three:
        draw = np.random.default_rng(0)
        best = {k: R[k].best() for k in three}
        text, clear = "; ".join(f"{NAMES[k]} {100 * best[k][0].mean():.0f} | {100 * best[k][1].mean():.0f}%" for k in three), []
        for i, p in enumerate(three):
            for q in three[i + 1:]:
                x, y = np.concatenate(best[p]), np.concatenate(best[q])   # (not the same questions, so each is drawn by itself)
                v = x[draw.integers(0, len(x), (20000, len(x)))].mean(1) - y[draw.integers(0, len(y), (20000, len(y)))].mean(1)
                lo, hi = np.quantile(v, (0.025, 0.975))
                text += f"; {p} - {q} {100 * (x.mean() - y.mean()):+.0f} ({100 * lo:.0f} to {100 * hi:.0f})"
                clear += [lo > 0 or hi < 0]
        if len(three) == 3:
            verdict(4, f"of the 60 surest are right: {text}", all(v.mean() >= 0.8 - 1e-9 for k in three for v in best[k]) and not any(clear))
        else:
            print(f"4. so far: of the 60 surest are right: {text}")

    def opinions(x, y):
        """The answer whose last step is surer, for every question."""
        return np.where(x.sure >= y.sure, x.right, y.right)
    if R[two].ok and R[lone].ok:
        c = opinions(R[two], R[lone])
        better = max((R[two], R[lone]), key=lambda r: r.right.mean())
        d = c - better.right
        s = [ranges.spread(d[:n], group[:n]), ranges.spread(d[n:], group[n:]), ranges.spread(d, group)]
        verdict(5, f"two opinions, one of each: {100 * c[:n].mean():.1f} | {100 * c[n:].mean():.1f} | both {100 * c.mean():.1f}%; against the better one ({NAMES[better.name]}): {show(s)}", s[2][1] > 0)
        if R["alone-a-sentence"].ok:
            e = opinions(R[lone], R["alone-a-sentence"])
            d = c - e
            s = [ranges.spread(d[:n], group[:n]), ranges.spread(d[n:], group[n:]), ranges.spread(d, group)]
            print(f"   two opinions of the same Qwen: {100 * e[:n].mean():.1f} | {100 * e[n:].mean():.1f} | both {100 * e.mean():.1f}%; one of each against these: {show(s)} (nothing was expected)")
    if not big and R["tree"].ok:
        for k, name, yes in ((6, "nods", lambda s: s[2][1] > 0), (7, "alone-four", lambda s: abs(s[2][0]) <= 3)):
            if R[name].ok:
                s = differ(R["tree"], R[name])
                verdict(k, f"the tree, against {NAMES[name]}: {show(s)}; half right counts half: {show(differ(R['tree'], R[name], 'half'))}", yes(s))
        for name in (lone, two):
            if R[name].ok:
                print(f"   (the tree, against {NAMES[name]}: {show(differ(R['tree'], R[name]))}; nothing was written down)")


if __name__ == "__main__":
    main()
