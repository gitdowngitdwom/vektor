"""Which end of the tree should be believed? From the trees that threads.py --at-end has written down; no model is needed.

SmolLM2 follows several threads by itself to the end of the plan, and Qwen nods once at all answers on the way. So every question has up to six ends, and every step on the way to each of them has two measures: how sure SmolLM2 was, and how sure it is after Qwen's nod. threads.py takes the
product of all steps, times how likely the plan ends there, and adds up what leads to the same answer. Is there a better rule? It is chosen on the watched questions alone (180 that no test contains), with a part of them left out at a time; then the test is looked at once.

    python3 -I which_end.py --out runs/which-end runs/threads-tree runs/threads-tree-other                       # learned from the first run's watched trees
    python3 -I which_end.py --out runs/which-end-big runs/threads-big-tree runs/threads-big-tree-other
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranges import groups, spread
from real import norm

SMALL = 1e-4
RULES = {"as in the run: all steps, the plan's end, and what leads to the same answer": None, "SmolLM2 by itself": "own", "all steps": "all", "the last step": "last", "the least sure step": "least", "all steps and the plan's end": "ends", "the last step and the plan's end": "last ends"}


def trees(path):
    """For every question its ends, and for each of them what can be known about it."""
    got = []
    for x in map(json.loads, open(path)):
        i, some = 0, []
        for e in x["ends"]:
            s = x["tree"][i:i + e["steps"]]
            i += e["steps"]
            nod, own, end = [max(t["with the nod"], SMALL) for t in s], [min(max(t["sure"], SMALL), 1.0) for t in s], max(e["the plan ends there"], SMALL)
            some.append({"answer": norm(e["answer"]), "right": e["right"], "own": np.log(max(e["by itself"], 1e-9)), "all": np.log(nod).sum(), "last": np.log(nod[-1]), "least": np.log(min(nod)), "ends": np.log(nod).sum() + np.log(end), "last ends": np.log(nod[-1]) + np.log(end), "first": np.log(nod[0]), "end": np.log(end),
                         "last own": np.log(own[-1]), "steps": e["steps"]})
        assert i == len(x["tree"])
        for e in some:
            e["same"] = np.log(sum(np.exp(k["ends"]) for k in some if k["answer"] == e["answer"])) - e["ends"]   # (what other ways to the same answer add)
        got.append({"q": x["q"], "ends": some, "run": x["right"], "itself": x["by itself, right"], "one": x["one of the ends is right"]})
    return got


def table(some, which):
    """All ends one below the other: what is known about them, which question they belong to, and whether they are right."""
    return np.array([[e[k] for k in which] for x in some for e in x["ends"]], float).reshape(-1, len(which)), np.array([i for i, x in enumerate(some) for _ in x["ends"]], int), np.array([e["right"] for x in some for e in x["ends"]], float)


def take(score, of, right, n):
    """Is the end with the best score right, for every question? (No end at all: wrong.)"""
    out, best = np.zeros(n), np.full(n, -np.inf)
    for s, i, r in zip(score, of, right):
        if s > best[i]:
            best[i], out[i] = s, r
    return out


def learn(X, of, right, n, little, rounds=3000, step=0.05):
    """Weights so that the right ends of a question get as much as possible of what all of its ends share (softmax within the question). Questions without a right end, or with nothing else, teach nothing."""
    good = [i for i in range(n) if 0 < right[of == i].sum() < (of == i).sum()]
    w, m, v = np.zeros(X.shape[1]), np.zeros(X.shape[1]), np.zeros(X.shape[1])
    keep = np.isin(of, good)
    X, of, right = X[keep], np.unique(of[keep], return_inverse=True)[1], right[keep]
    for t in range(1, rounds + 1):
        s = X @ w
        top = np.full(of.max() + 1, -np.inf)
        np.maximum.at(top, of, s)
        e = np.exp(s - top[of])
        p = e / np.bincount(of, e)[of]
        r = p * right
        r = r / np.maximum(np.bincount(of, r)[of], 1e-12)
        g = X.T @ (r - p) / (of.max() + 1) - little * w
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        w = w + step * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return w


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="runs of threads.py --at-end; the first one has watched trees (--watched)")
    p.add_argument("--out", default="runs/which-end")
    p.add_argument("--folds", type=int, default=10)
    args = p.parse_args()
    import torch
    one = lambda run, what: next(iter(sorted(Path(run).glob(f"{what}-*-a-plan-*.jsonl"))))
    W, res = trees(one(args.runs[0], "watched")), {"watched": {}, "test": {}}
    sets = {"what one sees at the steps": ["first", "least", "last"], "and the plan's end": ["first", "least", "last", "end"], "and SmolLM2's own opinion, and other ways to the same answer": ["first", "least", "last", "end", "own", "last own", "same"]}
    fold = np.random.default_rng(0).permutation(len(W)) % args.folds

    def scores(name, some):
        X, of, right = table(some, [RULES[name]])
        return take(X[:, 0], of, right, len(some))

    def fitted(which, teach, some, little):
        X, of, right = table(teach, which)
        mean, std = X.mean(0), X.std(0) + 1e-6
        w = learn((X - mean) / std, of, right, len(teach), little)
        Y, of_, right_ = table(some, which)
        return take(((Y - mean) / std) @ w, of_, right_, len(some)), {k: float(v) for k, v in zip(which, w)}
    print(f"{len(W)} watched trees, {np.mean([len(x['ends']) for x in W]):.1f} ends each; one of them is right in {np.mean([x['one'] for x in W]):.1%}")
    for name in RULES:
        got = np.array([x["run"] for x in W], float) if RULES[name] is None else scores(name, W)
        res["watched"][name] = float(got.mean())
        print(f"   {name:75s} {got.mean():.1%}")
    for name, which in sets.items():
        for little in (0.01, 0.1):
            got = np.zeros(len(W))
            for f in range(args.folds):
                out = np.where(fold == f)[0]
                got[out] = fitted(which, [W[i] for i in np.where(fold != f)[0]], [W[i] for i in out], little)[0]
            res["watched"][f"learned: {name}, {little}"] = float(got.mean())
            print(f"   {f'learned (each part left out once): {name}, {little}':75s} {got.mean():.1%}")
    best = max(res["watched"], key=lambda k: res["watched"][k])   # (at a tie the first one, which is the simpler one)
    res["chosen"] = best
    print(f"chosen on the watched trees: {best}")
    for run in args.runs:
        T = trees(one(run, "test"))
        z = torch.load(Path(json.loads((Path(run) / "config.json").read_text())["run"]) / "chains.pt", weights_only=False)["test"]
        assert [c["q"] for c in z][:len(T)] == [x["q"] for x in T]
        g, base = np.asarray(groups(z))[:len(T)], np.array([x["run"] for x in T], float)
        if best.startswith("learned"):
            name, little = best[len("learned: "):].rsplit(", ", 1)
            got, w = fitted(sets[name], W, T, float(little))
        else:
            got, w = base if RULES[best] is None else scores(best, T), None
        d = spread(got - base, g)
        res["test"][run] = {"as in the run": float(base.mean()), "chosen rule": float(got.mean()), "difference": d, "SmolLM2 by itself": float(np.mean([x["itself"] for x in T])), "one of the ends is right": float(np.mean([x["one"] for x in T])), "each": got.tolist(), "weights": w,
                            "every rule (seen afterwards)": {name: float(base.mean() if RULES[name] is None else scores(name, T).mean()) for name in RULES}}
        print(f"{run}: one of the ends is right {res['test'][run]['one of the ends is right']:.1%}; SmolLM2 by itself {res['test'][run]['SmolLM2 by itself']:.1%}; as in the run {base.mean():.1%}; the chosen rule {got.mean():.1%} ({d[0]:+.1f}, {d[1]:.1f} to {d[2]:.1f})" + (f"; weights {', '.join(f'{k} {v:+.2f}' for k, v in w.items())}" if w else ""))
        print("   seen afterwards:", "; ".join(f"{k} {v:.1%}" for k, v in res["test"][run]["every rule (seen afterwards)"].items()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
