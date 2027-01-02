"""The small Qwen makes the plan, SmolLM2 works it off, and a bigger one only looks at what has been found: does the bigger one have to plan at all?

In a tree (threads.py --at-end) SmolLM2 follows its threads by itself, and everything that it has said stands in the file of the run. So somebody else can nod at the same trees, without anybody reading the passages again, and then have the last word (last_word.py).
If a bigger Qwen that does only this is as good as one that makes the plan as well, then a big model need not learn to ask at all.

    python3 -I who_nods.py runs/threads-tree-other --nods runs/alone --sure runs/threads-nods --out runs/who-nods-same-other          # the one that has nodded there already: the same answers have to come out
    python3 -I who_nods.py runs/threads-tree-other --nods runs/big-alone --sure runs/threads-big-nods --out runs/who-nods-big-other
"""
import argparse, gc, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import NAMES, WAYS, Asker, beside, filled


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="a run of threads.py --at-end")
    p.add_argument("--nods", required=True, help="who looks at the trees now (alone.py)")
    p.add_argument("--sure", required=True, help="what its nod is worth beside SmolLM2's certainty (a run of threads.py --nods)")
    p.add_argument("--around", type=int, default=2)
    p.add_argument("--side", default="test", choices=("test", "watched"))
    p.add_argument("--out", required=True)
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from alone import lone, practised
    from nods import nod
    from quote import Quotes, around
    from ranges import groups, spread
    from real import grade, norm
    from reply import NOTHING
    from threads import several
    t0, was = time.time(), json.loads((Path(args.run) / "config.json").read_text())
    f = next(Path(args.run).glob(f"{args.side}-names-and-signs-a-plan-*.jsonl"))
    rows, z = [json.loads(x) for x in f.read_text().splitlines()][:args.few or None], torch.load(Path(was["run"]) / "chains.pt", weights_only=False)
    chains = z[args.side][:len(rows)]
    assert [x["q"] for x in rows] == [c["q"] for c in chains]
    texts = z["library"] if args.side == "test" else [z["texts"][t] for t in torch.load(Path(was["run"]) / "places.pt", weights_only=False)["at"]]
    odds = lambda run: next(x for x in json.loads((Path(run) / "results.json").read_text())["odds"]["names and signs, a plan"].values() if isinstance(x, list))
    by, sure, chance = odds(was["trusts"]), odds(args.sure), lambda w, v: 1 / (1 + math.exp(-(float(np.dot(w[:-1], v)) + w[-1])))
    about, most = SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)}), was["most"]
    A = Asker(about, torch.load(Path(was["run"]) / "asker.pt", weights_only=False))   # (what stood in the plans is not in the file)
    looks = beside(NAMES, A.looks([(c["q"], [f"#{j}" for j in range(1, n + 1)]) for c in chains for n in range(most + 1)]), was["with_words"])
    del A
    gc.collect()
    plans = [looks[c:c + most + 1] for c in range(0, len(looks), most + 1)]
    long = [next((n for n in range(1, most) if x[n]["done"] > 0.5), most) for x in plans]
    C, jobs, of, ends = lone(args.nods, args.cpu), [], {}, []
    C.quotes, way, empty = Quotes(C.tok, C.eos, NOTHING), practised(args.nods), lambda a: norm(a) in ("", NOTHING)
    for i, (x, c) in enumerate(zip(rows, chains)):
        at, some = 0, []
        for e in x["ends"]:   # (the steps on the way to every end stand one after the other)
            log = x["tree"][at:at + e["steps"]]
            at += e["steps"]
            some.append((e["the plan ends there"], log))
            for n, s in enumerate(log):
                key = i, tuple(norm(k) for k in s["known"])
                if s["f"] is not None and key not in of:
                    of[key] = len(jobs)
                    known = s["known"][:-1]
                    jobs.append(({"name": "", "q": "", "short": filled(plans[i][n]["words"], known), "whole": c["q"], "known": known, "of": long[i]}, around(texts[s["passage"]], [s["known"][-1]], args.around) if args.around else texts[s["passage"]], s["known"][-1]))
        ends.append(some)
    C.pieces = 0
    heard, best = nod(C, jobs, way), []
    pieces = C.pieces / len(rows)
    for i, some in enumerate(ends):
        tell = {}
        for goes, log in some:
            both = [chance(sure, [*s["f"], *heard[of[i, tuple(norm(k) for k in s["known"])]], chance_(by, s["f"])]) if s["f"] is not None else 0.02 for s in log]
            v, a = goes * math.prod(both), log[-1]["known"][-1]
            old = tell.get(norm(a), (0.0, "", []))
            tell[norm(a)] = old[0] + v, *((a, log) if v > old[0] or not old[1] else old[1:])
        best.append(max(tell.values(), key=lambda v: v[0]) if tell else (0.0, "", []))
    jobs, which = [], []
    for i, (_, a, log) in enumerate(best):
        if log and not empty(a) and log[-1]["passage"] >= 0:
            jobs.append((way, {"name": "", "q": "", "short": filled(plans[i][len(log) - 1]["words"], log[-1]["known"][:-1]), "whole": chains[i]["q"], "known": log[-1]["known"][:-1], "of": len(log)}, texts[log[-1]["passage"]]))
            which.append(i)
    nodded, last = [a for _, a, _ in best], [a for _, a, _ in best]
    for i, said in zip(which, several(C, jobs, 2)):
        last[i] = next((a for a, *_ in said if not empty(a)), last[i])
    g, old = np.asarray(groups(chains)), [x["answer"] for x in rows]
    score = lambda said: np.array([grade(a, c["gold"]) for a, c in zip(said, chains)], float)
    s0, s1, s2 = map(score, (old, nodded, last))
    say, res = lambda d: "%+.1f (%.1f to %.1f)" % tuple(d), {"the same answer as before": float(np.mean([norm(a) == norm(b) for a, b in zip(nodded, old)])), "pieces for the nods": pieces, "before": s0.mean(0).tolist(), "its nod": s1.mean(0).tolist(), "and its last word": s2.mean(0).tolist(),
                                                             "its nod - before": spread(s1[:, 0] - s0[:, 0], g), "last word - before": spread(s2[:, 0] - s0[:, 0], g), "last word - its nod": spread(s2[:, 0] - s1[:, 0], g), "answers": last, "nodded": nodded}
    print(f"{args.run}, {args.side}, {args.nods} looks at it: {100 * s1[:, 0].mean():.1f}% right (half right counts half: {100 * s1[:, 1].mean():.1f}), before {100 * s0[:, 0].mean():.1f}% ({100 * s0[:, 1].mean():.1f}): {say(res['its nod - before'])}; with its last word {100 * s2[:, 0].mean():.1f}% "
          f"({100 * s2[:, 1].mean():.1f}): {say(res['last word - before'])} against before, {say(res['last word - its nod'])} against its nod; the same answer as before in {res['the same answer as before']:.1%}; {pieces:.0f} pieces for the nods; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


def chance_(by, f):
    """How sure SmolLM2 is by itself: the logarithm of the odds, as it stands beside the nod (threads.py, tree)."""
    return float(np.dot(by[:-1], f)) + by[-1]


if __name__ == "__main__":
    main()
