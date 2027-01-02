"""Where do plans for questions that people wrote go wrong? Nobody has written down the steps of HotpotQA's questions, but the name that leads on is the title of the second text. So from what threads.py has stored about every step it can be told whether the first text was
found, whether the name that leads on was right, whether the second text was found then, and the answer. No model is needed.

And where a wrong first answer comes from: out of the first text, out of the second one (then it may be the last answer already), or out of another one. And whether it is a number when the whole question asks for a number and the name that leads on is none: then it
has answered the whole question too early.

Of a tree (threads.py --at-end) it is the way to the end that was chosen that counts; and beside it, whether the name that leads on was on any of the ways.

    python3 -I first_steps.py --out runs/first-steps
    python3 -I first_steps.py --show 10 runs/threads-points-other      # and some of its wrong first steps
"""
import argparse, json, random, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

RUNS = ["threads-other-names-and-signs", "threads-other-words", "threads-other-a-sentence", "threads-knows-other-names-and-signs", "threads-knows-other-words", "threads-knows-other-last-names-and-signs", "threads-knows-other-last-words", "threads-points-other", "threads-nods-other",
        "threads-alone-other-names-and-signs", "threads-alone-five-other", "threads-big-points-other", "threads-big-nods-other", "threads-big-alone-other", "threads-people-points-other", "threads-people-nods-other", "threads-people-alone-five-other",
        "threads-people-knows-names-and-signs-other", "threads-people-knows-words-other", "threads-people-knows-a-sentence-other",
        "threads-tree-early-other", "threads-nods-four-other", "threads-alone-four-other", "threads-big-tree-other", "threads-people-tree-other", "threads-people-alone-other", "threads-people-alone-four-other"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="runs of threads.py with --run runs/converse-other (nothing: all that there are)")
    p.add_argument("--questions", default="runs/converse-other")
    p.add_argument("--show", type=int, default=0)
    p.add_argument("--out", default="")
    args = p.parse_args()
    import torch
    from real import grade, norm
    from second import named
    z = torch.load(Path(args.questions) / "chains.pt", weights_only=False)
    C, texts, number, res = z["test"], z["library"], lambda t: bool(re.search(r"\d", t)), {}
    due = []
    for c in C:
        first, second = (texts[t["text"]] for t in c["turns"])
        title = second.partition(": ")[0]
        due.append(named(first, title) or re.sub(r"\s*\(.*?\)\s*$", "", title))

    def same(a, name):
        """One name for the same thing: one of them stands in the other."""
        a, name = norm(a), norm(name)
        return bool(a) and (a == name or f" {name} " in f" {a} " or len(a) > 3 and f" {a} " in f" {name} ")
    wants = np.array([number(c["gold"][0]) and not number(d) for c, d in zip(C, due)])
    print(f"{len(C)} questions; the whole question wants a number, and the name that leads on is none, in {wants.sum()}")
    for run in args.runs or [f"runs/{r}" for r in RUNS]:
        f = [f for f in Path(run).glob("test-*-a-plan-*.jsonl")]
        if len(f) != 1 or not (Path(run) / "results.json").exists():
            continue
        rows, kinds, ends, bad = [json.loads(x) for x in f[0].read_text().splitlines()], {}, {}, []
        assert [x["q"] for x in rows] == [c["q"] for c in C], run
        got = np.zeros((len(rows), 6))
        for i, (x, c, d) in enumerate(zip(rows, C, due)):
            (first, second), log = (t["text"] for t in c["turns"]), x["log"]
            one, two = log[0] if log else {"tried": [], "answer": "", "passage": None}, log[1] if len(log) > 1 else {"tried": []}
            got[i] = first in one["tried"], same(one["answer"], d), second in two["tried"], x["right"], number(one["answer"]), bool(grade(one["answer"], c["gold"])[0])
            if not got[i, 1]:
                k = "the first text" if one["passage"] == first else "the second text" if one["passage"] == second else "another one"
                kinds[k] = kinds.get(k, 0) + 1
                ends.setdefault(k, []).append(x["right"])
                bad.append((x, c, d, one, k))
        found, name, then, right, says, early = got.T
        ways = [any(len(e["known"]) == 1 and same(e["known"][0], d) for e in x["tree"]) for x, d in zip(rows, due)] if "tree" in rows[0] else None
        res[Path(run).name] = {"first text read": found.mean(), "name right": name.mean(), "second text read": then.mean(), "right at the end": right.mean(), "right at the end if the name was right": right[name == 1].mean(), "if not": right[name == 0].mean(),
                               "a number too early": says[wants].mean(), "the last answer at the first step": early.mean(), "and right at the end": right[early == 1].mean() if early.any() else 0, "wrong names from": kinds, **({"the name is on one of the ways": float(np.mean(ways)), "right at the end then": float(right[np.array(ways)].mean())} if ways else {})}
        v = res[Path(run).name]
        print(f"{Path(run).name:44s} first text {v['first text read']:.1%}, name right {v['name right']:.1%}, second text {v['second text read']:.1%}, end right {v['right at the end']:.1%} ({v['right at the end if the name was right']:.1%} and {v['if not']:.1%}); "
              f"a number too early {v['a number too early']:.1%}; the last answer at the first step already {v['the last answer at the first step']:.1%}, right at the end {v['and right at the end']:.0%} of these; wrong names from {', '.join(f'{k} {n} ({np.mean(ends[k]):.0%} right at the end)' for k, n in sorted(kinds.items()))}" + (f"; the name is on one of its ways {np.mean(ways):.1%}, right at the end then {right[np.array(ways)].mean():.1%}" if ways else ""))
        for x, c, d, one, k in random.Random(5).sample(bad, min(args.show, len(bad))):
            print(f"  {x['q']}\n     «{one.get('says', '')}» -> {one['answer']} (from {k}); due was {d}; at the end {x['answer']} ({'right' if x['right'] else 'right would be ' + c['gold'][0]})")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("done")


if __name__ == "__main__":
    main()
