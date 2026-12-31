"""New questions for the last word. All choices so far (how a message looks, how many passages are skimmed, what counts as sure) were made while looking at the same 600 questions of MuSiQue and 600 of HotpotQA. Here are 600 others of each, which no test has
used: whatever still holds with them was not found by looking for it.

Of MuSiQue's 1,815 questions that are left (more_questions.py) 300 of two steps, 200 of three and 100 of four, chosen so that they share as few steps as possible: many of them end with the same single question, and whoever gets that one right gets all of them
right (ranges.py). The 600 of the old test say as much as 81 independent ones would, these as much as 199. Of HotpotQA the next 600 of those that truly need two steps (other_talks.py). Nothing is practised and nothing is learned from them.

    python3 -I fresh.py --out runs/converse-fresh                      # MuSiQue; the passages stay the same 21,100
    python3 -I fresh.py --out runs/converse-fresh-other --other        # HotpotQA; SmolLM2 gives its passages their places (a few minutes)
"""
import argparse, os, random, sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def musique(args, out):
    """Questions that share as few steps as possible: one after the other the one whose steps have come least often so far, the longest questions first, because there are fewest of them."""
    import torch
    from ranges import groups
    from real import norm
    more, used, took, rng = torch.load("runs/converse-more/chains.pt")["test"], Counter(), [], random.Random(1)
    steps = [{(t["text"], norm(t["a"])) for t in c["turns"]} for c in more]
    for long, many in ((4, 100), (3, 200), (2, 300)):
        left = [i for i, c in enumerate(more) if len(c["turns"]) == long]
        rng.shuffle(left)
        for _ in range(many):
            i = min(left, key=lambda i: (max(used[k] for k in steps[i]), sum(used[k] for k in steps[i])))
            left.remove(i), took.append(i), used.update(steps[i])
    test, old = [more[i] for i in sorted(took)], {c["q"] for f in ("runs/converse-3", "runs/converse") for k in ("test", "watched") for c in torch.load(f"{f}/chains.pt")[k]}
    assert not any(c["q"] in old for c in test), "one of them has been used"
    torch.save({"texts": [], "library": torch.load("runs/converse-more/chains.pt")["library"], "practice": [], "watched": [], "test": test}, out / "chains.pt")
    for f in ("asker.pt", "knower.pt", "places.pt", "results.json"):
        if not (out / f).exists():
            os.symlink(os.path.relpath((Path("runs/converse-3") / f).resolve(), out.resolve()), out / f)
    many = np.bincount(np.unique(groups(test), return_inverse=True)[1])
    print(f"{len(test)} questions ({', '.join(f'{sum(len(c['turns']) == n for c in test)} of {n} steps' for n in (2, 3, 4))}) in {len(many)} groups that share no step, the largest one has {many.max()}; they say as much as {len(test) ** 2 / (many ** 2).sum():.0f} independent ones")


def hotpot(args, out):
    """The next ones of HotpotQA, made exactly as the first 600 were (other_talks.py)."""
    import json
    from types import SimpleNamespace
    import torch
    from converse import WAYS, Knower
    pool, library, at, test = json.loads(Path("data/hotpot/steps-dev.json").read_text()), [], {}, []
    old = {c["q"] for c in torch.load("runs/converse-other/chains.pt")["test"]} | {e["q"] for e in random.Random(62).sample(pool, len(pool))[:800]}   # (the 300 of the tests with single questions come from the beginning of this order: second.py)

    def place(title, text):
        t = f"{title}: {text}"
        if t not in at:
            at[t] = len(library)
            library.append(t)
        return at[t]
    print(f"{len(pool)} questions, {sum(e['q'] not in old for e in pool)} of them in no test so far")
    if args.count:
        return
    for e in random.Random(1).sample([e for e in pool if e["q"] not in old], args.many):
        start, end, *others = (place(t, e["texts"][t]) for t in (e["start"], e["end"], *e["others"]))
        blank = {"known": [], "ask": "", "words": [], "names": [], "a": ""}
        test.append({"q": e["q"], "gold": [e["a"]], "known": [], "turns": [{**blank, "text": start, "wrong": others}, {**blank, "known": [""], "text": end, "wrong": others, "a": e["a"]}]})
    assert not any(c["q"] in old for c in test)
    torch.save({"texts": [], "library": library, "practice": [], "watched": [], "test": test}, out / "chains.pt")
    for f in ("asker.pt", "knower.pt", "results.json"):
        if not (out / f).exists():
            os.symlink(os.path.relpath((Path("runs/converse-other") / f).resolve(), out.resolve()), out / f)
    K = Knower(SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)}), torch.load(out / "knower.pt"))
    torch.save({"watched": torch.zeros(0, 384).half(), "at": [], "test": K.places(library).half()}, out / "places.pt")
    print(f"{len(test)} questions, {len(library)} passages")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--other", action="store_true", help="HotpotQA instead of MuSiQue")
    p.add_argument("--many", type=int, default=600, help="with --other")
    p.add_argument("--count", action="store_true", help="with --other: only say how many are left")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (hotpot if args.other else musique)(args, out)
    print("done", flush=True)


if __name__ == "__main__":
    main()
