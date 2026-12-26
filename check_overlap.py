"""How much of the big test rests on texts that the maps have already met in practice? HotpotQA uses the same Wikipedia paragraphs for different questions, in its training part and in the part that we test on.

    python3 -I check_overlap.py runs/turns-both/answers.jsonl
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WAYS = ["until it knows, 6 looks at most, sure 0.9", "one thought, straight for the answer", "one or two, told", "the right texts given"]


def main():
    import torch
    rows = [json.loads(x) for x in open(sys.argv[1])]
    lib = torch.load(HERE / "runs/turns/library.pt", mmap=True)["texts"]
    train = json.load(open(HERE / "data/hotpot/steps-train.json"))
    piles = {"in our practice pile": set(torch.load(HERE / "runs/turns-both/texts.pt", mmap=True)["texts"]), "anywhere in the training part": {t for e in train for t in e["texts"].values()}}
    asked = {e["q"].strip().lower() for e in train}
    print(f"the same question in the training part: {sum(x['q'].strip().lower() in asked for x in rows)} times")
    two = np.array([x["kind"] == 2 for x in rows])
    for name, seen in piles.items():
        known = np.array([any(lib[x[k]] in seen for k in ("start", "goal")) for x in rows])
        print(f"{name} ({len(seen):,} texts): {sum(t in seen for t in lib)} of the {len(lib):,} texts of the test, and at least one needed text of {known.sum()} questions ({(known & two).sum()} of the {two.sum()} with two steps)")
        for way in WAYS:
            if way not in rows[0]["ways"]:
                continue
            right, found = np.array([bool(x["ways"][way][2]) for x in rows]), np.array([x["ways"][way][0] == x["goal"] for x in rows])
            show = lambda z: f"right {right[z].mean():.1%}, found {found[z].mean():.1%} ({z.sum()})"
            print(f"  {way}: all {show(np.ones(len(rows), bool))}; without the known ones {show(~known)}; two steps, known: {show(known & two)}; two steps, unknown: {show(~known & two)}")


if __name__ == "__main__":
    main()
