"""Practice for the memory of the really big one (big_memory.py --study): questions of several steps, and what somebody could have found for them. No model runs for it.

The 3,000 questions of study.py took our two small ones a night, and after one practice they are used up. But the memory does not have to practise the search, only to hold what was found. For that it is enough to know which passages lead to the answer and what stands in them, and the training sets
of MuSiQue and HotpotQA say so. Each question gets two sentences around the answer of every step, as many from wrong passages as in real finds (or, in half of them, up to two and a half times as many: on 2 January the memory was weakest where the finds were long), and as often as in the tests one
of the right places is missing. Nothing of it is in a test: both training sets have been checked against them (people.py, converse.py), and the questions of study.py are left out, because the practice is watched with them.

    python3 -I made.py --many 8000 --out runs/scout-made        # a minute
"""
import argparse, json, random
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--many", type=int, default=8000)
    p.add_argument("--like", default="runs/scout-study-0,runs/scout-study-1,runs/scout-study-2,runs/scout-study-3,runs/scout-study-4", help="real finds: how many places there are, and how often something is missing")
    p.add_argument("--long", type=float, default=2.5, help="in half of the questions up to so many times as many places")
    p.add_argument("--out", default="runs/scout-made")
    args = p.parse_args()
    import torch
    from quote import around, guess
    rng, out = random.Random(0), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    real = [x for d in args.like.split(",") for x in map(json.loads, (Path(d) / "see.jsonl").read_text().splitlines())]
    used, steps = {x["q"] for x in real}, lambda x: len(x["right"])
    sizes, lacks = {}, {}
    for x in real:
        k = x["whose"] == "put together", min(4, max(2, steps(x)))
        sizes.setdefault(k, []).append(len(x["finds"]))
        lacks.setdefault(k, []).append(1 - x["found"])
    z, more = torch.load("runs/converse-3/chains.pt", weights_only=False), torch.load("runs/people-more/chains.pt", weights_only=False)["practice"]
    pool, half = {n: [c for c in z["practice"] if len(c["turns"]) == n and c["q"] not in used] for n in (2, 3, 4)}, args.many // 2
    some = []
    for n, share in ((4, 1 / 6), (3, 1 / 3), (2, 1 / 2)):   # (as in the tests; those with four steps are few, so they come several times, each time with other wrong places around)
        want = round(half * share)
        turns = [c for _ in range(4 if n == 4 else 1) for c in rng.sample(pool[n], len(pool[n]))][:want]
        some += [(c, True) for c in turns]
    some += [(c, True) for c in rng.sample([c for c in pool[2] if c["q"] not in {d["q"] for d, _ in some}], half - len(some))]
    some += [(c, False) for c in rng.sample([c for c in more if c["q"] not in used], half)]
    rng.shuffle(some)
    rows = []
    for c, mine in some:
        text = (lambda t: z["texts"][t]) if mine else (lambda t: t)
        there = [(text(t["text"] if mine else t["passage"]), t["a"]) for t in c["turns"]]
        right = [t for t, _ in there]
        folder = list(dict.fromkeys(right + [text(w) for t in c["turns"] for w in t["wrong"]]))
        wrong, k = [t for t in folder if t not in right], (mine, min(4, max(2, len(right))))
        gone = {i for i in range(len(there)) if rng.random() < sum(lacks[k]) / len(lacks[k])}   # (as large a share of the steps as is missing in real finds)
        many = rng.choice(sizes[k]) * (rng.uniform(1, args.long) if rng.random() < 0.5 else 1)
        others = rng.sample(wrong, min(len(wrong), max(len(gone), round(many) - len(there) + len(gone))))
        places = [[around(t, [a], 2), [a]] for i, (t, a) in enumerate(there) if i not in gone]
        rest = [[around(t, [a], 2), [a]] for t in others for a in [guess(t, rng)]]
        if rng.random() < 0.5:   # (half of them in chance order, in the others the way comes first, as our small ones bring it)
            places = rng.sample(places + rest, len(places + rest))
        else:
            places += rest
        rows.append({"q": c["q"], "gold": c["gold"], "whose": "put together" if mine else "people", "steps": len(right), "folder": rng.sample(folder, len(folder)), "right": right, "finds": places, "found": 1 - len(gone) / len(there)})
    assert not {x["q"] for x in rows} & used
    (out / "see.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    words = sorted(sum(len(t.split()) for t, _ in x["finds"]) for x in rows)
    (out / "config.json").write_text(json.dumps({"config": vars(args), "questions": len(rows), "different": len({x["q"] for x in rows}), "kinds": {f"{w}, {n} steps": m for (w, n), m in sorted(Counter((x["whose"], x["steps"]) for x in rows).items())}, "everything found": sum(x["found"] == 1 for x in rows) / len(rows), "words": [words[len(words) * k // 10] for k in (1, 5, 9)]}, indent=1))
    print((out / "config.json").read_text())


if __name__ == "__main__":
    main()
