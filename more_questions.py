"""More questions for the test of whole conversations. converse.py --gather had drawn 600 of the 2,417 questions of MuSiQue's dev set, 200 of two, of three and of four steps. Many of them share a step, only 232 groups are independent (ranges.py), and that
is too few for small differences. Here are the 1,817 others. Nobody has practised on them and no test has used them. (sure.py has learned from single steps of some, for a question that is not asked here.) They look for their answers among the same
21,100 passages, so asker, knower and places stay as they are.

    python3 -I more_questions.py --out runs/converse-more
    python3 -I threads.py --out runs/threads-more-names-and-signs --run runs/converse-more --speaks runs/one-look --sure runs/threads-signs --with-words --modes plan --width 1 --ways "names and signs"
    python3 -I ranges.py --questions runs/converse-more runs/threads-more-names-and-signs runs/threads-more-a-sentence
"""
import argparse, json, os, re, sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import ASKING, plain


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/converse-3", help="the asker, the knower, and the 600 questions of the test so far")
    args = p.parse_args()
    import torch
    from ranges import groups
    out, run, key = Path(args.out), Path(args.run), lambda p: f"{p['title']}: {p['paragraph_text']}"
    out.mkdir(parents=True, exist_ok=True)
    z, rows = torch.load(run / "chains.pt"), [json.loads(x) for x in open("data/musique/musique_ans_v1.0_dev.jsonl")]
    library = list(dict.fromkeys(key(p) for r in rows for p in r["paragraphs"]))
    if library != z["library"]:
        raise SystemExit("these are not the passages of the test")
    at, many, often = {t: i for i, t in enumerate(library)}, len(z["texts"]), Counter(w for t in z["texts"] for w in set(plain(t)))

    def chain(r):   # (as in converse.py --gather)
        known, turns, q = [], [], r["question"]
        for d in r["question_decomposition"]:
            ask, p = d["question"], r["paragraphs"][d["paragraph_support_idx"]]
            for j, a in enumerate(known, 1):
                ask = ask.replace(f"#{j}", a)
            ask = re.sub(r"\s*>>\s*", ": ", ask).strip()
            here, there = set(plain(" ".join([q, *known]))), set(plain(key(p)))
            words = [w for w in dict.fromkeys(plain(ask)) if w in here and (often[w] < 0.1 * many or w in ASKING)]
            turns.append({"known": known[:], "ask": ask, "text": at[key(p)], "a": d["answer"].strip(), "words": words, "names": [w for w in words if w in there and often[w] < 0.01 * many], "wrong": [at[key(o)] for o in r["paragraphs"] if not o["is_supporting"]]})
            known.append(d["answer"].strip(" ."))
        return {"q": q, "gold": [r["answer"], *r["answer_aliases"]], "turns": turns, "known": known}
    everything, old = [chain(r) for r in rows], {c["q"] for c in z["test"]}
    if any(c not in [e for e in everything if e["q"] == c["q"]] for c in z["test"]):   # (two of them are asked twice, about other passages)
        raise SystemExit("the questions of the test come out differently")
    test = [c for c in everything if c["q"] not in old]
    torch.save({"texts": [], "library": library, "practice": [], "watched": [], "test": test}, out / "chains.pt")
    for f in ("asker.pt", "knower.pt", "places.pt", "results.json"):
        if not (out / f).exists():
            os.symlink(os.path.relpath((run / f).resolve(), out.resolve()), out / f)
    practised = {z["texts"][t["text"]] for c in z["practice"] for t in c["turns"]}
    turns, both = [t for c in test for t in c["turns"]], groups(z["test"] + test)
    print(f"{len(test)} questions ({', '.join(f'{sum(len(c['turns']) == n for c in test)} of {n} steps' for n in (2, 3, 4))}), {len(set(groups(test).tolist()))} groups that share no step; with the 600 of the test {len(both)} questions in {len(set(both.tolist()))} groups; "
          f"{np.mean([library[t['text']] in practised for t in turns]):.1%} of the {len(turns)} steps need a passage that practice needed, too\ndone", flush=True)


if __name__ == "__main__":
    main()
