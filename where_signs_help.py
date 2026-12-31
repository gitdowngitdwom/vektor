"""Where do the signs help when both know the question: in finding the passage, or in understanding what is wanted? From what threads.py has written down about every step; no model is needed.

  people's questions   600 of HotpotQA (other_talks.py). The answer to the whole question is known, those of the steps are not. Has it read the passage with the answer in its last step, does it take its answer from there, is it right? And where both ways
                       had that passage in front of them? This is where the second question came up: when a number is wanted (a year, a date, a height), does it say one?
  MuSiQue              600 questions that had no part in finding that. Here the right answer of the first step is known, too: where both ways have read the right passage, who gives the right answer? And does it say a number when one is wanted?

Ranges draw whole groups of questions again (ranges.py).

    python3 -I where_signs_help.py --out runs/where-signs-help
"""
import argparse, json, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranges import groups, spread

BOTH, WORDS, ENGLISH = "names-and-signs", "words", "a-sentence"   # (as the files are called)
PEOPLE = {"it knows the question: words and signs": ("threads-knows-other-names-and-signs", BOTH), "it knows the question: words": ("threads-knows-other-words", WORDS), "it knows the question: an English sentence": ("threads-knows-other-a-sentence", ENGLISH),
          "words and signs": ("threads-other-names-and-signs", BOTH), "words": ("threads-other-words", WORDS), "an English sentence": ("threads-other-a-sentence", ENGLISH),
          "it knows the question and the step: words and signs": ("threads-step-other-names-and-signs", BOTH), "it knows the question and the step: words": ("threads-step-other-words", WORDS), "it knows the question and the step: an English sentence": ("threads-step-other-a-sentence", ENGLISH),
          "it knows the question, and at the last step it hears it again: words and signs": ("threads-knows-other-last-names-and-signs", BOTH), "it knows the question, and at the last step it hears it again: words": ("threads-knows-other-last-words", WORDS)}
JOINED = {"it knows the question: words and signs": ("threads-knows-names-and-signs", BOTH), "it knows the question: words": ("threads-knows-words", WORDS), "it knows the question: an English sentence": ("threads-knows-a-sentence", ENGLISH),
          "words and signs": ("threads-signs", BOTH), "words": ("threads-words", WORDS), "an English sentence": ("threads-plan", ENGLISH),
          "it knows the question and the step: words and signs": ("threads-step-names-and-signs", BOTH), "it knows the question and the step: words": ("threads-step-words", WORDS), "it knows the question and the step: an English sentence": ("threads-step-a-sentence", ENGLISH),
          "it knows the question, and at the last step it hears it again: words and signs": ("threads-knows-last-names-and-signs", BOTH), "it knows the question, and at the last step it hears it again: words": ("threads-knows-last-words", WORDS)}
PAIRS = (("it knows the question: words and signs", "it knows the question: words"), ("it knows the question: words and signs", "it knows the question: an English sentence"), ("words and signs", "words"), ("words and signs", "an English sentence"),
         ("it knows the question and the step: words and signs", "it knows the question and the step: words"), ("it knows the question and the step: words and signs", "it knows the question and the step: an English sentence"),
         ("it knows the question, and at the last step it hears it again: words and signs", "it knows the question, and at the last step it hears it again: words"), ("it knows the question: words and signs", "it knows the question, and at the last step it hears it again: words"))
number = lambda t: bool(re.search(r"\d", t))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/where-signs-help")
    p.add_argument("--runs", default="runs")
    args = p.parse_args()
    import torch
    from real import grade, norm
    out, runs, res = Path(args.out), Path(args.runs), {}
    stands = lambda a, t: f" {norm(a)} " in f" {norm(t)} "

    def said(some, chains):
        """{way: what it did for every question}, of the runs that are there."""
        got = {}
        for name, (run, way) in some.items():
            f = runs / run / f"test-{way}-a-plan-1.jsonl"
            if f.exists():
                got[name] = [json.loads(x) for x in open(f)]
                assert [x["q"] for x in got[name]] == [c["q"] for c in chains], f
        return got

    def compare(what, a, b, some, group, among=None):
        """The difference between two ways in points with its range, over the questions of among."""
        m = np.ones(len(group), bool) if among is None else among
        d = spread(some[a][m] - some[b][m], group[m])
        print(f"      {what} (n={m.sum()}): {some[a][m].mean():.1%} and {some[b][m].mean():.1%}: {d[0]:+.1f} ({d[1]:.1f} to {d[2]:.1f})")
        return {"questions": int(m.sum()), "shares": [float(some[a][m].mean()), float(some[b][m].mean())], "difference": d}
    for name, run, some in (("people's questions", "converse-other", PEOPLE), ("MuSiQue", "converse-3", JOINED)):
        z = torch.load(runs / run / "chains.pt")
        C, texts, group = z["test"], z["library"], groups(z["test"])
        L = said(some, C)
        first = name == "MuSiQue"   # (the step that is looked at: the first one, or the last one)
        due = [c["turns"][0]["text"] if first else next((t["text"] for t in c["turns"][::-1] if any(stands(a, texts[t["text"]]) for a in c["gold"])), None) for c in C]
        gold, wanted = [[c["turns"][0]["a"]] if first else c["gold"] for c in C], np.array([number(c["gold"][0]) for c in C])
        step = {w: [(x["log"][0 if first else -1] if x["log"] else {"tried": [], "passage": None, "answer": ""}) for x in v] for w, v in L.items()}
        has = {w: np.array([d is not None and d in s["tried"] for s, d in zip(v, due)], float) for w, v in step.items()}
        takes = {w: np.array([d is not None and d == s["passage"] for s, d in zip(v, due)], float) for w, v in step.items()}
        right = {w: np.array([grade(s["answer"] if first else x["answer"], g)[0] for s, x, g in zip(step[w], L[w], gold)], float) for w in L}
        whole = {w: np.array([x["right"] for x in v], float) for w, v in L.items()}
        says = {w: np.array([number(x["answer"]) for x in v], float) for w, v in L.items()}
        print(f"\n{name}: {len(C)} questions, {len(set(group.tolist()))} groups, {'the first' if first else 'the last'} step; a number is wanted in {wanted.sum()}")
        for w in L:
            print(f"   {w:46s} right at the end {whole[w].mean():.1%}; has read the passage that it needs {has[w].mean():.1%}, takes its answer from there {takes[w].mean():.1%}; says a number when one is wanted {says[w][wanted].mean():.1%}, and when none is {says[w][~wanted].mean():.1%}")
        res[name] = {"ways": {w: {"right at the end": float(whole[w].mean()), "has read the passage": float(has[w].mean()), "takes its answer from there": float(takes[w].mean()), "says a number when one is wanted": float(says[w][wanted].mean()), "says a number when none is": float(says[w][~wanted].mean()),
                                  "right when a number is wanted": float(whole[w][wanted].mean()), "right when none is": float(whole[w][~wanted].mean())} for w in L}, "pairs": {}}
        for a, b in PAIRS:
            if a in L and b in L:
                print(f"   {a} - {b}")
                same = (has[a] == 1) & (has[b] == 1)
                res[name]["pairs"][f"{a} - {b}"] = {"right at the end": compare("right at the end", a, b, whole, group), "finds the passage": compare("has read the passage that it needs", a, b, has, group), "the step is right where both have read it": compare("the step is right where both have read it", a, b, right, group, same),
                                                    "says a number when one is wanted": compare("says a number when one is wanted", a, b, says, group, wanted), "right when a number is wanted": compare("right at the end when a number is wanted", a, b, whole, group, wanted), "right when none is": compare("right at the end when none is", a, b, whole, group, ~wanted)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
