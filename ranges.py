"""How sure are the differences over whole conversations? The 600 questions of MuSiQue are not independent: they were put together from single questions, and many share a step. "Who won the Indy car race in Phoenix?" ends several of them.
Whoever gets that step right gets all of them right. So questions that share a step (the same passage gives the same answer) belong together, which leaves 232 groups, and a range has to resample whole groups, not single questions.
Until the evening of 30 December 2026 our ranges for this test resampled single questions and were too narrow.

    python3 -I ranges.py                                                                  # every difference of whole plans that the paper names
    python3 -I ranges.py runs/threads-signs runs/threads-plan                             # one run against another (threads.py, solo.py)
    python3 -I ranges.py "runs/threads-plan:a sentence" "runs/threads-plan:words"         # with several ways in one run
    python3 -I ranges.py --half runs/threads-points runs/threads-alone-five               # what is half right counts half
    python3 -I ranges.py --questions runs/converse-more runs/threads-more-names-and-signs runs/threads-more-a-sentence      # the 1,817 further questions (more_questions.py)
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def groups(chains):
    """For every question the number of its group: questions that share a step, directly or through others, are in the same one."""
    from real import norm
    up, seen = list(range(len(chains))), {}

    def top(i):
        while up[i] != i:
            i = up[i]
        return i
    for i, c in enumerate(chains):
        for k in ((t["text"], norm(t["a"])) for t in c["turns"]):
            if k in seen:
                up[top(i)] = top(seen[k])
            seen.setdefault(k, i)
    return np.array([top(i) for i in range(len(chains))])


def spread(x, group, rounds=20000):
    """The mean difference in points, and its range (95%), with whole groups drawn again and again."""
    _, k = np.unique(group, return_inverse=True)
    total, many = np.bincount(k, x), np.bincount(k)
    pick = np.random.default_rng(0).integers(0, len(many), (rounds, len(many)))
    v = total[pick].sum(1) / many[pick].sum(1)
    return tuple(100 * float(q) for q in (x.mean(), *np.quantile(v, (0.025, 0.975))))


HALF = False   # (--half: an answer that is half right counts half, F1 with the best of the accepted ones, as is usual for MuSiQue and HotpotQA; from what the tests have stored)


def half(run):
    from real import grade
    f = [f for f in Path(run).glob("test-*-1.jsonl")] or [f for f in Path(run).glob("test-*-4.jsonl")]   # (one thread, or only four: a tree)
    assert len(f) == 1, f"{run}: {len(f)} files of answers"
    return np.array([grade(x["answer"], x["gold"])[1] for x in map(json.loads, f[0].read_text().splitlines())])


def each(run):
    """Right or wrong for every question of the test, from a run of threads.py (one way, or "run:way") or solo.py ("runs/solo:library" among all passages)."""
    if HALF:
        return half(run)
    run, _, way = run.partition(":")
    if Path(run).name.startswith("solo"):
        return np.array(json.loads((Path(run) / f"results{'-library' if way == 'library' else ''}.json").read_text())["each"])
    said = {k: (v["1 threads"] if "1 threads" in v else next(iter(v.values())))["each"] for k, v in json.loads((Path(run) / "results.json").read_text())["test"].items() if v}
    return np.array(said[f"{way}, a plan"] if way else next(iter(said.values())))


PAIRS = [("words and signs - English", "threads-signs", "threads-plan"), ("words and signs - words", "threads-signs", "threads-words"), ("the signs of its own - of another question", "threads-signs", "threads-others"),
         ("words - words and the signs of another question", "threads-words", "threads-others"), ("the signs of its own - signs that say nothing", "threads-signs", "threads-none"), ("the two - Qwen with everything in view", "threads-signs", "solo"),
         ("among all passages: words and signs - English", "threads-library-names-and-signs", "threads-library-a-sentence"), ("among all passages: the two - Qwen looks once", "threads-library-names-and-signs", "solo:library"),
         ("one Qwen by itself - the two", "threads-alone-names-and-signs", "threads-signs"), ("the same with sentences", "threads-alone-a-sentence", "threads-plan"),
         ("one Qwen by itself - the two, among all passages", "threads-alone-library-names-and-signs", "threads-library-names-and-signs"), ("the same with sentences", "threads-alone-library-a-sentence", "threads-library-a-sentence"),
         ("words: SmolLM2 knows the question - does not", "threads-knows-words", "threads-words"), ("words and signs: it knows the question - does not", "threads-knows-names-and-signs", "threads-signs"),
         ("it knows the question: words and signs - words", "threads-knows-names-and-signs", "threads-knows-words"), ("the two know the question - one Qwen by itself", "threads-knows-names-and-signs", "threads-alone-names-and-signs"),
         ("what is due is said - Qwen's own sentences", "threads-due-a-sentence", "threads-plan")]


def main():
    import torch
    global HALF
    said, of = sys.argv[1:], "runs/converse-3"
    if "--half" in said:
        HALF = said.pop(said.index("--half")) is not None
    if said[:1] == ["--questions"]:   # (another test: more_questions.py, other_talks.py)
        of, said = said[1], said[2:]
    g = groups(torch.load(Path(of) / "chains.pt")["test"])
    print(f"{len(g)} questions, {len(set(g.tolist()))} groups that share no step")
    pairs = PAIRS if len(said) < 2 else [(" - ".join(said[:2]), *said[:2])]
    path = lambda r: r if r.startswith("runs/") else f"runs/{r}"
    for name, a, b in pairs:
        if all(Path(path(r).partition(":")[0]).is_dir() for r in (a, b)):
            x = each(path(a)) - each(path(b))
            print(f"{name:58s} {'%+5.1f (%5.1f to %5.1f)' % spread(x, g)}   as if each stood for itself {'(%5.1f to %5.1f)' % spread(x, np.arange(len(x)))[1:]}")


if __name__ == "__main__":
    main()
