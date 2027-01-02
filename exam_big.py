"""The exams of the really big one: does what was written down beforehand hold (NOTEBOOK.md, 1 and 2 January)? The rules stand here, the answers come from scout.py and steps.py.

    python3 -I exam_big.py                 # 9 to 12: what SmolLM2 has found, the whole folder, its own search (every second of the 1,200 new questions); and 23: the whole folder without the two handicaps that we had given it
    python3 -I exam_big.py --lone          # 22: who has gone through the folder for it, SmolLM2 and the small Qwen together or the small Qwen by itself
    python3 -I exam_big.py --library       # 13 to 16: the same among all passages that there are (every fourth of them)
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load(folder, name, every):
    """What it has said to every question, as far as it was asked: right, half right, pieces, seconds."""
    from real import grade
    rows = [json.loads(x) for x in (Path(folder) / "see.jsonl").read_text().splitlines()][::every]
    if name == "small":
        return rows, np.array([[*grade(x["two small ones"], x["gold"])[:2], 0, 0] for x in rows], float)
    said = [json.loads(x) for x in (Path(folder) / f"said{f'-every{every}' * (every > 1)}-{name}.jsonl").read_text().splitlines()]
    assert len(said) == len(rows) and all(x["q"] == y["q"] for x, y in zip(rows, said))
    return rows, np.array([[*grade(y["answer"], x["gold"])[:2], y["pieces"], y["seconds"]] for x, y in zip(rows, said)], float)


def sets(run, every):
    """Which questions belong together (ranges.py), both kinds one behind the other."""
    import torch
    from ranges import groups
    out = []
    for n, r in enumerate(run):
        ch = torch.load(Path("runs") / r / "chains.pt", weights_only=False)["test"]
        out.append((np.asarray(groups(ch)) + 10 ** 6 * n)[::every])
    return out


def main():
    from ranges import spread
    library, lone = "--library" in sys.argv, "--lone" in sys.argv
    every, runs = (4 if library else 2), ("converse-fresh", "converse-fresh-other")
    g = sets(runs, every)
    # (who: folders for both kinds, name of the answers, every)
    it = "runs/scout-fresh-library" if library else "runs/scout-fresh"
    e = 2   # (in the library the folders themselves hold every second question only)
    who = {"finds": ("what SmolLM2 has found", it, "7B-shots-finds", e), "all": ("the twenty best passages of one search" if library else "the whole folder", it, "7B-shots-all", e), "seen": ("it searches itself, then reads all it has seen", it, "7B-shots-seen", e), "small": ("the two small ones by themselves", it, "small", e)}
    fair = not library and all((Path(it + s) / "said-every2-7B-long-shots-mixed.jsonl").exists() for s in ("", "-other"))
    if fair:
        who["mixed"] = ("the whole folder in chance order, with examples of its own kind", it, "7B-long-shots-mixed", e)
    if library:
        who["ranked"] = ("the ranker's five of a hundred", it, "7B-shots-ranked-5", e)
    if lone:
        who = {k: who[k] for k in ("finds", "all", "mixed", "small") if k in who} | {"lone": ("what the lone small Qwen has found", "runs/scout-lone", "7B-shots-finds", 1), "alone": ("the lone small Qwen by itself", "runs/scout-lone", "small", 1)}
    R, qs = {}, None
    for k, (_, folder, name, n) in who.items():
        got = [load(folder + s, name, n) for s in ("", "-other")]
        R[k] = [v for _, v in got]
        assert qs in (None, [x["q"] for rows, _ in got for x in rows]), k
        qs = [x["q"] for rows, _ in got for x in rows]
        assert [len(v) for v in R[k]] == [len(x) for x in g], (k, [len(v) for v in R[k]], [len(x) for x in g])
    # what its own search goes through: every round, and then everything once more
    went = []
    if "seen" in who:
        for s, v in zip(("", "-other"), R["seen"]):
            rounds = [json.loads(x) for x in (Path(it + s) / f"said-every{e}-7B-steps-itself.jsonl").read_text().splitlines()]
            went.append(np.array([x["pieces"] for x in rounds], float) + v[:, 2])
    # every question by its number only: who was right, how much was read, and which questions belong together (so that anybody can count again without the questions themselves)
    out = Path(it) / ("exam-lone.json" if lone else "exam.json")
    out.write_text(json.dumps({"who": {k: v[0] for k, v in who.items()}, "groups": [x.tolist() for x in g], **{k: [{"right": x[:, 0].astype(int).tolist(), "half": x[:, 1].round(3).tolist(), **({"pieces": x[:, 2].astype(int).tolist(), "seconds": x[:, 3].round(2).tolist()} if x[:, 2].any() else {})} for x in v] for k, v in R.items()}}))
    say = lambda d: "%+.1f (%.1f to %.1f)" % tuple(d)
    G, every_ = np.concatenate(g), {k: np.concatenate(v) for k, v in R.items()}
    for k, (name, *_) in sorted(who.items(), key=lambda v: -every_[v[0]][:, 0].mean()):
        a = R[k]
        print(f"| {name} | " + " | ".join(f"{100 * v[:, 0].mean():.1f} ({100 * v[:, 1].mean():.1f})" for v in (*a, every_[k])) + (" | " + ", ".join(f"{v[:, 2].mean():,.0f}" for v in a) + " | " + ", ".join(f"{v[:, 3].mean():.1f}" for v in a) if k not in ("small", "alone") else " | | ") + " |")
    for k, (name, *_) in who.items():
        if k != "finds":
            d = every_["finds"] - every_[k]
            print(f"finds minus {name}: " + "; ".join(f"{w} {say(spread(d[:, c], G))} (" + ", ".join(say(spread(R['finds'][i][:, c] - R[k][i][:, c], g[i])) for i in (0, 1)) + ")" for c, w in ((0, "right"), (1, "half"))))
    gap = lambda k: spread(every_["finds"][:, 0] - every_[k][:, 0], G)
    ok = lambda n, yes, what: print(f"{n}. {'holds' if yes else 'DOES NOT HOLD'}: {what}")
    if lone:
        d = gap("lone")
        return ok(22, d[1] <= 0 <= d[2], f"no difference that could be told from chance: {say(d)}")
    part = every_["finds"][:, 2].mean() / every_["all"][:, 2].mean(), every_["finds"][:, 2].mean() / np.concatenate(went).mean()
    first = 13 if library else 9
    ok(first, gap("all")[1] > 0, f"ahead of {who['all'][0]}: {say(gap('all'))}")
    if library:
        ok(14, gap("ranked")[1] > 0, f"ahead of the ranker's five: {say(gap('ranked'))}")
    ok(15 if library else 10, gap("seen")[0] >= -3, f"not below -3 against its own search: {say(gap('seen'))}")
    ok(16 if library else 11, part[0] <= 1 / 4 and part[1] <= 1 / 3, f"pieces: {part[0]:.1%} of {who['all'][0]}, {part[1]:.1%} of what its own search goes through ({', '.join(f'{x.mean():,.0f}' for x in went)})")
    if fair:
        both = spread(every_["mixed"][:, 0] - every_["all"][:, 0], G)
        ok(23, gap("mixed")[1] > 0, f"ahead of the whole folder without the two handicaps: {say(gap('mixed'))}; what these had cost it: {say(both)}")
    if not library:
        ok(12, -gap("small")[0] >= -3, f"the two small ones against the big one with the finds: {say([-x for x in (gap('small')[0], gap('small')[2], gap('small')[1])])}")


if __name__ == "__main__":
    main()
