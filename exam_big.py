"""The exams of the really big one: does what was written down beforehand hold (NOTEBOOK.md, 1 and 2 January)? The rules stand here, the answers come from scout.py and steps.py.

    python3 -I exam_big.py                 # 9 to 12: what SmolLM2 has found, the whole folder, its own search (every second of the 1,200 new questions); and 23: the whole folder without the two handicaps that we had given it
    python3 -I exam_big.py --lone          # 22: who has gone through the folder for it, SmolLM2 and the small Qwen together or the small Qwen by itself
    python3 -I exam_big.py --library       # 13 to 16: the same among all passages that there are (every fourth of them)
    python3 -I exam_big.py --memory        # 26 to 29: it reads nothing, it takes over SmolLM2's memory (big_memory.py; every fourth)
    python3 -I exam_big.py --spelled       # 33: and SmolLM2, who has the text, sees to the spelling
    python3 -I exam_big.py --second        # 35 and 36: after the second practice, on 300 questions that no memory has answered before
    python3 -I exam_big.py --eye           # 30 to 32: SmolLM2's memory of the whole folder
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
LEAST = 6   # big_memory.py --spelled: the spelled answer counts if it is at most so much less likely (in logs) than the free one. Found on other questions (2 January, 17:20), before the exam


def load(folder, name, every):
    """What it has said to every question, as far as it was asked: right, half right, pieces, seconds."""
    from real import grade
    rows = [json.loads(x) for x in (Path(folder) / "see.jsonl").read_text().splitlines()][::every]
    if name == "small":
        return rows, np.array([[*grade(x["two small ones"], x["gold"])[:2], 0, 0] for x in rows], float)
    said = [json.loads(x) for x in (Path(folder) / f"said{f'-every{every}' * (every > 1)}-{name}.jsonl").read_text().splitlines()]
    assert len(said) == len(rows) and all(x["q"] == y["q"] for x, y in zip(rows, said))
    return rows, np.array([[*grade(y["answer"], x["gold"])[:2], y["pieces"], y["seconds"]] for x, y in zip(rows, said)], float)


def sets(run, every, first=0):
    """Which questions belong together (ranges.py), both kinds one behind the other."""
    import torch
    from ranges import groups
    out = []
    for n, r in enumerate(run):
        ch = torch.load(Path("runs") / r / "chains.pt", weights_only=False)["test"]
        out.append((np.asarray(groups(ch)) + 10 ** 6 * n)[first::every])
    return out


def memory(maps="practised", name="memory"):
    """The big one that never reads: the 404 questions of December, and every fourth question of the exam."""
    from argparse import Namespace
    from big_memory import texts_of
    from ranges import spread
    say, out = lambda d: "%+.1f (%.1f to %.1f)" % tuple(d), Path("runs/big-memory")
    ok = lambda n, yes, what: print(f"{n}. {'holds' if yes else 'DOES NOT HOLD'}: {what}")
    fits = [v for v, _ in json.loads((out / "fit.json").read_text())["explained"]]
    asked = {w: v for f in ("closed", maps) for w, v in ((f"{w} ({f})" if w in ("memory", "other") else w, v) for w, v in json.loads((out / f"asked-{f}.json").read_text())["each"].items())}
    same = np.array([i for i, e in enumerate(texts_of(Namespace(test=96, per=5, watch=24))[2]) for _ in e["qs"]])   # questions about one text belong together
    right = {w: np.array([x["right"] for x in v], float) for w, v in asked.items()}
    took = {w: np.median([x["seconds to take in"] for x in v]) for w, v in asked.items()}
    for w, v in right.items():
        print(f"| {w} | {100 * v.mean():.1f} | {100 * np.mean([x['f1'] for x in asked[w]]):.1f} | {took[w]:.2f} s |")
    last = right[f"memory ({maps})"]
    ok(26, np.mean(fits) >= 0.7 and right["memory (closed)"].mean() >= 2 * right["nothing"].mean(), f"in closed form {np.mean(fits):.1%} explained; right {right['memory (closed)'].mean():.1%}, with nothing {right['nothing'].mean():.1%}")
    d = spread(last - right["text"], same)
    ok(27, last.mean() >= 0.65 and d[0] <= -10, f"after the practice {last.mean():.1%}, against the text {say(d)}")
    ok(28, took[f"memory ({maps})"] <= took["text"] / 5, f"{1000 * took[f'memory ({maps})']:.0f} ms against {1000 * took['text']:.0f} ms of reading: {took[f'memory ({maps})'] / took['text']:.0%}")
    g, R = sets(("converse-fresh", "converse-fresh-other"), 4), {}
    for k, n in (("what was found, as text", "7B-memory-text"), ("SmolLM2's memory of it", f"7B-memory-{name}")):
        R[k] = [load("runs/scout-fresh" + s, n, 4)[1] for s in ("", "-other")]
    for k, n in (("for comparison: as text, with six worked examples", "7B-shots-finds"), ("for comparison: the whole folder, with six worked examples", "7B-shots-all")):
        R[k] = [load("runs/scout-fresh" + s, n, 2)[1][::2] for s in ("", "-other")]
    for k, v in R.items():
        print(f"| {k} | " + " | ".join(f"{100 * x[:, 0].mean():.1f} ({100 * x[:, 1].mean():.1f})" for x in (*v, np.concatenate(v))) + " | " + ", ".join(f"{x[:, 3].mean():.2f}" for x in v) + " |")
    (text, mine, *rest), G = [np.concatenate(v) for v in R.values()], np.concatenate(g)
    d = spread(mine[:, 0] - text[:, 0], G)
    ok(29, d[0] >= -10 and mine[:, 3].mean() < text[:, 3].mean() / 2, f"memory against text {say(d)}; {mine[:, 3].mean():.2f} against {text[:, 3].mean():.2f} s")
    print(f"memory against the whole folder (six worked examples): {say(spread(mine[:, 0] - rest[1][:, 0], G))}")
    (Path("runs/big-memory") / "exam.json").write_text(json.dumps({"groups": [x.tolist() for x in g], **{k: [{"right": x[:, 0].astype(int).tolist(), "half": x[:, 1].round(3).tolist(), "seconds": x[:, 3].round(2).tolist()} for x in v] for k, v in R.items()}}))


def spelled_by(y, least):
    """The answer in the words of the text, if it is not much less likely than what the big one says freely; otherwise what it says freely."""
    return y["spelled"] if y["spelled"] and y["sure"] >= y["free"] - least else y["answer"]


def spelled(name="spelled", first=0, least=LEAST, ways=("text", "memory"), base="runs/scout-fresh"):
    """33: SmolLM2 sees to the spelling (big_memory.py --spelled). From where on the spelled answer counts was found on other questions. (first: 2 for the quarter of the exam that no memory has seen before)"""
    from real import grade
    from ranges import spread
    say = lambda d: "%+.1f (%.1f to %.1f)" % tuple(d)
    part = f"every4{f'-from{first}' * (first > 0)}"
    g, R = sets(("converse-fresh", "converse-fresh-other"), 4, first), {}
    for w in ways:
        for kind in ("free", "spelled"):
            R[w, kind] = []
            for s in ("", "-other"):
                d = Path(base + s)
                rows = [json.loads(x) for x in (d / "see.jsonl").read_text().splitlines()][first::4]
                said = [json.loads(x) for x in (d / f"said-{part}-7B-{name}-{w}.jsonl").read_text().splitlines()]
                assert all(x["q"] == y["q"] for x, y in zip(rows, said)) and len(rows) == len(said)
                R[w, kind].append(np.array([grade(y["answer"] if kind == "free" else spelled_by(y, least), x["gold"])[:2] for x, y in zip(rows, said)], float))
    R["whole folder, six worked examples", "free"] = [load(base + s, "7B-shots-all", 2)[1][first // 2::2, :2] for s in ("", "-other")]
    R["what was found as text, six worked examples", "free"] = [load(base + s, "7B-shots-finds", 2)[1][first // 2::2, :2] for s in ("", "-other")]
    for (w, kind), v in R.items():
        print(f"| {w}, {kind} | " + " | ".join(f"{100 * x[:, 0].mean():.1f} ({100 * x[:, 1].mean():.1f})" for x in (*v, np.concatenate(v))) + " |")
    G, E = np.concatenate(g), {k: np.concatenate(v) for k, v in R.items()}
    d = lambda a, b, c=0: spread(E[a][:, c] - E[b][:, c], G)
    mine = d(("memory", "spelled"), ("memory", "free"))
    if "text" in ways:
        text = d(("text", "spelled"), ("text", "free"))
        print(f"33. {'holds' if mine[0] >= 2 and text[0] < mine[0] else 'DOES NOT HOLD'}: the memory gains {say(mine)}, the text {say(text)}")
    else:
        print(f"the memory gains {say(mine)} by spelling")
    for b in R:
        if b != ("memory", "spelled"):
            print(f"spelled from memory against {', '.join(b)}: right {say(d(('memory', 'spelled'), b))}, half right counts half {say(d(('memory', 'spelled'), b, 1))}")
    (Path("runs/big-memory") / f"exam-{name}{f'-from{first}' * (first > 0)}.json").write_text(json.dumps({"least": least, "groups": [x.tolist() for x in g], **{", ".join(k): [{"right": x[:, 0].astype(int).tolist(), "half": x[:, 1].round(3).tolist()} for x in v] for k, v in R.items()}}))


def second(name="own", first=2, rivals="shots"):
    """35 and 36: after the second practice, on 300 questions that no memory has answered before: from the memory of what was found, and from that of the whole folder. The rivals read, with six worked examples in front of them; where they have been asked with the same help for the spelling, they get it, too."""
    from real import grade
    from ranges import spread
    say = lambda d: "%+.1f (%.1f to %.1f)" % tuple(d)
    g, R, secs = sets(("converse-fresh", "converse-fresh-other"), 4, first), {}, {}
    for w, n in (("memory", name), ("folder", name), ("text", rivals), ("all", rivals)):
        for s in ("", "-other"):
            d = Path("runs/scout-fresh" + s)
            rows, f = [json.loads(x) for x in (d / "see.jsonl").read_text().splitlines()][first::4], d / f"said-every4-from{first}-7B-{n}-{w}.jsonl"
            if f.exists():
                said = [json.loads(x) for x in f.read_text().splitlines()]
                assert len(rows) == len(said) and all(x["q"] == y["q"] for x, y in zip(rows, said))
                for kind, a in (("freely", lambda y: y["answer"]), ("only what stands there", lambda y: spelled_by(y, LEAST))):
                    R.setdefault((w, kind), []).append(np.array([grade(a(y), x["gold"])[:2] for x, y in zip(rows, said)], float))
                    secs.setdefault((w, kind), []).append(np.array([y["taken in"] + (y["seconds for it"] if kind != "freely" else y["seconds"] - y["taken in"]) for y in said]))
    for k, n in (("text", "7B-shots-finds"), ("all", "7B-shots-all")):
        v = [load("runs/scout-fresh" + s, n, 2)[1][first // 2::2] for s in ("", "-other")]
        R[k, "as in the exam of this morning"], secs[k, "as in the exam of this morning"] = [x[:, :2] for x in v], [x[:, 3] for x in v]
    names = {"memory": "SmolLM2's memory of what was found", "folder": "SmolLM2's memory of the whole folder, nobody searches", "text": "it reads what was found", "all": "it reads the whole folder"}
    for (w, kind), v in R.items():
        print(f"| {names[w]}, {kind} | " + " | ".join(f"{100 * x[:, 0].mean():.1f} ({100 * x[:, 1].mean():.1f})" for x in (*v, np.concatenate(v))) + f" | {np.concatenate(secs[w, kind]).mean():.2f} |")
    G, E, T = np.concatenate(g), {k: np.concatenate(v) for k, v in R.items()}, {k: float(np.concatenate(v).mean()) for k, v in secs.items()}
    d = lambda a, b, c=0: spread(E[a][:, c] - E[b][:, c], G)
    ok = lambda n, yes, what: print(f"{n}. {'holds' if yes else 'DOES NOT HOLD'}: {what}")
    mine, all_, was = ("memory", "only what stands there"), ("folder", "only what stands there"), "as in the exam of this morning"
    ok(35, d(mine, ("text", was))[0] >= -3, f"from the memory of what was found against reading it {say(d(mine, ('text', was)))}; {T[mine]:.2f} against {T['text', was]:.2f} s")
    ok(36, d(all_, ("all", was))[0] >= -3 and T[all_] < T["all", was] / 2, f"from the memory of the whole folder against reading it {say(d(all_, ('all', was)))}; {T[all_]:.2f} against {T['all', was]:.2f} s")
    for a in (mine, all_):
        for b in E:
            if b != a:
                print(f"  {names[a[0]]}, {a[1]}, against: {names[b[0]]}, {b[1]}: right {say(d(a, b))}, half right counts half {say(d(a, b, 1))}")
    (Path("runs/big-memory-own") / "exam.json").write_text(json.dumps({"least": LEAST, "first": first, "groups": [x.tolist() for x in g], **{", ".join(k): [{"right": x[:, 0].astype(int).tolist(), "half": x[:, 1].round(3).tolist(), "seconds": y.round(2).tolist()} for x, y in zip(v, secs[k])] for k, v in R.items()}}))


def eye(name="memory"):
    """30 to 32: SmolLM2's memory of the whole folder, around what was found (eye), to choose what is read (glance), or nothing else (folder)."""
    from real import grade
    from ranges import spread
    say = lambda d: "%+.1f (%.1f to %.1f)" % tuple(d)
    g, R, missing, all_of, secs = sets(("converse-fresh", "converse-fresh-other"), 4), {}, [], [], {}
    for s in ("", "-other"):
        d = Path("runs/scout-fresh" + s)
        rows = [json.loads(x) for x in (d / "see.jsonl").read_text().splitlines()][::4]
        missing.append(np.array([x["found"] < 1 for x in rows]))
        for w, n in (("text", "memory"), ("memory", "memory"), ("folder", name), ("eye", name), ("glance", name)):
            said = [json.loads(x) for x in (d / f"said-every4-7B-{n}-{w}.jsonl").read_text().splitlines()]
            assert all(x["q"] == y["q"] for x, y in zip(rows, said)) and len(rows) == len(said)
            R.setdefault(w, []).append(np.array([grade(y["answer"], x["gold"])[:2] for x, y in zip(rows, said)], float))
            secs.setdefault(w, []).append(np.array([[y["taken in"], y["seconds"]] for y in said]))
            if "spelled" in said[0]:
                R.setdefault(w + ", spelled", []).append(np.array([grade(spelled_by(y, LEAST), x["gold"])[:2] for x, y in zip(rows, said)], float))
            if w == "glance":
                top = [set(np.argsort(-np.array(y["looks"]))[:4].tolist()) for y in said]
                all_of.append(np.array([all(i in t for i, r in enumerate(y["right ones"]) if r) for y, t in zip(said, top)], float))
    for w, v in R.items():
        print(f"| {w} | " + " | ".join(f"{100 * x[:, 0].mean():.1f} ({100 * x[:, 1].mean():.1f})" for x in (*v, np.concatenate(v))) + (f" | {np.concatenate(secs[w])[:, 1].mean():.2f} |" if w in secs else " | |"))
    G, E, M = np.concatenate(g), {k: np.concatenate(v)[:, 0] for k, v in R.items()}, np.concatenate(missing)
    d, less = spread(E["eye"] - E["text"], G), spread((E["eye"] - E["text"])[M], G[M])
    ok = lambda n, yes, what: print(f"{n}. {'holds' if yes else 'DOES NOT HOLD'}: {what}")
    ok(30, d[0] >= -2 and less[0] > 0, f"eye against the finds alone {say(d)}; where something is missing among them ({M.sum()} questions) {say(less)}")
    ok(31, all_of[0].mean() >= 0.5 and all_of[1].mean() >= 0.75, f"all right texts among its four: {all_of[0].mean():.1%} put together, {all_of[1].mean():.1%} people's (our two small ones find them step by step in {1 - missing[0].mean():.1%} and {1 - missing[1].mean():.1%})")
    d = spread(E["folder"] - E["memory"], G)
    ok(32, d[0] <= -5, f"memory of the whole folder against memory of the finds {say(d)}")
    print(f"glance against the finds {say(spread(E['glance'] - E['text'], G))}")
    (Path("runs/big-memory") / f"exam-eye{'-' * (name != 'memory')}{name * (name != 'memory')}.json").write_text(json.dumps({"groups": [x.tolist() for x in g], "all right texts among its four": [x.astype(int).tolist() for x in all_of], "something is missing": [x.astype(int).tolist() for x in missing], **{k: [{"right": x[:, 0].astype(int).tolist(), "half": x[:, 1].round(3).tolist()} for x in v] for k, v in R.items()}}))


def main():
    from ranges import spread
    if "--memory" in sys.argv:
        return memory()
    if "--spelled" in sys.argv:   # --spelled NAME FIRST WAYS
        more = sys.argv[sys.argv.index("--spelled") + 1:]
        return spelled(*more[:1], *(int(x) for x in more[1:2]), **({"ways": more[2].split(",")} if more[2:] else {}))
    if "--second" in sys.argv:
        return second(*sys.argv[sys.argv.index("--second") + 1:][:1])
    if "--eye" in sys.argv:
        return eye(sys.argv[sys.argv.index("--eye") + 1] if len(sys.argv) > sys.argv.index("--eye") + 1 else "memory")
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
