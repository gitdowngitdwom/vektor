"""Four trails at once, to look at: page/trails.html filled with real questions. What Qwen sends after its one look (the words that it points at and 40 signs for every step), where SmolLM2 goes with it by itself, how sure it is at every stop, at what Qwen nods at the end, and the answer.

Every so manyth question of the tests, in the order in which they stand there, right or wrong; nobody has chosen them (threads.py --at-end).

    python3 -I trails_page.py --out page/trails-page.html      # a minute
"""
import argparse, gc, json, math, re, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
SETS = [("people", "runs/threads-people-tree-other", "runs/threads-people-alone-four-other", 24), ("put", "runs/threads-people-tree", "runs/threads-people-alone-four", 16)]


def verdict(said, gold):
    """right: one of the accepted answers stands in it, word for word (as everywhere in our tests). nearly: it is a part of one ("Santa Monica", where "Santa Monica, California" is due)."""
    from real import grade, norm
    a = norm(said)
    return "right" if grade(said, gold)[0] else "nearly" if a and a != "nothing" and any(f" {a} " in f" {norm(g)} " for g in gold) else "wrong"


def signs(looks, answerer, knower):
    """The numbers of the signs (each is one of 256 kinds): the 16 that SmolLM2 feels, and the 24 for the place."""
    import torch
    out = []
    for name, state in (("wanted", answerer["signs"]["books"]), ("sought", knower["signs"]["books"])):
        z = torch.stack([g[name] for g in looks]).float()
        z = z.view(len(z), len(state), -1)
        out.append(torch.cdist(z.transpose(0, 1), state.float()).argmin(2).T.tolist())
    return out


def questions(kind, tree, lone, many, cpu):
    import torch
    from converse import NAMES, WAYS, Asker, beside
    from quote import around, titled
    from real import norm
    about = json.loads((here / tree / "config.json").read_text())
    run, rows = here / about["run"], [json.loads(x) for x in next((here / tree).glob("test-*-a-plan-4.jsonl")).read_text().splitlines()]
    z = torch.load(run / "chains.pt", weights_only=False)
    step = len(rows) // many
    at = range(step // 2, len(rows), step)
    some, chains, texts = [rows[i] for i in at], [z["test"][i] for i in at], z["library"]
    f = list((here / lone).glob("test-*-a-plan-4.jsonl"))
    alone = [[json.loads(x) for x in f[0].read_text().splitlines()][i] for i in at] if f else [None] * many
    A = Asker(SimpleNamespace(**{**json.loads((here / "runs/converse/config.json").read_text())["converse"], "cpu": cpu, "ways": ";".join(WAYS)}), torch.load(run / "asker.pt", weights_only=False))
    most = max(len(e) for x in some for e in [[0] * y["steps"] for y in x["ends"]])
    looks = beside(NAMES, A.looks([(x["q"], [f"#{j}" for j in range(1, n + 1)]) for x in some for n in range(most)]), True)
    del A
    gc.collect()
    felt, place = signs(looks, torch.load(here / about["knows"] / "answerer.pt", weights_only=False), torch.load(run / "knower.pt", weights_only=False))
    out = []
    for i, (x, c, y) in enumerate(zip(some, chains, alone)):
        nodes, ends, n = {}, [], 0
        for e in x["ends"]:
            log, way, before = x["tree"][n:n + e["steps"]], [], ()
            n += e["steps"]
            for s in log:
                key = tuple(norm(k) for k in s["known"])
                if key not in nodes:
                    text = texts[s["passage"]] if s["passage"] >= 0 else ""
                    there = around(text, [s["known"][-1]], 2) if text else ""
                    nodes[key] = {"up": nodes[before]["id"] if before else -1, "id": len(nodes), "step": len(key), "a": s["known"][-1], "t": titled(text)[0] or " ".join(text.split()[:6]), "x": titled(there)[1] if there else "", "sure": round(100 * s["sure"]), "nod": round(100 * math.exp(s["nod"][2])) if s["nod"] else 0}
                way.append(nodes[key]["id"])
                before = key
            ends.append({"way": way, "w": e["the plan ends there"] * math.prod(s["with the nod"] for s in log), "own": e["by itself"]})
        whole = sum(e["w"] for e in ends) or 1
        same = lambda e: norm(list(nodes.values())[e["way"][-1]]["a"]) == norm(x["answer"])
        best = max((e for e in ends if same(e)), key=lambda e: e["w"], default=ends[0] if ends else None)
        for e in ends:
            e["w"] = round(100 * e["w"] / whole)
            e["own"] = round(100 * e["own"] / (sum(v["own"] for v in ends) or 1)) if e["own"] > 1 else e["own"]
        long = max((len(e["way"]) for e in ends), default=0)
        gaps = lambda words, k: " ".join(f"#{w}" if w.isdigit() and 0 < int(w) <= k else w for w in words.split())
        out.append({"q": x["q"], "gold": c["gold"][0], "kind": kind, "n": len(c["turns"]), "answer": x["answer"], "right": verdict(x["answer"], c["gold"]), "say": [{"w": gaps(looks[i * most + k]["words"], k), "f": felt[i * most + k], "p": place[i * most + k]} for k in range(long)],
                    "nodes": [{k: v for k, v in s.items() if k != "id"} for s in nodes.values()], "ends": [{"way": e["way"], "w": e["w"]} for e in sorted(ends, key=lambda e: -e["w"])], "best": best["way"] if best else [], "bytes": x["used"][1], **({"lone": [y["answer"], verdict(y["answer"], c["gold"])]} if y else {})})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--sets", default="", help="kind:tree:lone:many, with commas (instead of those above)")
    p.add_argument("--data", default="", help="write only what the page shows (json), or read it from there if it exists")
    p.add_argument("--gpu", action="store_true")
    args = p.parse_args()
    sets = [(k, t, a, int(n)) for k, t, a, n in (x.split(":") for x in args.sets.split(","))] if args.sets else SETS
    if args.data and Path(args.data).exists():
        data = json.loads(Path(args.data).read_text())
    else:
        data = [x for s in sets for x in questions(*s, not args.gpu)]
        if args.data:
            Path(args.data).write_text(json.dumps(data, ensure_ascii=False))
    page = (here / "page/trails.html").read_text() if (here / "page/trails.html").exists() else ""
    safe = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    if page:
        assert page.count("/*DATA*/[]") == 1
        empty = "/*NUMBERS*/{big:[],time:[],right:[],work:[]}"
        assert page.count(empty) == 1
        Path(args.out).write_text(page.replace("/*DATA*/[]", safe).replace(empty, (here / "page/trails.json").read_text().strip()))
    print(f"{len(data)} questions, {np.mean([x['right'] == 'right' for x in data]):.0%} right, {np.mean([x['right'] == 'nearly' for x in data]):.0%} nearly; {np.mean([len(x['nodes']) for x in data]):.1f} stops each; {len(safe) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
