"""Is there anything special about Qwen's thought? What a question changes in SmolLM2 just before it answers (reply.py) can be told from Qwen's state by a straight map. Can it be told as well from the vector that a ready-made search
model gives the same question? And how many questions does such a map need, how many numbers? All in closed form, before any practice: 193 watched questions, the right text in front of SmolLM2.

    python3 -I felt.py --out runs/felt --scan 8,12,16,18,20,22,24,26,28,30     # where a question does its work (fifteen minutes on the CPU)
    python3 -I felt.py --out runs/felt     # forty minutes; what the questions change is kept there
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reply
from reply import ASK, NAME, NOTHING, SIGNS

INTO = [12, 16, 20]


def changes(A, some, texts, into=INTO):
    """The question in English against the name alone: the difference in SmolLM2's state where the message ends, in front of some layers."""
    import torch
    A.ways, n = [NAME, ASK], len(A.enc(f" {NOTHING}")) + 1
    order, told = sorted(range(len(some)), key=lambda i: len(texts[some[i]["end"]])), {l: torch.zeros(len(some), A.model.config.hidden_size) for l in into}
    with torch.no_grad():
        for c in range(0, len(order), 8):
            part = order[c:c + 8]
            A.put = 0, 0, None
            A.packed([(some[i], texts[some[i]["end"]], NOTHING) for i in part], "practice")
            i, j, _ = A.at
            for l in into:
                h = A.kept[l][i[::n], j[::n]].float().view(len(part), 2, -1)
                told[l][part] = h[:, 1] - h[:, 0]
    A.put = None
    return {l: v.half() for l, v in told.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/felt")
    p.add_argument("--reply", default="runs/reply")
    p.add_argument("--scan", default="", help="only this: what a question really changes, put in in front of each of these layers")
    p.add_argument("--sets", default="", help="only this: the map from Qwen's state into these sets of layers, such as 12,16,20;22 or, with other strengths, 22*1.5")
    p.add_argument("--answerer", default="runs/reply-words/answerer.pt", help="SmolLM2 before it has practised with signs")
    args = p.parse_args()
    import torch
    out, t0 = Path(args.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    z, state = torch.load(Path(args.reply) / "questions.pt", weights_only=False), torch.load(args.answerer)
    watch, rest, texts = [x for x in z["practice"] if x["watched"]], [x for x in z["practice"] if not x["watched"]], z["texts"]
    into = [int(l) for l in args.scan.split(",")] if args.scan else INTO
    A = reply.Answerer(SimpleNamespace(who="S", ways=";".join((NAME, SIGNS, ASK)), cpu=True, rank=16, into=",".join(map(str, into))), z, {**state, "signs": None})
    A.model.eval()
    if args.scan:   # where does a question do its work? What it really changes, put in in front of one layer after the other
        true, size, res = changes(A, watch, texts, into), A.model.config.hidden_size, {}
        for l in into:
            A.ways, A.signs = [SIGNS], lambda m, drop=0.0: (m, 0.0)
            A.felt = {k: v for i in into for k, v in ((f"{i}", torch.eye(size) if i == l else torch.zeros(size, size)), (f"{i} always", torch.zeros(size)))}
            right, order = np.zeros(len(watch)), sorted(range(len(watch)), key=lambda i: len(texts[watch[i]["end"]]))
            with torch.no_grad():
                for c in range(0, len(order), 8):
                    part = order[c:c + 8]
                    s, goal, i, _, _ = A.packed([({**watch[j], "mind": true[l][j]}, texts[watch[j]["end"]], watch[j]["gold"][0]) for j in part], "practice")
                    right[part] = torch.zeros(len(part)).index_put_((i,), (s.argmax(1) != goal).float(), accumulate=True).numpy() == 0
            res[l] = float(right.mean())
            print(f"what the question really changes, put in in front of layer {l}: word for word {res[l]:.1%}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
            (out / "scan.json").write_text(json.dumps(res, indent=1))
        print("done", flush=True)
        return
    if args.sets:   # and where should the signs go? The map from Qwen's state, from 2,000 questions, into several sets of layers
        some = [rest[i] for i in torch.randperm(len(rest), generator=torch.Generator().manual_seed(5))[:2000].tolist()]
        every = sorted({int(l) for x in args.sets.split(";") for l in x.split("*")[0].split(",")})
        f, res = out / "changes-more.pt", {}
        old = reply.Answerer(SimpleNamespace(who="S", ways=";".join((NAME, SIGNS, ASK)), cpu=True, rank=16, into=",".join(map(str, every))), z, {**state, "signs": None})
        old.model.eval()
        if not f.exists():
            torch.save(changes(old, some, texts, every), f)
            print(f"what 2,000 questions change in front of the layers {every}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        change, X, W = torch.load(f), torch.stack([x["mind"] for x in some]).float(), torch.stack([x["mind"] for x in watch]).float()
        for x in args.sets.split(";"):
            where, strong = [int(l) for l in x.split("*")[0].split(",")], float(x.split("*")[1]) if "*" in x else 1.0
            begin, felt, _ = reply.straight(X, {f"{l}": change[l].float() for l in where}, 16)
            old.ways, size = [SIGNS], old.model.config.hidden_size
            old.signs = lambda m, drop=0.0: (((m - begin["mean"]) @ begin["axes"]) @ begin["turn"], 0.0)
            old.felt = {k: strong * v for l in every for k, v in ((f"{l}", felt[f"{l}"] if l in where else torch.zeros(64, size)), (f"{l} always", felt[f"{l} always"] if l in where else torch.zeros(size)))}
            right, order = np.zeros(len(watch)), sorted(range(len(watch)), key=lambda i: len(texts[watch[i]["end"]]))
            with torch.no_grad():
                for c in range(0, len(order), 8):
                    part = order[c:c + 8]
                    s, goal, i, _, _ = old.packed([({**watch[j], "mind": W[j]}, texts[watch[j]["end"]], watch[j]["gold"][0]) for j in part], "practice")
                    right[part] = torch.zeros(len(part)).index_put_((i,), (s.argmax(1) != goal).float(), accumulate=True).numpy() == 0
            res[x] = float(right.mean())
            print(f"from Qwen's state into the layers {where}" + (f", {strong} times as strong" if strong != 1 else "") + f": word for word {res[x]:.1%}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
            (out / "sets.json").write_text(json.dumps(res, indent=1))
        print("done", flush=True)
        return
    if not (out / "changes.pt").exists():
        torch.save({"watch": changes(A, watch, texts), "rest": changes(A, rest, texts)}, out / "changes.pt")
    if not (out / "asked-bge.pt").exists():
        from names import embedder
        embed = embedder("bge", torch.device("cpu"))
        torch.save({k: {"question": embed([x["q"] for x in some], True).float(), "named": embed([f"{x['name']} {x['q']}" for x in some], True).float()} for k, some in (("watch", watch), ("rest", rest))}, out / "asked-bge.pt")
    change, bge = torch.load(out / "changes.pt"), torch.load(out / "asked-bge.pt")
    mind, res = {k: torch.stack([x["mind"] for x in some]).float() for k, some in (("watch", watch), ("rest", rest))}, []

    class Plain:   # numbers instead of signs: nothing is rounded here
        def __init__(self, s):
            self.s = s

        def __call__(self, m, drop=0.0):
            return ((m - self.s["mean"]) @ self.s["axes"]) @ self.s["turn"], 0.0

    def look(what, X, n, parts, ridge=3000.0):
        pick = torch.randperm(len(rest), generator=torch.Generator().manual_seed(5))[:n]
        begin, felt, _ = reply.straight(X["rest"][pick], {f"{l}": change["rest"][l][pick].float() for l in INTO}, parts, ridge)
        A.signs, A.felt, A.ways = Plain(begin), felt, [SIGNS]
        v, right = A.signs(X["watch"])[0], np.zeros(len(watch))
        true = {l: change["watch"][l].float() for l in INTO}
        told = {l: 1 - float(((v @ felt[f"{l}"] + felt[f"{l} always"] - true[l]) ** 2).sum() / ((true[l] - change["rest"][l].float().mean(0)) ** 2).sum()) for l in INTO}
        order = sorted(range(len(watch)), key=lambda i: len(texts[watch[i]["end"]]))
        with torch.no_grad():
            for c in range(0, len(order), 8):
                part = order[c:c + 8]
                s, goal, i, _, _ = A.packed([({**watch[j], "mind": X["watch"][j]}, texts[watch[j]["end"]], watch[j]["gold"][0]) for j in part], "practice")
                right[part] = torch.zeros(len(part)).index_put_((i,), (s.argmax(1) != goal).float(), accumulate=True).numpy() == 0
        res.append({"from": what, "questions": n, "numbers": parts * reply.WIDE, "ridge": ridge, "word for word": float(right.mean()), "told of new questions' changes": {f"layer {l}": x for l, x in told.items()}})
        print(f"{what}, map from {n} questions, {parts * reply.WIDE} numbers: word for word {right.mean():.1%}; of what new questions change it tells " + ", ".join(f"{x:.0%}" for x in told.values()) + f" in front of the layers {INTO}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))
    for n in (500, 1000, 2000, len(rest)):
        look("Qwen's state", mind, n, 16)
    look("Qwen's state", mind, len(rest), 64)
    alone, named = ({k: v[w] for k, v in bge.items()} for w in ("question", "named"))
    for ridge in (30.0, 300.0, 3000.0):
        look("the search model's vector of the question", alone, len(rest), 16, ridge)
    look("the search model's vector of the question", alone, len(rest), 64, 300.0)
    look("the search model's vector of the name and the question", named, len(rest), 16, 300.0)
    look("both", {k: torch.cat([mind[k], alone[k] * alone[k].shape[1] ** 0.5], 1) for k in mind}, len(rest), 16)
    print("done", flush=True)


if __name__ == "__main__":
    main()
