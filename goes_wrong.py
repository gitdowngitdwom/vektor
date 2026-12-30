"""Where does a turn of a conversation go wrong: in what the asker asks, in what the knower finds, or in what it answers?

The turns of converse.py's questions, one by one, the answers so far as they should be. Every message goes to the knower twice: as the asker makes it, and as it should have been, with the question that is due in this turn (MuSiQue
has it, https://arxiv.org/abs/2108.00573, CC BY 4.0). For the signs that means: Qwen makes them once from the whole question and what is known so far, and once when it is told the question of the turn. What it finds is counted
among the some 20 passages of the question; what it answers, with the right passage in front of it.

    python3 -I goes_wrong.py --out runs/goes-wrong --cpu                          # every third question of the test, a quarter of an hour
    python3 -I goes_wrong.py --out runs/goes-wrong-2 --run runs/converse-2 --cpu  # the same with the asker that has practised on
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import BARE, NAMES, SENTENCE, WAYS, WORDS, Asker, Knower, beside
from reply import ASK, SHORT, SIGNS, Answerer
from want import DEPTHS, chip


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/converse", help="the asker, the one that finds, and the questions (converse.py)")
    p.add_argument("--speaks", default="runs/together-three", help="the one with the signs for the answer, and the one that answers (together.py)")
    p.add_argument("--told", default="runs/converse", help="the asker that is told the question of the turn (its signs for the search are what the knower has learned)")
    p.add_argument("--side", default="test", choices=("watched", "test"))
    p.add_argument("--every", type=int, default=3, help="every so-manieth question")
    p.add_argument("--with-words", action="store_true", help="beside the signs stand all the words that the asker points at, not only the names")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from library import Counted
    from real import grade
    from together import Thinker
    out, run, speaks, t0 = Path(args.out), Path(args.run), Path(args.speaks), time.time()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    z, kept = torch.load(run / "chains.pt"), torch.load(run / "places.pt")
    about = SimpleNamespace(**{**json.loads((Path(args.told) / "config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    texts, where = ([z["texts"][t] for t in kept["at"]], {t: i for i, t in enumerate(kept["at"])}) if args.side == "watched" else (z["library"], {i: i for i in range(len(z["library"]))})
    chains = z[args.side][::args.every]
    turns = [(c["q"], n, t, sorted({where[x] for y in c["turns"] for x in (y["text"], *y["wrong"]) if x in where})) for c in chains for n, t in enumerate(c["turns"]) if t["text"] in where]
    front, due, late = [(q, t["known"]) for q, _, t, _ in turns], [t["ask"] for _, _, t, _ in turns], np.array([n > 0 for _, n, _, _ in turns])
    A = Asker(about, torch.load(run / "asker.pt"))
    looks, wrote, one = A.looks(front), A.writes(front), "wanted" in A.x   # one: names and all signs from one look
    del A
    A = Asker(about, torch.load(Path(args.told) / "asker.pt"))
    knows, size = A.looks([(q, []) for q in due]), A.size
    del A
    T = Thinker(chip(args), 16, torch.load(speaks / "thinker.pt"))
    mind, told = None if one else T.all([T.turn(*f) for f in front], 32), T.all([T.head + T.ask(q) for q in due], 32)
    del T
    print(f"{len(turns)} turns of {len(chains)} questions; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    mine = [{**g, "ask": w, "for the answer": {"numbers": g["wanted"]} if one else {"mind": mind[i]}} for i, (g, (w, _)) in enumerate(zip(looks, wrote))]
    # as it should have been: the question of the turn, the names and words of it that stand in front of the asker, and the signs of a Qwen that is told it
    should = [{"ask": q, "names": " ".join(t["names"]) or g["names"], "words": " ".join(t["words"]) or g["words"], "mind": k["mind"], "for the answer": {"mind": told[i]}} for i, (g, k, q, (_, _, t, _)) in enumerate(zip(looks, knows, due, turns))]
    signs = [{**{k: v for k, v in g.items() if k != "sought"}, "mind": s["mind"], "for the answer": s["for the answer"]} for g, s in zip(mine, should)]
    cases = {"the sentence, its own": (SENTENCE, mine), "the sentence that was due": (SENTENCE, should), "the pointed words, its own": (WORDS, mine), "the words that were due": (WORDS, should), "names and signs, its own": (NAMES, mine), "its own names, the signs that were due": (NAMES, signs),
             "names and signs that were due": (NAMES, should), "signs alone, its own": (BARE, mine), "the signs that were due, alone": (BARE, signs)}
    cases = {name: (way, beside(way, some, args.with_words)) for name, (way, some) in cases.items()}
    res = {"turns": len(turns), "later turns": int(late.sum()), "finds": {}, "answers": {}}
    K = Knower(about, torch.load(run / "knower.pt"))
    there, count, weights = kept[args.side].float(), Counted(texts), {w: np.array(r["weights"]) for w, r in json.loads((run / "results.json").read_text())["watched"]["one turn"].items()}
    for name, (way, some) in cases.items():
        said = {SENTENCE: lambda x: x["ask"], WORDS: lambda x: x["words"], NAMES: lambda x: x["names"]}.get(way)
        fit = np.tensordot(weights[way], np.array([(K.looks_for(way, some) @ there.T).numpy()] + ([count([said(x) for x in some])] if said else [])), 1)
        best = [[folder[i] for i in np.argsort(-row[folder])[:3]] for row, (_, _, _, folder) in zip(fit, turns)]
        first, three = (np.array([float(where[t["text"]] in b[:n]) for b, (_, _, t, _) in zip(best, turns)]) for n in (1, 3))
        res["finds"][name] = {"the right passage first": float(first.mean()), "among three": float(three.mean()), "each": first.tolist()}
        print(f"finds, {name}: first {first.mean():.1%}, among three {three.mean():.1%}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    del K
    B = Answerer(SimpleNamespace(who="S", ways=f"{SIGNS};{ASK};{SHORT}", into="20,22,24", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * size)}]}, torch.load(speaks / "answerer.pt"))
    for name, (way, some) in cases.items():
        got = B.answers([({SENTENCE: ASK, WORDS: SHORT}.get(way, SIGNS), {"name": "" if way == BARE else x["names"], "q": x["ask"], "short": x["words"], **x["for the answer"]}, texts[where[t["text"]]]) for x, (_, _, t, _) in zip(some, turns)], "test")
        right = np.array([float(grade(a, [t["a"]])[0]) for (a, *_), (_, _, t, _) in zip(got, turns)])
        res["answers"][name] = {"right": float(right.mean()), "first turns": float(right[~late].mean()), "later turns": float(right[late].mean()), "each": right.tolist()}
        print(f"answers, {name}: {right.mean():.1%} (first turns {right[~late].mean():.1%}, later ones {right[late].mean():.1%}); {(time.time() - t0) / 60:.1f} minutes", flush=True)
        (out / f"results-{args.side}.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
