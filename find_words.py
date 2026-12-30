"""What should look for the passage: the names, or all the words that the asker points at, beside the 24 signs? One look each, among the some 20 passages of a question; how much signs and words count is learned from the watched turns.

    python3 -I find_words.py --run runs/converse-3 --cpu
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import NAMES, WAYS, WORDS, Asker, Knower


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="runs/converse-3")
    p.add_argument("--out", default="")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from library import Counted
    from turns import worth
    run, t0 = Path(args.run), time.time()
    z, kept = torch.load(run / "chains.pt"), torch.load(run / "places.pt")
    about = SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    A, K = Asker(about, torch.load(run / "asker.pt")), Knower(about, torch.load(run / "knower.pt"))
    kinds = {"signs and names, names counted": (NAMES, lambda g: g, "names"), "signs and names, words counted": (NAMES, lambda g: g, "words"), "signs and words, words counted": (NAMES, lambda g: {**g, "names": g["words"]}, "words"),
             "words, words counted": (WORDS, lambda g: g, "words"), "only words counted": (None, None, "words"), "only names counted": (None, None, "names")}
    weights, res = {}, {}
    for side in ("watched", "test"):
        texts, where = ([z["texts"][t] for t in kept["at"]], {t: i for i, t in enumerate(kept["at"])}) if side == "watched" else (z["library"], {i: i for i in range(len(z["library"]))})
        turns = [(c["q"], n, len(c["turns"]), t, np.array(sorted({where[x] for y in c["turns"] for x in (y["text"], *y["wrong"]) if x in where}))) for c in z[side] for n, t in enumerate(c["turns"]) if t["text"] in where]
        looks, there, count, gold = A.looks([(q, t["known"]) for q, _, _, t, _ in turns]), kept[side].float(), Counted(texts), np.array([where[t["text"]] for *_, t, _ in turns])
        for name, (way, change, words) in kinds.items():
            fits = ([(K.looks_for(way, [change(g) for g in looks]) @ there.T).numpy()] if way else []) + [count([g[words] for g in looks])]
            if side == "watched":
                weights[name] = worth(np.array(fits), gold) if len(fits) > 1 else np.ones(1)
            f = np.tensordot(weights[name], np.array(fits), 1)
            place = np.array([int(np.flatnonzero(folder[np.argsort(-row[folder], kind="stable")] == g)[0]) for row, g, (*_, folder) in zip(f, gold, turns)])
            res[f"{side}, {name}"] = {"first": float((place == 0).mean()), "among three": float((place < 3).mean()), "each": place.tolist(), "weights": list(map(float, weights[name]))}
            print(f"{side}, {name}: first {(place == 0).mean():.1%}, among three {(place < 3).mean():.1%}; weights {np.round(weights[name], 2)}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res))
    print("done", flush=True)


if __name__ == "__main__":
    main()
