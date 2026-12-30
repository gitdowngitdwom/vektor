"""How far should Qwen's pointing reach? A word goes along when it points at it more than not. Beside the signs, or alone, more words might help, also those that it is less sure of. The watched turns only: how often the right passage is found, and how
often the answer from the right passage is right, with the answers before in sight and as in a plan.

    python3 -I reach.py --out runs/reach --run runs/converse-4 --speaks runs/one-look-words
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import NAMES, WAYS, WORDS, Asker, Knower, filled
from reply import ASK, SHORT, SIGNS, Answerer
from want import DEPTHS


class Reaching(Asker):
    """The same asker; what it points at comes for several reaches at once."""

    def looks(self, some, reaches=(0.0,)):
        import torch
        out, front = [None] * len(some), [self.context(*x) for x in some]
        order = sorted(range(len(some)), key=lambda i: len(front[i][1]))
        with torch.no_grad():
            for c in range(0, len(order), 32):
                part = order[c:c + 32]
                (h, deep), end = self.states([front[i][1] for i in part], True), torch.tensor([len(front[i][1]) - 1 for i in part], device=self.dev)
                m, s, done, _ = self.reads(h, end)
                wanted, sought = (v.cpu() for v in self.says(deep, m, end))
                s, done = s.cpu().numpy(), done.sigmoid().tolist()
                for r, i in enumerate(part):
                    t, _, of, words = front[i]
                    at = np.flatnonzero(np.array(of) >= 0)
                    sure = [np.bincount(np.array(of)[at], s[k, r, at], len(words)) / np.maximum(1, np.bincount(np.array(of)[at], minlength=len(words))) for k in (0, 1)]   # a word: all of its pieces together
                    out[i] = {"done": done[r], "wanted": wanted[r].clone(), "sought": sought[r].clone(), "names": self.pointed(t, words, sure[0] > 0), "reach": {x: self.pointed(t, words, (sure[0] > 0) | (sure[1] > -x)) for x in reaches}}
                if self.dev.type == "mps":
                    torch.mps.empty_cache()
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/converse-4")
    p.add_argument("--speaks", default="runs/one-look-words")
    p.add_argument("--reaches", default="0,1,2,3,4,99", help="a word goes along when the pointing gives it more than minus so much (0: more likely than not; 99: every word)")
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from library import Counted
    from real import grade
    from turns import worth
    out, run, speaks, t0, reaches = Path(args.out), Path(args.run), Path(args.speaks), time.time(), [float(x) for x in args.reaches.split(",")]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    z, kept = torch.load(run / "chains.pt"), torch.load(run / "places.pt")
    about = SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    A, K = Reaching(about, torch.load(run / "asker.pt")), Knower(about, torch.load(run / "knower.pt"))
    texts, where = [z["texts"][t] for t in kept["at"]], {t: i for i, t in enumerate(kept["at"])}
    turns = [(c["q"], t, np.array(sorted({where[x] for y in c["turns"] for x in (y["text"], *y["wrong"]) if x in where}))) for c in z["watched"][::args.every] for t in c["turns"] if t["text"] in where]
    seen = A.looks([(q, t["known"]) for q, t, _ in turns], reaches)
    ahead = A.looks([(q, [f"#{j}" for j in range(1, len(t["known"]) + 1)]) for q, t, _ in turns], reaches)
    for x, (_, t, _) in zip(ahead, turns):
        x["reach"] = {k: filled(v, t["known"]) for k, v in x["reach"].items()}
    del A
    there, count, gold, late = kept["watched"].float(), Counted(texts), np.array([where[t["text"]] for _, t, _ in turns]), np.array([bool(t["known"]) for _, t, _ in turns])
    B = Answerer(SimpleNamespace(who="S", ways=f"{SIGNS};{ASK};{SHORT}", into="20,22,24", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * 896)}]}, torch.load(speaks / "answerer.pt"))
    print(f"{len(turns)} watched turns, {late.sum()} of them later ones; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    res = {}
    for reach in reaches:
        for way in (NAMES, WORDS):
            r = res.setdefault(f"{way}, reach {reach:g}", {})
            for case, looks in (("seen", seen), ("plan", ahead)):
                said = [{**x, "names": x["reach"][reach], "words": x["reach"][reach]} for x in looks]
                fits = np.array([(K.looks_for(way, said) @ there.T).numpy(), count([x["words"] for x in said])])
                w = worth(fits, gold)
                f = np.tensordot(w, fits, 1)
                place = np.array([int(np.flatnonzero(folder[np.argsort(-row[folder], kind="stable")] == g)[0]) for row, g, (*_, folder) in zip(f, gold, turns)])
                got = B.answers([(SIGNS if way == NAMES else SHORT, {"name": x["words"], "q": "", "short": x["words"], "numbers": x["wanted"]}, texts[g]) for x, g in zip(said, gold)], "test")
                right = np.array([float(grade(a, [t["a"]])[0]) for (a, *_), (_, t, _) in zip(got, turns)])
                r[case] = {"finds": float((place == 0).mean()), "right": float(right.mean()), "words": float(np.mean([len(x["words"].split()) for x in said])), "weights": list(map(float, w)), "each finds": (place == 0).tolist(), "each right": right.tolist()}
            print(f"reach {reach:g}, {way}: " + "; ".join(f"{case}: {v['words']:.1f} words, finds {v['finds']:.1%} (first {np.mean(np.array(v['each finds'])[~late]):.0%}, later {np.mean(np.array(v['each finds'])[late]):.0%}), "
                  f"right {v['right']:.1%} (first {np.mean(np.array(v['each right'])[~late]):.0%}, later {np.mean(np.array(v['each right'])[late]):.0%}), weights {v['weights'][0]:.1f}/{v['weights'][1]:.2f}" for case, v in r.items()) + f"; {(time.time() - t0) / 60:.1f} minutes", flush=True)
            (out / "results.json").write_text(json.dumps(res))
    print("done", flush=True)


if __name__ == "__main__":
    main()
