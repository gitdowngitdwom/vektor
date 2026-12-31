"""Real places for practice: where does SmolLM2 point when it hears a question that it has never practised with?

A Qwen that is to nod at SmolLM2's answers (nods.py) has to know its mistakes: the plausible ones, "Britney Spears" for a member of the Blackout All-Stars because one of her albums is called Blackout. alone.py --places makes up wrong places, some name in some
wrong passage. Here they are the real ones. Of the further questions that were put together for practice (chains.py, converse.py --further) SmolLM2 and the reading Qwen have practised with every second and every third only. From the others come 3,000 single
steps: Qwen points at its words, the five passages in which most of these are counted come out of some 40,000, SmolLM2 answers from each, and what it is surest of is kept, with its place, right or wrong.

    python3 -I pointed.py --out runs/pointed            # some thirty minutes; then: alone.py --places 1:0,1:2 --pointed runs/pointed
"""
import argparse, gc, json, random, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/converse-3", help="the asker (converse.py)")
    p.add_argument("--more", default="runs/converse-2", help="the further questions")
    p.add_argument("--knows", default="runs/knows", help="the SmolLM2 that points: it knows the question")
    p.add_argument("--trusts", default="runs/ten-knows", help="how sure it is of its answers (threads.py)")
    p.add_argument("--many", type=int, default=3000, help="so many single steps")
    p.add_argument("--passages", type=int, default=5)
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from converse import NAMES, WAYS, Asker, beside, filled
    from knows import WHOLE_SIGNS, reader
    from library import Counted
    from quote import Quotes
    from real import grade, norm
    from reply import NOTHING
    from threads import several
    out, t0, rng = Path(args.out), time.time(), random.Random(11)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    turns, pool, texts = [], {}, torch.load(Path(args.run) / "chains.pt")["texts"]
    passage = lambda t: texts[t["text"]] if t["text"] >= 0 else t["passage"]
    for f, every in (("composed.pt", 2), ("further.pt", 3)):   # (alone.py and knows.py take every second and every third of these)
        chains = torch.load(Path(args.more) / f)
        for c in chains:
            for t in c["turns"]:
                pool.setdefault(passage(t), len(pool))
        new = [{"q": c["q"], "known": t["known"], "a": t["a"], "passage": passage(t), "of": len(c["turns"])} for i, c in enumerate(chains) if i % every for t in c["turns"]]
        turns += rng.sample(new, min(len(new), (args.few or args.many) // 2))
    pool = list(pool)
    A = Asker(SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)}), torch.load(Path(args.run) / "asker.pt"))
    looks = beside(NAMES, A.looks([(x["q"], [f"#{j}" for j in range(1, len(x["known"]) + 1)]) for x in turns]), True)
    for x, g in zip(turns, looks):
        x.update({k: filled(g[k], x["known"]) for k in ("names", "words")}, wanted=g["wanted"])
    del A
    gc.collect()
    print(f"{len(turns)} steps, {len(pool)} passages; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    count, those = Counted(pool), []
    for c in range(0, len(turns), 100):
        v = count([x["words"] or x["q"] for x in turns[c:c + 100]])
        those += [np.argsort(-r)[:args.passages].tolist() for r in v]
    print(f"the right passage is among the {args.passages} in {np.mean([x['passage'] in [pool[t] for t in some] for x, some in zip(turns, those)]):.0%}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    B = reader(args, torch.load(Path(args.knows) / "answerer.pt"))
    B.quotes = Quotes(B.tok, B.eos, NOTHING)
    w = next(x for x in next(iter(json.loads((Path(args.trusts) / "results.json").read_text())["odds"].values())).values() if isinstance(x, list))
    jobs = [(WHOLE_SIGNS, {"name": x["names"], "q": "", "short": x["words"], "numbers": x["wanted"], "whole": x["q"], "known": x["known"], "of": x["of"]}, pool[t]) for x, some in zip(turns, those) for t in some]
    heard, kept, right = iter(several(B, jobs, 2)), [], []
    for x, some in zip(turns, those):
        best = {}
        for t in some:
            for a, silent, first, each in next(heard):
                if norm(a) in ("", NOTHING):
                    continue
                again = f" {norm(a)} " in f" {norm(x['q'])} " or norm(a) in map(norm, x["known"])
                sure = float(np.dot(w[1:-1], [np.clip(np.log(max(1 - silent, 1e-9) / max(silent, 1e-9)), -8, 8), max(first, -8.0), max(each, -5.0), float(again)]) + w[-1])   # (how well the passage fits is left out: here it was only counted words)
                if norm(a) not in best or sure > best[norm(a)][2]:
                    best[norm(a)] = pool[t], a, sure, bool(grade(a, [x["a"]])[0])
        best = sorted(best.values(), key=lambda v: -v[2])[:4]
        right.append([v[3] for v in best])
        if best:
            kept.append({**{k: x[k] for k in ("q", "known", "a", "of", "words", "names")}, "points": best})
    torch.save(kept, out / "pointed.pt")
    res = {"steps": len(kept), "its surest answer is right": float(np.mean([v[:1] == [True] for v in right])), "one of its two surest": float(np.mean([any(v[:2]) for v in right])), "one of its four surest": float(np.mean([any(v) for v in right]))}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(res, f"; {(time.time() - t0) / 60:.1f} minutes\ndone", flush=True)


if __name__ == "__main__":
    main()
