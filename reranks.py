"""The most uncomfortable rival for SmolLM2's finger: a ready-made model that does nothing but judge how well a passage goes with a question.

SmolLM2 skims the best passages of every step and points at the one where it is surest of its answer; Qwen reads only that one (skim.py). But for picking a passage there are models that one can simply download. MiniLM (22.7 million numbers, a
sixteenth of SmolLM2) and bge-reranker-base (278 million, three quarters of it) read a question together with a passage and say how well they go together. They have learned that from hundreds of thousands of questions that people asked a search
engine. Here they get what SmolLM2 has: the whole question, what is known so far, and the words that Qwen points at in this step. Or the sentence that Qwen writes for this step (that takes its time). And once the sentence that is due (no asker could say it better). Then Qwen reads the passage that they put first;
what it answers from there is known already (runs/ten-reads). The same single steps, the same way to the surest answer.

    python3 -I reranks.py --reads runs/ten-reads --finger runs/ten-knows --out runs/reranks       # some ten minutes, on the CPU
"""
import argparse, gc, json, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
MODELS = {"MiniLM": "cross-encoder/ms-marco-MiniLM-L6-v2", "bge-reranker": "BAAI/bge-reranker-base"}


def goes_with(model, pairs, device="cpu"):
    """How well every passage goes with its question."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok, m = AutoTokenizer.from_pretrained(MODELS[model]), AutoModelForSequenceClassification.from_pretrained(MODELS[model], dtype=torch.float32).to(device).eval()
    out, order = np.zeros(len(pairs)), sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    with torch.no_grad():
        for c in range(0, len(order), 32):
            some = order[c:c + 32]
            x = tok([pairs[i][0] for i in some], [pairs[i][1] for i in some], padding=True, truncation="only_second", max_length=512, return_tensors="pt").to(device)
            out[some] = m(**x).logits.view(-1).float().cpu().numpy()
    return out, sum(p.numel() for p in m.parameters())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reads", required=True, help="what the one that reads offers from its ten best passages (jobs/skim-mac.sh)")
    p.add_argument("--finger", default="", help="and what SmolLM2 offers")
    p.add_argument("--run", default="runs/converse-3")
    p.add_argument("--models", default="MiniLM,bge-reranker")
    p.add_argument("--many", default="3,5,10")
    p.add_argument("--asks", default="question,words,due,written", help="what they get")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    import torch
    from converse import NAMES, WAYS, Asker, beside, filled
    from skim import Tried
    out, run = Path(args.out), Path(args.run)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    offers = lambda r: [json.loads(x) for x in (Path(r) / "offers-names-and-signs.jsonl").read_text().splitlines()]
    rows, z, kept = offers(args.reads), torch.load(run / "chains.pt"), torch.load(run / "places.pt")
    texts, turns = [z["texts"][t] for t in kept["at"]], [(c, t) for c in z["watched"] for t in c["turns"]]
    assert all(r["q"] == c["q"] and r["known"] == t["known"] for r, (c, t) in zip(rows, turns))
    A = Asker(SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": True, "ways": ";".join(WAYS)}), torch.load(run / "asker.pt"))
    about = [filled(g["words"], t["known"]) for g, (_, t) in zip(beside(NAMES, A.looks([(c["q"], [f"#{j}" for j in range(1, len(t["known"]) + 1)]) for c, t in turns]), True), turns)]
    wrote = [w or c["q"] for (w, _), (c, t) in zip(A.writes([(c["q"], [f"#{j}" for j in range(1, len(t["known"]) + 1)]) for c, t in turns]), turns)] if "written" in args.asks else []
    wrote = [re.sub(r"#(\d)", lambda m: t["known"][int(m[1]) - 1] if 0 < int(m[1]) <= len(t["known"]) else m[0], w) for w, (_, t) in zip(wrote, turns)]
    del A
    gc.collect()
    ask = {"the question, what is known, and the words": [" ".join(filter(None, [c["q"], "; ".join(t["known"]), w])) for (c, t), w in zip(turns, about)],
           "the words and what is known": [w or c["q"] for (c, t), w in zip(turns, about)],
           "(the sentence that is due)": [t["ask"] for _, t in turns], "the sentence that Qwen writes": wrote}
    ask = {k: v for k, v in ask.items() if any(w in k for w in args.asks.split(",")) or "written" in args.asks and "writes" in k}
    order, many, T = [list(dict.fromkeys(p for p, *_ in r["offers"])) for r in rows], [int(n) for n in args.many.split(",")], Tried([r["q"] for r in rows])
    reads = lambda best: T.takes([[tuple(x) for x in r["offers"] if x[0] in b] for r, b in zip(rows, best)])
    base, res = reads([o[:3] for o in order]), {}
    print(f"Qwen reads the first three itself: {base.mean():.1%}; only the first one: {reads([o[:1] for o in order]).mean():.1%}", flush=True)

    def tell(name, score):
        """score: for every step {passage: how well it goes}. Qwen reads the best one, or the best two, of the first so many."""
        for n in many:
            best = [sorted(o[:n], key=lambda t: (-s[t], o.index(t))) for o, s in zip(order, score)]
            for k in (1, 2):
                x = reads([b[:k] for b in best])
                res[f"{name}, of {n}, Qwen reads {k}"] = {"right": float(x.mean()), "each": x.tolist()}
                print(f"  {name}, of the first {n}, Qwen reads {k}: {x.mean():.1%}  {T.spread(x - base)}", flush=True)
    if args.finger:
        theirs = offers(args.finger)
        for n in many:   # (how sure it is, is learned for every number of passages anew, as in skim.py)
            some = [[tuple(x) for x in r["offers"] if x[0] in o[:n]] for r, o in zip(theirs, order)]
            score = [{t: max([x for (u, *_), x in zip(r, c) if u == t], default=0.0) for t in o[:n]} for r, c, o in zip(some, T.chances(some), order)]
            keep, many = many, [n]
            tell("SmolLM2's finger", score)
            many = keep
    for model in args.models.split(","):
        for name, q in ask.items():
            t0, pairs = time.time(), [(q[i], texts[t]) for i, o in enumerate(order) for t in o]
            v, size = goes_with(model, pairs)
            v = iter(v)
            print(f"{model}, {size / 1e6:.1f} million numbers, gets {name}: {(time.time() - t0) / 60:.1f} minutes for {len(pairs)} passages", flush=True)
            tell(f"{model} gets {name}", [{t: next(v) for t in o} for o in order])
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
