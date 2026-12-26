"""A language of their own: how few symbols does a thought need, if the words that both know go along?

A request is one vector for what is wanted (320 numbers) and one for every piece of the question (64). Here the vectors of the practice questions' thoughts are sorted into a small vocabulary (second.symbols: k-means,
an error counts as much as it changes a fit), and a request says only which entry each of its vectors is nearest to, for the few pieces that say most (Want.said). Looked at on the 400 watched practice questions
among 6,825 texts (turns.py), together with the counted words that go along anyway (names.py): on the first look the question's, on the second one also those of the places that came back. No model runs here,
the states of all practice questions are kept.

    python3 -I symbols.py --out runs/symbols --turn 2             # ten minutes; also --turn 1
    python3 -I symbols.py --out runs/symbols --turn 2 --meaning   # which words share a symbol, the watched questions as sentences of symbols, and requests that speak so for turns.py (want-turn-2.pt)
    python3 -I symbols.py --out runs/symbols --turn 2 --want runs/turns-symbols/want-256-6.pt    # requests that practised it (second.py --learn --symbols 256 --most 6), next to the ones they came from
"""
import argparse, copy, json, math, re, sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from names import places
from real import load
from second import Kept, ears, past, symbols, thoughts_of, written
from turns import pile, worth
from want import FRAME, VOCABULARIES, Want


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--turn", type=int, default=2, choices=(1, 2))
    p.add_argument("--turns", default="runs/turns-2", help="a run of turns.py and second.py: practice questions, texts and requests")
    p.add_argument("--want", default="", help="look at these requests instead, separated by commas")
    p.add_argument("--meaning", action="store_true")
    p.add_argument("--symbols", type=int, default=256, help="with --meaning: so many")
    p.add_argument("--most", type=int, default=6, help="with --meaning: so many pieces of a question are said")
    p.add_argument("--share", type=float, default=0.2)
    p.add_argument("--intro", type=int, default=12)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    torch.set_grad_enabled(False)
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    out, run = Path(args.out), Path(args.turns)
    out.mkdir(parents=True, exist_ok=True)
    items, texts, keys = pile(SimpleNamespace(watch=400, looks=2000), run)
    items = [x for x in items[:400] if args.turn == 1 or x["kind"] == 2]
    kept = torch.load(run / ("questions.pt" if args.turn == 1 else "questions-second.pt"))
    mine, others = kept[:len(items)], kept[400:]
    assert all(tuple(a["ask"]) == tuple(b["ask"]) for a, b in zip(items, mine)), "other questions than in the pile"
    start, end = (np.array([x[k] for x in items]) for k in ("start", "end"))
    gold, but = (start, None) if args.turn == 1 else (end, start)
    first, path = Want(dev, run / "first.pt"), run / ("first.pt" if args.turn == 1 else "want.pt")
    also_words = written(args, run, items, {"texts": texts, "keys": keys}, args.turn, first, dev)
    base = Want(dev, path)
    shelf, thoughts = Kept(keys, texts, base.spells), lambda some: thoughts_of(some, int(base.spells), dev)
    m, words = thoughts(mine)
    asked = m.cpu(), tuple(x.cpu() for x in words)
    back = None if args.turn == 1 else tuple(torch.stack([x["back"][k] for x in mine]) for k in (0, 1))
    pieces = float(asked[1][1].sum(1).mean())
    print(f"{len(items)} questions with {pieces:.1f} pieces on average, {len(texts)} texts", flush=True)
    res = {"questions": len(items), "texts": len(texts), "pieces per question": pieces, "ways": {}}

    def tell(name, want, size=None, also=back, numbers=None):
        """How often the right text comes first, alone and with the words; and what a request costs: numbers, or bytes if it is said in symbols (size: bits for so many pieces, and for what is wanted)."""
        f = past(want, shelf, asked, also)
        alone, both = places([f], gold, but), places([f, also_words], gold, but)
        said = min(pieces, float(want.most) or pieces) if hasattr(want, "most") else pieces
        r = res["ways"][name] = {"alone": float((alone < 1).mean()), "with the words": float((both < 1).mean()), "among three": float((both < 3).mean()), "among six": float((both < 6).mean())}
        r |= {"bytes": round(sum(size(said)) / 8)} if size else {"numbers": want.q.shape[1] + round(said * want.words) if numbers is None else numbers}
        print(f"  {name}: " + ", ".join(f"{a} {b:.1%}" if isinstance(b, float) else f"{b} {a}" for a, b in r.items()), flush=True)
        (out / f"turn-{args.turn}.json").write_text(json.dumps(res, indent=1))
        return both

    def few(most, size=0, levels=1):
        """The request that says only so many pieces, in symbols if there is a vocabulary."""
        want = copy.copy(base)
        ears(want, shelf)
        want.most = torch.tensor(most)
        if size:
            symbols(SimpleNamespace(symbols=size, levels=levels, levels_aim=2), want, thoughts, others)
        return want
    if args.want and not args.meaning:
        tell("before", base)
        for f in args.want.split(","):
            want = Want(dev, f)
            tell(f, want, (lambda n, want=want: (n * len(want.signs) * math.log2(want.signs.shape[1]), len(want.aims) * math.log2(want.aims.shape[1]))) if hasattr(want, "signs") else None)
    elif args.meaning:
        from transformers import AutoTokenizer
        tok, want = AutoTokenizer.from_pretrained(VOCABULARIES["Q"]), Want(dev, args.want) if args.want else few(args.most, args.symbols)
        if not args.want:
            want.save(out / f"want-turn-{args.turn}.pt")   # requests that speak so: turns.py takes them like any others
        keys_ = tuple(torch.zeros(1, 8, n, device=dev) for n in (want.q.shape[1], want.words))
        gathers, sentences, kinds, common = [Counter() for _ in range(args.symbols)], [], {}, Counter()
        for c in range(0, len(kept), 64):
            some = kept[c:c + 64]
            want.score((m := thoughts(some))[0], keys_, words=m[1])
            aims, signs, on = (x.cpu() for x in want.spoken)
            for i, x in enumerate(some):
                spoken = [(j, int(signs[i, j, 0])) for j in range(len(x["ask"])) if on[i, j]]
                for j, k in spoken:
                    gathers[k][tok.decode([x["ask"][j]]).strip()] += 1
                q = set(re.findall(r"[a-z]{3,}", tok.decode(x["ask"][FRAME:len(x["ask"]) - FRAME]).lower()))   # what the first symbol for "what is wanted" goes with
                common.update(q)
                kinds.setdefault(int(aims[i, 0]), []).append(q)
                if c + i < len(items):
                    sentences.append({"q": tok.decode(x["ask"][FRAME:len(x["ask"]) - FRAME]).strip(), "wanted": aims[i].tolist(), "said": [[tok.decode([x["ask"][j]]).strip(), k] for j, k in spoken]})
        def typical(some):
            """The words that these questions have in common, and others do not."""
            n = Counter(w for q in some for w in q)
            return sorted((w for w in n if n[w] > 1), key=lambda w: -n[w] / len(some) * math.log(n[w] / len(some) / (common[w] / len(kept))))[:8]
        # what every sentence finds, and what the words alone would have found
        names = {t: name for e in json.load(open("data/hotpot/steps-train.json")) for name, t in e["texts"].items()}
        names |= {e["text"]: e["title"].replace("_", " ") for es in load("train", 1, 1000).values() for e in es}
        fits = np.array([past(want, shelf, asked, back), also_words])
        for how, f in (("with the symbols", fits), ("the words alone", fits[1:])):
            s, rank = np.tensordot(worth(f, gold, but), f, 1), places(f, gold, but)
            if but is not None:
                s[np.arange(len(s)), but] = -np.inf
            for i, x in enumerate(sentences):
                x |= {"from": names.get(texts[start[i]]), "to": names.get(texts[gold[i]]), how: {"finds": names.get(texts[int(s[i].argmax())]), "place of the right one": int(rank[i]) + 1}}
        used = sorted((k for k in range(args.symbols) if gathers[k]), key=lambda k: -sum(gathers[k].values()))
        print(f"{len(used)} of {args.symbols} symbols are used for the {args.most} pieces that say most")
        for k in used[:80]:
            print(f"  {k:4d} ({sum(gathers[k].values())}): " + ", ".join(w for w, _ in gathers[k].most_common(14)))
        (out / f"turn-{args.turn}-sentences.json").write_text(json.dumps({"symbols": {k: {"times": sum(gathers[k].values()), "words": gathers[k].most_common(20)} for k in used},
                                                                          "kinds": {k: {"times": len(some), "words": typical(some)} for k, some in sorted(kinds.items(), key=lambda x: -len(x[1]))}, "sentences": sentences}, indent=1, ensure_ascii=False))
    else:
        tell("the whole request", base)
        silent = few(1)
        silent.v, silent.b, silent.h = silent.v * 0, silent.b * 0, silent.h * 0
        if args.turn == 2:   # how much of it needs no saying: the sender knows which places it sent
            silent.table = {}
            tell("what is wanted, and pointing back", silent, numbers=silent.q.shape[1])
            silent.q = silent.q * 0
            tell("nothing but pointing back", silent, numbers=0)
            tell("the whole request without pointing back", base, also=None)
        for most in (2, 4, 6, 8):
            tell(f"the {most} pieces that say most, as vectors", few(most))
            tell(f"the {most} pieces that say most, a symbol of 256 each", few(most, 256), lambda n: (8 * n, 16))
        for size, levels in ((64, 1), (256, 1), (1024, 1), (4096, 1), (256, 2), (256, 4), (256, 8)):
            tell(f"every piece, {levels} symbol{'s' * (levels > 1)} of {size}", few(0, size, levels), lambda n: (levels * math.log2(size) * n, 2 * math.log2(size)))
    print("done", flush=True)


if __name__ == "__main__":
    main()
