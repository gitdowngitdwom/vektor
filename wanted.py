"""How much of their language is English in code, and what does the one sign add that is not a word?

A message of libraries.py holds names and a few signs: six for the pieces of the question that say most, and one (of 4,096) for what is wanted. Here every sign gets the word that it stood for most often in practice; how
often is that the very word again on new questions? And the same messages with and without what is wanted, beside the signs and beside the English words. How much every part of a message counts is learned on the 193 watched
questions of libraries.py --compare; what counts are the 300 questions of its test.

    python3 -I wanted.py --cpu     # after libraries.py --compare, --say and --test; ten minutes; writes runs/libraries/wanted.json
"""
import argparse, copy, json, sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
NOTHING = -20.0   # the logarithm of how loud a part of a request is


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--libraries", default="runs/libraries")
    p.add_argument("--turns", default="runs/turns-2", help="the practice questions and texts, as libraries.py uses them")
    p.add_argument("--library", default="runs/turns/library.pt", help="the texts of the test, as the sender remembers them")
    p.add_argument("--written", default="runs/names/searches.json")
    p.add_argument("--first", default="runs/want-spell/want.pt")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    if args.cpu:
        import run
        run.pick_device = lambda: torch.device("cpu")
    from hub import Party
    from library import Counted
    from libraries import takes_in
    from names import embedder, places
    from real import pieces
    from second import Kept, chosen, past, thoughts_of
    from transformers import AutoTokenizer
    from turns import pile, worth
    from vote import PROMPTS
    from want import VOCABULARIES, Want
    torch.set_grad_enabled(False)
    R, tok = Party("Q", 0.5, torch.float32), AutoTokenizer.from_pretrained(VOCABULARIES["S"])
    dev, run_, res, rng = R.device, Path(args.libraries), {}, np.random.default_rng(0)

    def three(f):
        """A request as it is, without what is wanted, and with nothing else."""
        full = Want(dev, run_ / f)
        words, only = copy.copy(full), copy.copy(full)
        words.warm = full.warm.clone()
        words.warm[0] = NOTHING
        only.loud = torch.full_like(full.loud, NOTHING)
        return full, words, only
    forms, embed = {"sign": three("want-read-4096-6.pt"), "vector": three("want-read-vectors-6.pt")}, embedder("bge", dev)
    signs = forms["sign"][0]
    spell = int(signs.spells)

    def fits(texts, keys, there, some, names, six):
        """How well every text fits every kind of message."""
        shelf, t, count = Kept(keys, texts, spell), thoughts_of(some, spell, dev), Counted(texts)
        t = t[0].cpu(), tuple(x.cpu() for x in t[1])
        english = [f"{a} {b}" for a, b in zip(names, six)]
        near, by, e = (embed(names, True) @ there).numpy(), count(names), [(embed(english, True) @ there).numpy(), count(english)]
        out = {"names only": [near, by], "English words": e}
        for name, wants in forms.items():
            a, b, c = (past(w, shelf, t) for w in wants)
            out |= {f"{name}s": [a, near, by], f"{name}s, without what is wanted": [b, near, by], f"English words, and what is wanted as a {name}": [c, *e]}
        return {k: np.array(v) for k, v in out.items()}

    def said(some):
        """The six pieces of every question that say most: which sign each of them is, and which word."""
        silence, out = tuple(torch.zeros(1, 8, n, device=dev) for n in (signs.q.shape[1], signs.words)), []
        for c in range(0, len(some), 64):
            m, a = thoughts_of(some[c:c + 64], spell, dev)
            signs.score(m, silence, words=a)
            which, on = (x.cpu() for x in signs.spoken[1:])
            out += [[(int(which[i, j, 0]), R.tok.decode([x["ask"][j]]).strip()) for j in range(len(x["ask"])) if on[i, j]] for i, x in enumerate(some[c:c + 64])]
        return out

    def ahead(d):
        s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
        return f"{100 * d.mean():+.1f} ({100 * np.percentile(s, 2.5):.1f} to {100 * np.percentile(s, 97.5):.1f})"
    pairs = [("signs", "signs, without what is wanted"), ("English words, and what is wanted as a sign", "English words"), ("English words, and what is wanted as a vector", "English words"), ("vectors", "vectors, without what is wanted")]

    def tell(name, hit):
        res[name] = {"finds the right text": {k: float(v.mean()) for k, v in hit.items()}, "ahead": {f"{a} minus {b}": ahead(hit[a].astype(float) - hit[b]) for a, b in pairs}}
        print(f"{name}: " + "; ".join(f"{k} {v:.1%}" for k, v in res[name]["finds the right text"].items()) + "\n  " + "\n  ".join(f"{k}: {v}" for k, v in res[name]["ahead"].items()), flush=True)
    # practice
    every = torch.load(run_ / "questions-second.pt")
    items, texts, keys = pile(SimpleNamespace(watch=400, looks=2000), Path(args.turns))
    items = [x for x in items[:400] if x["kind"] == 2]
    start, end = (np.array([x[k] for x in items]) for k in ("start", "end"))
    mine, z = every[:len(items)], torch.load(run_ / "meanings-bge.pt")
    assert z["texts"] == texts and all(tuple(a["ask"]) == tuple(b["ask"]) for a, b in zip(items, mine)), "other questions or texts"
    names = [f"{x['the practised Qwen']} {y['say']}" for x, y in zip(json.loads(Path(args.written).read_text()), mine)]
    english = {"practice": [f"{a} {' '.join(w for _, w in x)}" for a, x in zip(names, said(mine))]}
    f = fits(texts, keys, z["there"].float().T, mine, names, [" ".join(w for _, w in x) for x in said(mine)])
    weights = {k: worth(v, end, start) for k, v in f.items()}
    tell(f"{len(items)} practice questions, {len(texts)} texts", {k: places(v, end, start) < 1 for k, v in f.items()})
    # how much of it is words
    seen = {x[k] for x in every[:400] for k in ("start", "end")}
    often = defaultdict(Counter)
    for some in said([x for x in every[400:] if x["start"] not in seen and x["end"] not in seen]):
        for k, w in some:
            often[k][w.lower()] += 1
    word = {k: c.most_common(1)[0][0] for k, c in often.items()}
    res["the very word again"] = float(np.mean([word.get(k) == w.lower() for some in said(every[:400]) for k, w in some]))
    print(f"looked up in a dictionary of the practice questions, a sign of a new question is the very word again in {res['the very word again']:.1%}", flush=True)
    # the test
    ask, first = lambda q: R.ids(PROMPTS["three"][1].format(q=q)), Want(dev, args.first)
    pair = SimpleNamespace(R=R, first=first, head=PROMPTS["one"][0], m=SimpleNamespace(S=SimpleNamespace(tok=tok)), ask=ask)
    rows, z = [json.loads(x) for x in open(run_ / "test-answers.jsonl")], torch.load(args.library)
    two, _ = chosen(pair, len(rows))
    assert [e["q"] for e in two] == [x["q"] for x in rows], "other questions than in the test"
    own = [{"ids": pieces(R.tok, e["texts"][e["start"]])[0], "ask": ask(e["q"])} for e in two]
    takes_in(pair, own)
    start, end = (np.array([x[k] for x in rows]) for k in ("start", "goal"))
    names = [f"{x['the practised pen']} {x['name']}" for x in rows]
    english["test"] = [f"{a} {' '.join(w for _, w in x)}" for a, x in zip(names, said(own))]   # names and six English words, for thinker.py
    (run_ / "english.json").write_text(json.dumps(english, indent=1, ensure_ascii=False))
    f, hit = fits(z["texts"], z["keys"], embed(z["texts"]).T, own, names, [" ".join(w for _, w in x) for x in said(own)]), {}
    for k, v in f.items():
        s = np.tensordot(weights[k], v, 1)
        s[np.arange(len(s)), start] = -np.inf
        hit[k] = s.argmax(1) == end
    tell(f"{len(rows)} questions of the test, {len(z['texts'])} texts", hit)
    (run_ / "wanted.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
