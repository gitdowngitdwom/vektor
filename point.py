"""Which sentence did the answer come from? Qwen's attention over a memory, turned back into a place in the text.

Every position of a memory stands for one piece of the text its reader read. While Qwen says an answer behind a memory (or a text), this
adds up where the attention of each layer goes, takes off where it goes for a question about nothing in particular, and names the
sentence that gets the most. For a run of review.py: every final answer gets the sentence it points to, and the score is how often that
sentence holds an accepted answer. Chance is one in the number of sentences; "first" always names the study's first sentence.

    python3 -I point.py --run runs/review-practice-sq5
"""
import argparse, json, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gaps import digits, passages
from real import norm
from vote import NOW, PROMPTS, Reader, memories, patch

PLAIN = ["What is this text about?", "What else does it say?", "Who wrote it?"]


def pieces(R, text):
    """The text's pieces as the memory holds them (with the space before the text), and where each one starts and ends in it."""
    got = R.tok(" " + text, add_special_tokens=False, return_offsets_mapping=True)
    return [(max(0, a - 1), max(0, b - 1)) for a, b in got["offset_mapping"]]


def sentences(text):
    """[(start, end)] of the text's sentences; the title in front of the first ": " is one of its own."""
    cut = [0] + ([text.index(": ") + 2] if ": " in text else [])
    cut += [m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text) if m.end() > cut[-1]]
    return list(zip(cut, cut[1:] + [len(text)]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="a finished run of review.py")
    p.add_argument("--layers", default="", help="only these layers of the answering model, e.g. 12-20 (all)")
    args = p.parse_args()
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    patch()
    run = Path(args.run)
    c = json.loads((run / "config.json").read_text())
    sources, questions = (json.load(open(Path(c["folder"]) / f"{x}.json")) for x in ("sources", "questions"))
    parts = {(s["n"], j): f"{s['title']}: {t}" for s in sources for j, t in enumerate(passages(s["text"], c["chars"]))}
    reader = Reader("Q", torch.float32, c["prompt"])
    recall = {name.split(" from ")[1][0]: m for name, m in memories(c["memory"], {"Q": reader}).items()}
    looks, plain = [], ALL_ATTENTION_FUNCTIONS["texts"]

    def watch(module, query, key, value, attention_mask, scaling=1.0, **more):
        """Notes where one row's new pieces look in the text it stands behind (the only one on its shelf), summed over the heads."""
        if (now := NOW["step"]) is not None:
            B, H, W, d = query.shape
            G, kt = key.shape[1], now.shelf.kv[len(now.fresh)][0]
            q = (query * scaling).reshape(B, G, H // G * W, d)
            there = (q @ kt.transpose(-1, -2)).masked_fill(now.shelf.hide, -torch.inf)
            here = (q @ key.transpose(-1, -2)).masked_fill(now.later.repeat(H // G, 1), -torch.inf)
            looks.append(torch.cat([there, here], -1).softmax(-1)[..., :kt.shape[2]].reshape(H, W, -1).sum(0).cpu())
        return plain(module, query, key, value, attention_mask, scaling=scaling, **more)
    ALL_ATTENTION_FUNCTIONS.register("texts", watch)
    layers = slice(*(lambda a, b: (int(a), int(b) + 1))(*args.layers.split("-"))) if args.layers else slice(None)

    def look(place, question, said=""):
        """Where the pieces that say the answer look: [layers, positions of the text]."""
        ask = reader.R.ids(reader.ask.format(q=question))
        ids = ask + (reader.R.ids(" " + said) if said else [])
        looks.clear()
        with torch.no_grad():
            reader.go(place.shelf, [0], [ids], len(ids) + -len(ids) % 32)
        return torch.stack(looks)[layers][:, len(ask) - 1:len(ids) - bool(said)].mean(1)   # each piece is said from the place before it

    final = [r for r in json.load(open(run / "final.json")) if r["n"] is not None]
    out, score = [], {}
    for route in dict.fromkeys(r["route"] for r in final):
        got = []
        for (n, j), text in parts.items():
            mine = [r for r in final if r["route"] == route and (r["n"], r["part"]) == (n, j)]
            if not mine:
                continue
            m = recall[mine[0]["who"]] if route == "memories" else None
            place = m.read([[text]], PROMPTS["one"][0])[0] if m else reader.read([text])[0]
            start = place.shelf.lens[place.row] - len(at := pieces(m.S if m else reader.R, text))
            usual = torch.stack([look(place, q) for q in PLAIN]).mean(0)
            spans = sentences(text)
            of = np.array([next(k for k, (a, b) in enumerate(spans) if a <= min(max(y - 1, 0), len(text) - 1) < b) for _, y in at])   # by its last letter
            for r in mine:
                more = (look(place, r["q"], r["said"]) - usual).clamp(min=0).mean(0)[start:start + len(at)].numpy()
                share = np.array([more[of == k].sum() for k in range(len(spans))])
                k = int(share.argmax())
                gold = [i for i, (a, b) in enumerate(spans) if any(f" {norm(digits(g))} " in f" {norm(digits(text[a:b]))} " for g in questions[r["i"]]["a"])]
                got.append({"i": r["i"], "route": route, "n": n, "part": j, "said": r["said"], "right": r["right"], "sentence": k, "of": len(spans), "share": round(float(share[k] / share.sum()), 3),
                            "at": [round(float(np.flatnonzero(of == k)[0] / len(of)), 4), round(float((np.flatnonzero(of == k)[-1] + 1) / len(of)), 4)] if (of == k).any() else None,
                            "holds an answer": k in gold if n in questions[r["i"]]["sources"] and gold else None, "chance": len(gold) / len(spans)})
        out += got
        known = [g for g in got if g["holds an answer"] is not None]
        right = [g for g in known if g["right"]]
        score[route] = {"answers from the right study": len(known), "sentence holds an accepted answer": np.mean([g["holds an answer"] for g in known]),
                        "of the right answers": np.mean([g["holds an answer"] for g in right]) if right else None, "chance": np.mean([g["chance"] for g in known])}
        print(f"  {route}: " + ", ".join(f"{a} {b:.2f}" if isinstance(b, float) else f"{a} {b}" for a, b in score[route].items()), flush=True)
    (run / "sentences.json").write_text(json.dumps({"score": score, "answers": out}, indent=1, default=float))


if __name__ == "__main__":
    main()
