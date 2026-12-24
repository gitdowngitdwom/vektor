"""Does the learned protocol raise its voice? How loud each word is on the line, for names, numbers, everyday words and signs.

    python3 -I voice.py --line runs/protocol/line.pt:256
"""
import argparse, random, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import load, pieces, spread
from sound import Code

LITTLE = set("the a an of and or to in on at by for from with as is are was were be been that this these those it its which who whom he she they his her their not but also into than then there has have had can may would "
             "will such when where while some most more other only over under between during after before about against through no so if".split())


def kind(word, first):
    if any(c.isdigit() for c in word):
        return "numbers"
    if not any(c.isalpha() for c in word):
        return "signs"
    if word.lower() in LITTLE:
        return "little words"
    return "names" if word[0].isupper() and not first else "other words"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--line", required=True)
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--test", type=int, default=48)
    args = p.parse_args()
    import torch
    from protocol import Line
    from vote import Reader, memories, patch
    patch()
    key, (path, k) = args.memory.split(":")[1], args.line.split(":")
    reader = Reader(key, torch.float32, "three")
    m, = memories(args.memory, {key: reader}).values()
    code = Code(m, [], Path(f"runs/sound-code-{key}.pt"))
    lines = {"learned": Line(code, 0, path), "fixed": Line(code, int(k))}
    loud, examples = {n: defaultdict(list) for n in lines}, []
    for e in spread(load("dev", 3, 1000), args.test, 5, random.Random(6)):
        covers = pieces(m.S.tok, e["text"])[1]
        with torch.no_grad():
            flat = code.flat(m.translate(m.states(e["text"])))
            power = {n: line.send(flat, int(k)).pow(2).mean(1).cpu().numpy() for n, line in lines.items()}
        words = [(w.start(), w.end(), w[0]) for w in re.finditer(r"[^\W_]+(?:[.,'’-][^\W_]+)*|[^\w\s]", e["text"])]
        for n, x in power.items():
            x = x / x.mean()
            per = []
            for a, b, w in words:
                at = [i for i, (s, t) in enumerate(covers) if s - 1 < b and t - 1 > a]
                if at:
                    first = a == 0 or e["text"][:a].rstrip()[-1:] in ".!?"
                    loud[n][kind(w, first)].append(x[at].mean())
                    per.append((w, x[at].mean()))
            if n == "learned" and len(examples) < 3:
                examples.append(" ".join(f"{w}[{v:.1f}]" for w, v in per[:45]))
    for n, by in loud.items():
        print(n, {a: (round(float(np.mean(v)), 2), len(v)) for a, v in sorted(by.items(), key=lambda t: -np.mean(t[1]))})
    print(*examples, sep="\n")


if __name__ == "__main__":
    main()
