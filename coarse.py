"""How coarse may the learned protocol's numbers be? Every track rounded to whole steps (a share of its own usual swing), and the bits a perfect packer would need.

    python3 -I coarse.py --line runs/protocol/line.pt --out runs/protocol-coarse
"""
import argparse, json, random, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import grade, load, spread
from sound import Code


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--line", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--ways", default="128:0,128:0.5,128:1,128:1.5,256:1,256:1.5,256:2")
    p.add_argument("--test", type=int, default=48)
    args = p.parse_args()
    import torch
    from protocol import Line
    from vote import PROMPTS, Reader, memories, patch, write
    patch()
    out, key = Path(args.out), args.memory.split(":")[1]
    out.mkdir(parents=True, exist_ok=True)
    reader = Reader(key, torch.float32, "three")
    m, = memories(args.memory, {key: reader}).values()
    line, res = Line(Code(m, [], Path(f"runs/sound-code-{key}.pt")), 0, args.line), {}
    test = spread(load("dev", 3, 1000), args.test, 5, random.Random(6))
    for way in args.ways.split(","):
        k, step = int(way.split(":")[0]), float(way.split(":")[1])
        swing, seen, got = line.power[:k].sqrt(), [], []
        for e in test:
            with torch.no_grad():
                flat = line.code.flat(m.translate(m.states(e["text"])))
                t = line.send(flat, k)
                if step:
                    q = torch.round(t / swing / step)
                    seen.append(q.cpu().numpy().astype(int))
                    t = q * step * swing
                m.known = {("line", 0): line.split(line.hear(t, len(flat)))}
            place = m.read([["line"]], PROMPTS["one"][0])[0]
            jobs = write([{"q": q_, "gold": gold, "id": i, "rule": "solo", "team": [(reader, (key, "line"))]} for i, q_, gold in e["qs"]], {(key, "line"): place}, {}, 80, 400)
            got += [grade(j["said"], j["gold"])[0] for j in jobs]
        bits = 0.0
        if seen:
            q = np.concatenate(seen)
            for j in range(k):
                n = np.unique(q[:, j], return_counts=True)[1] / len(q)
                bits -= (n * np.log2(n)).sum()
        res[way] = {"right": float(np.mean(got)), "questions": len(got), "bits per piece": float(bits) if seen else None}
        print(f"  {k} tracks, steps of {step} swings: right {100 * np.mean(got):.1f}%" + (f", {bits:.0f} bits per piece" if seen else ""), flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
