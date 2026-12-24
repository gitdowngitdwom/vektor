"""A thought as a stream: what does it take to send a memory over a line that is not made for numbers?

sound.py's tracks (principal components of Qwen's keys and values, as SmolLM2's memory gives them), sent in other ways:
  noise:10       every track as a continuous value, with noise on the line, 10 decibels below the signal
  pulses:1024    1,024 pulses for every piece of the text, each one on or off, nothing in between. A pulse is on when a random mixture of all tracks is above
                 zero; the receiver guesses the tracks from the pattern (the best straight guess for normally distributed tracks)
  steps:1        every track rounded to whole steps of this size, the digital way: strong tracks get many steps, weak ones none. The bits a perfect packer would need
                 are counted
  slow:0.5       only the slow half of every track's movement along the text: is a thought a flow, or does it jump from word to word?
  slowest:64:0.25  the 64 strongest tracks whole, of the others only the slowest quarter

    python3 -I stream.py --out runs/stream --ways plain,noise:10,noise:3,pulses:1024,slow:0.5 --test 48
"""
import argparse, json, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import grade, load, spread
from sound import Code


class Pulses:
    """P on/off pulses for K tracks with the given variances, and the best straight guess of the tracks from them."""

    def __init__(self, p, variances, seed=0):
        v = np.asarray(variances, float)
        self.mix = np.random.default_rng(seed).normal(size=(p, len(v)))
        c = (self.mix * v) @ self.mix.T
        d = np.sqrt(np.diag(c))
        both = 2 / np.pi * np.arcsin(np.clip(c / d[:, None] / d[None], -1, 1))   # how pulses go together
        self.guess = np.linalg.solve(both + 1e-3 * np.eye(p), np.sqrt(2 / np.pi) * (self.mix * v) / d[:, None])   # [P, K]

    def send(self, x):
        return x @ self.mix.T > 0

    def hear(self, on):
        return (2.0 * on - 1) @ self.guess


def slow(x, share):
    """Only the slowest part of each track's movement along the text."""
    from scipy.fft import dct, idct
    y = dct(x, axis=0, norm="ortho")
    y[max(1, int(np.ceil(share * len(x)))):] = 0
    return idct(y, axis=0, norm="ortho")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--tracks", type=int, default=1024)
    p.add_argument("--ways", default="plain,noise:20,noise:10,noise:5,noise:0,pulses:4096,pulses:2048,pulses:1024,pulses:512,pulses:256,slow:0.5,slow:0.25,slowest:128:0.25")
    p.add_argument("--test", type=int, default=48)
    args = p.parse_args()
    import torch
    from vote import PROMPTS, Reader, memories, patch, write
    patch()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    key, k = args.memory.split(":")[1], args.tracks
    reader = Reader(key, torch.float32, "three")
    m, = memories(args.memory, {key: reader}).values()
    train = [q["text"] for ps in load("train", 1, 1000).values() for q in ps]
    code = Code(m, random.Random(3).sample(train, 400), Path(f"runs/sound-code-{key}.pt"))
    power = code.power[:k].cpu().numpy().astype(float)
    gain, spreads = power ** -0.25, power ** 0.5   # weak tracks a little louder; then their variances
    test, head, rng, res, rows, still = spread(load("dev", 3, 1000), args.test, 5, random.Random(6)), PROMPTS["one"][0], np.random.default_rng(0), {}, [], []
    print(f"{len(test)} paragraphs, {sum(len(e['qs']) for e in test)} questions", flush=True)
    for way in args.ways.split(","):
        t0, got, (kind, *how) = time.time(), [], way.split(":")
        pulses = Pulses(int(how[0]), spreads) if kind == "pulses" else None
        rounded = []
        for e in test:
            x = code.tracks(m.translate(m.states(e["text"])), k).cpu().numpy().astype(float) * gain
            if way == args.ways.split(",")[0]:
                z = x - x.mean(0)
                still.append([(z[a:] * z[:-a]).sum(0) / np.maximum((z ** 2).sum(0), 1e-9) for a in (1, 2, 4, 8)])
            if kind == "noise":
                n = spreads.sum() / k / 10 ** (float(how[0]) / 10)   # the same noise on every track
                x = (x + rng.normal(0, np.sqrt(n), x.shape)) * spreads / (spreads + n)
            elif kind == "pulses":
                x = pulses.hear(pulses.send(x))
            elif kind == "steps":
                q = np.round(x / gain / float(how[0]))
                rounded.append(q)
                x = q * float(how[0]) * gain
            elif kind == "slow":
                x = slow(x, float(how[0]))
            elif kind == "slowest":
                x[:, int(how[0]):] = slow(x[:, int(how[0]):], float(how[1]))
            m.known = {("thought", 0): code.memory(torch.tensor(x / gain, dtype=torch.float32, device=m.R.device))}
            place = m.read([["thought"]], head)[0]
            jobs = write([{"q": q, "gold": gold, "id": qid, "rule": "solo", "team": [(reader, (key, "thought"))]} for qid, q, gold in e["qs"]], {(key, "thought"): place}, {}, 80, 400)
            got += [(grade(j["said"], j["gold"])[0], j["id"], j["said"], e["title"]) for j in jobs]
        if len(still) and "how alike neighbours are" not in res:
            s = np.nanmean(np.array(still), 0)   # [lags, tracks]
            res["how alike neighbours are"] = {f"tracks {a} to {b}": [round(float(v), 3) for v in s[:, a:b].mean(1)] for a, b in ((0, 4), (4, 16), (16, 64), (64, 256), (256, k))}
            print("  a track's likeness to itself 1, 2, 4, 8 pieces later:", res["how alike neighbours are"], flush=True)
        res[way] = {"right": float(np.mean([g[0] for g in got])), "questions": len(got)}
        if rounded:
            q, bits = np.concatenate(rounded).astype(int), 0.0
            for j in range(q.shape[1]):
                n = np.unique(q[:, j], return_counts=True)[1] / len(q)
                bits -= (n * np.log2(n)).sum()
            res[way] |= {"bits per piece": float(bits), "tracks that move": int((q != 0).any(0).sum())}
        rows += [{"way": way, "id": i, "said": s, "right": bool(r), "title": t} for r, i, s, t in got]
        print(f"  {way}: right {100 * res[way]['right']:.1f}%" + (f", {res[way]['bits per piece']:.0f} bits per piece, {res[way]['tracks that move']} tracks in use" if rounded else "") + f"  ({time.time() - t0:.0f} s)", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("done", flush=True)


if __name__ == "__main__":
    main()
