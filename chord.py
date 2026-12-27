"""A question as one short sound: the name in letters, what is wanted as a chord.

In reply.py what Qwen wants to know goes to SmolLM2 as sixteen bytes, and before rounding these are 64 numbers. Numbers can travel as they are: every number is the strength of one tone, and all 64 sound at once for a tenth of
a second. A name has to be spelled, so its letters come first, as bits, every bit a tone that is turned one way or the other, and short names are said several times. Together that is 0.15 seconds, an ordinary WAV file. SmolLM2
hears the file, takes the tones apart, reads the name, adds the numbers to its own state, and answers.

The opponent is the question in English, name in front, as bits on the same 512 tones and with the same power: 0.17 seconds on average.

    python3 -I chord.py --cpu --noise none,5,0,-5,-10,-15,aac:64000     # right answers through the air, with the right text in front of SmolLM2; white noise in decibels against the sound (ten minutes each)
    python3 -I chord.py --cpu --page 40                                  # the numbers of the first questions of the test, to play them on a web page
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reply import ASK, SIGNS, Answerer
from sound import RATE, hear, read, save, sing, squeezed

M, LOW, WIDE, STEP = 2205, 50, 512, 8     # samples per step; the first tone (505 Hz, and then one every 10 Hz); so many tones; the chord takes every eighth
LENGTH = np.array([[STEP * (6 * r + b) + STEP // 2 for r in range(8)] for b in range(6)])   # between the tones of the chord: how long the name is, six bits, each on eight tones


def bits(data):
    return np.unpackbits(np.frombuffer(data, np.uint8)) * 2.0 - 1


def letters(x):
    """The strengths of tones, read as bits, as text. What cannot be read is a question mark."""
    t = np.packbits(np.asarray(x) > 0).tobytes().decode("utf-8", errors="replace").rstrip("\0")
    return "".join(c if c.isprintable() and c != "�" else "?" for c in t)


def asks(name, numbers):
    """The name, said as often as it fits into 64 letters, then the chord. numbers: 64, each of the usual size 1."""
    said = name.encode()[:63]
    x = np.zeros((2, WIDE))
    x[0] = np.resize(bits(said), WIDE)
    x[1, ::STEP] = numbers * np.sqrt(STEP) * 0.95
    x[1, LENGTH] = bits(bytes([len(said)]))[2:, None]
    return x


def asked(x):
    """The name and the numbers again. How loud a tone is meant to be, the letters say: they are all equally loud."""
    n = max(1, sum(int(x[1, at].sum() > 0) << (5 - b) for b, at in enumerate(LENGTH)))
    name, loud = np.zeros(8 * n), np.abs(x[0]).mean()
    np.add.at(name, np.arange(WIDE) % (8 * n), x[0])
    return letters(name), x[1, ::STEP] / loud / np.sqrt(STEP) / 0.95


def spells(text):
    data = text.encode()
    data += b"\0" * (-len(data) % (WIDE // 8))
    return bits(data).reshape(-1, WIDE)


def travels(x, noise, rng, path):
    """Tones to a sound file and back, with noise on the way."""
    wave = sing(x, M, LOW)
    wave *= 0.05 / np.sqrt(np.mean(wave ** 2))
    if noise not in ("none",) and not noise.startswith("aac"):
        wave = wave + rng.normal(0, 0.05 * 10 ** (-float(noise) / 20), len(wave))
        wave *= min(1.0, 0.95 / np.abs(wave).max())
    save(path, wave)
    return hear(squeezed(path, int(noise.split(":")[1]))[0] if noise.startswith("aac") else read(path), M, LOW, WIDE)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/chord")
    p.add_argument("--reply", default="runs/reply")
    p.add_argument("--into", default="12,16,20")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--who", default="S")
    p.add_argument("--noise", default="none")
    p.add_argument("--test", type=int, default=300)
    p.add_argument("--page", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from real import grade
    out, run = Path(args.out), Path(args.reply)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    args.ways = f"{SIGNS};{ASK}"
    z = torch.load(run / "questions.pt", weights_only=False)
    A, some = Answerer(args, z, torch.load(run / "answerer.pt")), z["test"][:args.page or args.test]
    usual = A.signs.numbers(A.minds.to(A.dev)).flatten(1).detach()
    mean, size = usual.mean(0).cpu().numpy(), usual.std(0).cpu().numpy()   # both sides know these: from the practice questions
    numbers = (A.signs.numbers(torch.stack([x["mind"] for x in some]).float().to(A.dev)).flatten(1).detach().cpu().numpy() - mean) / size
    names = [A.tok.decode(A.enc(x["name"])[:48]) for x in some]
    if args.page:
        (out / "page.json").write_text(json.dumps({"rate": RATE, "samples": M, "low": LOW, "tones": WIDE, "step": STEP, "length": LENGTH.tolist(), "chords": [{"name": n, "numbers": [round(float(v), 2) for v in x]} for n, x in zip(names, numbers)]}))
        print("done", flush=True)
        return

    def felt_by(jobs, spot):   # SmolLM2 has nothing but what it has heard
        those = [(r, x) for r, way, x in jobs if way == SIGNS]
        return (torch.tensor([r for r, _ in those], device=A.dev), torch.full((len(those),), spot, device=A.dev), torch.tensor(np.stack([x["heard"] for _, x in those]) * size + mean, dtype=torch.float32, device=A.dev)) if those else None
    said, A.felt_by = A.said, felt_by
    A.said = lambda way, x, side: A.enc("\nAbout: " + x["line"] + "\nAnswer:") if way == ASK else said(way, x, side)
    f, rng, t0 = out / "results.json", np.random.default_rng(0), time.time()
    res, rows = json.loads(f.read_text()) if f.exists() else {}, []
    for noise in args.noise.split(","):
        jobs, whole, off, long = [], {SIGNS: [], ASK: []}, [], {SIGNS: [], ASK: []}
        for x, name, n in zip(some, names, numbers):
            sent, line = asks(name, n), spells(f"{name}; {x['q']}")
            got, heard = asked(travels(sent, noise, rng, out / "message.wav"))
            text = letters(travels(line, noise, rng, out / "message.wav").ravel())
            whole[SIGNS].append(got == name), whole[ASK].append(text == f"{name}; {x['q']}"), off.append(np.mean((heard - n) ** 2))
            for w, v in ((SIGNS, sent), (ASK, line)):
                long[w].append((len(v) + 1) * M / RATE)
            jobs += [(SIGNS, {**x, "name": got, "heard": heard}, z["library"][x["end"]]), (ASK, {**x, "line": text}, z["library"][x["end"]])]
        says = A.answers(jobs, "test")
        each = [float(grade(answer, x["gold"])[0]) for (answer, *_), (_, x, _) in zip(says, jobs)]
        right = {SIGNS: each[::2], ASK: each[1::2]}
        d = 100 * (np.array(right[SIGNS]) - np.array(right[ASK]))
        m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
        res[noise] = {**{w: {"right": float(np.mean(right[w])), "letters all right": float(np.mean(whole[w])), "seconds": float(np.mean(long[w]))} for w in right}, "chord minus English": f"{d.mean():+.1f} ({np.percentile(m, 2.5):.1f} to {np.percentile(m, 97.5):.1f})",
                      "the numbers are off by": float(np.mean(off))}
        rows += [{"noise": noise, "q": x["q"], "gold": x["gold"], "heard": [a["name"], b["line"]], "says": [u[0], v[0]], "right": [r, s]} for x, (_, a, _), (_, b, _), u, v, r, s in zip(some, jobs[::2], jobs[1::2], says[::2], says[1::2], right[SIGNS], right[ASK])]
        f.write_text(json.dumps(res, indent=1))
        (out / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"noise {noise}: " + "; ".join(f"{w}: right {v['right']:.1%}, letters all right {v['letters all right']:.1%}, {v['seconds']:.2f} s" for w, v in res[noise].items() if isinstance(v, dict)) + f"; chord minus English {res[noise]['chord minus English']}; numbers off by {np.mean(off):.3f} (their usual size is 1); {(time.time() - t0) / 60:.1f} minutes", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
