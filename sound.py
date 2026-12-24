"""A thought as a sound: SmolLM2 reads a paragraph, its memory becomes one continuous wave, and Qwen answers from the wave alone.

What Qwen needs of a paragraph are the keys and values of 24 layers: 6,144 numbers for every piece of the text. They are far from independent. A fixed
set of directions (principal components, fitted once on other paragraphs) turns them into K parallel tracks, one number per piece and track. Each track gets a tone
of its own, whose strength follows its number from piece to piece, and all tones together are the sound: a lapped cosine transform (MDCT, what MP3 uses to take
music apart, here to put a thought together), written as an ordinary 16-bit WAV file. The receiver hears the file, takes the tones apart, and has the tracks again.

    python3 -I sound.py --out runs/sound-tracks --tracks 16,32,64,128,256,512,1024,6144 --test 48          # how many tracks does a thought need?
    python3 -I sound.py --out runs/sound-noise --tracks 256 --wave --noise none,30,20,10,5,0 --test 48      # and how much hiss does it bear?
"""
import argparse, json, random, subprocess, sys, time, wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import grade, load, spread

RATE = 44100


def frames(m):
    """The MDCT's window and cosines for m tones: [2m, m]."""
    n = np.arange(2 * m)
    return np.sin(np.pi / (2 * m) * (n + 0.5))[:, None] * np.sqrt(2 / m) * np.cos(np.pi / m * (n[:, None] + 0.5 + m / 2) * (np.arange(m)[None] + 0.5))


def sing(x, m, low):
    """Tracks [pieces, K] as one wave: m samples per piece, track 0 on tone `low`, the next on the tone above."""
    f, out = frames(m), np.zeros((len(x) + 1) * m)
    for i, row in enumerate(x @ f[:, low:low + x.shape[1]].T):
        out[i * m:(i + 2) * m] += row
    return out


def hear(sound, m, low, k):
    """The tracks again."""
    f, n = frames(m), len(sound) // m - 1
    return np.stack([sound[i * m:(i + 2) * m] for i in range(n)]) @ f[:, low:low + k]


def save(path, sound):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(np.clip(np.round(sound * 32767), -32768, 32767).astype("<i2").tobytes())


def read(path):
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2") / 32767


def squeezed(path, rate):
    """The file after a trip through AAC, the way messengers and music services shrink sound, at this many bits per second; put back in step with the original."""
    small, back = path.with_suffix(".m4a"), path.with_name(path.stem + "-back.wav")
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", str(rate), str(path), str(small)], check=True, capture_output=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{RATE}", str(small), str(back)], check=True, capture_output=True)
    a, b = read(path), read(back)
    n = 2 ** int(np.ceil(np.log2(len(a) + len(b))))
    shift = int(np.argmax(np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)))
    shift -= n if shift > n // 2 else 0
    b = b[shift:] if shift >= 0 else np.concatenate([np.zeros(-shift), b])
    return np.pad(b, (0, max(0, len(a) - len(b))))[:len(a)], shift


class Code:
    """Keys and values of all layers <-> K tracks, by principal components of paragraphs that are not in the test."""

    def __init__(self, m, texts, path):
        import torch
        self.m, dev = m, m.R.device
        if path.exists():
            z = torch.load(path)
        else:
            t0, n, mean, square = time.time(), 0, 0.0, 0.0
            for text in texts:
                x = self.flat(m.translate(m.states(text)))
                n, mean, square = n + len(x), mean + x.sum(0), square + x.T @ x
            mean = mean / n
            cov = (square / n - mean[:, None] * mean[None]).cpu().double()
            size = cov.diagonal().view(len(m.maps), 2, -1).mean(-1).sqrt()   # every layer's keys and every layer's values count alike
            scale = size[:, :, None].expand(-1, -1, cov.shape[0] // len(m.maps) // 2).reshape(-1)
            power, axes = torch.linalg.eigh(cov / scale[:, None] / scale[None])
            z = {"mean": mean.cpu(), "scale": scale.float(), "axes": axes.flip(1).float(), "power": power.flip(0).float(), "pieces": n}
            torch.save(z, path)
            print(f"{n} pieces of {len(texts)} paragraphs, {time.time() - t0:.0f} s", flush=True)
        self.mean, self.scale, self.axes, self.power = (z[k].to(dev) for k in ("mean", "scale", "axes", "power"))
        for k in (16, 32, 64, 128, 256, 512, 1024):
            print(f"{k} tracks hold {100 * (self.power[:k].sum() / self.power.sum()).item():.1f}%", end="; ")
        print(flush=True)

    @staticmethod
    def flat(kv):
        import torch
        return torch.cat([torch.cat(pair, 1) for pair in kv], 1).float()

    def tracks(self, kv, k):
        return ((self.flat(kv) - self.mean) / self.scale) @ self.axes[:, :k]

    def memory(self, x):
        y = (x @ self.axes[:, :x.shape[1]].T) * self.scale + self.mean
        d = y.shape[1] // len(self.m.maps)
        return [(p[:, :d // 2], p[:, d // 2:]) for p in y.split(d, 1)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--tracks", default="256")
    p.add_argument("--wave", action="store_true", help="through a WAV file; else the tracks are handed over as they are")
    p.add_argument("--samples", type=int, default=1024, help="samples per piece of the text (44,100 are a second)")
    p.add_argument("--low", type=int, default=6, help="the lowest tone used")
    p.add_argument("--line", default="", help="protocol.py's learned tracks in place of the principal components")
    p.add_argument("--noise", default="none", help="white noise added to the wave, as signal-to-noise ratios in decibels; aac:64000: squeezed as a messenger would, at so many bits per second")
    p.add_argument("--test", type=int, default=96)
    p.add_argument("--fit", type=int, default=400)
    args = p.parse_args()
    import torch
    from vote import PROMPTS, Reader, memories, patch, write
    patch()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    key = args.memory.split(":")[1]
    reader = Reader(key, torch.float32, "three")
    m, = memories(args.memory, {key: reader}).values()
    train = [q["text"] for ps in load("train", 1, 1000).values() for q in ps]
    code = Code(m, random.Random(3).sample(train, args.fit), Path(f"runs/sound-code-{key}.pt"))
    line = None
    if args.line:
        from protocol import Line
        line = Line(code, 0, args.line)
    test, head, rng, res, rows = spread(load("dev", 3, 1000), args.test, 5, random.Random(6)), PROMPTS["one"][0], np.random.default_rng(0), {}, []
    print(f"{len(test)} paragraphs, {sum(len(e['qs']) for e in test)} questions", flush=True)
    for k in [int(x) for x in args.tracks.split(",")]:
        for noise in args.noise.split(","):
            t0, got, seconds = time.time(), [], []
            for e in test:
                kv = m.translate(m.states(e["text"]))
                if line:
                    with torch.no_grad():
                        x = line.send(code.flat(kv), k)
                else:
                    x = code.tracks(kv, k)
                if args.wave:
                    gain = np.ones(k) if line else code.power[:k].cpu().numpy() ** -0.25   # weak tracks a little louder: the best straight code for a noisy line
                    sound = sing(x.cpu().numpy() * gain, args.samples, args.low)
                    peak = np.abs(sound).max() / 0.9
                    save(out / "last.wav", sound / peak)
                    heard = read(out / "last.wav")
                    if noise.startswith("aac"):
                        heard = squeezed(out / "last.wav", int(noise.split(":")[1]))[0]
                    elif noise != "none":
                        heard = heard + rng.normal(0, np.sqrt((heard ** 2).mean() / 10 ** (float(noise) / 10)), len(heard))
                    seconds.append(len(heard) / RATE)
                    y = hear(heard, args.samples, args.low, k) * peak
                    if noise != "none":   # what is known of the noise pulls uncertain tracks towards their mean
                        n = ((heard - read(out / "last.wav")) ** 2).mean() * peak ** 2
                        s = (line.power if line else code.power ** 0.5)[:k].cpu().numpy()
                        y = y * s / (s + n)
                    x = torch.tensor(y / gain, dtype=torch.float32, device=x.device)
                if line:
                    with torch.no_grad():
                        m.known = {("thought", 0): line.split(line.hear(x, len(x)))}
                else:
                    m.known = {("thought", 0): code.memory(x)}
                place = m.read([["thought"]], head)[0]
                jobs = write([{"q": q, "gold": gold, "id": qid, "rule": "solo", "team": [(reader, (key, "thought"))]} for qid, q, gold in e["qs"]], {(key, "thought"): place}, {}, 80, 400)
                got += [(grade(j["said"], j["gold"])[0], j["id"], j["said"], e["title"]) for j in jobs]
            name = f"{k} tracks" + (f", {'no noise' if noise == 'none' else noise if noise.startswith('aac') else noise + ' dB'}" if args.wave else "")
            res[name] = {"right": float(np.mean([g[0] for g in got])), "questions": len(got), **({"seconds of sound per paragraph": float(np.median(seconds))} if seconds else {})}
            rows += [{"way": name, "id": i, "said": s, "right": bool(r), "title": t} for r, i, s, t in got]
            print(f"  {name}: right {100 * res[name]['right']:.1f}%" + (f", {np.median(seconds):.2f} s of sound per paragraph" if seconds else "") + f"  ({time.time() - t0:.0f} s)", flush=True)
            (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("done", flush=True)


if __name__ == "__main__":
    main()
