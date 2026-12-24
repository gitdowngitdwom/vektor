"""A protocol of our own: the parallel tracks over which one model hands its thought to another are learned, with noise on the line.

stream.py showed what fixed directions can do: 1,024 tracks carry everything, 128 lose almost half of the answers. Here the way onto the line and off it again is trained, so
that the tracks carry what Qwen needs and not what varies most. Everything else stays frozen: both models and SmolLM2's maps into Qwen.
  sending     the 1,024 strongest principal components of a text piece (sound.py's tracks) times one matrix: K numbers
  the line    adds noise in proportion to the signal's own strength, so shouting does not help
  hearing     each track is shrunk by how noisy it is, then a second matrix gives the components back, and with them Qwen's 6,144 keys and values
Every text in training gets another number of tracks (the first K of them) and another noise, so one protocol serves narrow and wide, quiet and noisy lines, and
the first tracks learn to carry the most important things. The teacher is Qwen itself, as in asks.py: behind the line it must bet on every next piece as it does with the text.

With --words the word piece itself gets a few tracks of its own. Straight tracks blur names and numbers ("Llama-4-Scout" arrived as "Llama-4-Score"), because
half an arrow is not a word. So every piece of the sender's vocabulary has a fixed random pattern on these tracks, and the receiver takes the nearest one, exactly;
the other tracks then only have to carry what the sender thought about it.

    python3 -I protocol.py --out runs/protocol --steps 3000
    python3 -I protocol.py --out runs/protocol --score --tracks 32,64,128,256,512 --lines none,10,5
"""
import argparse, copy, json, math, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import BOOK, BOOKS, grade, load, pieces, spread
from sound import Code


class Words:
    """The word pieces on a few tracks of their own: a fixed random pattern for every piece of the sender's vocabulary (each track equally strong), and at the
    receiver the piece with the nearest pattern. What a piece alone means for the memory (the maps' dictionary part) then comes from the receiver's own table."""

    def __init__(self, m, n, seed=0):
        import torch
        dev, d = m.R.device, m.S.dim
        self.m, self.n, self.wrong, self.sent = m, n, 0, 0
        self.table = BOOKS[(id(m.S.tok), False)]
        self.patterns = torch.randn(len(self.table), n, generator=torch.Generator().manual_seed(seed)).to(dev)
        self.patterns /= self.patterns.pow(2).mean(1, keepdim=True).sqrt()
        at = [d * x["depth"].index(BOOK) for x in m.maps]
        self.part = torch.cat([x["W"][a:a + d] for x, a in zip(m.maps, at)], 1)   # [size, 6144]
        self.rest = copy.copy(m)   # the same maps without their dictionary part
        self.rest.maps = [{**x, "W": x["W"].clone()} for x in m.maps]
        for x, a in zip(self.rest.maps, at):
            x["W"][a:a + d] = 0

    def through(self, text, db=None):
        """The dictionary part of the memory of a text, from the pieces as they arrive."""
        import torch
        import torch.nn.functional as F
        ids = torch.tensor(pieces(self.m.S.tok, text)[0], device=self.patterns.device)
        if db is not None:
            t = self.patterns[ids]
            t = t + torch.randn_like(t) * 10 ** (-db / 20)
            got = (t @ self.patterns.T).argmax(1)   # all patterns are equally long: the nearest is the one that points the same way
            self.wrong, self.sent, ids = self.wrong + (got != ids).sum().item(), self.sent + len(ids), got
        x = self.table[ids].float()
        return F.pad(x, (0, self.part.shape[0] - x.shape[1])) @ self.part


class Line:
    """Sending: a frame's principal components (the BASE strongest of each piece, weak ones a little louder) times A gives K tracks. Hearing: the tracks times B
    give the components back. At the start A and B just pass the first K components on. power: each track's strength on the line, measured as it goes.
    pulses: every track is only on or off. merge: one frame for this many pieces of the text."""

    def __init__(self, code, k, path=None, pulses=False, merge=1, base=1024):
        import torch
        self.code, dev = code, code.axes.device
        if path is None:
            z = {"A": torch.eye(base)[:, :k].contiguous(), "B": torch.eye(base)[:k].contiguous(), "power": code.power[:k].cpu() ** 0.5, "base": base, "pulses": False, "merge": 1}
        else:
            z = torch.load(path)
        if pulses and not z["pulses"]:   # from a trained line with continuous tracks to k pulses: random mixtures of its tracks, and the best straight guess back
            from stream import Pulses
            v = z["power"].numpy()
            p_ = Pulses(k, v)
            z |= {"A": z["A"] @ torch.tensor(p_.mix.T, dtype=torch.float32), "B": torch.tensor(p_.guess, dtype=torch.float32) @ z["B"], "power": torch.tensor((p_.mix ** 2 * v).sum(1), dtype=torch.float32), "pulses": True}
        if merge > 1 and z["merge"] == 1:   # from a frame per piece to a frame per `merge` pieces with k tracks for all of them: at first k / merge for each, as before
            each = k // merge
            z |= {"A": torch.block_diag(*[z["A"][:, :each]] * merge), "B": torch.block_diag(*[z["B"][:each]] * merge), "power": z["power"][:each].repeat(merge), "merge": merge}
        self.base, self.pulses, self.merge = z["base"], z["pulses"], z["merge"]
        self.A, self.B, self.power = (z[n].to(dev).clone() for n in ("A", "B", "power"))
        self.loud, self.axes = code.power[:self.base] ** -0.25, code.axes[:, :self.base]
        self.A.requires_grad_(), self.B.requires_grad_()

    def send(self, flat, k):
        """The tracks of every frame [frames, k]."""
        import torch
        c = self.code
        x = ((flat - c.mean) / c.scale) @ self.axes * self.loud
        if self.merge > 1:
            x = torch.cat([x, x[-1:].expand(-len(x) % self.merge, -1)]).reshape(-1, self.merge * x.shape[1])
        return x @ self.A[:, :k]

    def hear(self, t, n):
        """The 6,144 numbers of n pieces from their tracks."""
        c = self.code
        return ((t @ self.B[:t.shape[1]]).reshape(-1, self.base)[:n] / self.loud) @ self.axes.T * c.scale + c.mean

    def through(self, flat, k, db=None, learn=False):
        """There and back. db: signal over noise in decibels, None for a silent line; for pulses the share that arrives wrong."""
        import torch
        t = self.send(flat, k)
        if learn:
            with torch.no_grad():
                self.power[:k] = 0.99 * self.power[:k] + 0.01 * t.var(0)
        p = self.power[:k]
        if self.pulses:
            soft = torch.tanh(t / p.sqrt())
            t = soft + (torch.where(t > 0, 1.0, -1.0) - soft).detach()   # on or off; the gradient sees the soft version
            if db:
                t = torch.where(torch.rand_like(t) < db, -t, t)
        elif db is not None:
            noise = t.pow(2).mean() / 10 ** (db / 10)
            t = (t + noise.sqrt() * torch.randn_like(t)) * p / (p + noise.detach())   # noisy tracks count less
        return self.hear(t, len(flat))

    def split(self, flat):
        d = flat.shape[1] // len(self.code.m.maps)
        return [(p[:, :d // 2], p[:, d // 2:]) for p in flat.split(d, 1)]

    def state(self):
        return {"A": self.A.detach().cpu().clone(), "B": self.B.detach().cpu().clone(), "power": self.power.cpu().clone(), "base": self.base, "pulses": self.pulses, "merge": self.merge}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--asks", default="runs/asks/squad-c.pt,runs/asks/abstracts-c0.pt,runs/asks/abstracts-c1.pt,runs/asks/abstracts-c2.pt")
    p.add_argument("--widest", type=int, default=512)
    p.add_argument("--start", default="", help="a trained line to start from")
    p.add_argument("--pulses", action="store_true", help="every track is only on or off; --widest pulses per frame, --widths the same; noise: up to 5% arrive wrong")
    p.add_argument("--merge", type=int, default=1, help="one frame for this many pieces of the text, with --widest tracks")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--widths", default="64,128,256,512", help="how many tracks a text gets in training, by lot")
    p.add_argument("--texts", type=int, default=4, help="per step, half of them SQuAD paragraphs, half study abstracts")
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--average", type=float, default=0.998)
    p.add_argument("--words", type=int, default=0, help="so many more tracks for the word pieces themselves, which arrive exactly")
    p.add_argument("--score", action="store_true")
    p.add_argument("--fixed", action="store_true", help="with --score: the principal components, untrained")
    p.add_argument("--tracks", default="32,64,128,256,512")
    p.add_argument("--lines", default="none,10,5")
    p.add_argument("--test", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    import torch
    from transformers import DynamicCache
    from vote import PROMPTS, Reader, memories, patch, write
    patch()
    torch.manual_seed(args.seed)
    out, key = Path(args.out), args.memory.split(":")[1]
    out.mkdir(parents=True, exist_ok=True)
    reader = Reader(key, torch.float32, "three")
    m, = memories(args.memory, {key: reader}).values()
    R, dev = reader.R, reader.R.device
    if args.words:
        words = Words(m, args.words)
        train = [] if Path(f"runs/sound-code-{key}-rest.pt").exists() else random.Random(3).sample([q["text"] for ps in load("train", 1, 1000).values() for q in ps], 400)
        code = Code(words.rest, train, Path(f"runs/sound-code-{key}-rest.pt"))
    else:
        words, code = None, Code(m, [], Path(f"runs/sound-code-{key}.pt"))
    flat = lambda text: code.flat((words.rest if words else m).translate(m.states(text)))

    if args.score:
        line = Line(code, args.widest, None if args.fixed else out / "line.pt")
        test, res, rows = spread(load("dev", 3, 1000), args.test, 5, random.Random(6)), {}, []
        torch.manual_seed(1)
        for k in map(int, args.tracks.split(",")):
            for db in args.lines.split(","):
                got = []
                for e in test:
                    noise = None if db == "none" else float(db)
                    with torch.no_grad():
                        got_ = line.through(flat(e["text"]), k, noise) if k else code.mean.expand(len(pieces(m.S.tok, e["text"])[0]), -1)
                        m.known = {("line", 0): line.split(got_ + (words.through(e["text"], noise) if words else 0))}
                    place = m.read([["line"]], PROMPTS["one"][0])[0]
                    jobs = write([{"q": q, "gold": gold, "id": qid, "rule": "solo", "team": [(reader, (key, "line"))]} for qid, q, gold in e["qs"]], {(key, "line"): place}, {}, 80, 400)
                    got += [(grade(j["said"], j["gold"])[0], j["id"], j["said"], e["title"]) for j in jobs]
                name = f"{k}{f' + {args.words}' if words else ''} {'pulses' if line.pulses else 'tracks'}{f' for {line.merge} pieces' if line.merge > 1 else ''}, " + ("silent line" if db == "none" else f"{100 * float(db):.0f}% wrong" if line.pulses else f"{db} dB")
                res[name] = {"right": float(np.mean([g[0] for g in got])), "questions": len(got)}
                if words and words.sent:
                    res[name]["pieces that arrive wrong"], words.wrong, words.sent = words.wrong / words.sent, 0, 0
                rows += [{"way": name, "id": i, "said": s, "right": bool(r), "title": t} for r, i, s, t in got]
                print(f"  {name}: right {100 * res[name]['right']:.1f}%", flush=True)
                tag = "fixed" if args.fixed else "learned"
                (out / f"results-{tag}.json").write_text(json.dumps(res, indent=1))
                (out / f"answers-{tag}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        return

    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    line = Line(code, args.widest, args.start or None, args.pulses, args.merge)
    for q in R.model.parameters():
        q.requires_grad_(False)
    piles = {"squad": [], "abstracts": []}
    for path in args.asks.split(","):
        z = torch.load(path)
        for e in z["items"]:
            if z["config"]["kind"] == "squad":   # people's answers count as certain, as in real.py
                for r in e["rows"]:
                    if r["kind"] == "own":
                        r["p"][r["cut"] - 1:] = 0
                        r["p"][r["cut"] - 1:, 0] = 1
                        r["top"][r["cut"] - 1:, 0] = torch.tensor(r["ids"][r["cut"]:])
            piles[z["config"]["kind"]].append(e)
    watch = torch.load("data/asks/abstracts-watch.pt")["items"]
    print({k: len(v) for k, v in piles.items()}, "texts to learn from,", len(watch), "to watch", flush=True)
    with torch.no_grad():
        ids = R.bos + R.ids(PROMPTS["three"][0])
        cache = R.model.model(input_ids=torch.tensor([ids], device=dev), use_cache=True).past_key_values
        H, before = len(ids), [(l.keys, l.values) for l in cache.layers]
    G = before[0][0].shape[1]

    def loss_of(e, rows, k, db, scale=None):
        """How far Qwen's bets behind the line are from those behind the text, over the pieces of the questions and the answers."""
        with torch.no_grad():
            f = flat(e["text"])
            n = len(f)
            f = torch.cat([f, f[-1:].expand(-n % 128, -1)])   # a few sizes only
            exact = words.through(e["text"], db) if words else 0
            if words:
                exact = torch.cat([exact, exact[-1:].expand(len(f) - n, -1)])
        place = torch.arange(H, H + len(f), device=dev)
        seen = torch.cat([torch.ones(H, dtype=torch.bool), torch.arange(len(f)) < n])
        cos, sin = R.model.model.rotary_emb(before[0][0], place[None])
        rows, total = sorted(rows, key=lambda r: len(r["ids"])), 0.0
        noise_seed = random.getrandbits(31)
        for c in range(0, len(rows), args.rows):
            part = rows[c:c + args.rows]
            w = max(len(r["ids"]) for r in part)
            w += -w % 32
            torch.manual_seed(noise_seed)   # the same noise for all questions about one text
            kv, cache = line.split(line.through(f, k, db, learn=scale is not None and c == 0) + exact), DynamicCache()
            for l, (a, b) in enumerate(kv):
                a, b = (x.view(len(f), G, -1).transpose(0, 1)[None] for x in (a, b))
                half = a.shape[-1] // 2
                a = a * cos + torch.cat((-a[..., half:], a[..., :half]), -1) * sin
                a, b = (torch.cat([x, y], 2).expand(args.rows, -1, -1, -1) for x, y in zip(before[l], (a, b)))
                cache.update(a, b, l)
            see = torch.cat([seen.expand(w, -1), torch.ones(w, w, dtype=torch.bool).tril()], 1)
            mask = torch.zeros(args.rows, 1, w, see.shape[1]).masked_fill(~see, torch.finfo(torch.float32).min).to(dev)
            full = part + part[-1:] * (args.rows - len(part))
            h = R.model.model(input_ids=torch.tensor([r["ids"] + [R.eos] * (w - len(r["ids"])) for r in full], device=dev),
                              position_ids=torch.arange(H + n, H + n + w, device=dev)[None].expand(args.rows, -1), attention_mask=mask, past_key_values=cache, use_cache=True).last_hidden_state
            at = [(i, j, r, j - r["cut"] + 1 >= 0) for i, r in enumerate(part) for j in range(2, len(r["ids"]) - 1)]
            share = torch.tensor([1 / (len(r["ids"]) - r["cut"]) if a else 1 / (r["cut"] - 3) for _, _, r, a in at] + [0.0] * (-len(at) % 64), device=dev)
            fill = at + at[-1:] * (-len(at) % 64)
            top, bets = torch.stack([r["top"][j] for _, j, r, _ in fill]).long().to(dev), torch.stack([r["p"][j] for _, j, r, _ in fill]).float().to(dev)
            q = R.model.lm_head(h[[a[0] for a in fill], [a[1] for a in fill]]).float().log_softmax(-1).gather(1, top)
            left, over = (1 - bets.sum(1)).clamp(min=0), (1 - q.exp().sum(1)).clamp(min=1e-6)
            kl = (torch.xlogy(bets, bets) - bets * q).sum(1) + torch.xlogy(left, left) - left * over.log()
            loss = (kl * share).sum() / len(rows)
            if scale is not None:
                (scale * loss).backward()
            total += loss.item()
            del h, q, kl, loss, cache, kv
        return total

    def some(rng, e):
        out_ = []
        for kind, n in (("own", 4), ("foreign", 2), ("retell", 2)):
            of = [r for r in e["rows"] if r["kind"] == kind]
            out_ += rng.sample(of, min(n, len(of)))
        return out_
    calm = [line.A.detach().clone(), line.B.detach().clone()]   # the running mean of both matrices over about 500 steps: this is what is watched and kept
    opt, rng, log = torch.optim.Adam([line.A, line.B], lr=args.lr), random.Random(args.seed), open(out / "log.jsonl", "a")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    widths, step, t0, mean = [int(k) for k in args.widths.split(",")], 0, time.time(), None
    if (out / "resume.pt").exists():
        z = torch.load(out / "resume.pt")
        with torch.no_grad():
            line.A.copy_(z["A"]); line.B.copy_(z["B"]); line.power.copy_(z["power"].to(dev))
            calm = [x.to(dev) for x in z["calm"]]
        opt.load_state_dict(z["opt"]); sched.load_state_dict(z["sched"]); rng.setstate(z["rng"]); step, weight = z["step"], z["weight"]
        print("goes on after step", step, flush=True)

    def swap():
        with torch.no_grad():
            for x, y in zip((line.A, line.B), calm):
                z_ = x.clone()
                x.copy_(y)
                y.copy_(z_)

    def look():
        with torch.no_grad():
            state = torch.random.get_rng_state()
            got = {f"held-out, {k} pulses, 2% wrong" if args.pulses else f"held-out, {k} tracks, 10 dB": sum(loss_of(e, some(random.Random(5), e), k, 0.02 if args.pulses else 10.0) for e in watch[:16]) / 16 for k in widths}
            torch.random.set_rng_state(state)
        return got
    if step == 0:
        first = look()   # a narrow line's losses are larger: weighed so that every width has the same say
        weight = {k: 1 / v for k, v in zip(widths, first.values())}
        print("step 0", {k: round(v, 3) for k, v in first.items()}, flush=True)
        log.write(json.dumps({"step": 0, **first}) + "\n")
    while step < args.steps:
        step += 1
        opt.zero_grad()
        texts = [rng.choice(piles["squad" if i % 2 == 0 else "abstracts"]) for i in range(args.texts)]
        lots = [rng.choice(widths) for _ in texts]
        loss = sum(loss_of(e, some(rng, e), k, rng.uniform(0, 0.05) if args.pulses else rng.uniform(3, 20), weight[k] / args.texts) * weight[k] for e, k in zip(texts, lots)) / args.texts
        size = torch.nn.utils.clip_grad_norm_([line.A, line.B], 1.0).item()
        opt.step()
        sched.step()
        with torch.no_grad():
            keep = min(args.average, (step + 1) / (step + 10))   # a shorter memory at the start
            for x, y in zip((line.A, line.B), calm):
                y.mul_(keep).add_(x, alpha=1 - keep)
        mean = loss if mean is None else 0.98 * mean + 0.02 * loss
        if step % 25 == 0:
            row = {"step": step, "answer loss": round(mean, 4), "gradient norm": round(size, 3), "s_per_step": round((time.time() - t0) / 25, 2)}
            t0 = time.time()
            if step % 500 == 0 or step == args.steps:
                swap()
                row |= look()
                torch.save(line.state(), out / "line.pt")
                swap()
                torch.save({**line.state(), "calm": [x.cpu() for x in calm], "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.getstate(), "step": step, "weight": weight}, out / "resume.pt")
                t0 = time.time()
            print(" ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items()), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
