"""The learned protocol (protocol.py) trained in one piece and in fixed sizes, so that the same script runs on a Mac, on an NVIDIA card and on a Google TPU.

protocol.py goes text by text, every text in its own size, and stops many times per step to look at a number. A TPU has every operation compiled first, once for every new
size, and works best when a whole step is one single program (tpu_check.py counts this). So here
  - the texts come in two sizes only (--sizes: places in the memory, pieces the sender reads), filled up at the end where nothing looks,
  - all questions about a text stand one after another in one row, and each piece sees the memory and what came before it in its own question,
  - both models' layers are written out below: from the pieces to the loss it is one function of plain arrays (Whole.loss), which --compile hands over as a whole,
  - positions are turned into angles by plain multiplication, because a TPU rounds the factors of matrix products (there 513 would be 512),
  - numbers come back from the chip only when something is written down.
What is learned is the same: the way onto the line (A) and off it again (B); the result (line.pt) is scored by protocol.py --score.

    python3 -I own.py --out runs/own --steps 2800 --widths 64,128,256 --at-once 1                      # Mac
    python3 -I own.py --out runs/own --steps 2800 --widths 64,128,256 --compile inductor --texts 16    # NVIDIA card
    python3 -I own.py --out runs/own --steps 2800 --widths 64,128,256 --compile tpu --texts 16         # TPU, one process per chip
    python3 -I own.py --out runs/try --check                                                           # against protocol.py's own loss and gradient
"""
import argparse, json, math, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import AHEAD, BOOK, BOOKS, DEMO, at_depth, pieces, places
from sound import Code


def turned(x, cos, sin):
    """Keys or questions turned to their positions."""
    import torch
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin


def angles(freq, pos):
    import torch
    a = pos[..., None].float() * freq
    a = torch.cat((a, a), -1)[:, None]
    return a.cos(), a.sin()


def layers(model, x, cos, sin, mask=None, memory=None, look=None):
    """The layers of a Llama or Qwen model (transformers' own modules, one after another). memory: keys and values [layers, 2, texts, heads, places, size] that come
    before x in every layer. look(depth, states) is shown the states before each layer and after the last."""
    import torch
    import torch.nn.functional as F
    T, S, _ = x.shape
    for l, layer in enumerate(model.layers):
        if look is not None:
            look(l, x)
        a, h = layer.self_attn, layer.input_layernorm(x)
        q, k, v = (f(h).view(T, S, -1, a.head_dim).transpose(1, 2) for f in (a.q_proj, a.k_proj, a.v_proj))
        q, k = turned(q, cos, sin), turned(k, cos, sin)
        if memory is not None:
            k, v = torch.cat([memory[l, 0], k], 2), torch.cat([memory[l, 1], v], 2)
        k, v = (z[:, :, None].expand(-1, -1, a.num_key_value_groups, -1, -1).flatten(1, 2) for z in (k, v))
        x = x + a.o_proj(F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None).transpose(1, 2).reshape(T, S, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    x = model.norm(x)
    if look is not None:
        look(len(model.layers), x)
    return x


class Whole:
    """Everything between a text's pieces and the reader's bets."""

    def __init__(self, m, code, head, words=None, base=1024):
        import torch
        self.R, self.S, self.words = m.R, m.S, words
        dev, R, rest = m.R.device, m.R, (words.rest if words else m)
        N, self.L = len(code.mean), len(rest.maps)
        loud = code.power[:base] ** -0.25
        # from the sender's states straight to the line's 1,024 starting tracks: the maps and the principal components as one matrix per depth
        self.ways, d, size = {}, m.S.dim, N // self.L
        off = -code.mean.clone()
        for l, one in enumerate(rest.maps):
            at = slice(l * size, (l + 1) * size)
            down = code.axes[at, :base] * loud / code.scale[at, None]
            off[at] += one["b"]
            for i, depth in enumerate(one["depth"]):
                if not (words and depth == BOOK):
                    self.ways[depth] = self.ways.get(depth, 0) + one["W"][i * d:(i + 1) * d] @ down
        self.off = (off / code.scale) @ code.axes[:, :base] * loud
        self.up, self.mean = (code.axes[:, :base] / loud).T * code.scale, code.mean   # and from them to the reader's keys and values
        if BOOK in self.ways or words:
            self.table = BOOKS[(id(m.S.tok), False)]
        with torch.no_grad():
            ids = R.bos + R.ids(head)
            got = R.model.model(input_ids=torch.tensor([ids], device=dev), use_cache=True).past_key_values
        self.H, self.head = len(ids), torch.stack([torch.stack((l.keys, l.values)) for l in got.layers])   # [layers, 2, 1, heads, H, size]
        self.freq, self.freq_s = (x.model.model.rotary_emb.inv_freq.float().to(dev) for x in (R, m.S))

    def send(self, b):
        """The starting tracks [texts, places, 1024] of a batch, from the sender's reading."""
        import torch
        import torch.nn.functional as F
        T, P = b["own"].shape
        row, got = torch.arange(T, device=b["own"].device)[:, None], [self.off.expand(T, P, -1)]

        def look(depth, x):
            for kind, at in ((0, b["own"]), (1, b["last"])):
                if AHEAD * kind + depth in self.ways:
                    got[0] = got[0] + F.layer_norm(x[row, at].float(), (x.shape[-1],)) @ self.ways[AHEAD * kind + depth]
        cos, sin = (z.to(self.S.dtype) for z in angles(self.freq_s, torch.arange(b["read"].shape[1], device=row.device)[None]))
        layers(self.S.model.model, self.S.emb(b["read"]), cos, sin, look=look)
        if BOOK in self.ways:
            x = self.table[b["pieces"]].float()
            got[0] = got[0] + F.pad(x, (0, self.ways[BOOK].shape[0] - x.shape[-1])) @ self.ways[BOOK]
        return got[0]

    def loss(self, A, B, start, noise, b):
        """How far the reader's bets behind the line are from those behind the text, summed over the texts with their weights; the tracks as they leave; and the loss of every text."""
        on, there = b["tracks"][:, None], b["there"][:, :, None]     # which tracks a text may use, which places it has
        t = start @ A * on
        level = (t.pow(2) * there).sum((1, 2)) / (there.sum((1, 2)) * on.sum((1, 2))) * b["hiss"]     # hiss: noise over signal, 0 for a silent line
        p, level = b["power"], level[:, None, None]
        heard = (t + (level + 1e-12).sqrt() * noise) * p / (p + level.detach()) * on
        each = self.judge(self.memory(heard, B, b.get("arrived")), b)
        return (each * b["weight"]).sum(), t.detach(), each.detach()

    def memory(self, heard, B, arrived=None, place=None):
        """The reader's memory [layers, 2, texts, heads, places, size] from the tracks as they arrived [texts, places, tracks]: its own beginning, then the text. place: where they stand
        [texts, places], if not one behind the other from the first on."""
        import torch
        import torch.nn.functional as F
        T, P, _ = heard.shape
        y = heard @ B @ self.up + self.mean
        if self.words:
            x = self.table[arrived].float()
            y = y + F.pad(x, (0, self.words.part.shape[0] - x.shape[-1])) @ self.words.part
        G, d = self.head.shape[3], self.head.shape[5]
        y = y.view(T, P, self.L, 2, G, d).permute(2, 3, 0, 4, 1, 5)
        cos, sin = angles(self.freq, torch.arange(self.H, self.H + P, device=heard.device)[None] if place is None else place)
        y = torch.stack((turned(y[:, 0], cos[None], sin[None]), y[:, 1]), 1)
        return torch.cat([self.head.expand(-1, -1, T, -1, -1, -1), y], 4)

    def mask(self, b):
        """What every piece of the questions may look at: the memory's places, and what came before it in its own question."""
        import torch
        T, S = b["ask"].shape
        mine = (b["row"][:, :, None] == b["row"][:, None]) & torch.ones(S, S, dtype=torch.bool, device=b["row"].device).tril()
        return torch.cat([torch.ones(T, S, self.H, dtype=torch.bool, device=mine.device), b["there"].bool()[:, None].expand(-1, S, -1), mine], 2)[:, None]

    def judge(self, memory, b):
        """How far the reader's bets behind these memories are from those behind the texts themselves: the loss of every text."""
        import torch
        T = len(b["ask"])
        h = layers(self.R.model.model, self.R.emb(b["ask"]), *angles(self.freq, b["place"]), self.mask(b), memory)
        q = self.R.model.lm_head(h.flatten(0, 1)[b["at"].flatten()]).float().log_softmax(-1).gather(1, b["top"].flatten(0, 1))
        bets = b["bets"].flatten(0, 1)
        left, over = (1 - bets.sum(1)).clamp(min=0), (1 - q.exp().sum(1)).clamp(min=1e-6)
        kl = (torch.xlogy(bets, bets) - bets * q).sum(1) + torch.xlogy(left, left) - left * over.log()
        return (kl * b["share"].flatten()).view(T, -1).sum(1)


def batch(m, H, items, widths, hiss, weight, P, read, ask, most, widest):
    """Texts as arrays of one size. items: [(text, its rows)]; what does not fit is left out (whole texts beforehand, see fits)."""
    import torch
    S, R, b, before = m.S, m.R, {}, m.before
    add = lambda name, x: b.setdefault(name, []).append(x)
    for i, (e, rows) in enumerate(items):
        ids = pieces(S.tok, e["text"])[0]
        own, last, _ = places(S.tok, e["text"])
        n, F = len(own), len(before)
        more = P - n
        add("read", before + ids + [S.eos] * (read - F - n))
        add("own", [F + x for x in own] + [F + own[-1]] * more)
        add("last", [F + x for x in last] + [F + last[-1]] * more)
        add("pieces", ids + ids[-1:] * more)
        add("there", [1.0] * n + [0.0] * more)
        q, row, place, at, top, bets, share, kept = [], [], [], [], [], [], [], []
        for r in rows:
            if len(q) + len(r["ids"]) <= ask and len(at) + len(r["ids"]) - 3 <= most:
                for j in range(2, len(r["ids"]) - 1):
                    at.append(i * ask + len(q) + j)
                    top.append(r["top"][j])
                    bets.append(r["p"][j])
                    share.append(1 / (len(r["ids"]) - r["cut"]) if j - r["cut"] + 1 >= 0 else 1 / (r["cut"] - 3))
                row += [len(kept)] * len(r["ids"])
                place += range(H + n, H + n + len(r["ids"]))
                q += r["ids"]
                kept.append(r)
        gap, fill = ask - len(q), most - len(at)
        add("ask", q + [R.eos] * gap)
        add("row", row + [-1 - x for x in range(gap)])
        add("place", place + [H + n] * gap)
        add("at", at + [i * ask] * fill)
        add("top", torch.cat([torch.stack(top).long(), torch.zeros(fill, top[0].shape[0], dtype=torch.long)]))
        add("bets", torch.cat([torch.stack(bets).float(), torch.full((fill, bets[0].shape[0]), 1 / bets[0].shape[0])]))
        add("share", [x / len(kept) for x in share] + [0.0] * fill)
        add("tracks", [1.0] * widths[i] + [0.0] * (widest - widths[i]))
    b = {k: torch.stack(v) if isinstance(v[0], torch.Tensor) else torch.tensor(v) for k, v in b.items()}
    b["hiss"], b["weight"] = torch.tensor([0.0 if x is None else 10 ** (-x / 10) for x in hiss]), torch.tensor(weight, dtype=torch.float32)
    return b


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--asks", default="runs/asks/squad-c.pt,runs/asks/abstracts-c0.pt,runs/asks/abstracts-c1.pt,runs/asks/abstracts-c2.pt")
    p.add_argument("--watch", default="data/asks/abstracts-watch.pt")
    p.add_argument("--start", default="", help="a trained line to start from")
    p.add_argument("--words", type=int, default=0, help="so many more tracks for the word pieces themselves, as in protocol.py")
    p.add_argument("--widths", default="64,128,256", help="how many tracks a text gets in training, by lot; the last is the widest")
    p.add_argument("--texts", type=int, default=4, help="per step, half of them SQuAD paragraphs, half study abstracts")
    p.add_argument("--at-once", type=int, default=0, help="so many texts through the chip together (the gradients add up); 0: all of one size; 1 for a Mac's memory")
    p.add_argument("--sizes", default="256:384,512:640", help="for paragraphs and for abstracts: places of the memory, and pieces that the sender reads")
    p.add_argument("--ask", type=int, default=320, help="room for the questions about a text, in pieces")
    p.add_argument("--most", type=int, default=288, help="and for the pieces of them that count")
    p.add_argument("--steps", type=int, default=2800)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--average", type=float, default=0.998)
    p.add_argument("--compile", default="", help="hand the whole step over as one program: tpu, inductor (NVIDIA), or aot_eager (only takes it apart: a test that works anywhere)")
    p.add_argument("--check", action="store_true", help="compare loss and gradient with protocol.py's, then stop")
    p.add_argument("--probe", default="", help="a file with the loss and gradient of a few texts: compared with those here if it exists, else written; to hold one chip against another")
    p.add_argument("--code", default="", help="the principal components (sound.py), else runs/sound-code-<reader>.pt")
    p.add_argument("--every", type=int, default=25, help="write down how it goes every so many steps")
    p.add_argument("--look", type=int, default=500, help="watch held-out texts and save every so many steps")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    import torch
    if args.cpu:
        import run
        run.pick_device = lambda: torch.device("cpu")
    from protocol import Line, Words
    from vote import PROMPTS, Reader, memories
    torch.manual_seed(args.seed)
    out, key, widths = Path(args.out), args.memory.split(":")[1], [int(k) for k in args.widths.split(",")]
    out.mkdir(parents=True, exist_ok=True)
    reader = Reader(key, torch.float32, "three")
    reader.R.model.config._attn_implementation = "sdpa"
    m, = memories(args.memory, {key: reader}).values()
    R, dev = reader.R, reader.R.device
    for q in (*R.model.parameters(), *m.S.model.parameters()):
        q.requires_grad_(False)
    words = Words(m, args.words) if args.words else None
    code = Code(words.rest if words else m, [], Path(args.code or f"runs/sound-code-{key}{'-rest' if words else ''}.pt"))
    whole = Whole(m, code, PROMPTS["three"][0], words)
    line = Line(code, widths[-1], args.start or None)
    print(f"pieces before a text: {whole.H} for the reader, {len(m.before)} for the sender, whose states are read at {len(whole.ways)} depths", flush=True)
    sizes = dict(zip(("squad", "abstracts"), (tuple(map(int, s.split(":"))) for s in args.sizes.split(","))))
    piles, out_ = {"squad": [], "abstracts": []}, 0
    for path in args.asks.split(","):
        z = torch.load(path)
        kind = z["config"]["kind"]
        for e in z["items"]:
            if len(pieces(m.S.tok, e["text"])[0]) > sizes[kind][0]:
                out_ += 1
                continue
            if kind == "squad":   # people's answers count as certain, as in real.py
                for r in e["rows"]:
                    if r["kind"] == "own":
                        r["p"][r["cut"] - 1:] = 0
                        r["p"][r["cut"] - 1:, 0] = 1
                        r["top"][r["cut"] - 1:, 0] = torch.tensor(r["ids"][r["cut"]:])
            piles[kind].append(e)
    watch = [e for e in torch.load(args.watch)["items"] if len(pieces(m.S.tok, e["text"])[0]) <= sizes["abstracts"][0]][:16]
    print({k: len(v) for k, v in piles.items()}, f"texts to learn from ({out_} are too long),", len(watch), "to watch", flush=True)

    def some(rng, e):
        out_ = []
        for kind, n in (("own", 4), ("foreign", 2), ("retell", 2)):
            of = [r for r in e["rows"] if r["kind"] == kind]
            out_ += rng.sample(of, min(n, len(of)))
        return out_
    ways = dict(backend=args.compile, fullgraph=True, dynamic=False)
    send, loss_of = (torch.compile(f, **ways) if args.compile else f for f in (whole.send, whole.loss))
    noise_ = torch.Generator().manual_seed(args.seed + 1)

    def go(items, kind, ks, hiss, weight, learn):
        """One size's texts through everything: the gradients are added up in line.A and line.B."""
        b = batch(m, whole.H, items, ks, hiss, weight, *sizes[kind], args.ask, args.most, widths[-1])
        noise = torch.randn(len(items), sizes[kind][0], widths[-1], generator=noise_)
        if words:
            db = torch.tensor([0.0 if x is None else 10 ** (-x / 20) for x in hiss])[:, None, None]
            t = words.patterns[b["pieces"].to(dev)] + (db * torch.randn(len(items), sizes[kind][0], words.n, generator=noise_)).to(dev)
            b["arrived"] = (t @ words.patterns.T).argmax(-1)
        b = {k: v.to(dev) for k, v in b.items()} | {"power": line.power}
        with torch.no_grad():
            start = send(b)
        loss, t, each = loss_of(line.A, line.B, start, noise.to(dev), b)
        if learn:
            loss.backward()
        return each, t, b["there"], b["tracks"]

    if args.check:
        check(args, m, whole, line, code, go, some, piles, words, PROMPTS)
        return
    if args.probe:
        got, there = [], torch.load(args.probe) if Path(args.probe).exists() else None
        for kind in ("squad", "abstracts"):
            line.A.grad = line.B.grad = None
            each, *_ = go([(e, some(random.Random(1), e)) for e in piles[kind][:2]], kind, [widths[0], widths[-1]], [10.0, 10.0], [0.5, 0.5], True)
            got.append((each.mean().item(), torch.cat([x.grad.flatten().cpu() for x in (line.A, line.B)])))
        if there is None:
            torch.save(got, args.probe)
        for kind, (a, x), (b, y) in zip(("paragraphs", "longer texts"), got, there or got):
            print(f"{kind}: loss {a:.4f} on {dev.type}" + (f", {b:.4f} before; the gradients point the same way to {100 * (x.double() @ y.double() / x.double().norm() / y.double().norm()).item():.2f}%" if there else ""), flush=True)
        return
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    calm = [line.A.detach().clone(), line.B.detach().clone()]   # the running mean of both matrices: this is what is watched and kept
    opt, rng, log = torch.optim.Adam([line.A, line.B], lr=args.lr), random.Random(args.seed), open(out / "log.jsonl", "a")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    step, mean, sums = 0, None, []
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
        state, got = noise_.get_state(), {}
        half = args.at_once or args.texts // 2
        with torch.no_grad():
            for k in widths:
                noise_.manual_seed(5)
                each = [go([(e, some(random.Random(5), e)) for e in watch[c:c + half]], "abstracts", [k] * half, [10.0] * half, [1.0] * half, False)[0] for c in range(0, len(watch) - half + 1, half)]
                got[f"held-out, {k} tracks, 10 dB"] = torch.cat(each).mean().item()
        noise_.set_state(state)
        return got
    if step == 0:
        first = look()   # a narrow line's losses are larger: weighed so that every width has the same say
        weight = {k: 1 / v for k, v in zip(widths, first.values())}
        print("step 0", {k: round(v, 3) for k, v in first.items()}, flush=True)
        log.write(json.dumps({"step": 0, **first}) + "\n")
    t0 = time.time()
    while step < args.steps:
        step += 1
        opt.zero_grad()
        for kind in ("squad", "abstracts"):
            texts = [rng.choice(piles[kind]) for _ in range(args.texts // 2)]
            lots = [rng.choice(widths) for _ in texts]
            asks_, hiss, one = [(e, some(rng, e)) for e in texts], [rng.uniform(3, 20) for _ in texts], args.at_once or len(texts)
            parts = [go(asks_[c:c + one], kind, lots[c:c + one], hiss[c:c + one], [weight[k] / args.texts for k in lots[c:c + one]], True) for c in range(0, len(texts), one)]
            each, t, there, on = (torch.cat(x) for x in zip(*parts))
            sums.append((each * torch.tensor([weight[k] / args.texts for k in lots]).to(dev)).sum())
            with torch.no_grad():   # how strong every track is, over the texts that used it
                n = there.sum(1, keepdim=True)
                var = ((t - ((t * there[..., None]).sum(1) / n)[:, None]).pow(2) * there[..., None]).sum(1) / n
                used = on.sum(0)
                line.power += 0.02 * (used > 0) * ((var * on).sum(0) / used.clamp(min=1) - line.power)
        size = torch.nn.utils.clip_grad_norm_([line.A, line.B], 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            keep = min(args.average, (step + 1) / (step + 10))   # a shorter memory at the start
            for x, y in zip((line.A, line.B), calm):
                y.mul_(keep).add_(x, alpha=1 - keep)
        if step % args.every == 0:
            loss = torch.stack(sums).sum().item() / args.every
            sums, mean = [], loss if mean is None else 0.6 * mean + 0.4 * loss
            row = {"step": step, "answer loss": round(mean, 4), "gradient norm": round(size.item(), 3), "s_per_step": round((time.time() - t0) / args.every, 2)}
            if step % args.look == 0 or step == args.steps:
                swap()
                row |= look()
                torch.save(line.state(), out / "line.pt")
                swap()
                torch.save({**line.state(), "calm": [x.cpu() for x in calm], "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.getstate(), "step": step, "weight": weight}, out / "resume.pt")
            print(" ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items()), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if dev.type == "mps":
                torch.mps.empty_cache()
            t0 = time.time()
    if dev.type in ("cuda", "tpu"):
        print(f"at most {torch.accelerator.max_memory_allocated() / 2 ** 30:.1f} GB in use", flush=True)
    print("done", flush=True)


def check(args, m, whole, line, code, go, some, piles, words, prompts):
    """The same texts and questions through protocol.py's way (transformers' own models, cache and masks) and through this one, on a silent line."""
    import torch
    from transformers import DynamicCache
    R, dev = whole.R, whole.R.device
    head = whole.head
    for kind in ("squad", "abstracts"):
        e, k = piles[kind][7], line.A.shape[1]
        rows = some(random.Random(1), e)
        line.A.grad = line.B.grad = None
        each, *_ = go([(e, rows)], kind, [k], [None], [1.0], True)
        mine = [each.item(), line.A.grad.cpu().clone(), line.B.grad.cpu().clone()]
        line.A.grad = line.B.grad = None
        with torch.no_grad():
            f = code.flat((words.rest if words else m).translate(m.states(e["text"])))
            exact = words.through(e["text"]) if words else 0
        n, total, G = len(f), 0.0, head.shape[3]
        cos, sin = R.model.model.rotary_emb(head, torch.arange(whole.H, whole.H + n, device=dev)[None])
        for r in rows:
            cache = DynamicCache()
            for l, (a, b) in enumerate(line.split(line.through(f, k) + exact)):
                a, b = (x.view(n, G, -1).transpose(0, 1)[None] for x in (a, b))
                cache.update(torch.cat([head[l, 0], turned(a, cos, sin)], 2), torch.cat([head[l, 1], b], 2), l)
            h = R.model.model(input_ids=torch.tensor([r["ids"]], device=dev), past_key_values=cache, use_cache=True).last_hidden_state[0]
            j = torch.arange(2, len(r["ids"]) - 1)
            q = R.model.lm_head(h[j.to(dev)]).float().log_softmax(-1).gather(1, r["top"][j].long().to(dev))
            bets, share = r["p"][j].float().to(dev), torch.where(j - r["cut"] + 1 >= 0, 1 / (len(r["ids"]) - r["cut"]), 1 / (r["cut"] - 3)).to(dev)
            left, over = (1 - bets.sum(1)).clamp(min=0), (1 - q.exp().sum(1)).clamp(min=1e-6)
            loss = (((torch.xlogy(bets, bets) - bets * q).sum(1) + torch.xlogy(left, left) - left * over.log()) * share).sum() / len(rows)
            loss.backward()
            total += loss.item()
        gap = [(a - b.cpu()).norm().item() / b.norm().item() for a, b in zip(mine[1:], (line.A.grad, line.B.grad))]
        print(f"{kind}, {n} places, {len(rows)} questions: loss {mine[0]:.5f} here and {total:.5f} there; gradients differ by {gap[0]:.1e} and {gap[1]:.1e} of their size", flush=True)


if __name__ == "__main__":
    main()
