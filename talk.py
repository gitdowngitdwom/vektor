"""A protocol learned as a conversation: a thin glance, the reader's request, a closer look where it asked (glance.py), trained as one exchange.

own.py's tracks were learned for lines that give every piece of a text the same width. In a conversation the few tracks of the glance have another job: the reader has to
find the place with them, not to read everything off them. So every training step plays the whole exchange:
  1. a glance       a text goes over the line on its first 8, 16 or 32 tracks, by lot
  2. asking back    the reader takes in each question over the glance; what its pointing heads (glance.py --rules) search with goes to the sender, who holds it against the sharp
                    memory: the places that fit best are asked for, 0, 5, 10 or 20% of all, by lot. With --places the reader points at its own blurred memory instead
  3. a closer look  these places get the other tracks as well (every question has its own memory), and the reader must bet as it does with the text in front of it
Only the way onto the line and off it is learned; both models and SmolLM2's maps stay frozen. The result (line.pt) is tested with glance.py --line.

With --point the reader's pointing is trained directly, too: over the glance its pointing heads should rest where they rest over the full memory.
With --want the request is a learned one (want.py) and goes on learning with the line: the places asked for should be those of the answer.
A glance of 0 tracks is none: the reader takes in the question with nothing in front of it, and gets to see nothing but the places asked for (then with a request from want.py --alone).

    python3 -I talk.py --out runs/talk --steps 2000
    python3 -I talk.py --out runs/talk-want --start runs/talk/line.pt --want runs/want/want.pt --point 0.5
    python3 -I talk.py --out runs/talk-alone --want runs/want-alone/want.pt --want-lr 0 --glances 0 --shares 3,5,10,20 --closer 128,256 --told 1 --foreign 0 --db 6:30
    python3 -I talk.py --out runs/try --check      # the same places asked for as in glance.py, the same loss as in own.py
"""
import argparse, json, math, random, sys, time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from own import Whole, angles, batch, layers, turned
from real import pieces
from sound import Code
from want import DEPTHS, WIDE, Want, states


class Talk(Whole):
    """The exchange about some texts, every question with a memory of its own."""

    def __init__(self, m, code, head, heads, thought=True):
        super().__init__(m, code, head)
        self.heads, self.thought, self.want, self.even = {}, thought, None, code.power[:WIDE] ** 0.25
        for l, h in heads:
            self.heads.setdefault(l, []).append(h)

    def request(self, memory, b, sharp=None, keep=None):
        """How the reader's pointing heads rest on the places of the text at the end of each question [questions, places]. What comes above them is not computed.
        sharp: the sender's full memory, against which the heads' search vectors are held; else the reader's own. keep: {depth: }, filled with its states there (want.py)."""
        import torch
        N, model, got = len(b["ask"]), self.R.model.model, []
        rows, end = torch.arange(N, device=memory.device), b["end"]
        cos, sin = angles(self.freq, b["place"][rows, end][:, None])

        def look(l, x):
            if keep is not None and l in keep:
                keep[l] = x[rows, end]
            if l in self.heads:
                a = model.layers[l].self_attn
                q = a.q_proj(model.layers[l].input_layernorm(x[rows, end])).view(N, -1, 1, a.head_dim)[:, self.heads[l]]
                k = (memory if sharp is None else sharp)[l, 0][:, [h // a.num_key_value_groups for h in self.heads[l]], self.H:]
                s = (turned(q, cos, sin) @ k.transpose(-1, -2))[:, :, 0] * a.head_dim ** -0.5
                got.append(s.masked_fill(b["there"][:, None] == 0, -torch.inf).softmax(-1))
        below = SimpleNamespace(layers=model.layers[:max(self.heads)], norm=lambda x: x)
        layers(below, self.R.emb(b["ask"]), *angles(self.freq, b["place"]), self.mask(b | {"there": b["there"] * self.glanced(b)}), memory, look)
        return torch.cat(got, 1).mean(1)

    def glanced(self, b):
        """1 for the questions about a text that came with a glance, 0 for those without [questions, 1]."""
        return (b["few"].sum(1) > 0).float()[b["of"]][:, None]

    def chosen(self, score, b):
        """The places that count as asked for: the best, each with the one before it and the three behind it, as many as the lot allows [questions, places, 1]."""
        import torch
        import torch.nn.functional as F
        s = F.max_pool1d(F.pad(score[:, None], (3, 1)), 5, 1)[:, 0].masked_fill(b["there"] == 0, -1)
        order = s.argsort(dim=-1, descending=True, stable=True)
        rank = torch.zeros_like(order).scatter(1, order, torch.arange(s.shape[1], device=s.device).expand_as(order))
        return (rank < b["many"][:, None]).float()[..., None]

    def exchange(self, A, B, start, noise, b, back=True, point=0.0):
        """start and noise: [texts, places, ...]; b: a row per question, b["of"] says about which text. back: whether anything is asked for."""
        import torch
        of, p, few, there, hiss = b["of"], b["power"], b["few"][:, None], b["text there"][..., None], b["hiss"][:, None, None]
        t = start @ A
        level = hiss * (t.pow(2) * there * few).sum((1, 2), keepdim=True) / (there.sum((1, 2), keepdim=True) * few.sum((1, 2), keepdim=True).clamp(min=1))
        heard = (t + (level + 1e-12).sqrt() * noise) * p / (p + level.detach()) * few
        aim, asked = 0.0, None
        if back:
            with torch.no_grad():
                full = self.whole(start)[:, :, of] if (point or self.thought) and not (self.want and self.want.free) else None
            seen = dict.fromkeys(DEPTHS) if self.want else None
            with torch.set_grad_enabled(point > 0 and torch.is_grad_enabled()):
                if self.want and self.want.free:   # nothing but the question goes into the request
                    logp = self.want(b["mind"], (start[..., :WIDE] / self.even)[of], there=b["there"] > 0, words=b.get("words"))
                else:
                    score = self.request(self.memory(heard, B)[:, :, of], b, full if self.thought else None, seen)
                    logp = self.want(states(seen), (start[..., :WIDE] / self.even)[of], (score + 1e-6).log(), b["there"] > 0) if self.want else (score + 1e-9).log()
                score = logp.exp()
            if point and self.want:   # the places of the answer should share the whole request (one of the times it stands there is enough); nothing to learn where it is not known
                each, known = (b["goal"] * logp.clamp(min=-50)[:, None]).sum(-1), b["goal"].sum(-1) > 0
                aim = -torch.where(known.any(1), torch.where(known, each, -1e4).logsumexp(1), 0.0)
            elif point:
                with torch.no_grad():
                    whole = self.request(full, b)   # where it would look with everything in front of it
                aim = (torch.xlogy(whole, whole) - whole * logp).sum(1)
            score = score.detach()
            if b.get("told") is not None:   # practice only: the answer's places come first, where it stands best by the request, and the request's own behind them
                fits = torch.where(b["goal"].sum(-1) > 0, (b["goal"] * (score + 1e-9).log()[:, None]).sum(-1), -1e4)
                score = score + b["told"][:, None] * (b["goal"][torch.arange(len(of), device=of.device), fits.argmax(1)] > 0)
            asked = self.chosen(score, b)
            t_, more = t[of], asked * (1 - few[of]) * b["most"][of][:, None]
            level = hiss[of] * (t_.pow(2) * more).sum((1, 2), keepdim=True) / more.sum((1, 2), keepdim=True).clamp(min=1)
            heard = heard[of] + (t_ + (level + 1e-12).sqrt() * noise[of]) * p / (p + level.detach()) * more
            each = self.judge(self.memory(heard, B), b | {"there": torch.where(self.glanced(b) > 0, b["there"], asked[..., 0])})
        else:
            each = self.judge(self.memory(heard, B)[:, :, of], b)
        return ((each + point * aim) * b["weight"]).sum(), t.detach(), each.detach(), asked, aim.detach() if torch.is_tensor(aim) else each.detach() * 0

    def whole(self, start):
        """The memory from all 1,024 starting tracks."""
        import torch
        return self.memory(start, torch.eye(start.shape[-1], device=start.device))


def talk_batch(m, H, texts, P, read, S, widest, closer=None):
    """texts: [(text, its questions, tracks of the glance, share of the places asked for, decibels, weight)]. Arrays for the sender (a row per text) and for the reader (a row per question).
    closer: tracks of a closer look, if not all."""
    import torch
    items = [(e, [r]) for e, rows, *_ in texts for r in rows]
    b = batch(m, H, items, [widest] * len(items), [None] * len(items), [w / len(rows) for _, rows, _, _, _, w in texts for _ in rows], P, read, S, S - 3, widest)
    of = [i for i, (_, rows, *_) in enumerate(texts) for _ in rows]
    first = [of.index(i) for i in range(len(texts))]
    out = {k: b.pop(k)[first] for k in ("read", "own", "last", "pieces")}
    b["text there"], b["of"], b["end"] = b["there"][first], torch.tensor(of), torch.tensor([r["cut"] - 1 for _, (r,) in items])
    b["few"] = (torch.arange(widest)[None] < torch.tensor([s for _, _, s, *_ in texts])[:, None]).float()
    b["most"] = (torch.arange(widest) < (closer or widest)).float().expand(len(texts), -1)
    b["many"] = (b["there"].sum(1) * torch.tensor([texts[i][3] for i in of]) - 1e-4).ceil()
    b["hiss"] = torch.tensor([0.0 if x is None else 10 ** (-x / 10) for _, _, _, _, x, _ in texts])
    return out, b


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--asks", default="runs/asks/squad-c.pt,runs/asks/abstracts-c0.pt,runs/asks/abstracts-c1.pt,runs/asks/abstracts-c2.pt")
    p.add_argument("--watch", default="data/asks/abstracts-watch.pt")
    p.add_argument("--start", default="runs/own-plain/line.pt", help="a trained line to start from")
    p.add_argument("--heads", default="runs/glance/heads.json:5", help="the reader's pointing heads, and how many of them")
    p.add_argument("--places", action="store_true", help="the reader points at places of its own blurred memory instead of sending its question as a thought")
    p.add_argument("--want", default="", help="a learned request (want.py) to start from: it goes on learning together with the line")
    p.add_argument("--want-lr", type=float, default=3e-4)
    p.add_argument("--glances", default="8,16,32", help="tracks of the glance, by lot")
    p.add_argument("--shares", default="0,5,10,20", help="percent of the places asked for, by lot")
    p.add_argument("--widest", type=int, default=256, help="tracks of a closer look, the glance's included")
    p.add_argument("--closer", default="", help="other numbers of tracks for a closer look, by lot (64,128,256)")
    p.add_argument("--point", type=float, default=0.0, help="weight of the direct training of the pointing")
    p.add_argument("--db", default="3:20", help="noise on the line, so many decibels below the signal, by lot between these two")
    p.add_argument("--foreign", type=int, default=2, help="questions per text that it does not answer")
    p.add_argument("--told", type=float, default=0.0, help="with --want: in so many of the questions the answer's places are among those asked for, whatever the request says: the line learns to say what is there")
    p.add_argument("--texts", type=int, default=4, help="per step, half of them SQuAD paragraphs, half study abstracts")
    p.add_argument("--sizes", default="256:384,512:640", help="for paragraphs and for abstracts: places of the memory, and pieces that the sender reads")
    p.add_argument("--ask", type=int, default=52, help="room for a question with its answer, in pieces")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--average", type=float, default=0.998)
    p.add_argument("--check", action="store_true")
    p.add_argument("--every", type=int, default=25)
    p.add_argument("--look", type=int, default=500)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    import torch
    if args.cpu:
        import run
        run.pick_device = lambda: torch.device("cpu")
    from protocol import Line
    from vote import PROMPTS, Reader, memories
    torch.manual_seed(args.seed)
    out, key, glances, shares = Path(args.out), args.memory.split(":")[1], [int(k) for k in args.glances.split(",")], [float(x) / 100 for x in args.shares.split(",")]
    out.mkdir(parents=True, exist_ok=True)
    reader = Reader(key, torch.float32, "three")
    reader.R.model.config._attn_implementation = "sdpa"
    m, = memories(args.memory, {key: reader}).values()
    dev = reader.R.device
    for q in (*reader.R.model.parameters(), *m.S.model.parameters()):
        q.requires_grad_(False)
    code = Code(m, [], Path(f"runs/sound-code-{key}.pt"))
    path, n = args.heads.split(":")
    talk = Talk(m, code, PROMPTS["three"][0], [(l, h) for l, h, _ in json.loads(Path(path).read_text())[:int(n)]], not args.places)
    line = Line(code, args.widest, args.start)
    learned, widths = [line.A, line.B], [int(k) for k in args.closer.split(",") if k]
    if args.want:
        talk.want = Want(dev, args.want)
        learned += [x.requires_grad_() for some_ in talk.want.learned() for x in some_]
    quiet = [float(x) for x in args.db.split(":")]
    sizes, piles = dict(zip(("squad", "abstracts"), (tuple(map(int, s.split(":"))) for s in args.sizes.split(",")))), {"squad": [], "abstracts": []}

    def fitting(e, kind):
        """The questions of a text that can be used (not the ones that go on word for word: they need all of it), if the text fits."""
        rows, (ids, covers) = [r for r in e["rows"] if r["kind"] != "retell" and len(r["ids"]) <= args.ask], pieces(m.S.tok, e["text"])
        if args.want:   # where the answers stand
            from glance import spots
            rows = [{**r, "at": [x for x in spots(e["text"], [r["a"]], covers) if len(x) <= 24] if r["kind"] == "own" else []} for r in rows]
        return {**e, "rows": rows} if any(r["kind"] == "own" or args.foreign for r in rows) and len(ids) <= sizes[kind][0] else None
    for path in args.asks.split(","):
        z = torch.load(path)
        kind = z["config"]["kind"]
        for e in filter(None, (fitting(e, kind) for e in z["items"])):
            if kind == "squad":   # people's answers count as certain, as in real.py
                for r in e["rows"]:
                    if r["kind"] == "own":
                        r["p"][r["cut"] - 1:] = 0
                        r["p"][r["cut"] - 1:, 0] = 1
                        r["top"][r["cut"] - 1:, 0] = torch.tensor(r["ids"][r["cut"]:])
            piles[kind].append(e)
    watch = [e for e in (fitting(e, "abstracts") for e in torch.load(args.watch)["items"]) if e][:12]
    print({k: len(v) for k, v in piles.items()}, "texts to learn from,", len(watch), "to watch", flush=True)
    noise_, luck = torch.Generator().manual_seed(args.seed + 1), random.Random(args.seed + 2)

    def some(rng, e):
        got = []
        for kind, n in (("own", 4), ("foreign", args.foreign)):
            of = [r for r in e["rows"] if r["kind"] == kind]
            got += rng.sample(of, min(n, len(of)))
        return got

    def go(e, rows, kind, glance, share, db, weight, learn, closer=None, told=0.0):
        """One text's exchange; the gradients are added up in line.A and line.B."""
        out_, b = talk_batch(m, talk.H, [(e, rows, glance, share, db, weight)], *sizes[kind], args.ask, args.widest, closer)
        noise = torch.randn(1, sizes[kind][0], args.widest, generator=noise_).to(dev)
        out_, b = {k: v.to(dev) for k, v in out_.items()}, {k: v.to(dev) for k, v in b.items()} | {"power": line.power}
        if talk.want:
            goal = torch.zeros(len(rows), max(1, *(len(r["at"]) for r in rows)), sizes[kind][0])
            for i, r in enumerate(rows):
                for j, x in enumerate(r["at"]):
                    goal[i, j, x] = 1 / len(x)
            b["goal"] = goal.to(dev)
            if told:
                b["told"] = torch.tensor([float(luck.random() < told) for _ in rows], device=dev)
            if talk.want.free:
                b["mind"], words = talk.want.think(m.R, [r["ids"][:r["cut"]] for r in rows])
                b |= {"words": words} if words else {}
        with torch.no_grad():
            start = talk.send(out_)
        with torch.set_grad_enabled(learn):
            loss, t, each, asked, aim = talk.exchange(line.A, line.B, start, noise, b, share > 0, args.point if learn else 0.0)
            if learn:
                loss.backward()
        return each.mean(), t, b["text there"], asked, aim.mean()

    if args.check:
        check(args, m, talk, line, code, piles, sizes, some, go)
        return
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    calm = [x.detach().clone() for x in learned]   # the running mean of what is learned: this is what is watched and kept
    opt, rng, log = torch.optim.Adam([{"params": learned[:2]}, {"params": learned[2:], "lr": args.want_lr}] if args.want else learned, lr=args.lr), random.Random(args.seed), open(out / "log.jsonl", "a")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    step, mean, sums, aims = 0, None, [], []
    if (out / "resume.pt").exists():
        z = torch.load(out / "resume.pt")
        with torch.no_grad():
            for x, y in zip(learned, (z["A"], z["B"], *z.get("want", []))):
                x.copy_(y)
            line.power.copy_(z["power"].to(dev))
            calm = [x.to(dev) for x in z["calm"]]
        opt.load_state_dict(z["opt"]); sched.load_state_dict(z["sched"]); rng.setstate(z["rng"]); step, weight = z["step"], z["weight"]
        print("goes on after step", step, flush=True)

    def swap():
        with torch.no_grad():
            for x, y in zip(learned, calm):
                z_ = x.clone()
                x.copy_(y)
                y.copy_(z_)

    def look():
        state, got = noise_.get_state(), {}
        for k in glances:
            for share in (0, 0.1) if k else (0.1,):
                noise_.manual_seed(5)
                got[f"held-out, {k} tracks, {100 * share:.0f}% asked for"] = sum(go(e, some(random.Random(5), e), "abstracts", k, share, 10.0, 1.0, False)[0].item() for e in watch) / len(watch)
        noise_.set_state(state)
        return got
    if step == 0:
        first = look()   # a thin glance's losses are larger: weighed so that every kind of exchange has the same say
        weight = {kind: 1 / v for kind, v in zip([(k, back) for k in glances for back in ((False, True) if k else (True,))], first.values())}
        print("step 0", {k: round(v, 3) for k, v in first.items()}, flush=True)
        log.write(json.dumps({"step": 0, **first}) + "\n")
    t0 = time.time()
    while step < args.steps:
        step += 1
        opt.zero_grad()
        for i in range(args.texts):
            kind = "squad" if i % 2 == 0 else "abstracts"
            e, k, share = rng.choice(piles[kind]), rng.choice(glances), rng.choice(shares)
            share = share or (0 if k else 0.1)   # without a glance something has to be asked for
            w = weight[(k, share > 0)] / args.texts
            each, t, there, _, aim = go(e, some(rng, e), kind, k, share, rng.uniform(*quiet), w, True, rng.choice(widths) if widths else None, args.told if args.want else 0.0)
            sums.append(each * w)
            aims += [aim] if share else []
            with torch.no_grad():   # how strong every track is
                n = there.sum(1, keepdim=True)
                var = ((t - ((t * there[..., None]).sum(1) / n)[:, None]).pow(2) * there[..., None]).sum(1) / n
                line.power += 0.01 * (var.mean(0) - line.power)
        size = torch.nn.utils.clip_grad_norm_(learned[:2], 1.0)
        if args.want:
            torch.nn.utils.clip_grad_norm_(learned[2:], 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            keep = min(args.average, (step + 1) / (step + 10))   # a shorter memory at the start
            for x, y in zip(learned, calm):
                y.mul_(keep).add_(x, alpha=1 - keep)
        if step % args.every == 0:
            loss = torch.stack(sums).sum().item() / args.every
            row = {"step": step, "answer loss": round(loss if mean is None else 0.6 * mean + 0.4 * loss, 4), "gradient norm": round(size.item(), 3), "s_per_step": round((time.time() - t0) / args.every, 2)}
            if args.point and aims:
                row["pointing loss"] = round(torch.stack(aims).mean().item(), 4)
            mean, sums, aims = row["answer loss"], [], []
            if step % args.look == 0 or step == args.steps:
                swap()
                row |= look()
                torch.save(line.state(), out / "line.pt")
                if args.want:
                    talk.want.save(out / "want.pt")
                swap()
                torch.save({**line.state(), "want": [x.detach().cpu() for x in learned[2:]], "calm": [x.cpu() for x in calm], "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.getstate(), "step": step, "weight": weight}, out / "resume.pt")
            print(" ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items()), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if dev.type == "mps":
                torch.mps.empty_cache()
            t0 = time.time()
    print("done", flush=True)


def check(args, m, talk, line, code, piles, sizes, some, go):
    """The places asked for against glance.py's way (every layer, every piece of the question), and the loss of a glance alone against own.py's."""
    import torch
    from glance import Closer, best, widen
    from protocol import Line
    from vote import PROMPTS, patch
    patch()
    talk.R.model.config._attn_implementation = "texts"   # for the reader as glance.py uses it; the layers in own.py do without
    k = int(args.glances) if args.glances.isdigit() else 64
    closer = Closer(m, line, args.heads, PROMPTS["three"][0], k, args.widest, thought=talk.thought, want=args.want)
    for kind in ("squad", "abstracts"):
        e = piles[kind][7]
        rows = some(random.Random(1), e)
        line.A.grad = line.B.grad = None
        each, _, _, asked, aim = go(e, rows, kind, k, 0.1, None, 1.0, True)
        with torch.no_grad():
            flat = code.flat(m.translate(m.states(e["text"])))
            place, = closer.stand(closer.arrive(flat))
            wants = closer.request(place, [r["ids"][:r["cut"]] for r in rows], Line(code, 1024).through(flat, 1024))   # the sharp memory is rebuilt from 1,024 components here
        same = []
        for i, s in enumerate(wants):
            top, mine = set(best(widen(s, "three behind"), math.ceil(0.1 * len(s))).tolist()), set(asked[i, :, 0].nonzero()[:, 0].tolist())
            same.append(len(top & mine) / len(top | mine))
        if args.told:   # is the answer always among them, then?
            for told in (0.0, 1.0):
                _, _, _, got, _ = go(e, rows, kind, k, 0.1, None, 1.0, False, None, told)
                hit = [any(set(x) <= set(got[i, :, 0].nonzero()[:, 0].tolist()) for x in r["at"]) for i, r in enumerate(rows) if r["at"]]
                print(f"  {kind}, told {told:.0f}: the whole answer among the places asked for in {sum(hit)} of {len(hit)} questions, {got[..., 0].sum(1).int().tolist()} places each", flush=True)
        alone = go(e, rows, kind, k or 64, 0.0, None, 1.0, False)[0].item()
        b = batch(m, talk.H, [(e, rows)], [k or 64], [None], [1.0], *sizes[kind], 320, 288, args.widest)
        b = {x: y.to(talk.R.device) for x, y in b.items()} | {"power": line.power}
        with torch.no_grad():
            theirs = Whole.loss(talk, line.A, line.B, talk.send(b), torch.zeros(1, sizes[kind][0], args.widest, device=talk.R.device), b)[2].item()
        print(f"{kind}: of the places asked for, {[round(x, 2) for x in same]} the same as in glance.py; a glance alone: loss {alone:.5f} here, {theirs:.5f} in own.py; {k} tracks and 10% asked for: {each.item():.5f}, "
              f"pointing {aim.item():.3f}; gradients {line.A.grad.norm().item():.2f} and {line.B.grad.norm().item():.2f}" + (f", request {talk.want.q.grad.norm().item():.3f} and {talk.want.k.grad.norm().item():.3f}" if talk.want and args.point else ""), flush=True)


if __name__ == "__main__":
    main()
