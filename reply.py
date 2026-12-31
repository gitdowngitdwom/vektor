"""The one who has the text answers itself.

In libraries.py the reader asks with a few dozen bytes and the sender finds the text. But then the text itself goes back, some 400 bytes, or places of it as numbers, which are far more, and the reader answers from them.
The sender has read its texts. If it knew what is wanted, it could answer itself, and nothing but the answer would have to travel: a dozen bytes.

What has to be said for that? Whom it is about: a name. And what is wanted about that one. The reader has it in mind at the end of the question. Here that state, which nobody can read, becomes sixteen signs, each of them one
of 256 kinds. Nobody tells the two what a sign means: the signs, and how the sender understands them, are learned from nothing but whether the right answer comes out. The rivals say it in English and get the same practice
behind the same texts: small additions to the sender's attention (as in writer.py) learn from all ways of asking at once. Behind a wrong text the right answer is "nothing".

    python3 -I reply.py --out runs/reply --gather     # what every question says in every way (two minutes)
    python3 -I reply.py --out runs/reply --learn      # the sender practises answering
    python3 -I reply.py --out runs/reply --find       # which texts every way of asking finds
    python3 -I reply.py --out runs/reply --test       # its answers from the right text, and from what was found
    python3 -I reply.py --out runs/reply --control --cpu --into 12,16,20   # and with the signs of another question?
    python3 -I reply.py --out runs/reply --compare    # what comes out in the end, for every way of asking (--three: it looks through the best three)

As words the signs say nothing at first, and next to nothing after an hour of practice (runs/reply-words). But the state that they come from can be felt: a straight map, in closed form, from the reader's state to what the question changes in the sender's
own state just before it answers, and that difference is added there. With --into the signs begin like that, on top of what the sender has practised already:

    python3 -I reply.py --out runs/reply --from runs/reply-words/answerer.pt --into 12,16,20 --steps 690 --learn

And the strongest rival with text: the reader has everything in front of it, both texts and the question, after the same practice (runs/reply-reader/questions.pt and found.pt are links to those of runs/reply):

    for step in learn test; do python3 -I reply.py --out runs/reply-reader --who Q --ways "the question and the whole first text" --$step; done
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from want import VOCABULARIES, chip

NAME, SIGNS, PLACE, SHORT, ASK, ALL = WAYS = ("the name", "the name and signs", "the name and the 24 signs that find the text", "names and six English words", "the name and the question", "the question and the whole first text")
EVERYTHING = "everything as text, there and back, and the reader answers"
OWN = "its own question"   # (alone.py: nobody has asked it; the whole question, what is known, and the words that it points at itself)
OWN_STEP = "its own question and the step"   # (the same, and "Step: 1 of 2": at which step of its plan it is)
NOTHING, LONGEST = "nothing", 320          # what is right behind a wrong text; so many pieces of a text at most (one in a hundred is longer)
MIND, PARTS, WIDE, KINDS = 256, 16, 4, 256 # of the reader's state: so many of its strongest directions; so many signs, of so many numbers each, and so many kinds of each sign


def gather(args, out):
    """What every question says in every way. Practice (first the watched ones, for which the reader has written its names) and the 300 questions of libraries.py's test."""
    import torch
    from transformers import AutoTokenizer
    from libraries import takes_in
    from real import pieces
    from rival import messages
    from second import Pair
    from thinker import tests, those
    (items, texts), (rows, lib), tok = those(args), tests(args), AutoTokenizer.from_pretrained(VOCABULARIES["Q"])
    same = lambda t: re.sub(r"\W+", "", t)   # (the question mark belongs to a piece of the frame around it)
    steps = {(e["texts"][e["end"]], same(e["q"])): e for e in json.load(open("data/hotpot/steps-train.json"))}
    said, vectors, picked, some = messages(args, texts, random.Random(0)), torch.load(Path(args.thinker) / "vectors.pt"), torch.load(args.picked), []
    for i, x in enumerate(items):
        if tuple(x["ask"]) not in said:   # watched ones without a written name
            continue
        e, (name, rest) = steps[texts[x["end"]], same(tok.decode(x["ask"][3:-3]))], said[tuple(x["ask"])]
        wrong = picked["wrong"][i - args.watch] if i >= args.watch else [t for t in picked["near"][i].tolist() if t not in (x["start"], x["end"])][:5]
        some.append({"q": e["q"], "gold": [e["a"]], "start": x["start"], "end": x["end"], "name": name, "short": f"{name} {rest}", "mind": x["m"].half(), "place": vectors["practice"][i], "wrong": wrong, "watched": i < args.watch})
    pair, short = Pair(args), json.loads((Path(args.libraries) / "english.json").read_text())["test"]
    own = [{"ids": pieces(pair.R.tok, lib[x["start"]])[0], "ask": pair.ask(x["q"])} for x in rows]
    takes_in(pair, own)
    test = [{"q": x["q"], "gold": x["gold"], "start": x["start"], "end": x["goal"], "name": x["the practised pen"], "short": s, "mind": o["m"], "place": v} for x, s, o, v in zip(rows, short, own, vectors["test"])]
    torch.save({"practice": some, "texts": texts, "test": test, "library": lib}, out / "questions.pt")
    print(sum(x["watched"] for x in some), "watched questions,", sum(not x["watched"] for x in some), "to learn from,", len(test), "of the test; for example:", {k: some[300][k] for k in ("q", "gold", "name", "short")}, "\ndone", flush=True)


class Ear:
    """Numbers that take the places of words in a message: groups of them, every group one word."""

    def __init__(self, parts, wide, size, loud, device, state=None):
        import torch
        g = torch.Generator().manual_seed(parts)
        self.parts, x = parts, state or {"each": torch.randn(parts, wide, size, generator=g) * loud / math.sqrt(wide * size), "always": torch.zeros(parts, size)}
        self.x = {k: v.to(device).requires_grad_() for k, v in x.items()}

    def __call__(self, z):
        import torch
        return torch.einsum("npd,pds->nps", z.view(len(z), self.parts, -1), self.x["each"]) + self.x["always"]


class Signs:
    """The reader's state at the end of a question as a few signs: its strongest directions, turned as practice wants it, in groups, and every group is rounded to one of 256 kinds. What a sign is follows the turning: the
    kinds are drawn again and again from all practice questions (k-means)."""

    def __init__(self, minds, device, state=None, parts=PARTS):
        import torch
        g, wide, self.parts = torch.Generator().manual_seed(0), parts * WIDE, parts
        if state is None:
            mean, std = minds.mean(0), minds.std(0).clamp(min=1e-6)
            x = (minds - mean) / std
            v = torch.linalg.eigh(x.T @ x / len(x))[1].flip(1)[:, :MIND]
            state = {"mean": mean, "axes": v / (x @ v).std(0) / std[:, None], "books": None,
                     "turn": torch.cat([torch.linalg.qr(torch.randn(wide, wide, generator=g))[0], torch.zeros(MIND - wide, wide)])}
        self.mean, self.axes, self.turn, self.books = state["mean"].to(device), state["axes"].to(device), state["turn"].to(device).requires_grad_(), state["books"]
        if self.books is None:
            z = (((minds.to(device) - self.mean) @ self.axes) @ self.turn).detach().view(len(minds), parts, WIDE)
            self.books = torch.stack([z[torch.randperm(len(z), generator=g).repeat(-(-KINDS // len(z)))[:KINDS].to(device), p] for p in range(parts)])
        self.books = self.books.to(device)

    def state(self):
        return {"mean": self.mean.cpu(), "axes": self.axes.cpu(), "turn": self.turn.detach().cpu(), "books": self.books.cpu()}

    def inside(self, minds):
        """The reader's state in the directions that count (they stay as they are)."""
        return (minds - self.mean) @ self.axes

    def numbers(self, minds, drop=0.0, x=None):
        import torch
        x = self.inside(minds) if x is None else x
        return (torch.nn.functional.dropout(x, drop) @ self.turn).view(len(x), self.parts, WIDE)

    def kinds(self, z):
        """Which kind every sign is [questions, signs]."""
        import torch
        return torch.cdist(z.transpose(0, 1), self.books).argmin(2).T

    def drawn(self, minds, rounds, x=None, z=None):
        """The kinds again, from what the practice questions say now."""
        import torch
        with torch.no_grad():
            z = self.numbers(minds, x=x) if z is None else z.view(len(z), self.parts, WIDE)
            for _ in range(rounds):
                for p, k in enumerate(self.kinds(z).T):
                    n = torch.zeros(KINDS, device=z.device).index_add_(0, k, torch.ones(len(k), device=z.device))
                    self.books[p] = torch.where(n[:, None] > 0, torch.zeros_like(self.books[p]).index_add_(0, k, z[:, p]) / n.clamp(min=1)[:, None], self.books[p])

    def __call__(self, minds, drop=0.0, z=None):
        """The rounded numbers, and how far the reader's own are from them. On the way back it is as if they had not been rounded. z: the numbers, if somebody has them already."""
        import torch
        z = self.numbers(minds, drop) if z is None else z.view(len(z), self.parts, WIDE)
        near = self.books[torch.arange(self.parts, device=z.device)[None], self.kinds(z.detach())]
        return (z + (near - z).detach()).flatten(1), ((z - near) ** 2).mean()


def straight(X, changes, parts, ridge=3000.0):
    """A straight map in closed form: from the reader's states X [questions, numbers] to several things that a question changes in the sender, {name: [questions, numbers]}. Of what it can say the strongest directions are kept,
    as many as there are numbers in the signs. Returns what the signs begin with, how their numbers add up to each of these things (and what is always added), and how good it is."""
    import torch
    mean, std = X.mean(0), X.std(0).clamp(min=1e-6)
    X, usual, wide = (X - mean) / std, {k: v.mean(0) for k, v in changes.items()}, parts * WIDE
    loud = {k: float((v - usual[k]).std()) * math.sqrt(v.shape[1] / next(iter(changes.values())).shape[1]) for k, v in changes.items()}   # each of these things counts the same
    Y = torch.cat([(v - usual[k]) / loud[k] for k, v in changes.items()], 1)
    A = X.T @ torch.linalg.solve(X @ X.T + ridge * torch.eye(len(X)), Y)
    P = X @ A
    v = torch.linalg.eigh(P.T @ P / len(P))[1].flip(1)[:, :MIND]
    strong, spin = (P @ v).std(0).clamp(min=1e-6), torch.linalg.qr(torch.randn(wide, wide, generator=torch.Generator().manual_seed(0)))[0]
    out = (spin.T @ (strong[:wide, None] * v[:, :wide].T)).split([x.shape[1] for x in changes.values()], 1)
    return ({"mean": mean, "axes": (A @ v) / strong / std[:, None], "turn": torch.cat([spin, torch.zeros(MIND - wide, wide)]), "books": None}, {k: x for (n, o) in zip(changes, out) for k, x in ((n, o * loud[n]), (f"{n} always", usual[n]))},
            f"the reader's state explains {1 - float(((Y - P) ** 2).sum() / (Y ** 2).sum()):.0%} of it; {wide} numbers keep {float((strong[:wide] ** 2).sum() / (strong ** 2).sum()):.0%} of that")


class Answerer:
    """The model that has the text, what it has learned, and every way of asking it."""
    through, along, grid = (), None, 128   # (grid: rows are filled up to a multiple of so many pieces)

    def __init__(self, args, z, state=None):
        import torch
        import writer
        from thinker import rounder
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.dev = chip(args)
        name = VOCABULARIES[args.who]
        self.tok, self.model = AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if args.cpu else torch.bfloat16).to(self.dev).eval()
        self.learned, self.emb, self.eos = writer.add(self.model, args.rank, self.dev, state and state["lora"]), self.model.model.embed_tokens.weight, self.tok.eos_token_id
        self.ways, size, usual, self.first = args.ways.split(";"), self.model.config.hidden_size, float(self.emb.float().norm(dim=1).mean()), {"practice": z["texts"], "test": z["library"]}
        self.enc = lambda t: self.tok(t, add_special_tokens=False)["input_ids"]
        rest = [x for x in z["practice"] if not x["watched"]]
        self.minds = torch.stack([x["mind"] for x in (rest if len(rest) <= 8000 else random.Random(3).sample(rest, 8000))]).float() if SIGNS in self.ways else None   # (enough to draw 256 kinds of every sign from)
        self.signs = Signs(self.minds, self.dev, state and state["signs"]) if SIGNS in self.ways else None
        self.into, self.put, self.kept = [int(l) for l in args.into.split(",") if l], None, {}   # signs that are felt: in front of these layers they are added to the state at the end of the message
        self.felt = {k: v.to(self.dev).requires_grad_() for k, v in (state or {}).get("felt", {}).items()}
        self.through, self.along = sorted({int(l) for l in getattr(args, "through", "").split(",") if l} | {int(k.split()[0]) for k in self.felt if "through" in k}), None   # and in front of these to all the other pieces of the message (at first nothing)
        for l in self.through:
            for k, shape in ((f"{l} through", (PARTS * WIDE, size)), (f"{l} through always", (size,))):
                if k not in self.felt:
                    self.felt[k] = torch.zeros(*shape, device=self.dev).requires_grad_()
        self.ears = {w: Ear(p, n, size, usual / 2, self.dev, state["ears"].get(w) if state else None) for w, p, n in ((SIGNS, PARTS, WIDE), (PLACE, 24, 16)) if w in self.ways and not (w == SIGNS and self.into)}
        for l in sorted({*self.into, *self.through}):
            self.model.model.layers[l].register_forward_pre_hook(self.feels(l), with_kwargs=True)
        if PLACE in self.ways:   # the vector that finds the text, rounded as it is sent, and its 24 parts as numbers of the usual size
            places = torch.stack([x["place"] for x in rest]).float()
            code, turn, mean = rounder(places, 24), torch.linalg.qr(torch.randn(384, 384, generator=torch.Generator().manual_seed(0)))[0], places.mean(0)   # (as rounder turns them)
            wide = ((places - mean) @ turn).std()
            self.placed = lambda some: ((code(torch.stack([x["place"] for x in some]).float()) - mean) @ turn / wide).to(self.dev)

    def feels(self, l):
        """In front of layer l: what the signs say is added where a message with signs ends (and, if practised so, to all of the message), once, before the answer begins."""
        def f(module, a, kw):
            h = a[0]
            if self.put is None or h.shape[1] == 1:
                return None
            rows, spots, z = self.put
            if z is None:   # (only looking; otherwise nothing is kept: behind this state hangs all that was calculated before it, and after a step with too little memory none of that could be freed)
                self.kept[l] = h
                return None
            if l in self.into:
                h = h.index_put((rows, spots), h[rows, spots] + (z @ self.felt[f"{l}"] + self.felt[f"{l} always"]).to(h.dtype))
            if l in self.through and self.along is not None:
                r, j, which = self.along
                h = h.index_put((r, j), h[r, j] + (z @ self.felt[f"{l} through"] + self.felt[f"{l} through always"])[which].to(h.dtype))
            return (h, *a[1:]), kw
        return f

    def felt_by(self, some, spot):
        """some: [(row, way, question)]. What is added to the states of these rows, all of which end at the same spot."""
        import torch
        those = [(r, x) for r, way, x in some if way == SIGNS and self.into]
        z = lambda k: torch.stack([x[k] for _, x in those]).float().to(self.dev)
        return (torch.tensor([r for r, _ in those], device=self.dev), torch.full((len(those),), spot, device=self.dev), (self.signs(None, z=z("numbers")) if those[0][1].get("numbers") is not None else self.signs(z("mind")))[0]) if those else None

    def warm(self, rest, texts, many=2000):
        """The signs begin with what a straight map can say (closed form): from the reader's state to what the question changes in the sender's own state where a message ends. Of that the strongest directions are kept."""
        import torch
        some, ways, told = random.Random(1).sample(rest, min(many, len(rest))), self.ways, {l: [] for l in self.into}
        self.ways = [NAME, ASK]
        with torch.no_grad():
            for c in range(0, len(some), 4):
                part = some[c:c + 4]
                self.put = 0, 0, None
                self.packed([(x, texts[x["end"]], NOTHING) for x in part], "practice")
                (i, j, k), n = self.at, len(self.enc(f" {NOTHING}")) + 1
                for l in self.into:
                    h = self.kept[l][i[::n], j[::n]].float().view(len(part), 2, -1)
                    told[l].append((h[:, 1] - h[:, 0]).cpu())
                if c % 400 == 0 and self.dev.type == "mps":
                    torch.mps.empty_cache()
        self.ways, self.put = ways, None
        begin, felt, note = straight(torch.stack([x["mind"] for x in some]).float(), {f"{l}": torch.cat(v) for l, v in told.items()}, PARTS)
        self.signs, self.felt = Signs(self.minds, self.dev, begin), {k: v.to(self.dev).requires_grad_() for k, v in felt.items()}
        print(f"closed form, from {len(some)} questions, what a question changes in front of the layers {self.into}: {note}", flush=True)

    def cut(self, t):
        """A text in pieces, or several texts in a row (three.py)."""
        return self.enc(t)[:LONGEST] if isinstance(t, str) else [i for n, x in enumerate(t) for i in (self.enc("\n\n") if n else []) + self.enc(x)[:LONGEST]]

    def said(self, way, x, side):
        """What stands behind the text. Signs have no piece of their own: -1 and -2 are places for what the ears hear."""
        name = self.tok.decode(self.enc(x["beside"] if way == SIGNS and "beside" in x else x["name"])[:48])   # (beside its signs may stand more than names: all the words that the asker points at)
        if way in (OWN, OWN_STEP):
            now = len(x["known"]) + 1
            return self.enc(f"\nQuestion: {x['whole']}\nKnown: {'; '.join(x['known']) or 'nothing yet'}" + (f"\nStep: {now} of {max(now, x['of'])}" if way == OWN_STEP else "") + f"\nAbout: {self.tok.decode(self.enc(x['short'])[:96])}\nAnswer:")
        if way == ALL:
            return self.enc(f"\nKnown: {self.tok.decode(self.cut(self.first[side][x['start']]))}\nQuestion: {x['q']}\nAnswer:")
        if way == PLACE or way == SIGNS and not self.into:
            return self.enc(f"\nAbout: {name};") + ([-1] * PARTS if way == SIGNS else [-2] * 24) + self.enc("\nAnswer:")
        return self.enc("\nAbout: " + {NAME: name, SIGNS: name, SHORT: self.tok.decode(self.enc(x["short"])[:96]), ASK: f"{name}; {x['q']}"}[way] + "\nAnswer:")

    def embedded(self, ids, asked, drop=0.0):
        """ids [rows, pieces] as vectors, with what the ears hear in its places. asked: {way: the questions whose signs stand there, in this order}. Also how far the reader's numbers are from their signs."""
        import torch
        e, far = self.emb[ids.clamp(min=0)].float(), 0.0
        for mark, way in ((-1, SIGNS), (-2, PLACE)):
            if asked.get(way):
                if way == SIGNS:
                    z, far = self.signs(torch.stack([x["mind"] for x in asked[way]]).float().to(self.dev), drop)
                else:
                    z = self.placed(asked[way])
                e = e.index_put(tuple(torch.nonzero(ids == mark).T), self.ears[way](z).flatten(0, 1))
        return e, far

    def packed(self, part, side, drop=0.0):
        """part: [(question, text, answer)]. The text stands in a row once, behind it every way of asking with the answer, and none of them sees another. Returns the logarithms of the shares of all pieces wherever a
        piece of an answer is due, those pieces, and (row, way) of each."""
        import torch
        rows, block, place, at, goal, along = [], [], [], [], [], []
        for r, (x, text, answer) in enumerate(part):
            ids, g = self.cut(text), self.enc(f" {answer}") + [self.eos]
            n = len(ids)
            b, p = [0] * n, list(range(n))
            for k, way in enumerate(self.ways):
                a = self.said(way, x, side)
                along += [(r, len(ids) + j, r) for j in range(len(a) - 1)] if way == SIGNS else []
                at += [(r, len(ids) + len(a) - 1 + j, k) for j in range(len(g))]
                goal += g
                ids, b, p = ids + a + g[:-1], b + [k + 1] * (len(a) + len(g) - 1), p + list(range(n, n + len(a) + len(g) - 1))
            rows, block, place = rows + [ids], block + [b], place + [p]
        w = max(map(len, rows))
        w += -w % self.grid
        fill = lambda some, v: torch.tensor([x + [v] * (w - len(x)) for x in some], device=self.dev)
        ids, b, p, some = fill(rows, self.eos), fill(block, -9), fill(place, 0), [x for x, *_ in part]
        on = torch.ones(w, w, dtype=torch.bool, device=self.dev).tril() & ((b[:, None] == 0) | (b[:, None] == b[:, :, None]))
        e, far = self.embedded(ids, {k: some for k in self.ears if k in self.ways}, drop)
        if self.into and SIGNS in self.ways and self.felt:   # it stays there until the way back is done
            z, far = self.signs(None, z=torch.stack([x["numbers"] for x in some]).float().to(self.dev)) if some[0].get("numbers") is not None else self.signs(torch.stack([x["mind"] for x in some]).float().to(self.dev), drop)
            n = {(r, k): j for r, j, k in reversed(at)}   # where every message ends
            self.put = torch.arange(len(part), device=self.dev), torch.tensor([n[r, self.ways.index(SIGNS)] for r in range(len(part))], device=self.dev), z
            self.along = tuple(torch.tensor(v, device=self.dev) for v in zip(*along)) if self.through else None
        h = self.model.model(inputs_embeds=e.to(self.emb.dtype), attention_mask=on[:, None], position_ids=p, use_cache=False).last_hidden_state
        i, j, k = (torch.tensor(v, device=self.dev) for v in zip(*at))
        self.at = i, j, k   # (for whoever wants to look inside)
        return self.model.lm_head(h[i, j]).float().log_softmax(-1), torch.tensor(goal, device=self.dev), i, k, far

    def answers(self, jobs, side, most=20):
        """jobs: [(way, question, text)]. For each: what it says, how likely it finds that this text has nothing to say, and the logarithm of how likely its own words are, per piece."""
        import torch
        parts = [(self.cut(text), self.said(way, x, side)) for way, x, text in jobs]
        order, out, none = sorted(range(len(jobs)), key=lambda i: sum(map(len, parts[i]))), [None] * len(jobs), self.enc(f" {NOTHING}")[0]
        with torch.no_grad():
            for c in range(0, len(order), 16):
                some = order[c:c + 16]
                some = some + [some[-1]] * (2 ** math.ceil(math.log2(len(some))) - len(some))   # (few sizes: the card keeps memory for every one of them)
                w = max(sum(map(len, parts[i])) for i in some)
                w += -w % 64
                pad = [w - sum(map(len, parts[i])) for i in some]
                rows, on = [[self.eos] * n + parts[i][0] + parts[i][1] for n, i in zip(pad, some)], torch.tensor([[0] * n + [1] * (w - n) for n in pad], device=self.dev)
                e, _ = self.embedded(torch.tensor(rows, device=self.dev), {k: [jobs[i][1] for i in some if jobs[i][0] == k] for k in self.ears})
                self.put = self.felt_by([(r, *jobs[i][:2]) for r, i in enumerate(some)], w - 1)
                if self.through and self.put is not None:
                    which = {r: n for n, r in enumerate(self.put[0].tolist())}
                    self.along = tuple(torch.tensor(v, device=self.dev) for v in zip(*[(r, j, which[r]) for r, i in enumerate(some) if r in which for j in range(w - len(parts[i][1]), w - 1)]))
                got = self.model.generate(inputs_embeds=e.to(self.emb.dtype), attention_mask=on, max_new_tokens=most, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=self.eos,
                                          eos_token_id=self.eos, output_scores=True, return_dict_in_generate=True)
                share = torch.stack(got.scores, 1).float().log_softmax(-1)
                each, silent = share.gather(2, got.sequences[..., None])[..., 0].cpu(), share[:, 0, none].exp().tolist()
                for r, i in enumerate(some):
                    ids = got.sequences[r].tolist()
                    n = ids.index(self.eos) + 1 if self.eos in ids else len(ids)
                    out[i] = self.tok.decode(ids[:n], skip_special_tokens=True).split("\n")[0].strip(), silent[r], float(each[r, :n].mean())
                if (c % 64 == 0 or c + 16 >= len(order)) and self.dev.type == "mps":
                    torch.mps.empty_cache()
        return out


def learn(args, out):
    import torch
    z, rng = torch.load(out / "questions.pt", weights_only=False), random.Random(0)
    before = torch.load(args.start) if args.start else None
    if before:   # the additions go on from there; the signs begin anew
        before = {**before, "signs": None}
    A, t0 = Answerer(args, z, before), time.time()
    A.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    texts, watch, rest = z["texts"], [x for x in z["practice"] if x["watched"]][:args.watched], [x for x in z["practice"] if not x["watched"]]
    if A.into:
        A.warm(rest, texts)
    groups = [{"params": list(A.learned.values()), "lr": args.lr}, {"params": [v for e in A.ears.values() for v in e.x.values()] + list(A.felt.values()), "lr": args.lr_ear}, {"params": [A.signs.turn] if A.signs else [], "lr": args.lr_ear, "weight_decay": 0.0}]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = args.steps or args.rounds * len(rest) // (args.batch * args.gather_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    if A.signs:
        minds = A.minds.to(A.dev)
        A.signs.drawn(minds, 25)
    none, many, long = A.enc(f" {NOTHING}")[0], len(A.ways), lambda x: len(texts[x["end"]]) + (len(texts[x["start"]]) if ALL in A.ways and x["start"] is not None else 0)

    def look():
        """Behind the right texts of the watched questions: how often every piece of the answer is the likeliest one, and how often it would rather say "nothing"; and behind the wrong text that looks best."""
        A.model.eval()
        right, silent = np.zeros((len(watch), many)), np.zeros((2, len(watch), many))
        order = sorted(range(len(watch)), key=lambda i: long(watch[i]))
        with torch.no_grad():
            for turn in (0, 1):
                for c in range(0, len(order), 4):
                    part = order[c:c + 4]
                    s, goal, i, k, _ = A.packed([(watch[j], texts[watch[j]["wrong"][0] if turn else watch[j]["end"]], watch[j]["gold"][0]) for j in part], "practice")
                    first = torch.ones(len(i), dtype=torch.bool, device=A.dev)
                    first[1:] = (i[1:] != i[:-1]) | (k[1:] != k[:-1])
                    silent[turn, part] = s[first, none].exp().view(len(part), many).cpu().numpy() > 0.5
                    if not turn:
                        right[part] = torch.zeros(len(part), many, device=A.dev).index_put_((i, k), (s.argmax(1) != goal).float(), accumulate=True).cpu().numpy() == 0
        return {w: {"word for word": float(right[:, k].mean()), "nothing, behind the right text": float(silent[0, :, k].mean()), "behind a wrong one": float(silent[1, :, k].mean())} for k, w in enumerate(A.ways)}
    if args.start:
        print("  before, word for word: " + "; ".join(f"{w}: {v['word for word']:.1%} (nothing: {v['nothing, behind the right text']:.0%}, {v['behind a wrong one']:.0%})" for w, v in look().items()), flush=True)
    print(f"{len(rest)} questions to learn from, {steps} steps, {sum(v.numel() for g in groups for v in g['params']):,} numbers; {len(watch)} watched", flush=True)
    mean, pile, log = {}, [], []
    for step in range(1, steps + 1):
        opt.zero_grad()
        A.model.train()   # (there is no dropout in it; only so the steps are not kept)
        for _ in range(args.gather_steps):
            if len(pile) < args.batch:   # texts of similar length together, in chance order
                pile = sorted(rng.sample(range(len(rest)), len(rest)), key=lambda i: long(rest[i]) // 128)
                pile = [i for c in rng.sample(range(0, len(pile) - args.batch + 1, args.batch), len(pile) // args.batch) for i in pile[c:c + args.batch]]
            part, pile = [rest[i] for i in pile[:args.batch]], pile[args.batch:]
            astray = [bool(x["wrong"]) and rng.random() < args.astray for x in part]
            s, goal, i, k, far = A.packed([(x, texts[rng.choice(x["wrong"]) if a else x["end"]], NOTHING if a else x["gold"][0]) for x, a in zip(part, astray)], "practice", args.drop)
            loss = torch.nn.functional.nll_loss(s, goal, reduction="none")
            ((loss.mean() + args.near * far) / args.gather_steps).backward()
            for w, v in zip(A.ways, (torch.zeros(many, device=A.dev).index_add_(0, k, loss.detach()) * many / len(loss)).tolist()):   # (every way has the same pieces to say)
                mean[w] = v if w not in mean else 0.99 * mean[w] + 0.01 * v
        for g in groups:
            torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
        opt.step()
        sched.step()
        if A.signs and step % 10 == 0:
            A.signs.drawn(minds, 2)
        if step % 10 == 0 and A.dev.type == "mps":
            torch.mps.empty_cache()
        if step % 50 == 0:
            print(f"step {step} of {steps}: " + ", ".join(f"{w} {v:.3f}" for w, v in mean.items()) + f"; {(time.time() - t0) / step:.2f} s per step", flush=True)
        if step % args.look == 0 or step == steps:
            told = look()
            log.append({"step": step, "loss": dict(mean), "watched": told})
            print(f"  after {step} steps, word for word: " + "; ".join(f"{w}: {v['word for word']:.1%} (nothing: {v['nothing, behind the right text']:.0%}, {v['behind a wrong one']:.0%})" for w, v in told.items()), flush=True)
            torch.save({"lora": {n: v.detach().cpu() for n, v in A.learned.items()}, "signs": A.signs and A.signs.state(), "felt": {n: v.detach().cpu() for n, v in A.felt.items()}, "ears": {w: {n: v.detach().cpu() for n, v in e.x.items()} for w, e in A.ears.items()}}, out / "answerer.pt")
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def find(args, out):
    """The three texts that every way of asking brings up first, for the watched questions and for those of the test: a list of drawings (of the vocabularies that round a vector), each [questions, 3]."""
    import torch
    from library import SEARCH, Counted
    from names import embedder, places
    from thinker import rounder
    from turns import worth
    torch.set_grad_enabled(False)
    dev, z = chip(args), torch.load(out / "questions.pt", weights_only=False)
    SEARCH["messages"] = (str(Path(args.messages) / "model"), *SEARCH["practised"][1:])
    watch, test = [x for x in z["practice"] if x["watched"]], z["test"]
    sides = [(watch, z["texts"]), (test, z["library"])]
    gold, start = ([np.array([x[k] for x in some]) for some, _ in sides] for k in ("end", "start"))
    counts, fits, found, res = [Counted(t) for _, t in sides], {}, {}, {}
    words = {NAME: lambda x, t: x["name"], SHORT: lambda x, t: x["short"], ASK: lambda x, t: f"{x['name']} {x['q']}", ALL: lambda x, t: f"{x['q']} {t[x['start']]}"}
    for which, ways in (("bge", (NAME, ASK)), ("practised", (ASK, ALL)), ("messages", (SHORT, ASK))):
        embed, f = embedder(which, dev), out / f"there-{which}.pt"
        if not f.exists():
            torch.save([embed(t).half() for _, t in sides], f)
        there = torch.load(f)
        for w in ways:
            fits[w, which] = [[(embed([words[w](x, t) for x in some], True) @ k.float().T).numpy(), c([words[w](x, t) for x in some])] for (some, t), k, c in zip(sides, there, counts)]
        print(which, flush=True)
        del embed

    def tell(name, draws):
        tops, hits, practice = [], [], []
        for a, b in draws:
            a, b, both = np.array(a), np.array(b), []
            w = worth(a, gold[0], start[0])
            for s, but in ((np.tensordot(w, a, 1), start[0]), (np.tensordot(w, b, 1), start[1])):
                s[np.arange(len(s)), but] = -np.inf
                both.append(np.argsort(-s, 1)[:, :3])
            tops.append(both)
            practice.append(np.mean(places(a, gold[0], start[0]) < 1))
            hits.append([np.mean(both[1][:, 0] == gold[1]), np.mean((both[1] == gold[1][:, None]).any(1))])
        found[name], (one, three) = tops, np.mean(hits, 0)
        res[name] = {"practice": float(np.mean(practice)), "test": float(one), "test, among three": float(three)}
        print(f"{name}: practice {res[name]['practice']:.1%}, test {one:.1%}, among three {three:.1%}", flush=True)
    tell(NAME, [fits[NAME, "bge"]])
    for which in ("bge", "practised", "messages"):
        tell(f"{ASK}: {which}", [fits[ASK, which]])
    tell(SHORT, [fits[SHORT, "messages"]])
    tell(ALL, [fits[ALL, "practised"]])
    # the names, and 24 bytes of a vector: from the search model, from the reader itself, and from the reader to the places that the sender has given its texts
    s, v, own = (torch.load(Path(args.thinker) / f) for f in ("search.pt", "vectors.pt", "places.pt"))
    for name, (P, Q, ka, kb) in {"the search model's vector": (s["practice"], s["test"], s["texts"], s["library"]), "the reader's own vector": (v["practice"], v["test"], s["texts"], s["library"]),
                                 "the reader's own vector and the sender's own places": (v["practice"], v["test"], own["texts"], own["library"])}.items():
        draws = []
        for seed in range(args.draws):
            code = rounder(P[args.watch:].float(), 24, seed)
            draws.append([[(code(x.float()) @ k.float().T).numpy(), *names] for x, k, names in zip((P[:len(watch)], Q), (ka, kb), fits[NAME, "bge"])])
        tell(f"{NAME} and 24 bytes of {name}", draws)
    torch.save(found, out / "found.pt")
    (out / "found.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


def test(args, out):
    """Every way of asking behind every text that some way of asking has brought up, and behind the right one."""
    import torch
    from real import grade
    z, found = torch.load(out / "questions.pt", weights_only=False), torch.load(out / "found.pt", weights_only=False)
    A, t0 = Answerer(args, z, torch.load(out / "answerer.pt")), time.time()
    for k, (side, some, texts) in enumerate((("practice", [x for x in z["practice"] if x["watched"]], z["texts"]), ("test", z["test"], z["library"]))):
        if side == "practice" and args.only_test:
            continue
        some = some[:args.few or len(some)]
        jobs = [(way, i, t) for i, x in enumerate(some) for t in sorted({x["end"], *(int(t) for draws in ({} if args.right_only else found).values() for both in draws for t in both[k][i])}) for way in A.ways]
        got = A.answers([(way, some[i], texts[t]) for way, i, t in jobs], side)
        rows = [{"q": x["q"], "gold": x["gold"], "start": x["start"], "end": x["end"], "ways": {w: {} for w in A.ways}} for x in some]
        for (way, i, t), (said, silent, sure) in zip(jobs, got):
            rows[i]["ways"][way][t] = [said, bool(grade(said, some[i]["gold"])[0]), round(silent, 4), round(sure, 4)]
        (out / f"{side}-{'right' if args.right_only else 'answers'}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        print(f"{side}: {len(jobs)} answers, {(time.time() - t0) / 60:.1f} minutes; with the right text: " + "; ".join(f"{w} {np.mean([x['ways'][w][x['end']][1] for x in rows]):.1%}" for w in A.ways), flush=True)
    print("done", flush=True)


def control(args, out):
    """Are the signs about this question at all? The right text and the right name in front of the sender, and behind them the signs of this question, its numbers before rounding, or the signs of another question."""
    import torch
    from real import grade
    args.ways = f"{NAME};{SIGNS}"
    z = torch.load(out / "questions.pt", weights_only=False)
    A, some, res, rounded, rng = Answerer(args, z, torch.load(out / "answerer.pt")), z["test"], {}, Signs.__call__, np.random.default_rng(0)
    for what, call, off in (("its own signs", rounded, 0), ("its own numbers, not rounded", lambda self, minds, drop=0.0: (self.numbers(minds, drop).flatten(1), 0.0), 0), ("the signs of another question", rounded, 7)):
        Signs.__call__ = call
        got = A.answers([(SIGNS, {**x, "mind": some[i - off]["mind"]}, z["library"][x["end"]]) for i, x in enumerate(some)], "test")
        each = [float(grade(said, x["gold"])[0]) for (said, *_), x in zip(got, some)]
        res[what] = {"right": float(np.mean(each)), "each": each, "said": [said for said, *_ in got], "nothing": float(np.mean([n > 0.5 for _, n, _ in got]))}
        print(f"{what}: {np.mean(each):.1%} right, says nothing in {res[what]['nothing']:.1%}", flush=True)
    d = 100 * (np.array(res["its own numbers, not rounded"]["each"]) - np.array(res["its own signs"]["each"]))
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
    print(f"not rounded minus rounded {d.mean():+.1f} ({np.percentile(m, 2.5):.1f} to {np.percentile(m, 97.5):.1f})\ndone", flush=True)
    (out / "control.json").write_text(json.dumps(res))


def compare(args, out):
    """From the question to the answer: what is sent, which text it finds, and what the sender answers from it. With --three it looks through the best three until one of them has something to say."""
    import torch
    z, found, rng = torch.load(out / "questions.pt", weights_only=False), torch.load(out / "found.pt", weights_only=False), np.random.default_rng(0)
    some, rows = z["test"], [json.loads(x) for x in open(out / "test-answers.jsonl")]
    f = Path(args.other) / "test-answers.jsonl"
    other = [json.loads(x) for x in open(f)] if f.exists() else None
    size = lambda f: float(np.mean([len(f(x).encode()) for x in some]))
    name, short, ask, text = size(lambda x: x["name"]), size(lambda x: x["short"]), size(lambda x: x["q"]), size(lambda x: z["library"][x["start"]])
    vector = {k: f"{NAME} and 24 bytes of {v}" for k, v in (("the reader's own signs for the place, and the sender's own places", "the reader's own vector and the sender's own places"), ("the reader's own signs for the place", "the reader's own vector"), ("a search model's signs for the place", "the search model's vector"))}
    best = max((k for k in found if k.startswith(ASK)), key=lambda k: json.loads((out / "found.json").read_text())[k]["practice"])
    talks = {NAME: (NAME, NAME, name), SIGNS: (NAME, SIGNS, name + PARTS), **{f"{SIGNS}, and {k}": (v, SIGNS, name + PARTS + 24) for k, v in vector.items()}, SHORT: (SHORT, SHORT, short), ASK: (best, ASK, name + 1 + ask),
             **{f"{ASK}, and {k}": (v, ASK, name + 1 + ask + 24) for k, v in vector.items()}, ALL: (ALL, ALL, ask + 1 + text)}
    hits, res, talks = {}, {}, {k: v for k, v in talks.items() if v[1] in rows[0]["ways"]}

    def tell(what, finds, reads, bytes_, rows, text_back=False):
        each, first, back = [], [], []
        for draw in found[finds]:
            got, top, came = [], draw[1], []
            for x, r in zip(top, rows):
                said = [r["ways"][reads][str(int(t))] for t in x[:3 if args.three else 1]]
                k = next((k for k, s in enumerate(said) if s[2] < 0.5), None)
                got.append(said[k or 0])
                came.append(sum(len(z["library"][int(t)].encode()) for t in x[:len(said) if k is None else k + 1]) if text_back else len(got[-1][0].encode()))
            each.append([float(s[1]) for s in got])
            first.append(np.mean([int(t[0]) == r["end"] for t, r in zip(top, rows)]))
            back.append(np.mean(came))
        hits[what] = np.mean(each, 0)
        given = float(np.mean([r["ways"][reads][str(r["end"])][1] for r in rows]))
        res[what] = {"bytes there": bytes_, "bytes back": float(np.mean(back)), "the right text first": float(np.mean(first)), "right answers": float(hits[what].mean()), "right answers with the right text": given}
        print(f"{what}: {bytes_:.0f} bytes there, {res[what]['bytes back']:.0f} back; finds {res[what]['the right text first']:.1%}, right {res[what]['right answers']:.1%} (with the right text {given:.1%})", flush=True)
    for what, (finds, reads, n) in talks.items():
        tell(what, finds, reads, n, rows)
    ways_back = {EVERYTHING: (ALL, ask + 1 + text), "names and six English words, the text comes back, and the reader answers": (SHORT, short), "the name and a search model's signs for the place, the text comes back, and the reader answers":
                 (vector["a search model's signs for the place"], name + 24), "the name and the reader's own signs for the place, the text comes back, and the reader answers": (vector["the reader's own signs for the place"], name + 24)} if other else {}
    for what, (finds, n) in ways_back.items():   # the text comes back, and the reader answers with everything in front of it: the text that it has read itself, the question, and what came
        tell(what, finds, ALL, n, other, True)
    old = Path(args.libraries) / "test-answers.jsonl"   # what libraries.py had: places of the text come back as numbers, and the reader answers, unpractised
    before = [json.loads(x) for x in open(old)]
    for k, way in (("libraries.py: names and seven signs, places come back", "the practised pen's names, the pointed words, and thought: 7 signs of 4096"), ("libraries.py: question and whole text, the text comes back", "practised and the words: the question and the whole first text")):
        hits[k] = np.array([float(x["ways"][way][2]) for x in before])
        res[k] = {"right answers": float(hits[k].mean())}
    own, theirs = "the reader's own signs for the place, and the sender's own places", "a search model's signs for the place"
    pairs = [(a, b) for a in (f"{SIGNS}, and {own}", f"{SIGNS}, and {theirs}") for b in (NAME, SIGNS, SHORT, ASK, f"{ASK}, and {theirs}", ALL, EVERYTHING)] + [(f"{ASK}, and {theirs}", b) for b in (SHORT, ALL, EVERYTHING)]
    pairs += [(a, EVERYTHING) for a in ways_back] + [(a, b) for a in (f"{SIGNS}, and {own}", f"{ASK}, and {theirs}", EVERYTHING) for b in hits if b.startswith("libraries.py")]
    res["ahead"] = {}
    for a, b in pairs:
        if a in hits and b in hits:
            if a != b:
                d = 100 * (hits[a] - hits[b])
                m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
                res["ahead"][f"{a} minus {b}"] = f"{d.mean():+.1f} ({np.percentile(m, 2.5):.1f} to {np.percentile(m, 97.5):.1f})"
    print("\n".join(f"{k}: {v}" for k, v in res["ahead"].items()), flush=True)
    (out / ("results-three.json" if args.three else "results.json")).write_text(json.dumps(res, indent=1))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    for step in ("gather", "learn", "find", "test", "control", "compare"):
        p.add_argument(f"--{step}", action="store_true")
    p.add_argument("--who", default="S", choices=["S", "Q"], help="who has the text and answers")
    p.add_argument("--ways", default=";".join(WAYS))
    p.add_argument("--from", dest="start", default="", help="with --learn: go on from what this one has practised")
    p.add_argument("--into", default="", help="the signs are not put among the words but felt: added to the state at the end of a message, in front of these layers")
    p.add_argument("--libraries", default="runs/libraries")
    p.add_argument("--turns", default="runs/turns-2")
    p.add_argument("--library", default="runs/turns/library.pt")
    p.add_argument("--thinker", default="runs/thinker-long", help="the reader's own vectors, the search model's, and the sender's places")
    p.add_argument("--messages", default="runs/rival-messages", help="the search model that has practised on short messages in English")
    p.add_argument("--picked", default="runs/reads/picked.pt")
    p.add_argument("--written", default="runs/names/searches.json")
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--line", default="fixed:1024")
    p.add_argument("--first", default="runs/want-spell/want.pt")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--rounds", type=int, default=3, help="so many times through all questions")
    p.add_argument("--steps", type=int, default=0, help="or so many steps")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--gather-steps", type=int, default=4, help="so many batches per step")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-ear", type=float, default=1e-3)
    p.add_argument("--drop", type=float, default=0.1, help="so much of the reader's state is left out in practice, by chance")
    p.add_argument("--near", type=float, default=0.1, help="how much it counts that the reader's numbers are near their signs")
    p.add_argument("--astray", type=float, default=0.2, help="so often the text is a wrong one, and the right answer is that there is nothing")
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--look", type=int, default=345)
    p.add_argument("--watch", type=int, default=400)
    p.add_argument("--watched", type=int, default=193)
    p.add_argument("--few", type=int, default=0, help="with --test: only so many questions, for a trial")
    p.add_argument("--right-only", action="store_true", help="with --test: behind the right text alone, not behind what was found")
    p.add_argument("--only-test", action="store_true", help="with --test: not the watched practice questions")
    p.add_argument("--three", action="store_true", help="with --compare: the sender looks through the best three texts until one of them has something to say")
    p.add_argument("--other", default="runs/reply-reader", help="with --compare: the run of the rival")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cpu:
        import run
        import torch
        run.pick_device = lambda: torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("gather", "learn", "find", "test", "control", "compare"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
