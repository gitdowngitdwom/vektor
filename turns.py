"""Asking until it knows: the reader notices by itself whether what came back is enough.

second.py prescribes two turns, for questions that need two. Here both kinds of questions lie in one pile, about one library, and nobody says which is which: one-step questions about Wikipedia
paragraphs (SQuAD) and two-step ones (HotpotQA). With the places of a text in front of it, the reader's state at the end of the question says one of three things: this is enough, the answer is
among it; it is not, but it leads on, and a second thought starts from here (second.py); or neither, the text only looked right. The reader follows whatever it believes in most, one text after
another, and answers when it believes that it knows.

The trap: the two kinds of questions come from two collections, and their style gives them away. A direction that is learned from one text per question learns the style: from the question alone,
with nothing in front of it, 97% are told apart as well (--enough shows it). So here every question is learned from behind several texts: the right one, the one that leads on, and the ones that
the request itself would have brought by mistake.

And a text has to introduce itself: besides the places that were asked for, its first twelve always come along (--intro). They say what it is about. Without them the reader has only what fits best before it, of
a wrong text as well as of the right one, and is much worse at telling them apart (bring.py).

And the words of these places come along, too: the reader takes in the question a second time behind them, and both states together say what to do (--mute: only the signal). A signal carries what a name
means, not how it is written, and the second turn hangs on just that: is this the one whom the first text named?

The same goes for the search. A thought runs past texts in which the very name stands that the question asks about. So a request also takes the question's words along, as they are written, and the second
one those of the places that came back (which the sender knows already); a text is found by both, what it means and which rare words it shares (--thought-only: the thought alone).

And the sender may say what it knows (--both). It has read its texts, all of them and in full, and it has the question now; its own state behind a text says better than the reader's whether the answer stands
there. Both states together decide then. It costs the reader nothing.

    python3 -I turns.py --out runs/turns --mix        # both piles, from want.py --alone and second.py --gather
    for step in learn-first think learn; do python3 -I second.py --out runs/turns --first runs/want-spell/want.pt --$step; done
    python3 -I turns.py --out runs/turns --look       # the reader looks at several texts per question (half an hour)
    python3 -I turns.py --out runs/turns --enough     # a minute: what its state says then
    python3 -I turns.py --out runs/turns --practice   # the whole search on questions that nothing was learned from: when should it stop?
    python3 -I turns.py --out runs/turns --test       # 300 other questions of each kind
    python3 -I turns.py --out runs/turns --papers     # sixty questions about ten papers in full: nothing here was practised on such texts
    python3 -I turns.py --out runs/turns --judge      # the same answers by kinder rules (--test, --papers and --medicine end with it)
    python3 -I turns.py --out runs/turns --medicine   # 215 questions of biomedical experts about 1,490 abstracts (data/mrqa/make.py): nor on such

The rival does the same with nothing but text: a search model and the same count of words find whole texts, by the question and then by the question with the best sentences of what was found, the reader
reads them, and learns in the same way to notice whether it knows enough:

    for step in look enough practice test papers medicine; do python3 -I turns.py --out runs/turns --text bge --$step; done
"""
import argparse, json, random, sys, time
from types import SimpleNamespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glance import Closer, excerpts, sentences
from library import Counted
from real import grade, load, norm, pieces
from second import LONGEST, Kept, Pair, chosen, home, past, together
from want import DEPTHS, Want, questions, states

MOST = 12   # texts of a ranking that are kept
HEARD = (12, 16, 20, 24, 28, 32)   # the sender's states before these layers (it has 32) say what it knows


def mix(args, out):
    """Both kinds of questions in one pile, each with the text to go to first and the places there that lead on (via), and two texts that only look right."""
    import torch
    rng, pool = random.Random(63), torch.load(Path(args.two) / "texts.pt")
    texts, keys = list(pool["texts"]), list(pool["keys"])
    items, where, arts = [{**x, "kind": 2} for x in torch.load(Path(args.two) / "questions.pt")], {t: i for i, t in enumerate(texts)}, {}
    for f in sorted(Path(args.one).glob("kept-*.pt")):
        for e in torch.load(f):
            if e["kind"] == "squad" and not e["held"] and len(e["k"]) <= LONGEST:
                arts.setdefault(e["title"], []).append(e)

    def known(e):
        if e["text"] not in where:
            where[e["text"]] = len(texts)
            texts.append(e["text"])
            keys.append(e["k"].clone())
        return where[e["text"]]
    some = [(t, e) for t, es in arts.items() if len(es) > 2 for e in es]
    for t, e in rng.sample(some, args.questions):
        i = rng.randrange(len(e["asks"]))
        if len(e["asks"][i]) <= 64:
            a, b = rng.sample([x for x in arts[t] if x is not e], 2)
            items.append({"kind": 1, "ask": e["asks"][i], "via": e["at"][i], "at": e["at"][i], "start": known(e), "end": known(a), "other": known(b), "m": e["m"][i].clone(), "w": e["w"][i].clone()})
    rng.shuffle(items)
    torch.save({"texts": texts, "keys": keys}, out / "texts.pt")
    torch.save(items, out / "questions.pt")
    print(f"{sum(x['kind'] == 1 for x in items)} questions of one step, {sum(x['kind'] == 2 for x in items)} of two, {len(texts)} texts\ndone", flush=True)


def ranking(s, but=None):
    """The texts that fit every request best [requests, MOST], and how likely each is, among all texts. s: logarithms [requests, texts]; but: one text per request that is out of question."""
    s = np.array(s, dtype=np.float64)
    if but is not None:
        s[np.arange(len(s)), but] = -np.inf
    s -= np.logaddexp.reduce(s, 1, keepdims=True)
    order = np.argsort(-s, axis=1, kind="stable")[:, :MOST]
    return order, np.exp(np.take_along_axis(s, order, 1))


def worth(fits, gold, but=None):
    """How much every search counts, so that the right texts get the greatest shares, all in all. fits: [searches, requests, texts]; but: one text per request that is out of question."""
    import torch
    x, gold, rows = torch.tensor(np.array(fits), dtype=torch.float64), torch.tensor(gold), torch.arange(fits.shape[1])
    spread = x.std((1, 2))
    out = torch.zeros(x.shape[1:], dtype=torch.bool)
    if but is not None:
        out[rows, torch.tensor(but)] = True
    w = torch.zeros(len(x), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(torch.tensordot(w / spread, x, 1).masked_fill(out, -torch.inf), gold)
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    return (w.detach() / spread).tolist()


class Library:
    """The two models, the requests, and a library that the sender has read. A look is {"turn": which request (0 straight for the answer, 1 for what leads on, 2 on from there), "request", "before":
    what came before it [(text, what came from it)], "text": the text to look at}. A request is (what is wanted, the question's pieces, what it points back at, the words to look for; behind a text also the question with that whole text, which the sender knows: for a search model, --also)."""

    def __init__(self, args, out, pair, texts, keys):
        self.pair, self.R, self.args, self.texts, self.talk = pair, pair.R, args, texts, None
        self.wants = [Want(self.R.device, p) for p in (args.first, out / "first.pt", out / "want.pt")]
        self.keys, self.file = Kept(keys, texts, self.wants[1].spells), out / f"sharp{'-' * bool(args.text)}{args.text}.json"
        self.counted = None if args.thought_only else Counted(texts)
        self.also = None
        if getattr(args, "also", "") and not args.text:   # the sender has the words of a request and the texts that it sent: it may look for them with a search model as well
            from names import embedder
            self.also = embedder(args.also, self.R.device)
            self.meanings = self.also(texts).T
        kept = json.loads(self.file.read_text()) if self.file.exists() else [[1.0, 1.0]] * 3
        self.sharp = [[1 / x] if isinstance(x, float) else x for x in kept]   # how much each search counts for every request (one number: a fit was divided by it, when there was only the thought)

    def tune(self, items):
        """How much the thought counts in either turn, and how much the words: learned from the watched questions, a number for each."""
        asks, (start, end, kind) = [x["ask"] for x in items], (np.array([x[k] for x in items]) for k in ("start", "end", "kind"))
        alone, two = self.alone(asks), np.where(kind == 2)[0]
        behind = [{"turn": 1, "request": alone[i], "before": [], "text": int(start[i])} for i in two]
        self.look(behind, [asks[i] for i in two])
        for turn, requests, gold, but in ((1, alone, start, None), (2, [x["next"] for x in behind], end[two], start[two])):
            fits = self.fits(turn, requests)
            self.sharp[turn], one = worth(fits, gold, but), np.eye(len(fits))
            for name, w in ((self.args.text or "the thought", one[0]), ("the words", one[-1]), ("both", self.sharp[turn]))[:1 if len(fits) == 1 else 3]:
                order, _ = ranking(np.tensordot(w, fits, 1), but)
                print(f"turn {turn}, {name}: the right text first in {np.mean(order[:, 0] == gold):.1%}, among three in {np.mean((order[:, :3] == gold[:, None]).any(1)):.1%}", flush=True)
            print(f"turn {turn}: {' and '.join(f'{x:.3f}' for x in self.sharp[turn])} times the fit", flush=True)
        self.sharp[0] = self.sharp[1]
        self.file.write_text(json.dumps(self.sharp))

    def free(self):
        import torch
        if self.R.device.type == "mps":
            torch.mps.empty_cache()

    def mind(self, asks):
        """What the reader has in mind at the end of the questions alone [questions, size]."""
        import torch
        out = []
        for c in range(0, len(asks), 8):
            x, on = questions(self.R, asks[c:c + 8], self.pair.head)
            out.append(x[torch.arange(len(x), device=x.device), on.sum(1) - 1].cpu())
        return torch.cat(out)

    def question(self, ask):
        """The words of a question."""
        a, b = self.pair.reader.ask.split("{q}")
        q = self.R.tok.decode(ask)
        assert q.startswith(a) and q.endswith(b), q
        return q[len(a):-len(b)]

    def alone(self, asks, turn=1):
        """Requests from the questions alone."""
        out = []
        for c in range(0, len(asks), 8):
            m, words = home(self.wants[turn].think(self.R, asks[c:c + 8]))
            out += [(m[j], tuple(z[j] for z in words), None, self.question(asks[c + j])) for j in range(len(m))]
        return out

    def fits(self, turn, requests):
        """How well every text fits every request [searches, requests, texts]: its best place the thought, and its words those that the request looks for."""
        import torch
        also = None if requests[0][2] is None else tuple(torch.stack(z) for z in zip(*(x[2] for x in requests)))
        s = past(self.wants[turn], self.keys, together([(m[None], tuple(z[None] for z in words)) for m, words, *_ in requests]), also)
        more = [(self.also([x[-1] for x in requests], True) @ self.meanings).numpy()] if self.also else []
        return np.stack([s] + more + ([self.counted([x[3] for x in requests])] if self.counted else []))

    def rank(self, turn, requests, but=None):
        return ranking(np.tensordot(self.sharp[turn], self.fits(turn, requests), 1), but)

    def places(self, x, share):
        """The places that a look asks for, and what a next request would point back at."""
        (m, words, also, *_), dev = x["request"], self.R.device
        return self.pair.places(self.wants[x["turn"]], (m[None].to(dev), tuple(z[None].to(dev) for z in words)), 0, self.keys[x["text"]], share, also and tuple(z[None].to(dev) for z in also))

    def reading(self, texts, asks):
        """What the reader has in mind at the end of each question when it has read a text itself [questions, size]."""
        import torch
        from own import angles, layers
        R, model = self.R, self.R.model.model
        ids, out = [R.bos + R.ids(self.pair.head) + R.ids(" " + t) + a for t, a in zip(texts, asks)], [None] * len(texts)
        order, c = sorted(range(len(ids)), key=lambda i: len(ids[i])), 0
        while c < len(order):
            part = order[c:c + (8 if len(ids[order[min(c + 7, len(order) - 1)]]) <= 512 else 4)]   # several whole texts at once take room
            w, kept = max(len(ids[i]) for i in part), {}
            w += -w % 64
            last = torch.tensor([len(ids[i]) - 1 for i in part], device=R.device)

            def see(l, x):
                if l in DEPTHS:
                    kept[l] = x[torch.arange(len(part), device=x.device), last]
            with torch.no_grad():
                layers(SimpleNamespace(layers=model.layers[:max(DEPTHS)], norm=lambda x: x), R.emb(torch.tensor([ids[i] + [R.eos] * (w - len(ids[i])) for i in part], device=R.device)),
                       *angles(model.rotary_emb.inv_freq.float(), torch.arange(w, device=R.device)[None]), look=see)
            for i, m in zip(part, states(kept).cpu()):
                out[i] = m
            c += len(part)
            if c % 80 < len(part) or w > 512:
                self.free()
        self.free()
        return torch.stack(out)

    def opinion(self, some, asks):
        """What the sender has in mind at the end of each question behind the texts of a look, which it has read itself [looks, depths * size]."""
        import torch
        S, texts, out = self.pair.m.S, ["\n".join(self.texts[t] for t in (*(t for t, _ in x["before"]), x["text"])) for x in some], [None] * len(some)
        ids = [S.tok(f"{self.pair.head} {t}{self.R.tok.decode(a)}", add_special_tokens=False)["input_ids"] for t, a in zip(texts, asks)]
        order, c, kept = sorted(range(len(ids)), key=lambda i: len(ids[i])), 0, {}
        ends = {d: S.model.model.layers[d].register_forward_pre_hook(lambda _, a, k, d=d: kept.__setitem__(d, (a[0] if a else k["hidden_states"])[kept["rows"], kept["last"]]), with_kwargs=True) for d in HEARD if d < len(S.model.model.layers)}
        while c < len(order):
            part = order[c:c + (8 if len(ids[order[min(c + 7, len(order) - 1)]]) <= 448 else 4)]
            w = max(len(ids[i]) for i in part)
            w += -w % 64
            kept["rows"], kept["last"] = torch.arange(len(part), device=self.R.device), torch.tensor([len(ids[i]) - 1 for i in part], device=self.R.device)
            with torch.no_grad():   # only what stands at the end of every question is kept, the state before some of the layers and the one behind all of them
                h = S.model.model(input_ids=torch.tensor([ids[i] + [S.tok.eos_token_id] * (w - len(ids[i])) for i in part], device=self.R.device), use_cache=False).last_hidden_state
                kept[len(S.model.model.layers)] = h[kept["rows"], kept["last"]]
                x = torch.cat([torch.nn.functional.layer_norm(kept[d].float(), (kept[d].shape[-1],)) for d in HEARD], -1).cpu()
            del h
            for i, m in zip(part, x):
                out[i] = m
            c += len(part)
            if c % 80 < len(part) or w > 512:
                self.free()
        for x in ends.values():
            x.remove()
        self.free()
        return out

    def words(self, text, places):
        """The words that stand at these places of a text."""
        return excerpts(self.texts[text], pieces(self.pair.m.S.tok, self.texts[text])[1], places)

    def introduced(self, x, places):
        """With the first places of the text, which say what it is about."""
        return np.union1d(np.arange(min(self.args.intro, len(self.keys.keys[x["text"]]))), places)

    def look(self, some, asks):
        """Adds to every look what comes back ("places", "came") and what the reader has in mind then ("m"), with the request that would follow ("next")."""
        import torch
        order = sorted(range(len(some)), key=lambda i: len(self.keys.keys[some[i]["text"]]))
        for c in range(0, len(order), 8):
            part, mine = [some[i] for i in order[c:c + 8]], [asks[i] for i in order[c:c + 8]]
            wanted, backs = zip(*(self.places(x, self.args.share) for x in part))
            seen = [self.introduced(x, p) for x, p in zip(part, wanted)]
            came = self.pair.bring([self.texts[x["text"]] for x in part], seen)
            m, words = home(self.wants[2].made(*self.pair.behind([[*(b for _, b in x["before"]), b] for x, b in zip(part, came)], mine), mine))
            if learned := self.wants[2].intro != self.args.intro:   # the next request has learned to start from the places asked for alone
                bare = [(at[on := np.isin(at, p)], tracks[on], n) for (at, tracks, n), p in zip(came, wanted)]
                start, words = home(self.wants[2].made(*self.pair.behind([[b] for b in bare], mine), mine))
            for j, x in enumerate(part):
                x["m"], x["came"], x["places"] = m[j], came[j], seen[j]
                x["next"] = (start if learned else m)[j], tuple(z[j] for z in words), backs[j], f"{self.question(mine[j])} {self.words(x['text'], seen[j])}", f"{self.question(mine[j])} {self.texts[x['text']]}"
            if c % 80 == 0:
                self.free()
        self.free()
        if not self.args.mute:
            read = self.reading(["\n".join(self.words(t, at) for t, at in (*((t, b[0]) for t, b in x["before"]), (x["text"], x["places"]))) for x in some], asks)
            for x, m in zip(some, read):
                x["m"] = torch.cat([x["m"], m])
        if self.args.both:
            for x, m in zip(some, self.opinion(some, asks)):
                x["m"] = torch.cat([x["m"], m])

    def views(self, some):
        """What the reader has in front of it when it answers: the signal of the places that the request asks for (somewhat more of them than for a look), and the words that stand there."""
        pair, a = self.pair, self.args
        self.talk = self.talk or Closer(pair.m, pair.line, a.heads, pair.head, 0, pair.line.B.shape[0], want=a.first)
        tops, texts = [self.introduced(x, self.places(x, a.last)[0]) for x in some], [self.texts[x["text"]] for x in some]
        arrived = [self.talk.arrive(pair.code.flat(pair.m.translate(pair.m.states(t))), [p])[1] for t, p in zip(texts, tops)]
        return [self.talk.only(self.talk.stand(arrived), tops), pair.reader.read([self.words(x["text"], p) for x, p in zip(some, tops)], [pair.head] * len(some))]


class Texts(Library):
    """The rival: the same with nothing but text. A request is text, too: the question, and then the question with the best sentences of the text that was found (--sentences; 0: all of it)."""

    def __init__(self, args, out, pair, texts, keys):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from library import SEARCH
        super().__init__(args, out, pair, texts, keys)
        name, self.pool, self.prompt = SEARCH[args.text]
        self.tok, self.model = AutoTokenizer.from_pretrained(name, padding_side="left" if self.pool == "last" else "right"), AutoModel.from_pretrained(name, dtype=torch.float32).to(self.R.device).eval()
        self.vectors = self.embed(texts)

    def embed(self, xs, before=""):
        import torch
        order, out = sorted(range(len(xs)), key=lambda i: len(xs[i])), [None] * len(xs)
        with torch.no_grad():
            for c in range(0, len(order), 16):
                some = order[c:c + 16]
                enc = self.tok([before + xs[i] for i in some], padding=True, truncation=True, max_length=512, pad_to_multiple_of=64, return_tensors="pt").to(self.R.device)
                h, m = self.model(**enc).last_hidden_state, enc["attention_mask"][..., None].float()
                h = (h * m).sum(1) / m.sum(1) if self.pool == "mean" else h[:, 0] if self.pool == "first" else h[:, -1]
                for i, v in zip(some, torch.nn.functional.normalize(h.float(), dim=1).cpu()):
                    out[i] = v
                if c % 1600 == 0:
                    self.free()
        return torch.stack(out)

    def alone(self, asks, turn=1):
        return [self.question(a) for a in asks]

    def fits(self, turn, requests):
        return np.stack([(self.embed(requests, self.prompt) @ self.vectors.T).numpy()] + ([self.counted(requests)] if self.counted else []))

    def onward(self, asks, texts):
        """What to search for next: the question, and what the text says about it."""
        qs, parts = [self.question(a) for a in asks], [[self.texts[t][a:b].strip() for a, b in sentences(self.texts[t])] for t in texts]
        if not self.args.sentences:
            return [f"{q} {self.texts[t]}" for q, t in zip(qs, texts)]
        fit, at = self.embed(qs, self.prompt), np.cumsum([0] + [len(p) for p in parts])
        each, out = self.embed([x for p in parts for x in p]), []
        for j, (q, p) in enumerate(zip(qs, parts)):
            best = (each[at[j]:at[j + 1]] @ fit[j]).topk(min(self.args.sentences, len(p))).indices.tolist()
            out.append(" ".join([q, *(p[k] for k in sorted(best))]))
        return out

    def look(self, some, asks):
        """The reader reads whole texts, one behind the other, and then the question."""
        import torch
        m = self.reading(["\n".join(self.texts[t] for t in (*(t for t, _ in x["before"]), x["text"])) for x in some], asks)
        for i, (x, then) in enumerate(zip(some, self.onward(asks, [x["text"] for x in some]))):
            x |= {"m": m[i], "places": np.arange(2 * LONGEST), "came": None, "next": then}
        if self.args.both:
            for x, m in zip(some, self.opinion(some, asks)):
                x["m"] = torch.cat([x["m"], m])

    def views(self, some):
        return [self.pair.reader.read(["\n".join(self.texts[t] for t in x.get("texts", [x["text"]])) for x in some], [self.pair.head] * len(some))]


def pile(args, out):
    """The practice questions: first those that nothing was learned from, then others that share no text with them; and the library of all their texts."""
    import torch
    items, kept = torch.load(out / "questions.pt"), torch.load(out / "texts.pt")
    watch, rest = items[:args.watch], items[args.watch:]
    near = {x[k] for x in watch for k in ("start", "end")}
    some = watch + [x for x in rest if x["start"] not in near and x["end"] not in near][:args.looks]
    where = {t: j for j, t in enumerate(dict.fromkeys(x[k] for x in some for k in ("start", "end", "other")))}
    return [{**x, **{k: where[x[k]] for k in ("start", "end", "other")}} for x in some], [kept["texts"][t] for t in where], [kept["keys"][t] for t in where]


def says(x, text, places):
    """What the reader should notice about question x with these places of a text in front of it: 0 enough, 1 it leads on, 2 neither; None where the right text came without the right places."""
    came = lambda spots: any(set(s) <= set(places.tolist()) for s in spots)
    if text == x["end" if x["kind"] == 2 else "start"]:
        return 0 if came(x["at"]) else None
    if x["kind"] == 2 and text == x["start"]:
        return 1 if came(x["via"]) else None
    return 2


def opened(args, out, texts, keys, pair=None):
    return (Texts if args.text else Library)(args, out, pair or Pair(args), texts, keys)


def named(args, name):
    """A file of this run: the rival's have its search model in their names."""
    a, b = name.rsplit(".", 1)
    return f"{a}-{args.text}.{b}" if args.text else name


def look(args, out):
    """The reader behind several texts per question: the two that its request finds best, the right one, and the same for the second thought behind the text that leads on and behind a wrong one."""
    import torch
    (items, texts, keys), t0 = pile(args, out), time.time()
    lib, asks = opened(args, out, texts, keys), [x["ask"] for x in items]
    print(f"{len(items)} questions, {len(texts)} texts", flush=True)
    with torch.no_grad():
        lib.tune(items[:args.watch])
    rows = {k: [] for k in ("m", "says", "question", "turn", "natural", "share", "text", "over")}

    def keep(some, turn):
        for x in some:
            for k, v in (("m", x["m"].half()), ("says", says(items[x["i"]], x["text"], x["places"])), ("question", x["i"]), ("turn", turn), ("natural", x["natural"]), ("share", x["share"]), ("text", x["text"]),
                         ("over", x["before"][0][0] if x["before"] else -1)):
                rows[k].append(v)
        n = np.bincount([v for v, t in zip(rows["says"], rows["turn"]) if v is not None and t == turn], minlength=3)
        print(f"turn {turn}: {len(some)} looks, {(time.time() - t0) / 60:.1f} minutes; enough {n[0]}, it leads on {n[1]}, neither {n[2]}", flush=True)
        torch.save(rows, out / named(args, "looks.pt"))
    alone, there = lib.alone(asks), out / named(args, "looks.pt")
    order, p = lib.rank(1, alone)
    print(f"the text to start from is the best one in {np.mean([o[0] == x['start'] for o, x in zip(order, items)]):.1%}", flush=True)
    some = [{"i": i, "turn": 1, "request": alone[i], "before": [], "text": t, "natural": t in order[i, :2], "share": float(p[i][order[i] == t].sum())}
            for i, x in enumerate(items) for t in dict.fromkeys([*order[i, :2].tolist(), x["start"]])]
    if args.text and args.go_on:   # what a rival searches for next is made of words alone: the looks of a first turn that is already there need not be repeated
        rows |= torch.load(there)
        assert set(rows["turn"]) == {1} and [(x["i"], x["text"]) for x in some] == list(zip(rows["question"], rows["text"])), "the first turn that is there is another one"
        for x, then in zip(some, lib.onward([asks[x["i"]] for x in some], [x["text"] for x in some])):
            x |= {"next": then, "came": None}
    else:
        lib.look(some, [asks[x["i"]] for x in some])
        keep(some, 1)
    # on from the text that leads on, and from the best one that is wrong
    on = [x for x in some if x["text"] == items[x["i"]]["start"] and items[x["i"]]["kind"] == 2] + list({x["i"]: x for x in reversed(some) if x["text"] != items[x["i"]]["start"]}.values())
    order, p = lib.rank(2, [x["next"] for x in on], [x["text"] for x in on])
    more = []
    for x, o, share in zip(on, order, p):
        item = items[x["i"]]
        led = item["kind"] == 2 and x["text"] == item["start"]
        for t in dict.fromkeys([*o[:2].tolist(), item["end"]] if led else o[:1].tolist()):
            more.append({"i": x["i"], "turn": 2, "request": x["next"], "before": [(x["text"], x["came"])], "text": t, "natural": t in o[:2], "share": float(share[o == t].sum())})
    lib.look(more, [asks[x["i"]] for x in more])
    keep(more, 2)
    print("done", flush=True)


def fit(x, y, ridge, classes=3):
    """Directions [size, classes] and a level for each: what a state says, as shares."""
    import torch
    mean = x.mean(0)
    w, b = torch.zeros(x.shape[1], classes, requires_grad=True), torch.zeros(classes, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy((x - mean) @ w + b, y) + ridge * w.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), (b - mean @ w).detach()


def enough(args, out):
    """What the reader's state behind a text says, learned from the same questions behind different texts; and what the question alone would say."""
    import torch
    rows, items = torch.load(out / named(args, "looks.pt")), pile(args, out)[0]
    on = [j for j, v in enumerate(rows["says"]) if v is not None]
    take = lambda k: np.array([rows[k][j] for j in on])
    x, y, q, turn, natural = torch.stack([rows["m"][j] for j in on]).float(), torch.tensor(take("says")), take("question"), take("turn"), take("natural")
    kind, alone = np.array([items[i]["kind"] for i in q]), torch.stack([items[i]["m"] for i in q]).float()
    learn, watch, best = torch.tensor(q >= args.watch), q < args.watch, None
    print(f"{int(learn.sum())} looks to learn from, {watch.sum()} to watch (questions that nothing was learned from)", flush=True)

    def tell(name, p):
        """The same question behind the right text and behind a wrong one: which looks better? And how often is the most likely of the three right?"""
        p, w = p.numpy(), lambda t, k, v: watch & (turn == t) & (kind == k) & (y.numpy() == v)
        pairs = {"one step, enough": (0, w(1, 1, 0), w(1, 1, 2)), "two steps, it leads on": (1, w(1, 2, 1), w(1, 2, 2)), "two steps, enough": (0, w(2, 2, 0), w(2, 2, 2))}
        right = {a: np.mean([(np.sign(p[i, c] - p[j, c]) + 1) / 2 for i in np.where(g)[0] for j in np.where(b)[0] if q[i] == q[j]]) for a, (c, g, b) in pairs.items()}
        some = watch & natural
        loss = -np.log(np.clip(p[np.arange(len(p)), y.numpy()], 1e-9, 1))[watch].mean()
        print(f"  {name}: right in {(p.argmax(1) == y.numpy())[some].mean():.1%} of {some.sum()} looks that the requests ask for; the right text above a wrong one: "
              + ", ".join(f"{a} {b:.1%}" for a, b in right.items()) + f"; loss {loss:.3f}", flush=True)
        return loss
    chance = np.bincount(y.numpy()[watch & natural], minlength=3) / (watch & natural).sum()
    print("  of these looks: " + ", ".join(f"{a} {b:.1%}" for a, b in zip(("enough", "it leads on", "neither"), chance)), flush=True)
    for name, z in (("the question alone", alone), ("behind the text", x)):
        for ridge in (1e-3, 3e-3, 1e-2, 3e-2):
            w, b = fit(z[learn], y[learn], ridge)
            loss = tell(f"{name}, ridge {ridge}", (z @ w + b).softmax(1))
            if name == "behind the text" and (best is None or loss < best[0]):
                best = loss, w, b, ridge
    half = learn & (torch.tensor(q) < args.watch + args.looks // 2)
    w, b = fit(x[half], y[half], best[3])
    tell(f"behind the text, from half as many questions, ridge {best[3]}", (x @ w + b).softmax(1))
    # the trap: one text per question, the right one of the first turn
    one = learn & torch.tensor((turn == 1) & (y.numpy() < 2))
    style = fit(alone[one], y[one], 1e-2, 2)
    seen = watch & (turn == 1) & (y.numpy() < 2)
    print(f"  one step or two, from the question alone: {((alone[seen] @ style[0] + style[1]).argmax(1) == y[seen]).float().mean():.1%} right", flush=True)
    torch.save({"w": best[1], "b": best[2], "ridge": best[3], "style": style}, out / named(args, "enough.pt"))
    print("done", flush=True)


def clues(x):
    """What speaks for a look: what the reader's state says behind it, how likely the search was right to go there, and whether something came before."""
    e, l, n = np.log(np.clip(x["state"], 1e-6, 1))
    return [e - n, l - n, float(np.log(max(x["likely"], 1e-6))), float(bool(x["before"]))]


def believed(looks, weights):
    """The three shares of every look, once state and search are weighed (see practice)."""
    import torch
    return (torch.tensor([clues(x) for x in looks], dtype=torch.float32) @ weights[0] + weights[1]).softmax(1).tolist()


def roam(lib, asks, gate, most, deep=2):
    """Every question looks at so many texts, one after another, always at the one that is most likely to help. Its beliefs lie on rankings: at first all of it on that of the first thought; when a
    look says "this leads on", so much of it goes on to the ranking of the second thought from there, and as much as it says "neither" stays with the texts that are left."""
    alone, seen = lib.alone(asks), [[] for _ in asks]
    order, p = lib.rank(1, alone)
    hopes = [[{"belief": 1.0, "texts": order[i].tolist(), "p": p[i].tolist(), "turn": 1, "request": alone[i], "before": []}] for i in range(len(asks))]
    likely = lambda h: h["belief"] * h["p"][0] / max(sum(h["p"]), 1e-9) if h["texts"] else -1.0
    for turn in range(most):
        some, t0 = [], time.time()
        for i, mine in enumerate(hopes):
            h = max(mine, key=likely)
            some.append({"i": i, "hope": h, "likely": likely(h), "text": h["texts"].pop(0), **{k: h[k] for k in ("turn", "request", "before")}})
            h["p"].pop(0)
        lib.look(some, asks)
        for x in some:
            x["state"] = x["says"] = (x["m"] @ gate["w"] + gate["b"]).softmax(0).tolist()
        for x, v in zip(some, believed(some, gate["weights"]) if "weights" in gate else [x["says"] for x in some]):
            x["says"] = v
            x.pop("hope")["belief"] *= v[2]
            seen[x["i"]].append(x)
        on = [x for x in some if len(x["before"]) < deep - 1] if turn + 1 < most else []
        if on:
            order, p = lib.rank(2, [x["next"] for x in on], [x["text"] for x in on])
            for x, o, share in zip(on, order, p):
                hopes[x["i"]].append({"belief": x["says"][1], "texts": o.tolist(), "p": share.tolist(), "turn": 2, "request": x["next"], "before": [(x["text"], x["came"])]})
        print(f"look {turn + 1}: {(time.time() - t0) / 60:.1f} minutes; it says enough in {np.mean([x['says'][0] > 0.5 for x in some]):.1%}", flush=True)
    return seen


def settle(looks, sure, most):
    """Which look the reader answers from, and after how many: the first one that it believes to be enough, else the one that comes closest."""
    for k, x in enumerate(looks[:most]):
        if x["says"][0] > sure:
            return k, k + 1
    return int(np.argmax([x["says"][0] for x in looks[:most]])), min(most, len(looks))


def weigh(seen, items):
    """How much the reader's state counts and how much the search's own belief: a few numbers, learned from the looks of the watched questions."""
    import torch
    rows = [(x, says(items[x["i"]], x["text"], x["places"])) for some in seen for x in some]
    rows = [(x, v) for x, v in rows if v is not None]
    z, y, fold = torch.tensor([clues(x) for x, _ in rows], dtype=torch.float32), torch.tensor([v for _, v in rows]), torch.tensor([x["i"] % 5 for x, _ in rows])
    print(f"  {len(rows)} looks: enough {(y == 0).float().mean():.1%}, it leads on {(y == 1).float().mean():.1%}, neither {(y == 2).float().mean():.1%}", flush=True)
    raw = torch.tensor([x["state"] for x, _ in rows]).clamp(min=1e-6)
    print(f"  the state as it is: right {(raw.argmax(1) == y).float().mean():.1%}, loss {-raw.log()[torch.arange(len(y)), y].mean():.3f}", flush=True)
    for name, use in (("the state, weighed", [0, 1, 3]), ("the search's belief alone", [2, 3]), ("both", [0, 1, 2, 3])):   # on questions that the weights did not see
        q = torch.zeros(len(y), 3)
        for f in range(5):
            w, b = fit(z[fold != f][:, use], y[fold != f], 1e-3)
            q[fold == f] = (z[fold == f][:, use] @ w + b).softmax(1)
        knows = q[:, 0] > 0.5
        print(f"  {name}: right {(q.argmax(1) == y).float().mean():.1%}, loss {-q.log()[torch.arange(len(y)), y].mean():.3f}; says enough {knows.float().mean():.1%}, of these right {(y[knows] == 0).float().mean():.1%}", flush=True)
    return fit(z, y, 1e-3)


def practice(args, out):
    """The whole search on the watched questions: how much a fit is worth, how much the reader's state counts; and how often the text with the answer is the one that it settles on, for every patience
    and every demand."""
    import torch
    items, texts, keys = pile(args, out)
    items, gate = items[:args.watch], torch.load(out / named(args, "enough.pt"))
    lib, asks = opened(args, out, texts, keys), [x["ask"] for x in items]
    start, end, kind = (np.array([x[k] for x in items]) for k in ("start", "end", "kind"))
    gate.pop("weights", None)
    with torch.no_grad():
        lib.tune(items)
        seen = roam(lib, asks, gate, args.most)
    gate["weights"] = weigh(seen, items)
    torch.save(gate, out / named(args, "enough.pt"))
    with torch.no_grad():
        seen = roam(lib, asks, gate, args.most)
    goal, res = np.where(kind == 2, end, start), []
    for most in range(1, args.most + 1):
        for sure in (0.3, 0.5, 0.7, 0.9):
            at = [settle(s, sure, most) for s in seen]
            right, n = np.array([s[k]["text"] == g for s, (k, _), g in zip(seen, at, goal)]), np.array([n for _, n in at])
            knows = np.array([s[k]["says"][0] > sure for s, (k, _) in zip(seen, at)])
            res.append({"most": most, "sure": sure, "right": right.mean(), "one step": right[kind == 1].mean(), "two steps": right[kind == 2].mean(), "looks": n.mean(), "says it knows": knows.mean(),
                        "right when it says so": right[knows].mean() if knows.any() else None, "right when it does not": right[~knows].mean() if (~knows).any() else None})
            print("  " + ", ".join(f"{a} {b if a in ('most', 'sure') else 'none' if b is None else f'{b:.2f}' if a == 'looks' else f'{b:.1%}'}" for a, b in res[-1].items()), flush=True)
    (out / named(args, "practice.json")).write_text(json.dumps([{k: None if v is None else float(v) for k, v in r.items()} for r in res], indent=1))
    torch.save([[{k: x[k] for k in ("text", "state", "says", "likely", "turn")} | {"label": says(items[x["i"]], x["text"], x["places"]), "over": x["before"][0][0] if x["before"] else None} for x in s] for s in seen], out / named(args, "practice-looks.pt"))
    print("done", flush=True)


def answered(lib, items, ways, judge):
    """One answer for every look that some way settles on: {id of the look: (what the reader says, whether it is right)}."""
    import torch
    from vote import write
    look_of, done, reader = {id(x): (x, items[i]) for way in ways.values() for i, (x, _) in enumerate(way)}, {}, lib.pair.reader
    long = lambda k: sum(len(lib.texts[t]) for t in look_of[k][0].get("texts", [look_of[k][0]["text"]]))
    order, t0, c = sorted(look_of, key=long), time.time(), 0
    with torch.no_grad():
        while c < len(order):
            part = order[c:c + next(n for n, most in ((16, 2000), (4, 4500), (2, 9000), (1, float("inf"))) if long(order[min(c + n - 1, len(order) - 1)]) <= most)]   # several whole texts at once take room
            views = lib.views([look_of[k][0] for k in part])
            said = write([{"q": look_of[k][1]["q"], "gold": look_of[k][1]["gold"], "rule": "product" if len(views) > 1 else "solo", "team": [(reader, ("Q", v, k)) for v in range(len(views))]} for k in part],
                         {("Q", v, k): x for v, some in enumerate(views) for k, x in zip(part, some)}, {}, 80, 400)
            done |= {k: (j["said"], judge(j["said"], j["gold"])) for k, j in zip(part, said)}
            lib.free()
            c += len(part)
            if c % 320 < len(part):
                print(f"  {c} of {len(order)} answers, {(time.time() - t0) / 60:.1f} minutes", flush=True)
    return done


def judge(args, out):
    """The same answers by two kinder rules. So far an answer is right if an accepted one stands in it as a whole, and HotpotQA accepts only one: "Seoul" is wrong where it says "Seoul, South Korea". Here also
    F1, HotpotQA's own measure, and "either": one of the two contains the other."""
    for name in ("test", "papers", "medicine"):
        f, lines = out / named(args, "results.json" if name == "test" else f"{name}.json"), out / named(args, "answers.jsonl" if name == "test" else f"{name}-answers.jsonl")
        if not f.exists() or not lines.exists():
            continue
        res, rows = json.loads(f.read_text()), [json.loads(x) for x in open(lines)]
        kind, inside = np.array([r.get("kind", 0) for r in rows]), lambda a, b: f" {a} " in f" {b} "
        each = lambda x: {"all": float(np.mean(x)), **{f"{k} step{'s' * (k - 1)}": float(np.mean(np.asarray(x)[kind == k])) for k in (1, 2) if (kind == k).any()}}
        print(name, flush=True)
        for way, r in res["ways"].items():
            said = [(norm(x["ways"][way][1]), [norm(g) for g in x["gold"] if norm(g)]) for x in rows]
            r["F1"] = each([grade(x["ways"][way][1], x["gold"])[1] for x in rows])
            r["either"] = each([bool(s) and any(inside(g, s) or inside(s, g) for g in gold) for s, gold in said])
            print(f"  {way}: " + "; ".join(f"{a} " + ", ".join(f"{k} {v:.1%}" for k, v in (x if isinstance(x, dict) else {"all": x}).items()) for a, x in (("right", r["right"]), ("F1", r["F1"]), ("either", r["either"]))), flush=True)
        f.write_text(json.dumps(res, indent=1))
    print("done", flush=True)


def test(args, out):
    import torch
    pair, gate = Pair(args), torch.load(out / named(args, "enough.pt"))
    tok = pair.m.S.tok
    # the questions of two steps are second.py's, those of one step stand in SQuAD's other half; the library holds the texts of both, and all other paragraphs of those articles
    two, texts = chosen(pair, args.test_questions)
    rng, squad = random.Random(64), [e for es in load("dev", 2, 1000).values() for e in es if len(pieces(tok, e["text"])[0]) <= LONGEST]
    one = [(e, *rng.choice(e["qs"])[1:]) for e in rng.sample(squad, args.test_questions)]
    items = [{"kind": 2, "q": e["q"], "gold": [e["a"]], "end": e["texts"][e["end"]], "start": e["texts"][e["start"]]} for e in two] + [{"kind": 1, "q": q, "gold": gold, "end": e["text"], "start": e["text"]} for e, q, gold in one]
    old = {}
    for f in (out / "library.pt", Path(args.two) / "library.pt"):
        if f.exists():
            z = torch.load(f)
            old |= dict(zip(z["texts"], z["keys"]))
    texts = list(dict.fromkeys(texts + [e["text"] for e in squad]))
    fresh = [t for t in texts if t not in old]
    old |= dict(zip(fresh, pair.read(fresh, "library") if fresh else []))
    torch.save({"texts": texts, "keys": [old[t] for t in texts]}, out / "library.pt")
    where, asks, kind = {t: i for i, t in enumerate(texts)}, [pair.ask(e["q"]) for e in items], np.array([e["kind"] for e in items])
    start, goal, every = np.array([where[e["start"]] for e in items]), np.array([where[e["end"]] for e in items]), range(len(items))
    lib = opened(args, out, texts, [old[t] for t in texts], pair)
    print(len(items), "questions,", len(texts), "texts in the library", flush=True)
    with torch.no_grad():
        f = out / named(args, "test-looks.pt")   # the looks of the whole search: they need not be repeated if the answers break off
        seen = torch.load(f, weights_only=False) if args.go_on and f.exists() else roam(lib, asks, gate, args.most)
        torch.save(seen, f)
        lib.free()
        alone, first = lib.alone(asks, 0), lib.alone(asks)
        best = lambda turn, requests, but=None: lib.rank(turn, requests, but)[0][:, 0].tolist()
        straight = [{"turn": 0, "request": r, "before": [], "text": t} for r, t in zip(alone, best(0, alone))]
        ones = [s[0] for s in seen]
        twos = [{"turn": 2, "request": x["next"], "before": [(x["text"], x["came"])], "text": t} for x, t in zip(ones, best(2, [x["next"] for x in ones], [x["text"] for x in ones]))]
        led = [{"turn": 1, "request": first[i], "before": [], "text": int(start[i])} for i in every]   # with the right texts given
        lib.look([led[i] for i in every if kind[i] == 2], [asks[i] for i in every if kind[i] == 2])
        given = [x if k == 1 else {"turn": 2, "request": x["next"], "before": [(x["text"], x["came"])], "text": int(t)} for x, k, t in zip(led, kind, goal)]
        style = (lib.mind(asks) @ gate["style"][0] + gate["style"][1]).argmax(1).tolist()   # from the question alone: one step (0) or two (1)?
    # way: which look each question is answered from, and after how many
    ways = {"one thought, straight for the answer": [(x, 1) for x in straight], "always one, for what leads on": [(x, 1) for x in ones], "always two": [(x, 2) for x in twos],
            "one or two, by the question alone": [((ones, twos)[style[i]][i], 1 + style[i]) for i in every], "one or two, told": [((ones, twos)[kind[i] - 1][i], int(kind[i])) for i in every],
            "the right texts given": [(x, int(k)) for x, k in zip(given, kind)]}
    if args.text:   # what most systems do: the best few texts at once, the best one first or last
        order = lib.rank(1, first)[0]
        for n in (3, 5):
            for name, turn in (("first", 1), ("last", -1)):
                ways[f"the best {n} at once, the best one {name}"] = [({"text": int(o[0]), "texts": o[:n][::turn].tolist()}, 1) for o in order]
    for most in range(1, args.most + 1):
        for sure in sorted({0.3, 0.5, 0.7, args.sure}):
            ways[f"until it knows, {most} looks at most, sure {sure:g}"] = [(s[k], n) for s in seen for k, n in [settle(s, sure, most)]]

    done = answered(lib, items, ways, lambda said, gold: bool(grade(said, gold)[0]))
    each = lambda x: {"all": float(np.mean(x)), **{f"{k} step{'s' * (k - 1)}": float(np.mean(np.asarray(x)[kind == k])) for k in (1, 2)}}
    say = lambda x: ", ".join(f"{a} {b:.1%}" for a, b in x.items())
    res = {"questions": len(items), "texts": len(texts), "sharp": lib.sharp, "one step or two, from the question alone": each(np.array(style) == kind - 1), "ways": {}}
    print(f"one step or two, from the question alone: right {say(res['one step or two, from the question alone'])}", flush=True)
    for way, some in ways.items():
        right, found, n = [done[id(x)][1] for x, _ in some], [g in x.get("texts", [x["text"]]) for (x, _), g in zip(some, goal)], [n for _, n in some]
        r = res["ways"][way] = {"right": each(right), "found": each(found), "looks": {k: float(v) for k, v in zip(("all", "1 step", "2 steps"), (np.mean(n), np.mean(np.array(n)[kind == 1]), np.mean(np.array(n)[kind == 2])))}}
        if way.startswith("until"):
            knows = np.array([x["says"][0] > float(way.split()[-1]) for x, _ in some])
            r["says it knows"], r["right when it says so"], r["right when it does not"] = float(knows.mean()), *(float(np.mean(np.array(right)[m])) if m.any() else None for m in (knows, ~knows))
        print(f"  {way}: right {say(r['right'])}; found {say(r['found'])}; {r['looks']['all']:.2f} looks" + (f"; says it knows {r['says it knows']:.1%}" if "says it knows" in r else ""), flush=True)
    (out / named(args, "results.json")).write_text(json.dumps(res, indent=1))
    lines = [{"i": i, "kind": e["kind"], "q": e["q"], "gold": e["gold"], "start": int(start[i]), "goal": int(goal[i]), "style": style[i],
              "looks": [{"text": int(x["text"]), "over": int(x["before"][0][0]) if x["before"] else None, "says": [round(v, 4) for v in x["says"]], "likely": round(x["likely"], 4),
                         "places": x["places"].tolist() if not args.text else None, **dict(zip(("said", "right"), done.get(id(x), (None, None))))} for x in seen[i]],
              "ways": {way: [int(some[i][0]["text"]), *done[id(some[i][0])], some[i][1]] for way, some in ways.items()}} for i, e in enumerate(items)]
    (out / named(args, "answers.jsonl")).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    judge(args, out)


def papers(args, out):
    """In the wild: sixty questions about ten papers in full (data/papers), cut at their own paragraphs. Neither the requests nor the beliefs ever practised on such texts."""
    from library import clear
    from review import score
    sources, asked = (json.loads(Path(f"data/papers/{x}.json").read_text()) for x in ("sources", "questions"))
    parts = [(s["n"], j, f"{s['title']}{' (' + t['section'] + ')' if 'section' in t else ''}: {t['text']}") for s in sources for j, t in enumerate(s["parts"])]
    items = [{"q": q["q"], "gold": q["a"], "in": [k for k, (n, j, _) in enumerate(parts) if n == q["sources"][0] and j in q["passages"]]} for q in asked]
    wild(args, out, "papers", [t for *_, t in parts], items, lambda said, gold: bool(score(clear(said), [clear(a) for a in gold])[0]))


def medicine(args, out):
    """In the wild: questions of biomedical experts about abstracts from PubMed (BioASQ, data/mrqa/make.py). Several abstracts may hold the answer; any of those that the experts named is right."""
    z = json.loads(Path("data/mrqa/bioasq.json").read_text())
    wild(args, out, "medicine", z["texts"], [{"q": x["q"], "gold": x["a"], "in": x["texts"]} for x in z["questions"]], lambda said, gold: bool(grade(said, gold)[0]))


def wild(args, out, name, texts, items, mark):
    """The whole search in a library that has nothing to do with the practice. items: questions, accepted answers, and the texts that hold them ("in")."""
    import torch
    pair, gate, f = Pair(args), torch.load(out / named(args, "enough.pt")), out / f"{name}.pt"
    if not f.exists():
        torch.save(pair.read(texts, name), f)
    lib, asks, gold = opened(args, out, texts, torch.load(f), pair), [pair.ask(e["q"]) for e in items], [set(e["in"]) for e in items]
    print(f"{len(items)} questions, {len(texts)} texts in the library", flush=True)
    with torch.no_grad():
        f = out / named(args, f"{name}-looks.pt")   # as in the test: the looks need not be repeated if the answers break off
        seen = torch.load(f, weights_only=False) if args.go_on and f.exists() else roam(lib, asks, gate, args.most)
        torch.save(seen, f)
        lib.free()
        first, alone = lib.alone(asks), lib.alone(asks, 0)
        order, straight = lib.rank(1, first)[0], lib.rank(0, alone)[0]
    ways = {"the right text given": [({"turn": 1, "request": r, "before": [], "text": min(g)}, 1) for r, g in zip(first, gold)],
            "one thought, straight for the answer": [({"turn": 0, "request": r, "before": [], "text": int(o[0])}, 1) for r, o in zip(alone, straight)]}
    if args.text:
        for n in (3, 5):
            for which, turn in (("first", 1), ("last", -1)):
                ways[f"the best {n} at once, the best one {which}"] = [({"text": int(o[0]), "texts": o[:n][::turn].tolist()}, 1) for o in order]
    for most in range(1, args.most + 1):
        for sure in sorted({0.3, 0.5, 0.7, args.sure}):
            ways[f"until it knows, {most} looks at most, sure {sure:g}"] = [(s[k], n) for s in seen for k, n in [settle(s, sure, most)]]
    done, res = answered(lib, items, ways, mark), {"questions": len(items), "texts": len(texts), "ways": {},
                                                    "among the first": {str(n): float(np.mean([bool(g & set(o[:n].tolist())) for g, o in zip(gold, order)])) for n in (1, 3, 6)}}
    print("the first request finds a right text: " + ", ".join(f"among {n} {v:.1%}" for n, v in res["among the first"].items()), flush=True)
    for way, some in ways.items():
        right, found = np.array([done[id(x)][1] for x, _ in some]), [bool(g & set(x.get("texts", [x["text"]]))) for (x, _), g in zip(some, gold)]
        r = res["ways"][way] = {"right": float(right.mean()), "found": float(np.mean(found)), "looks": float(np.mean([n for _, n in some]))}
        if way.startswith("until"):
            knows = np.array([x["says"][0] > float(way.split()[-1]) for x, _ in some])
            r |= {"says it knows": float(knows.mean()), "right when it says so": float(right[knows].mean()) if knows.any() else None, "right when it does not": float(right[~knows].mean()) if (~knows).any() else None}
        print(f"  {way}: " + ", ".join(f"{a} {'none' if b is None else f'{b:.2f}' if a == 'looks' else f'{b:.1%}'}" for a, b in r.items()), flush=True)
    (out / named(args, f"{name}.json")).write_text(json.dumps(res, indent=1))
    (out / named(args, f"{name}-answers.jsonl")).write_text("".join(json.dumps({"i": i, "q": e["q"], "gold": e["gold"], "in": sorted(gold[i]), "looks": [
        {"text": int(x["text"]), "over": int(x["before"][0][0]) if x["before"] else None, "says": [round(v, 4) for v in x["says"]], "likely": round(x["likely"], 4), "places": x["places"].tolist() if not args.text else None,
         **dict(zip(("said", "right"), done.get(id(x), (None, None))))} for x in seen[i]],
        "ways": {way: [int(some[i][0]["text"]), *done[id(some[i][0])], some[i][1]] for way, some in ways.items()}}, ensure_ascii=False) + "\n" for i, e in enumerate(items)))
    judge(args, out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    for step in ("mix", "look", "enough", "practice", "test", "papers", "medicine", "judge"):
        p.add_argument(f"--{step}", action="store_true")
    p.add_argument("--one", default="runs/want-alone", help="with --mix: questions of one step, as want.py --gather --alone keeps them")
    p.add_argument("--two", default="runs/second-spell", help="questions of two steps, as second.py --gather keeps them")
    p.add_argument("--questions", type=int, default=6000, help="with --mix: so many of one step")
    p.add_argument("--looks", type=int, default=2000, help="with --look: so many practice questions, besides those that are watched")
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--line", default="fixed:1024")
    p.add_argument("--first", default="runs/want-spell/want.pt")
    p.add_argument("--heads", default="runs/glance/heads.json:5")
    p.add_argument("--share", type=float, default=0.2, help="so much of a text comes back for a look")
    p.add_argument("--last", type=float, default=0.3, help="and so much of it for the answer")
    p.add_argument("--mute", action="store_true", help="the words of the places do not come along for the looks, only the signal (for the answer they always do)")
    p.add_argument("--intro", type=int, default=12, help="so many places from the beginning of a text always come along")
    p.add_argument("--go-on", action="store_true", help="with --look and --text: the first turn is already in the file of this run; with --test, --medicine and --papers: so are the looks")
    p.add_argument("--both", action="store_true", help="what the sender has in mind behind its own text decides, too, whether it is enough")
    p.add_argument("--thought-only", action="store_true", help="texts are found by the thought alone (or by the search model alone), not by their words, too")
    p.add_argument("--sentences", type=int, default=3, help="with --text: so many sentences of a text that was found go into the next search, besides the question (0: all of it)")
    p.add_argument("--text", default="", choices=("", "bge", "practised", "Qwen3", "MiniLM"), help="the rival: this search model instead of thoughts, whole texts instead of a signal (practised: bge after rival.py, with --sentences 0)")
    p.add_argument("--also", default="", choices=("", "bge", "practised"), help="besides the thought and the counted words the sender searches with this model, for the words that it has anyway")
    p.add_argument("--watch", type=int, default=400)
    p.add_argument("--most", type=int, default=6, help="with --practice and --test: so many looks at most")
    p.add_argument("--sure", type=float, default=0.5, help="with --test: the reader answers when it believes this much that it knows")
    p.add_argument("--test-questions", type=int, default=300, help="of each kind")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cpu:
        import run
        import torch
        run.pick_device = lambda: torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("mix", "look", "enough", "practice", "test", "papers", "medicine", "judge"):
        if getattr(args, step):
            about[step if step != "test" else "test turns"] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
