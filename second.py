"""A second thought: some questions can only be asked once the first answer is there.

"The actor playing Father Gabriel Stokes was born when?" One text names the actor, another one has the date, and the question does not say whom to look for. Here the reader (Qwen) thinks
twice, and the sender (SmolLM2), who has read a whole library before, answers twice. No word goes between them:
  1. a thought       from the question alone goes past the memories of all texts; the places that fit best come back from the best text
  2. a second one    the reader takes in the question again, now with these places in front of it, and thinks again: this time for the answer, which stands in another text. It points back at
                     what it got: the sender knows which places it sent and how well each of them fitted, and looks for their words ("Seth Gilliam") elsewhere. That costs no number
  3. the answer      from the places that come back this time
Both models stay as they are, and so do the sender's keys (want.py --alone --among). How the reader turns its states into a request is learned for each of the two turns. A request that only
knows one-step questions runs straight for the answer ("born when?": some text with a date of birth); the first thought has to learn to ask for what leads there: the place where the
first text names the second one's subject. The questions are HotpotQA's, only those that need both steps (data/hotpot/make.py).

    python3 -I second.py --out runs/second --gather         # reads the practice questions and their texts once (half an hour)
    python3 -I second.py --out runs/second --learn-first    # minutes: the first thought
    python3 -I second.py --out runs/second --think          # the reader takes in every question again, behind what the first thought brings (a quarter of an hour)
    python3 -I second.py --out runs/second --learn          # minutes: the second thought
    python3 -I second.py --out runs/second --test           # 300 other questions, the library: the 3,000 paragraphs that belong to them or that a word search found for them

Rivals in the test: one step only; and the same two steps with text: a search method takes the question, then the question together with the text it found first, or with the best sentence of it.
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glance import best, excerpts, sentences, spots, widen
from own import Whole, angles, batch, layers
from real import NOTHING, grade, pieces
from want import DEPTHS, FRAME, MIND, VOCABULARIES, WIDE, Want, roomy, spelled, states

LONGEST = 384   # pieces of a text
SHARE = 0.2     # of a text's places come back, if nothing else is said


class Kept:
    """What the keys of many texts are made of, with their word pieces if a request spells (put together when they are needed: they take more room)."""

    def __init__(self, keys, texts, spells):
        from transformers import AutoTokenizer
        self.keys, self.texts, self.spells, self.tok = keys, texts, spells, AutoTokenizer.from_pretrained(VOCABULARIES["S"])

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        return spelled(self.keys[i], pieces(self.tok, self.texts[i])[0]) if self.spells else self.keys[i]


class Pair:
    """The two models as they are, the line between them, and the first request."""

    def __init__(self, args):
        import torch
        from protocol import Line
        from sound import Code
        from vote import PROMPTS, Reader, memories, patch
        patch()
        key = args.memory.split(":")[1]
        self.reader, self.head = Reader(key, torch.float32, "three"), PROMPTS["one"][0]
        self.m, = memories(args.memory, {key: self.reader}).values()
        self.R, self.code = self.reader.R, Code(self.m, [], Path(f"runs/sound-code-{key}.pt"))
        usual, self.R.model.config._attn_implementation = self.R.model.config._attn_implementation, "sdpa"
        path, tracks = args.line.split(":")
        self.whole, self.loud, self.line = Whole(self.m, self.code, self.head), self.code.power[:WIDE] ** 0.25, Line(self.code, int(tracks), None if path == "fixed" else path)
        self.R.model.config._attn_implementation = usual   # vote.py's, for the answers
        self.first = Want(self.R.device, args.first)

    def ask(self, q):
        return self.R.ids(self.reader.ask.format(q=q))

    def start(self, texts):
        """The sender reads some texts: the 1,024 strongest components of its memory of them, on the reader's device [texts, places, 1024], and how many places each has."""
        import torch
        n = [len(pieces(self.m.S.tok, t)[0]) for t in texts]
        P, none = max(n) + -max(n) % 64, {"ids": [self.R.eos] * 5, "cut": 3, "top": torch.zeros(5, 32).int(), "p": torch.zeros(5, 32).half()}
        b = batch(self.m, self.whole.H, [({"text": t}, [none]) for t in texts], [1] * len(texts), [None] * len(texts), [1.0] * len(texts), P, P + 128, 8, 4, 1)
        with torch.no_grad():
            return self.whole.send({k: v.to(self.R.device) for k, v in b.items()}), n

    def read(self, texts, say):
        """What the keys of every text are made of [places, WIDE], on the CPU in half precision."""
        import torch
        order, out, t0 = sorted(range(len(texts)), key=lambda i: len(texts[i])), [None] * len(texts), time.time()
        for c in range(0, len(order), 8):
            some = order[c:c + 8]
            x, n = self.start([texts[i] for i in some])
            x = (x[..., :WIDE] / self.loud).half().cpu()
            for j, i in enumerate(some):
                out[i] = x[j, :n[j]].clone()
            if c % 800 == 0:
                print(f"{say}: {c + len(some)} of {len(texts)} texts read, {(time.time() - t0) / 60:.1f} minutes", flush=True)
                if self.R.device.type == "mps":
                    torch.mps.empty_cache()
        return out

    def bring(self, texts, seen):
        """What comes back from some texts, as it crosses the line: for each (the places, their tracks, how many places the text has). It stays with the reader."""
        x, n = self.start(texts)
        x = x.half().cpu()
        return [(np.asarray(at), x[i, np.asarray(at)], n[i]) for i, at in enumerate(seen)]

    def behind(self, parts, asks):
        """The reader's states at every piece of each question [questions, pieces, depths * size], with nothing in front of it but what has come back so far, and which pieces there are. parts: for
        every question what came from one text or from several, in that order (see bring)."""
        import torch
        R, H, dev, kept, w = self.R, self.whole.H, self.R.device, {}, max(map(len, asks))
        w, P = w + -w % 8, max(sum(len(at) for at, *_ in some) for some in parts)
        P += -P % 32
        heard, stand, there, n = torch.zeros(len(parts), P, self.line.A.shape[0]), torch.zeros(len(parts), P), torch.zeros(len(parts), P), []
        for i, some in enumerate(parts):
            k = far = 0
            for at, tracks, long in some:
                here = slice(k, k + len(at))
                heard[i, here], stand[i, here], there[i, here] = tracks.float(), torch.tensor(H + far + at, dtype=torch.float32), 1
                k, far = k + len(at), far + long
            n.append(far)   # the question stands behind the last text
        ids = torch.tensor([a + [R.eos] * (w - len(a)) for a in asks], device=dev)
        on, j = torch.tensor([[k < len(a) for k in range(w)] for a in asks], device=dev), torch.arange(w, device=dev)[None]
        place = H + torch.tensor(n, device=dev)[:, None] + j

        def look(l, x):
            if l in DEPTHS:
                kept[l] = x
        with torch.no_grad():
            layers(SimpleNamespace(layers=R.model.model.layers[:max(DEPTHS)], norm=lambda x: x), R.emb(ids), *angles(self.whole.freq, place),
                   self.whole.mask({"ask": ids, "row": torch.where(on, 0, -1 - j), "there": there.to(dev)}), self.whole.memory(heard.to(dev) @ self.line.A, self.line.B, place=stand.to(dev)), look)
        return states(kept), on

    def places(self, want, thought, i, keys, share=SHARE, also=None):
        """The places of one text that question i of a request asks for, and what a next turn would point back at."""
        import torch
        (m, words), (x, there) = thought, roomy(keys, self.R.device)
        with torch.no_grad():
            k = want.keys(x, there)
            s = want(m[i:i + 1], k, there=there, words=tuple(x[i:i + 1] for x in words), also=also)[0, :len(keys)].exp()
            back = want.backwards(s, k[1][0, :len(keys)])
        s = s.cpu().numpy()
        return np.sort(best(widen(s, "three behind"), math.ceil(share * len(s)))), back


def home(thought):
    """A request on the processor."""
    return thought[0].cpu(), tuple(x.cpu() for x in thought[1])


def together(some):
    """Requests from several batches as one: (ends, (pieces, which there are))."""
    import torch
    ends, words = zip(*some)
    w = max(x.shape[1] for x, _ in words)
    return torch.cat(ends), tuple(torch.cat([torch.nn.functional.pad(x[i], (0, 0) * (x[i].dim() - 2) + (0, w - x[i].shape[1])) for x in words]) for i in (0, 1))


def past(want, keys, thought, also=None):
    """Requests past a whole library [requests, texts]: how well the best place of every text fits. The library's keys are on the GPU only for this long: beside them there is no room for a
    second reading."""
    import torch
    dev, (m, words), got, order = want.q.device, thought, [], np.argsort([-int(x.nonzero().max()) if x.any() else 0 for x in thought[1][1]], kind="stable")   # long questions together
    m, words, also = m[order], tuple(x[order] for x in words), also and tuple(x[order] for x in also)
    free = torch.mps.empty_cache if dev.type == "mps" else (lambda: None)
    with torch.no_grad():
        shelf = want.shelf(keys, dev)
        for c in range(0, len(m), 8):
            got.append(want.fits(m[c:c + 8].to(dev), tuple(x[c:c + 8].to(dev) for x in words), shelf, None if also is None else tuple(x[c:c + 8].to(dev) for x in also)).cpu())
            free()   # what the GPU set aside for this
    return torch.cat(got)[np.argsort(order)].numpy()


def named(text, title):
    """The places' text where a paragraph names the subject of another one: "Belle de Jour (film)" is Belle de Jour, in whatever letters."""
    name = re.sub(r"\s*\(.*?\)\s*$", "", title)
    at = text.lower().find(name.lower())
    return text[at:at + len(name)] if at >= 0 else ""


def gather(args, out):
    """Questions as the reader has them in mind, each on its own, and the three texts of each as the sender remembers them."""
    import torch
    pair, rng, items = Pair(args), random.Random(61), []
    tok = pair.m.S.tok
    long = lambda t: len(pieces(tok, t)[0]) > LONGEST
    pool = json.load(open("data/hotpot/steps-train.json"))
    for e in rng.sample(pool, len(pool)):
        t = e["texts"]
        at, ask = spots(t[e["end"]], [e["a"]], pieces(tok, t[e["end"]])[1]), pair.ask(e["q"])
        if at and len(at[0]) <= 24 and len(ask) <= 64 and e["others"] and not long(t[e["start"]]) and not long(t[e["end"]]):
            other = next((x for x in rng.sample(e["others"], len(e["others"])) if not long(t[x])), None)
            if other:
                items.append({"ask": ask, "at": at, "via": spots(t[e["start"]], [named(t[e["start"]], e["end"])], pieces(tok, t[e["start"]])[1]),
                              **{k: t[x] for k, x in (("start", e["start"]), ("end", e["end"]), ("other", other))}})
        if len(items) == args.questions:
            break
    texts = list(dict.fromkeys(e[k] for e in items for k in ("start", "end", "other")))
    where = {t: i for i, t in enumerate(texts)}
    print(len(items), "questions,", len(texts), "texts", flush=True)
    kept = torch.load(out / "texts.pt") if (out / "texts.pt").exists() else {"texts": None}
    if kept["texts"] != texts:
        kept = {"texts": texts, "keys": pair.read(texts, "practice")}
        torch.save(kept, out / "texts.pt")
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ask"]))
    for c in range(0, len(order), 64):
        some = [items[i] for i in order[c:c + 64]]
        m, (w, _) = pair.first.think(pair.R, [e["ask"] for e in some])
        for j, e in enumerate(some):
            e["m"], e["w"] = m[j].half().cpu(), w[j, :len(e["ask"]), :MIND].half().cpu()
    torch.save([{**e, **{k: where[e[k]] for k in ("start", "end", "other")}} for e in items], out / "questions.pt")
    print("done", flush=True)


def think(args, out):
    """The same questions, taken in behind the places that the first thought brings back from the text they start from."""
    import torch
    pair, kept = Pair(args), torch.load(out / "texts.pt")
    items = [x for x in torch.load(out / "questions.pt") if x.get("kind", 2) == 2]   # (turns.py's pile also holds questions that need no second turn)
    pair.first, t0, some_of = Want(pair.R.device, out / "first.pt"), time.time(), []
    keys = Kept(kept["keys"], kept["texts"], pair.first.spells)
    order = sorted(range(len(items)), key=lambda i: len(kept["keys"][items[i]["start"]]))
    for c in range(0, len(order), 16):
        some = [items[i] for i in order[c:c + 16]]
        asks, at = [e["ask"] for e in some], [e["start"] for e in some]
        one = pair.first.think(pair.R, asks)
        seen, back = zip(*[pair.places(pair.first, one, j, keys[i], args.share) for j, i in enumerate(at)])
        for s, e in zip(seen, some):
            e["came"] = any(set(x) <= set(s.tolist()) for x in e["via"])
        some_of += [e["came"] for e in some]
        seen = [np.union1d(np.arange(min(args.intro, len(kept["keys"][i]))), s) for i, s in zip(at, seen)]
        m, (w, _) = pair.first.made(*pair.behind([[b] for b in pair.bring([kept["texts"][i] for i in at], seen)], asks), asks)
        for j, e in enumerate(some):
            e["m"], e["w"], e["back"] = m[j].half().cpu(), w[j, :len(asks[j]), :MIND].half().cpu(), back[j]
        if c % 1600 == 0:
            print(f"{c + len(some)} second thoughts, {(time.time() - t0) / 60:.1f} minutes; the name that leads on is among what came back in {np.mean(some_of):.1%}", flush=True)
            if pair.R.device.type == "mps":
                torch.mps.empty_cache()
    torch.save(items, out / "questions-second.pt")
    print("done", flush=True)


def thoughts_of(some, spell, device):
    """What requests are made of, from the kept states of some practice questions (see gather and think): (ends, (pieces, which there are))."""
    import torch
    a, on = torch.zeros(len(some), 64, MIND + spell), torch.zeros(len(some), 64)
    for i, x in enumerate(some):
        a[i, :len(x["w"]), :MIND], on[i, FRAME:len(x["w"]) - FRAME] = x["w"].float(), 1
        if spell:
            a[i, :len(x["w"]), MIND] = torch.tensor(x["ask"], dtype=torch.float32)
    return torch.stack([x["m"] for x in some]).float().to(device), (a.to(device), on.to(device))


def ears(want, keys, many=1500):
    """How the sender's keys hear an error in a request: where they vary much, it counts much. Sets want.heed (for what is wanted) and want.hark (for the pieces)."""
    import torch
    dev = want.q.device
    a, b = (torch.cat([x[0] for x in z])[::5].float() for z in zip(*(want.keys(keys[i][None].float().to(dev)) for i in range(0, len(keys), max(1, len(keys) // many)))))
    for name, z in (("heed", a), ("hark", b)):
        power, axes = torch.linalg.eigh((z.T @ z / len(z)).cpu().double())
        setattr(want, name, (axes * power.clamp(min=power.max() * 1e-6).sqrt()).float().to(dev))


def written(args, out, items, kept, turn, want, device):
    """How well the words that go along with every request, as they are written, fit every text [questions, texts], as in turns.py: the question's, and in the second turn those of the places that came back."""
    import torch
    from types import SimpleNamespace
    from transformers import AutoTokenizer
    from library import Counted
    from vote import PROMPTS
    (a, b), q, s = PROMPTS["three"][1].split("{q}"), AutoTokenizer.from_pretrained(VOCABULARIES["Q"]), AutoTokenizer.from_pretrained(VOCABULARIES["S"])
    look_for = [q.decode(x["ask"])[len(a):-len(b)] for x in items]
    if "say" in items[0]:   # libraries.py: the sender knows neither the question nor the first text, only what is named
        look_for = [x["say"] for x in items]
    elif turn == 2:   # which places the first thought asked for: no model has to run for that, its states are kept
        first = {tuple(x["ask"]): x for x in torch.load(out / "questions.pt") if x.get("kind", 2) == 2}
        keys, there = Kept(kept["keys"], kept["texts"], want.spells), SimpleNamespace(R=SimpleNamespace(device=device))
        for i, x in enumerate(items):
            e = first[tuple(x["ask"])]
            w, ids = e["w"].float(), torch.tensor(e["ask"], dtype=torch.float32)[:, None]
            on = torch.zeros(len(w))
            on[FRAME:len(w) - FRAME] = 1
            thought = e["m"].float()[None].to(device), (torch.cat([w, ids], 1)[None].to(device), on[None].to(device))
            seen = np.union1d(np.arange(min(args.intro, len(kept["keys"][x["start"]]))), Pair.places(there, want, thought, 0, keys[x["start"]], args.share)[0])
            text = kept["texts"][x["start"]]
            look_for[i] += " " + excerpts(text, pieces(s, text)[1], seen)
    known = Counted(kept["texts"])(look_for).astype(np.float32)
    if args.known:   # and what a search model finds with the same words (libraries.py); together as they count for the watched questions
        from names import embedder
        from turns import worth
        f = out / f"known-{args.known}.pt"
        have = torch.load(f) if f.exists() else {}
        if isinstance(have, tuple):   # an older file: it does not say which words it was made of
            have = {"there": have[1]}
        if have.get("said") != look_for:   # the texts stay as they are, the words may have changed
            embed = embedder(args.known, device)
            have = {"said": look_for, "ask": embed(look_for, True).half(), "there": have["there"] if "there" in have else embed(kept["texts"]).half()}
            torch.save(have, f)
        meant = (have["ask"].float() @ have["there"].float().T).numpy()
        some, gold, but = range(min(args.watch, len(items))), *(np.array([x[k] for x in items[:args.watch]]) for k in ("end", "start"))
        a, b = worth(np.stack([meant[some], known[some]]), gold, but)
        print(f"the words that go along: {a:.1f} times what {args.known} says and {b:.3f} times what they count", flush=True)
        known = a * meant + b * known
    return known.astype(np.float32)


def symbols(args, want, thoughts, items, many=4000, rounds=30, seed=0):
    """A vocabulary for a request: what the thoughts of some practice questions say now, sorted into so many kinds (k-means, from the vocabulary so far if there is one), where an error counts as much as it
    changes a fit."""
    import torch
    dev, some = want.q.device, random.Random(seed).sample(items, min(many, len(items)))
    aim, say = [], []
    with torch.no_grad():
        for c in range(0, len(some), 64):
            m, (w, on) = thoughts(some[c:c + 64])
            v, count = w[..., :MIND] @ want.v, w[..., :MIND] @ want.g
            if want.spells:
                v, count = v + want.letters("b", w[..., MIND].long()), count + want.letters("h", w[..., MIND].long())
            aim.append(m @ want.q)
            u = v * torch.sigmoid(count)[..., None]
            if n := int(want.most):   # only what is ever said needs a symbol: the few pieces of each question that say most
                loud = (u @ want.hark).norm(dim=-1).masked_fill(on == 0, -1.0)
                on = on * (loud >= loud.topk(min(n, loud.shape[1]), 1).values[:, -1:])
            say.append(u[on > 0])

        def books(x, ear, levels, old):
            rest, out, g = x @ ear, [], torch.Generator().manual_seed(seed)
            near = lambda c: torch.cat([torch.cdist(z, c).argmin(1) for z in rest.split(8192)])
            for level in range(levels):
                c = rest[torch.randperm(len(rest), generator=g)[:args.symbols].to(dev)].clone() if old is None else old[level] @ ear
                for _ in range(rounds):
                    i = near(c)
                    n = torch.zeros(len(c), device=dev).index_add_(0, i, torch.ones(len(i), device=dev))
                    new = torch.zeros_like(c).index_add_(0, i, rest)
                    c = torch.where(n[:, None] > 0, new / n.clamp(min=1)[:, None], rest[torch.randint(len(rest), (len(c),), generator=g).to(dev)])
                out.append(c)
                rest = rest - c[near(c)]
            return torch.stack(out) @ torch.linalg.inv(ear.cpu().double()).float().to(dev)
        want.aims, want.signs = books(torch.cat(aim), want.heed, args.levels_aim, getattr(want, "aims", None)), books(torch.cat(say), want.hark, args.levels, getattr(want, "signs", None))


def learn(args, out, turn=2):
    """turn 1: from the question alone to the place that names what to look for next; turn 2: from the question behind that to the answer."""
    import torch
    import torch.nn.functional as F
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    kept, items, rng = torch.load(out / "texts.pt"), torch.load(out / ("questions.pt" if turn == 1 else "questions-second.pt")), random.Random(0)
    aim, goals = ("start", "via") if turn == 1 else ("end", "at")   # in which of its texts, and at which places
    items = [x for x in items if turn == 1 or x.get("kind", 2) == 2]
    watch, items = items[:args.watch], items[args.watch:]
    seen = {x[k] for x in watch for k in ("start", "end")}
    items = [x for x in items if x["end"] not in seen and x["start"] not in seen]   # nothing that is watched is learned from
    second = Want(dev, args.start or args.first)   # either turn begins with a request that asks for answers; the sender's keys stay
    points, second.intro = turn == 2 and not args.no_back, args.intro * (turn == 2)
    if points and not (args.start and hasattr(second, "back")):
        second.back = torch.tensor([0.0, 0.0, 0.0], device=dev)
    keys, spell = Kept(kept["keys"], kept["texts"], second.spells), int(second.spells)
    also_words = written(args, out, watch + items, kept, turn, Want(dev, out / "first.pt" if turn == 2 else args.first), dev) if args.counted else None   # what is written helps to find a text, too
    row, lures = {id(x): i for i, x in enumerate(watch + items)}, []
    if args.hard:   # texts that share words with a question and are not the right ones
        for i, x in enumerate(watch + items):
            some = np.argpartition(-also_words[i], 4 * args.hard + 2)[:4 * args.hard + 2]
            lures.append([int(t) for t in some if t not in (x["start"], x["end"])])
    wide, small = [second.q, second.v, second.g] + ([second.b, second.h] if spell else []), [second.warm, second.loud] + ([second.back] if points else [])
    if args.counted:
        second.counts = torch.tensor(-1.0, device=dev)   # how much (its logarithm)
        small.append(second.counts)
    torch.manual_seed(0)
    print(len(items), "questions to learn from,", len(watch), "to watch", flush=True)

    thoughts = lambda some: thoughts_of(some, spell, dev)

    def before(some):
        """What they point back at."""
        return tuple(torch.stack([x["back"][i] for x in some]).to(dev) for i in (0, 1)) if points else None

    if args.symbols or args.most:   # only the few pieces that say most are said; or a language of their own: these and what is wanted, each as a symbol of a small vocabulary
        with torch.no_grad():
            ears(second, keys)
        second.most = torch.tensor(args.most)
        if args.symbols:
            symbols(args, second, thoughts, items)
            wide += [second.aims, second.signs]
    for x in wide + small:
        x.requires_grad_()

    def shelf(at):
        some = [keys[i].float() for i in at]
        w = max(map(len, some))
        w += -w % 64
        k, there = torch.zeros(len(at), w, WIDE + spell), torch.zeros(len(at), w, dtype=torch.bool)
        for j, x in enumerate(some):
            k[j, :len(x)], there[j, :len(x)] = x, True
        k, there = k.to(dev), there.to(dev)
        with torch.no_grad():
            return *second.keys(k, there), there

    shown = list(dict.fromkeys([x[k] for x in watch for k in ("start", "end", "other")] + [i for some in lures[:len(watch)] for i in some]))
    if args.counted:   # begins with what the words are worth beside the thought as it is now
        from turns import worth
        with torch.no_grad():
            made, at = second.shelf([keys[i] for i in shown], dev), {i: j for j, i in enumerate(shown)}
            fits = torch.cat([second.fits(*thoughts(watch[c:c + 50]), made, before(watch[c:c + 50])) for c in range(0, len(watch), 50)]).cpu().numpy()
            a, b = worth(np.stack([fits, also_words[:len(watch)][:, shown]]), np.array([at[x[aim]] for x in watch]), np.array([at[x["start"]] for x in watch]) if turn == 2 else None)
            second.counts.fill_(math.log(max(b, 1e-3) / max(a, 1e-3)))
        del made

    def look():
        """How often the text it should find is the best one, among all texts of the watched questions (in the second turn but the one that was found first)."""
        texts = shown
        at, first, got = {i: j for j, i in enumerate(texts)}, Want(dev, args.first), {}
        with torch.no_grad():
            made = second.shelf([keys[i] for i in texts], dev)
            for name, want in (("before it learned", first), ("now", second)):
                fits = torch.cat([want.fits(*thoughts(watch[c:c + 50]), made, before(watch[c:c + 50]) if want is second else None) for c in range(0, len(watch), 50)])
                if args.counted:
                    fits = fits + second.counts.exp() * torch.tensor(also_words[:len(watch)][:, texts], device=dev)
                rows = torch.arange(len(watch), device=dev)
                if turn == 2:
                    fits[rows, torch.tensor([at[x["start"]] for x in watch], device=dev)] = -torch.inf
                place = (fits > fits[rows, torch.tensor([at[x[aim]] for x in watch], device=dev)][:, None]).sum(1)
                got[name] = f"{100 * (place < 1).float().mean():.1f} / {100 * (place < 3).float().mean():.1f}%"
        return f"the {'text to start from' if turn == 1 else 'text with the answer'} first / among three of {len(texts)}: " + ", ".join(f"{a} {b}" for a, b in got.items())
    print("before:", look(), flush=True)
    opt = torch.optim.AdamW([{"params": wide, "weight_decay": 0.01}, {"params": small, "weight_decay": 0.0, "lr": 20 * args.lr}], lr=args.lr)   # a few single numbers may move faster
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    mean, t0 = None, time.time()
    for step in range(1, args.steps + 1):
        some = rng.sample(items, 64)
        (m, (w, on)), also = thoughts(some), before(some)
        m, w, parts = F.dropout(m, args.drop), torch.cat([F.dropout(w[..., :MIND], args.drop / 2), w[..., MIND:]], -1), []

        def against(at, turns):
            """How well the places of one text per question fit the questions: each its own, or (by so many turns) the next one's."""
            (a, b, there), out = shelf(at), []
            for r in turns:
                out.append(second.score(m, (a.roll(-r, 0), b.roll(-r, 0)), there=there.roll(-r, 0), words=(w, on), also=also))
                if args.counted:
                    out[-1] = out[-1] + second.counts.exp() * torch.tensor([also_words[row[id(x)], t] for x, t in zip(some, at[r:] + at[:r])], device=dev)[:, None]
            return out
        for kind in (aim, *({"end", "start"} - {aim}), "other"):   # the text it should find, the one of the other turn, one that only looks right; and those of the next questions
            turns = range(int(turn == 2 and kind == "start"), args.among)   # (the second turn does not look again at the text it has: its own words fit that best)
            more = against([x[kind] for x in some], turns)
            if args.crowd:   # the texts of other questions stand for a whole library: each counts as many times as it takes to be one
                more = [p + math.log(args.crowd / (3 * (args.among - 1))) * (r > 0) for r, p in zip(turns, more)]
            parts += more
        for _ in range(args.hard):
            at = [rng.choice(lures[row[id(x)]]) for x in some]
            parts += against(at, (0,))
            if args.crowd:   # and so do those that the words wrongly like: a few are drawn from all of them. Without this it looks as if the words were mostly wrong, and they count for less and less
                parts[-1] = parts[-1] + torch.tensor([math.log(len(lures[row[id(x)]]) / args.hard) for x in some], device=dev)[:, None]
        logp = torch.cat(parts, 1).log_softmax(-1)
        many = max(1, *(len(x[goals]) for x in some))
        goal = torch.zeros(len(some), many, parts[0].shape[1])
        for i, x in enumerate(some):
            for j, places in enumerate(x[goals]):
                goal[i, j, places] = 1 / len(places)
        goal = goal.to(dev)
        loss = -(goal * logp[:, None, :goal.shape[2]].clamp(min=-50)).sum(-1).masked_fill(goal.sum(-1) == 0, -torch.inf).logsumexp(1).mean()
        if args.symbols:   # different thoughts should use different symbols
            loss, apart = loss + args.settle * second.dull, [x.item() for x in second.off] if step % args.look == 0 else None
            spoken = f"{len(second.spoken[1][second.spoken[2]].unique())} different symbols among the {int(second.spoken[2].sum())} that {len(some)} thoughts say"
            second.heat = max(0.1, 0.5 * (1 - step / args.steps))   # at first a symbol stands for many thoughts around it, in the end for itself
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        mean = loss.detach() if mean is None else 0.98 * mean + 0.02 * loss.detach()
        if step % 25 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % args.look == 0 or step == args.steps:
            print(f"step {step}: loss {mean.item():.3f}; {look()}; {(time.time() - t0) / step * 1000:.0f} ms per step" + (f"; the words count {second.counts.exp().item():.2f}" if args.counted else "")
                  + (f"; rounding loses {' and '.join(f'{x:.0%}' for x in apart)}; {spoken}" if args.symbols and apart else ""), flush=True)
            second.save(out / (args.save or ("first.pt" if turn == 1 else "want.pt")))
    print("done", flush=True)


def learn_first(args, out):
    learn(args, out, 1)


def chosen(pair, many):
    """The test: so many two-step questions, and all texts that belong to them."""
    short = lambda t: len(pieces(pair.m.S.tok, t)[0]) <= LONGEST
    pool = json.load(open("data/hotpot/steps-dev.json"))
    items = [e for e in random.Random(62).sample(pool, len(pool)) if short(e["texts"][e["start"]]) and short(e["texts"][e["end"]]) and len(pair.ask(e["q"])) <= 64][:many]
    return items, list(dict.fromkeys(t for e in items for t in e["texts"].values() if short(t)))


def test(args, out):
    import torch
    from glance import Closer
    from library import bm25, close
    from vote import write
    pair = Pair(args)
    pair.first, second, R, key = Want(pair.R.device, out / "first.pt"), Want(pair.R.device, out / "want.pt"), pair.R, args.memory.split(":")[1]
    items, texts = chosen(pair, args.test_questions)
    where, qs = {t: i for i, t in enumerate(texts)}, [e["q"] for e in items]
    start, end = (np.array([where[e["texts"][e[k]]] for e in items]) for k in ("start", "end"))
    print(len(items), "questions,", len(texts), "texts in the library", flush=True)
    kept = torch.load(out / "library.pt") if (out / "library.pt").exists() else {"texts": None}
    if kept["texts"] != texts:
        kept = {"texts": texts, "keys": pair.read(texts, "library")}
        torch.save(kept, out / "library.pt")
    keys, asks, rows = Kept(kept["keys"], texts, pair.first.spells), [pair.ask(q) for q in qs], np.arange(len(items))
    free = torch.mps.empty_cache if R.device.type == "mps" else (lambda: None)

    # the first thought past the library, then a second one behind the places that came back from each of the best texts
    straight_on = Want(R.device, args.first)

    with torch.no_grad():
        alone = together([home(pair.first.think(R, asks[c:c + 8])) for c in range(0, len(asks), 8)])
        one, straight = past(pair.first, keys, alone), past(straight_on, keys, alone)
        firsts, found = np.argsort(-one, axis=1, kind="stable")[:, :args.beam], {}
        for b in range(args.beam):
            thoughts, backs = [], []
            for c in range(0, len(items), 8):
                at, some = firsts[c:c + 8, b], asks[c:c + 8]
                thought = pair.first.think(R, some)
                seen, back = zip(*[pair.places(pair.first, thought, j, keys[i], args.share) for j, i in enumerate(at)])
                thoughts.append(home(second.made(*pair.behind([[b] for b in pair.bring([texts[i] for i in at], seen)], some), some)))
                backs += back
                free()
            found[b] = past(second, keys, together(thoughts), tuple(torch.stack(x) for x in zip(*backs)))
            found[b][rows, firsts[:, b]] = -np.inf
    sure = lambda x: x - np.logaddexp.reduce(x, 1, keepdims=True)
    along = np.stack([sure(one)[rows, firsts[:, b]][:, None] + sure(found[b]) for b in range(args.beam)])   # how likely the way over each of the first texts is
    ways = {"one thought, straight for the answer": straight, "the first thought": one, "two thoughts": found[0], f"two thoughts, over the best {args.beam} first texts": along.max(0)}

    # the same with text: the question, then the question with the text that was found first
    for name in args.rivals.split(","):
        f = bm25 if name == "BM25" else lambda q, t, name=name: close(name, q, t, "cpu", longest=250)[0]
        s = f(qs, texts)
        top = s.argmax(1)
        more = f([f"{q} {texts[i]}" for q, i in zip(qs, top)], texts)
        # or with nothing but the best sentence of the first text, by the same method
        lines_ = [[texts[i][a:b].strip() for a, b in sentences(texts[i])] for i in top]
        flat, at = [x for some in lines_ for x in some], np.cumsum([0] + [len(some) for some in lines_])
        fit = f(qs, flat)
        keen = f([f"{q} {some[int(fit[i, at[i]:at[i + 1]].argmax())]}" for i, (q, some) in enumerate(zip(qs, lines_))], texts)
        more[rows, top] = keen[rows, top] = -np.inf
        ways |= {f"{name}, one step": s, f"{name}, two steps": more, f"{name}, two steps, best sentence": keen}
    res = {"questions": len(items), "texts": len(texts), "finds": {}, "right": {}}
    for name, s in ways.items():
        rank = lambda gold: (s > s[rows, gold][:, None]).sum(1)
        res["finds"][name] = {"the first text first": float((rank(start) < 1).mean()), "the text with the answer first": float((rank(end) < 1).mean()), "among three": float((rank(end) < 3).mean()), "among ten": float((rank(end) < 10).mean())}
        print(f"  {name}: " + ", ".join(f"{a} {100 * b:.1f}%" for a, b in res["finds"][name].items()), flush=True)
    np.savez_compressed(out / "scores.npz", start=start, end=end, firsts=firsts, **{k: v for k, v in ways.items()})

    (out / "results.json").write_text(json.dumps(res, indent=1))
    if args.search_only:
        print("done", flush=True)
        return
    # the answers: from the places that the last thought asked for in the text it found, or from the text that a rival found
    direct = Want(R.device, args.first)
    talk, lines, trace = Closer(pair.m, pair.line, args.heads, pair.head, 0, pair.line.B.shape[0], want=args.first), [], {}
    title = {t: name for e in items for name, t in e["texts"].items()}

    def signals(part, at, over):
        """What the reader has in front of it: for question i the places that come back from text at[i], asked for by the second thought behind text over[i] (over None: by a thought that goes
        straight for the answer)."""
        arrived, tops = [], []
        for i in part:
            thought = pair.first.think(R, [asks[i]])
            top, back = pair.places(direct if over is None else pair.first, thought, 0, keys[at[i] if over is None else over[i]], args.last if over is None else args.share)
            trace[i] = {} if over is None else {"first text": title[texts[over[i]]], "first places": top.tolist()}
            if over is not None:
                also = tuple(x[None].to(R.device) for x in back)
                top, _ = pair.places(second, second.made(*pair.behind([pair.bring([texts[over[i]]], [top])], [asks[i]]), [asks[i]]), 0, keys[at[i]], args.last, also)
            arrived.append(talk.arrive(pair.code.flat(pair.m.translate(pair.m.states(texts[at[i]]))), [top])[1])
            tops.append(top)
            trace[i] |= {"places": top.tolist()}
        return talk.only(talk.stand(arrived), tops)
    over, last = np.unravel_index(along.transpose(1, 0, 2).reshape(len(items), -1).argmax(1), (args.beam, len(texts)))
    wide = f"two thoughts, over the best {args.beam} first texts"
    answers = {"nothing": (None, None), "one thought": (straight.argmax(1), None), "two thoughts": (found[0].argmax(1), firsts[:, 0]), wide: (last, firsts[rows, over]), "the right text given, second thought": (end, start)}
    answers |= {f"{name}, signal and words": answers[name] for name in ("one thought", "two thoughts", wide, "the right text given, second thought")} | {"the right text given, read": (end, "text")}
    for name in args.rivals.split(","):
        answers |= {f"{name}, one step, read": (ways[f"{name}, one step"].argmax(1), "text"), f"{name}, two steps, read": (ways[f"{name}, two steps"].argmax(1), "text"),
                    f"{name}, two steps, best sentence, read": (ways[f"{name}, two steps, best sentence"].argmax(1), "text")}
    covers = lambda t: pieces(pair.m.S.tok, t)[1]
    for name, (at, how) in answers.items():
        said = []
        trace.clear()
        with torch.no_grad():
            for c in range(0, len(items), 16):
                part = range(c, min(c + 16, len(items)))
                read = lambda some: pair.reader.read(some, [pair.head] * len(part))
                views = [signals(part, at, how) if at is not None and not isinstance(how, str) else read([NOTHING if at is None else texts[at[i]] for i in part])]
                if name.endswith("signal and words"):   # the words that stand at these places, as a second view: one answer from both, letter by letter
                    views.append(read([excerpts(texts[at[i]], covers(texts[at[i]]), trace[i]["places"]) for i in part]))
                said += write([{"q": qs[i], "gold": [items[i]["a"]], "rule": "product" if len(views) > 1 else "solo", "team": [(pair.reader, (key, v, i)) for v in range(len(views))]} for i in part],
                              {(key, v, i): x for v, some in enumerate(views) for i, x in zip(part, some)}, {}, 80, 400)
                free()
        right = [bool(grade(j["said"], j["gold"])[0]) for j in said]
        lines += [{"way": name, "id": e["id"], "q": e["q"], "a": e["a"], "said": j["said"], "right": r, "found": at is not None and bool(at[i] == end[i]),
                   "text": None if at is None else title[texts[at[i]]], "should be": e["end"], **trace.get(i, {})} for i, (e, j, r) in enumerate(zip(items, said, right))]
        res["right"][name] = float(np.mean(right))
        print(f"  {name}: {100 * np.mean(right):.1f}% right", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))
        (out / "answers.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--gather", action="store_true")
    p.add_argument("--learn-first", action="store_true")
    p.add_argument("--think", action="store_true")
    p.add_argument("--learn", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--line", default="fixed:1024", help="what comes back crosses this line, with so many tracks per place (fixed: the memory's strongest components, as they are)")
    p.add_argument("--first", default="runs/want-library-2/want.pt", help="a request for questions of one step, to begin from; its keys serve both turns")
    p.add_argument("--heads", default="runs/glance/heads.json:5")
    p.add_argument("--questions", type=int, default=6000, help="with --gather: so many practice questions, three texts each")
    p.add_argument("--share", type=float, default=SHARE, help="so much of the first text comes back before the second thought")
    p.add_argument("--last", type=float, default=0.3, help="with --test: so much of the last text comes back for the answer")
    p.add_argument("--intro", type=int, default=0, help="with --think and --learn: so many places from the beginning of the first text come back as well (turns.py)")
    p.add_argument("--watch", type=int, default=400)
    p.add_argument("--start", default="", help="with --learn: a request to go on from, instead of --first")
    p.add_argument("--counted", action="store_true", help="with --learn: the words that go along with a request, as they are written, count, too (as in turns.py): the thought learns what they do not say")
    p.add_argument("--known", default="", help="with --counted: a search model that looks for the same words, too (bge)")
    p.add_argument("--crowd", type=int, default=0, help="with --learn: the other questions' texts count as if they were a library of so many (0: each once, as in all runs before 26 December)")
    p.add_argument("--hard", type=int, default=0, help="with --counted: so many more texts compete for every question, which share words with it and are wrong")
    p.add_argument("--symbols", type=int, default=0, help="with --learn: the request is said in a language of the models' own, with so many symbols (0: in vectors)")
    p.add_argument("--most", type=int, default=0, help="with --learn: only so many pieces of a question are said, those that say most (0: all)")
    p.add_argument("--levels", type=int, default=1, help="with --symbols: so many symbols for each of them")
    p.add_argument("--levels-aim", type=int, default=2, help="with --symbols: and so many for what is wanted")
    p.add_argument("--settle", type=float, default=0.5, help="with --symbols: how much it counts that different symbols are used")
    p.add_argument("--save", default="", help="with --learn: the file for what was learned (want.pt, or first.pt for the first turn)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--look", type=int, default=500)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--drop", type=float, default=0.5)
    p.add_argument("--among", type=int, default=8, help="with --learn: the texts of so many questions compete")
    p.add_argument("--test-questions", type=int, default=300)
    p.add_argument("--beam", type=int, default=3, help="with --test: so many first texts are followed up")
    p.add_argument("--no-back", action="store_true", help="with --learn: the second thought does not point back at what the first one brought")
    p.add_argument("--rivals", default="BM25,ColBERT small")
    p.add_argument("--search-only", action="store_true", help="with --test: which texts are found, no answers")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cpu:
        import run
        import torch
        run.pick_device = lambda: torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("gather", "learn_first", "think", "learn", "test"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
