"""First a glance, then a closer look: the reader shows with its own attention where it wants more detail, and only that is sent.

Over the learned line (protocol.py, own.py) every piece of a text gets the same number of tracks, and the sender talks without knowing what will matter. Here the two
models exchange signals in both directions, without a word:
  1. a glance       the sender sends every piece on a few tracks (--sketch)
  2. asking back    the reader takes in the question over this blurred memory; the places in the text where its attention rests are its request, a few bytes. Or, with --thought,
                    the question itself goes to the sender: the 64 numbers each of these heads searches with. The sender holds them against its own sharp memory
  3. a closer look  for these places only, the sender sends the other tracks (the first ones are there already), and the reader answers

Compared with the same number of closer looks
  lot       at places drawn by lot
  surprise  at the pieces the sender itself found hardest to guess while reading (people, too, take longer over such words); nobody has to ask back
  blur      at the places that lose most on the few tracks; nobody has to ask back
  told      at the answer itself and what stands around it: not a way to do it, but the most that asking back could bring
  focus     nothing more is sent: the reader only stops looking at the places it did not ask for. Is it the details that help, or only the pointing?
  alone     the closer looks without the blurred rest around them
with the same number of tracks spread evenly over all pieces, and with the strongest rival: text. If the reader can point at places, the sender may just as well send
the words that stand there ("words": the reader reads them behind the blurred memory; "words only": without it). And with what anyone would build today: an ordinary search
model picks the sentence that fits the question best, and the reader reads it as text ("MiniLM:1": the best one, "MiniLM:2": the best two; "BM25:1" by words). To compare finder with
finder: "sentence:1" is the sentence that holds most of the reader's own request; and text with signal: "signal sentence:1", "signal MiniLM:1" send the same sentences as signals.

Signals and words can also go together, the words cost next to nothing: "with words" (the reader has the closer looks, then the words that stand there as an excerpt, in one view), or
"vote with words" (it has them in two separate views and writes one answer from both, letter by letter, vote.py's rule "product").

    python3 -I glance.py --out runs/glance --rules     # which of the reader's attention heads point at the answer (paragraphs from SQuAD's training half)
    python3 -I glance.py --out runs/glance             # the test: 404 questions

With --want the request is learned (want.py) instead of borrowed from the reader's attention heads. Then a question can also ask for as many places as it takes to be, say, 90% sure
("sure:90"), instead of a fixed share.

With --sketch 0 there is no glance: the reader takes in the question with nothing in front of it, its thought is held against the sender's memory, and only the places that fit come back.
Attention from one model into the memory of another.
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from own import turned
from real import grade, load, pieces, spread
from sound import Code

WORD = re.compile(r"\S+")
SEARCHERS = ("BM25", "MiniLM", "bge", "ColBERT", "ColBERT small")   # library.py's
SENTENCE = re.compile(r"(?<=[.!?])[\"'”’)\]]*(?:\[\d+\])*\s+(?=[\"'“‘(\[]?[A-Z0-9])")   # where a sentence ends and the next one begins
AROUND = {"alone": (0, 0), "one around": (1, 1), "three behind": (1, 3)}   # what comes along with a place: so many before it, so many behind it


def looks(R, place, asks, H, sharp=None, blind=False, keep=None):
    """How the reader's attention lies on the places of a memory while it takes in each question: [questions, layers, heads, pieces of the question, places], and its last states.
    sharp: a Place behind the full memory of the same text. The question then goes to the sender as a thought (what each head searches with), and is held against that memory;
    blind: and the reader has seen nothing of the text while it takes in the question. keep: {depth: }, filled with its states there at each question's last piece."""
    import torch
    model, n, Q = R.model.model, place.shelf.lens[place.row], len(asks)
    mem = place.shelf.kv[:, :, place.row, :, :n]
    w = max(map(len, asks))
    w += -w % 16
    x = model.embed_tokens(torch.tensor([a + [R.eos] * (w - len(a)) for a in asks], device=R.device))
    cos, sin = (z[:, None] for z in model.rotary_emb(x, torch.arange(n, n + w, device=R.device)[None]))
    later, out = torch.ones(w, w, dtype=torch.bool, device=R.device).triu(1), []
    for l, layer in enumerate(model.layers):
        if keep is not None and l in keep:
            keep[l] = x[torch.arange(Q, device=R.device), torch.tensor([len(r) - 1 for r in asks], device=R.device)]
        a, h = layer.self_attn, layer.input_layernorm(x)
        q, k, v = (f(h).view(Q, w, -1, a.head_dim).transpose(1, 2) for f in (a.q_proj, a.k_proj, a.v_proj))
        q, k = turned(q, cos, sin), turned(k, cos, sin)
        k, v = (torch.cat([old[None].expand(Q, -1, -1, -1), new], 2).repeat_interleave(a.num_key_value_groups, 1) for old, new in zip(mem[l], (k, v)))
        s = q @ k.transpose(-1, -2) * a.head_dim ** -0.5
        s[..., n:] = s[..., n:].masked_fill(later, -torch.inf)
        if blind:
            s[..., H:n] = -torch.inf
        s = s.softmax(-1)
        if sharp is None:
            out.append(s[..., H:n])
        else:
            there = sharp.shelf.kv[l, 0, sharp.row, :, H:n].repeat_interleave(a.num_key_value_groups, 0)
            out.append((q @ there.transpose(-1, -2) * a.head_dim ** -0.5).softmax(-1))
        x = x + a.o_proj((s @ v).transpose(1, 2).reshape(Q, w, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return torch.stack(out, 1), model.norm(x)


def widen(score, around):
    """A place counts as much as the best place that brings it along."""
    before, behind = AROUND[around]
    s = np.pad(score, (behind, before), constant_values=-np.inf)
    return np.stack([s[i:i + len(score)] for i in range(before + behind + 1)]).max(0) if before + behind else score


def best(score, k):
    return np.argsort(-score, kind="stable")[:k]


def enough(p, sure, around):
    """As many places as it takes to be this sure, and those that come along with them. p: a request as probabilities."""
    order = np.argsort(-p, kind="stable")
    on = np.zeros(len(p))
    on[order[:np.searchsorted(np.cumsum(p[order]) / p.sum(), sure) + 1]] = 1
    return np.flatnonzero(widen(on, around) > 0)


class Closer:
    """A text sent as a glance (a few tracks for every piece), and closer looks at it: all tracks for the places that a question asks for. db: noise on the line, in every
    message that many decibels below its own signal. exact: the closer look brings all 6,144 numbers."""

    def __init__(self, m, line, heads, head, sketch, closer, around="three behind", db=None, thought=False, want=None):
        """heads: a file of --rules and how many of its heads to follow (path:5). thought: the question goes to the sender, not the places. want: a learned request (want.py)."""
        path, n = heads.split(":")
        self.thought, self.want, self.exact = thought or bool(want) or not sketch, None, False   # exact: a closer look brings all 6,144 numbers
        self.m, self.R, self.line, self.head, self.sketch, self.closer, self.around, self.db = m, m.reader.R, line, head, sketch, closer, around, db
        self.heads = [(l, h) for l, h, _ in json.loads(Path(path).read_text())[:int(n)]]
        self.H = len(self.R.bos + self.R.ids(head))
        if want:
            from want import Want
            self.want, self.plain = Want(self.R.device, want), type(line)(line.code, 1024)   # its practice held questions against memories of 1,024 components

    def cost(self, ask):
        """How many numbers a question's request is on the line (where the places are named, next to nothing)."""
        return self.want.cost(ask) if self.want else 64 * len(self.heads) * self.thought

    def stand(self, flats):
        """One Place behind each of these memories [pieces, 6144]."""
        self.m.known = {(("line", i), 0): self.line.split(f) for i, f in enumerate(flats)}
        return self.m.read([[("line", i)] for i in range(len(flats))], self.head)

    def arrive(self, flat, tops=(), seed=0, exact=False):
        """The memories as they arrive: the glance alone, then for every list of places the glance with a closer look there."""
        import torch
        t, p = self.line.send(flat, self.closer), self.line.power[:self.closer]
        noise = None if self.db is None else torch.randn(*t.shape, generator=torch.Generator().manual_seed(seed)).to(t.device)
        few = (torch.arange(self.closer, device=t.device) < self.sketch).float().expand(len(t), -1)

        def heard(on):
            if noise is None:
                return t * on
            level = (t.pow(2) * on).sum() / on.sum().clamp(min=1) / 10 ** (self.db / 10)
            return (t + level.sqrt() * noise) * p / (p + level) * on
        glance = heard(few)
        out = [self.line.hear(glance[:, :self.sketch], len(flat))]
        for top in tops:
            at = torch.zeros(len(t), 1, device=t.device)
            if len(top):
                at[torch.tensor(np.array(top), device=t.device)] = 1
            out.append(torch.where(at > 0, flat, out[0]) if exact else self.line.hear(glance + heard(at * (1 - few)), len(flat)))
        return out

    def request(self, place, asks, flat):
        """What the reader asks for: per question a share for every place, from where its pointing heads rest at the question's last piece. flat: the sender's sharp memory."""
        import torch
        kept = None
        if self.want and self.want.free:
            return list(self.want.alone(self.R, asks, self.line.code, flat).cpu().numpy())
        if self.want:
            from want import DEPTHS, components, states
            kept = dict.fromkeys(DEPTHS)
            flat = self.plain.through(flat, 1024)
        a, _ = looks(self.R, place, asks, self.H, self.stand([flat])[0] if self.thought else None, not self.sketch, kept)
        x = torch.stack([a[:, l, h] for l, h in self.heads], 1)                 # [questions, heads, pieces, places]
        x = torch.stack([x[i, :, len(r) - 1] for i, r in enumerate(asks)])
        x = (x / (x.sum(-1, keepdim=True) + 1e-9)).mean(1)
        if self.want:
            x = self.want(states(kept), components(self.line.code, flat)[None], (x + 1e-6).log()).exp()
        return list(x.cpu().numpy())

    def __call__(self, flat, asks, share, seed=0, sure=0):
        """The whole exchange about one text: a Place per question. sure: ask for as many places as it takes to be this sure, instead of a share of them."""
        glance, = self.stand(self.arrive(flat, seed=seed))
        k, wants = math.ceil(share * len(flat)), self.request(glance, asks, flat)
        tops = [enough(s, sure, self.around) if sure else best(widen(s, self.around), k) for s in wants]
        places, self.tops = self.stand(self.arrive(flat, tops, seed, self.exact)[1:]), tops
        return places if self.sketch else self.only(places, tops)

    def only(self, places, tops):
        """Hides from the reader all places of the text but these."""
        import torch
        for x, top in zip(places, tops):
            n = x.shelf.lens[x.row] - self.H
            x.shelf.hide[x.row, 0, 0, self.H:self.H + n] = ~torch.isin(torch.arange(n, device=self.R.device), torch.tensor(np.array(top), device=self.R.device))
        return places


def spots(text, answers, covers):
    """The places of every occurrence of an accepted answer in the text."""
    out = []
    for a in dict.fromkeys(answers):
        at = text.find(a)
        while a and at >= 0:
            out.append([i for i, (s, e) in enumerate(covers) if s < at + len(a) + 1 and e > at + 1])
            at = text.find(a, at + 1)
    return [x for x in out if x]


def excerpts(text, covers, top):
    """The words at these places, as they stand in the text."""
    on, parts = np.zeros(len(text) + 2, bool), []
    for i in top:
        on[max(0, covers[i][0] - 1):covers[i][1] - 1] = True
    for w in WORD.finditer(text):   # whole words
        if on[w.start():w.end()].any():
            if parts and parts[-1][1] == w.start() - 1:
                parts[-1][1] = w.end()
            else:
                parts.append([w.start(), w.end()])
    return " ... ".join(text[a:b] for a, b in parts)


def sentences(text):
    """[(from, to)]"""
    cuts = [0] + [m.end() for m in SENTENCE.finditer(text)] + [len(text)]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if text[a:b].strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--line", default="runs/own-plain/line.pt", help="a trained line; fixed: the memory's strongest components, as they are")
    p.add_argument("--sketch", type=int, default=64, help="tracks of the glance; 0: no glance, nothing but the places asked for")
    p.add_argument("--closer", type=int, default=256)
    p.add_argument("--rules", action="store_true", help="find the heads that point at the answer, then stop")
    p.add_argument("--heads", default="runs/glance/heads.json:5", help="the reader's heads to follow, and how many of them")
    p.add_argument("--thought", action="store_true", help="the reader sends its question as a thought, the sender finds the places")
    p.add_argument("--want", default="", help="a learned request (want.py), instead of the heads' own")
    p.add_argument("--around", default="three behind", choices=AROUND, help="what comes along with a place the reader asks for")
    p.add_argument("--practice", action="store_true", help="paragraphs from SQuAD's training half, to choose such things")
    p.add_argument("--even", default="64,80,96,128,256", help="tracks for all pieces alike")
    p.add_argument("--ways", default="asked:5,asked:10,asked:20,asked:30,twice:10,twice:20,exact:5,exact:10,exact:20,lot:10,lot:20,surprise:10,surprise:20,blur:10,blur:20,told:10,words:5,words:10,words:20,"
                   "words only:5,words only:10,words only:20", help="way:percent of the places (exact: all 6,144 numbers for the places asked for; sure: how sure of having asked for the answer)")
    p.add_argument("--db", type=float, default=None, help="noise on the line, this many decibels below the signal")
    p.add_argument("--test", type=int, default=96)
    p.add_argument("--time", action="store_true", help="how long each part of the exchange takes, then stop")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    if args.cpu:
        import run
        run.pick_device = lambda: torch.device("cpu")
    from protocol import Line
    from vote import PROMPTS, Reader, memories, patch, write
    patch()
    torch.manual_seed(1)
    torch.set_grad_enabled(False)
    out, key = Path(args.out), args.memory.split(":")[1]
    out.mkdir(parents=True, exist_ok=True)
    reader = Reader(key, torch.float32, "three")
    m, = memories(args.memory, {key: reader}).values()
    R, code = reader.R, Code(m, [], Path(f"runs/sound-code-{key}.pt"))
    line, head = Line(code, args.closer, None if args.line == "fixed" else args.line), PROMPTS["one"][0]
    H = len(R.bos + R.ids(head))
    asks_of = lambda e: [R.ids(reader.ask.format(q=q)) for _, q, _ in e["qs"]]

    if args.rules:
        some = spread(load("train", 3, 1000), 160, 4, random.Random(12))
        found, first = [], True
        for e in some:
            covers, asks = pieces(m.S.tok, e["text"])[1], asks_of(e)
            flat = code.flat(m.translate(m.states(e["text"])))
            behind = []
            for f in (line.through(flat, args.sketch), flat):
                m.known = {(("line", 0), 0): line.split(f)}
                behind += m.read([[("line", 0)]], head)
            for name, (place, *more) in (("blurred", behind[:1]), ("sharp", behind[1:]), ("thought", behind), ("blind thought", behind + [True])):
                a, h = looks(R, place, asks, H, *more)
                if first:   # the same states as in the reader that answers?
                    w = max(map(len, asks))
                    h_, *_ = reader.go(place.shelf, [0] * len(asks), asks, w + -w % 32)
                    print(f"last states differ by {max((h[i, len(x) - 1] - h_[i, len(x) - 1]).abs().max().item() for i, x in enumerate(asks)):.1e}", flush=True)
                    first = False
                for i, (x, (_, _, gold)) in enumerate(zip(asks, e["qs"])):
                    at = spots(e["text"], gold, covers)
                    if at:
                        found.append((name, e["title"], at, a[i, :, :, len(x) - 1].flatten(0, 1).cpu().numpy(), a[i, :, :, :len(x)].mean(2).flatten(0, 1).cpu().numpy()))
        titles = sorted({f[1] for f in found})
        half = set(titles[::2])
        L, A = a.shape[1:3]
        for name in ("blurred", "sharp", "thought", "blind thought"):
            learn, check = ([f for f in found if f[0] == name and (f[1] in half) == b] for b in (True, False))
            # how much of its attention on the text each head gives the answer, at the last piece of the question ("Answer:")
            mass = np.mean([np.stack([x[:, s].sum(1) for s in at]).max(0) / (x.sum(1) + 1e-9) for _, _, at, x, _ in learn], 0)
            ranked = np.argsort(-mass)
            if name in ("blurred", "thought", "blind thought"):
                (out / f"heads{'' if name == 'blurred' else '-' + name.replace(' ', '-')}.json").write_text(json.dumps([[int(b) // A, int(b) % A, round(float(mass[b]), 3)] for b in ranked[:40]]))
            print(name, len(learn), "questions to choose from; the heads that point at the answer most:", [(int(b) // A, int(b) % A, round(float(mass[b]), 2)) for b in ranked[:12]], flush=True)
            by = {"end, all heads": lambda x, y: x.mean(0), "whole question, all heads": lambda x, y: y.mean(0), "end, strongest head": lambda x, y: x.max(0)}
            for k in (1, 3, 5, 10, 20, 40):
                by[f"end, the best {k}"] = lambda x, y, k=k: (x[ranked[:k]] / (x[ranked[:k]].sum(1, keepdims=True) + 1e-9)).mean(0)
            for rule, f in by.items():
                line_ = []
                for around in AROUND:
                    for share in (0.05, 0.1, 0.2):
                        hit = []
                        for _, _, at, x, y in check:
                            s = widen(f(x, y), around)
                            top = set(np.argsort(-s, kind="stable")[:math.ceil(share * len(s))].tolist())
                            hit.append(max(len(top & set(v)) / len(v) for v in at))
                        line_.append(f"{100 * np.mean(hit):.0f}")
                print(f"  {rule}: of the answer's places among the 5 / 10 / 20% looked at: " + ", ".join(f"{a} {' / '.join(line_[3 * i:3 * i + 3])}" for i, a in enumerate(AROUND)), flush=True)
        return

    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    test, rows, t0 = spread(load("train" if args.practice else "dev", 3, 1000), args.test, 5, random.Random(13 if args.practice else 6)), [], time.time()
    talk = Closer(m, line, args.heads, head, args.sketch, args.closer, args.around, args.db, args.thought, args.want)

    if args.time:
        sync = torch.mps.synchronize if R.device.type == "mps" else torch.cuda.synchronize if R.device.type == "cuda" else (lambda: None)
        took = {}

        def timed(name, f):
            sync()
            t = time.perf_counter()
            got = f()
            sync()
            took.setdefault(name, []).append(1000 * (time.perf_counter() - t))
            return got
        for e in test[:4] + test[:32]:   # the first four only warm the machine up
            ask = asks_of(e)[:1]
            x = timed("SmolLM2 reads the text", lambda: code.flat(m.translate(m.states(e["text"]))))
            place = timed("the glance reaches Qwen", lambda: talk.stand(talk.arrive(x))[0])
            want = timed("Qwen takes in the question and asks back", lambda: talk.request(place, ask, x))
            behind = timed("the closer look reaches Qwen", lambda: talk.stand(talk.arrive(x, [best(widen(want[0], args.around), math.ceil(0.1 * len(x)))])[1:]))
            timed("Qwen takes in the question again, first piece of the answer", lambda: reader.ahead([(behind[0], ask[0], False, False)]))
            timed("for comparison: Qwen reads the text itself", lambda: reader.read([e["text"]]))
        for name, v in took.items():
            print(f"  {name}: {np.median(v[4:]):.0f} ms", flush=True)
        return

    def surprise(text):
        """How hard each piece was to guess for the sender, in nats."""
        ids = m.before + pieces(m.S.tok, text)[0]
        z = m.S.model(input_ids=torch.tensor([ids], device=m.S.device), use_cache=False).logits[0, len(m.before) - 1:-1].float().log_softmax(-1)
        return -z.gather(1, torch.tensor(ids[len(m.before):], device=z.device)[:, None])[:, 0].cpu().numpy()
    found = {}
    for by in {w.split(":")[0].removeprefix("signal ") for w in args.ways.split(",")} & set(SEARCHERS):   # how well every sentence of its paragraph fits a question
        from library import bm25, close
        for e in test:
            parts, qs = [e["text"][a:b] for a, b in sentences(e["text"])], [q for _, q, _ in e["qs"]]
            found[(by, e["text"])] = bm25(qs, parts) if by == "BM25" else (parts, qs)
        if by != "BM25":
            todo = [k for k in found if k[0] == by]
            texts, asked = ([x for k in todo for x in found[k][i]] for i in (0, 1))
            fits, a, b = close(by, asked, texts, "cpu")[0], 0, 0   # every question against every sentence: a search model reads each of them alone
            for k in todo:
                x, y = map(len, found[k])
                found[k], a, b = fits[b:b + y, a:a + x], a + x, b + y
    for c, e in enumerate(test):
        ids, covers = pieces(m.S.tok, e["text"])
        n, asks, flat = len(ids), asks_of(e), code.flat(m.translate(m.states(e["text"])))
        thin, = talk.arrive(flat, seed=c)
        raw, sent = talk.request(talk.stand([thin])[0], asks, flat), [talk.cost(a) / n for a in asks]   # the question's own numbers count, too
        wants = [widen(s, args.around) for s in raw]
        hard, lots = surprise(e["text"]), np.random.default_rng(c)
        blur = line.send(flat, args.closer)[:, args.sketch:].pow(2).sum(1).cpu().numpy()
        quoted = lambda top: excerpts(e["text"], covers, top)
        for way in [f"even:{k}" for k in args.even.split(",") if k] + [w for w in args.ways.split(",") if w]:
            (kind, v), heard = way.split(":"), [None] * len(asks)
            by_sentence = kind.removeprefix("signal ") if kind.removeprefix("signal ") in ("sentence", *SEARCHERS) else ""
            if kind == "even":
                torch.manual_seed(c)
                used, mem = float(v), [line.through(flat, int(v), args.db)]
            else:
                k = math.ceil(float(v) / 100 * n)
                if kind in ("asked", "exact", "words", "words only", "focus", "alone", "with words", "vote with words"):
                    tops = [best(s, k) for s in wants]
                elif kind == "twice":   # half of the places first; then the reader looks again, over what it has now
                    one = [best(s, k // 2) for s in wants]
                    again = [widen(talk.request(place, [a], flat)[0], args.around) for place, a in zip(talk.stand(talk.arrive(flat, one, c)[1:]), asks)]
                    tops = []
                    for a, s in zip(one, again):
                        s = s.copy()
                        s[a] = -np.inf
                        tops.append(np.concatenate([a, best(s, k - len(a))]))
                elif kind == "sure":
                    tops = [enough(s, float(v) / 100, args.around) for s in raw]
                elif by_sentence:   # here v is a number of sentences
                    parts = [[i for i, (s, t) in enumerate(covers) if s - 1 < b and t - 1 > a] for a, b in sentences(e["text"])]   # each one's places
                    fits = [[s[x].sum() for x in parts] for s in raw] if by_sentence == "sentence" else found[(by_sentence, e["text"])]
                    tops = [np.array(sorted({i for j in best(np.array(f), int(v)) for i in parts[j]})) for f in fits]
                elif kind == "told":
                    tops = []
                    for _, _, gold in e["qs"]:
                        s = np.full(n, -1.0)
                        for at in spots(e["text"], gold, covers):
                            for d in range(n):
                                s[d] = max(s[d], 1 - min(abs(d - a) for a in at) / n)
                        tops.append(best(s, k))
                else:
                    tops = [best(lots.random(n) if kind == "lot" else hard if kind == "surprise" else blur, k) for _ in asks]
                used, mem = [args.sketch + k / n * (args.closer - args.sketch) + x * (kind in ("asked", "twice")) for x in sent], None if kind.startswith("words") or kind == by_sentence else talk.arrive(flat, tops, c, kind == "exact")[1:]
                if by_sentence:
                    used = [len(t) / n * (16 if kind == by_sentence else args.closer) + x * (by_sentence == "sentence") for t, x in zip(tops, sent)]
                elif kind == "sure":
                    used = [args.sketch + len(t) / n * (args.closer - args.sketch) + x for t, x in zip(tops, sent)]
                elif kind == "exact":
                    used = args.sketch + k / n * flat.shape[1]
                elif kind == "words":   # 16 tracks carry a word piece exactly (protocol.py --words)
                    used, mem, heard = args.sketch + k / n * 16, [thin], [f" {quoted(t)}" + reader.ask.format(q=q) for t, (_, q, _) in zip(tops, e["qs"])]
                elif kind == "words only":
                    used, mem = args.sketch + k / n * 16, None
                elif kind.endswith("with words"):
                    used = [args.sketch + k / n * (args.closer - args.sketch + 16) + x for x in sent]
                    if kind == "with words":
                        heard = [f"\nExcerpts: {quoted(t)}" + reader.ask.format(q=q) for t, (_, q, _) in zip(tops, e["qs"])]
                elif kind == "focus":
                    used, mem = args.sketch, [thin] * len(asks)
            if mem is None:
                places = reader.read([quoted(t) for t in tops], [head] * len(tops))
            else:
                places = talk.stand(mem) if len(mem) > 1 else talk.stand(mem) * len(asks)
            if kind in ("focus", "alone") or not args.sketch and kind in ("asked", "sure", "told", "lot", "exact", "with words", "vote with words") or by_sentence and kind != by_sentence:
                talk.only(places, tops)
            views = [places] + ([reader.read([quoted(t) for t in tops], [head] * len(tops))] if kind == "vote with words" else [])
            jobs = write([{"q": q, "gold": gold, "id": qid, "rule": "product" if len(views) > 1 else "solo", "team": [(reader, (key, v, i)) for v in range(len(views))], **({"ask": heard[i]} if heard[i] else {})}
                          for i, (qid, q, gold) in enumerate(e["qs"])], {(key, v, i): x for v, some in enumerate(views) for i, x in enumerate(some)}, {}, 80, 400)
            rows += [{"way": way, "id": j["id"], "said": j["said"], "right": bool(grade(j["said"], j["gold"])[0]), "title": e["title"], "tracks": round(used[i] if isinstance(used, list) else used, 1), "ll": round(float(j["ll"][0]), 3),
                      **({"of": n, "asked for": sorted(int(x) for x in tops[i])} if kind in ("asked", "sure") or by_sentence else {})} for i, j in enumerate(jobs)]
        if (c + 1) % 8 == 0 or c + 1 == len(test):
            by = {}
            for r in rows:
                by.setdefault(r["way"], []).append(r)
            res = {w: {"right": float(np.mean([r["right"] for r in v])), "questions": len(v), "tracks per piece": float(np.mean([r["tracks"] for r in v]))} for w, v in by.items()}
            (out / "results.json").write_text(json.dumps(res, indent=1))
            (out / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            print(f"{c + 1} paragraphs, {time.time() - t0:.0f} s: " + ", ".join(f"{w} {100 * v['right']:.1f}% ({v['tracks per piece']:.0f})" for w, v in res.items()), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
