"""A request of its own: the reader learns what to ask for.

In glance.py the reader asks back with what five of its attention heads search with. Nobody ever taught them to ask another model; they point at answers because that is how the
reader reads. Here the request is learned, with both models and the line left as they are: one matrix makes 320 numbers of the reader's states at the end of a question (taken in
over the glance), another one gives every place of the sender's sharp memory its key, and the places that fit best are asked for. It learns from questions whose answer stands word
for word in the text: where does it stand? (People's questions about SQuAD paragraphs, Qwen's own questions about study abstracts, from the training of the maps.)

    python3 -I want.py --out runs/want --gather      # reads texts and questions once and keeps what the learning needs (half an hour)
    python3 -I want.py --out runs/want --learn       # minutes; other articles: how often the whole answer is among the places asked for
    python3 -I glance.py --out runs/glance-want --want runs/want/want.pt

Without a glance (--alone) the reader has nothing but the question, and its request is the same for every text. It can say more, then: besides the one vector for what is wanted, a
short one for every piece of the question, because the answer often stands near the question's own words. The sender looks for places that fit the first and have the others around.
Texts and questions are read separately and only once, so there can be many more of them.

    python3 -I want.py --out runs/want-alone --gather --alone     # all of SQuAD's training half and the abstracts (a quarter of an hour)
    python3 -I want.py --out runs/want-alone --learn --words 64
    python3 -I glance.py --out runs/glance-alone --sketch 0 --want runs/want-alone/want.pt

Such a request can also go past a whole library, because it does not depend on a text. For that the places of several texts compete in practice (--among), some of them from the same
article. (runs/want-library holds links to what was gathered in runs/want-alone.)

    python3 -I want.py --out runs/want-library --learn --among 16 --start runs/want-alone/want.pt --steps 3000 --lr 5e-4
    python3 -I want.py --out runs/want-spell --learn --among 16 --mates 8 --start runs/want-library-2/want.pt --steps 3000 --lr 5e-4 --spell   # finds names by their letters, too
    python3 -I seek.py --out runs/seek-want --want runs/want-library/want.pt --squad --papers
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import load, pieces, spread

DEPTHS = (12, 16, 18, 20)   # the reader's states before these layers (the pointing heads sit in layers 16 to 20)
WIDE = 256                  # and so many of a memory's strongest components, each about equally strong
MIND = 256                  # a piece of a question: so many principal components of these states
AROUND = (4, 16)            # the question's words count for a place if they stand at most so many places away
FRAME = 3                   # "Question:" before it and "Answer:" behind it: so many pieces on each side say nothing


def states(kept):
    """A question as the reader has it in mind at its last piece [questions, depths * size]; kept: {depth: states}."""
    import torch
    import torch.nn.functional as F
    return torch.cat([F.layer_norm(kept[d].float(), (kept[d].shape[-1],)) for d in DEPTHS], -1)


def questions(R, asks, head):
    """The reader's states at every piece of each question, with nothing but its own beginning in front [questions, pieces, depths * size], and which pieces there are."""
    import torch
    from own import angles, layers
    model, before = R.model.model, R.bos + R.ids(head)
    H, w = len(before), max(map(len, asks))
    w += -w % 8
    kept = {}

    def look(l, x):
        if l in DEPTHS:
            kept[l] = x[:, H:]
    from types import SimpleNamespace
    cos, sin = angles(model.rotary_emb.inv_freq.float(), torch.arange(H + w, device=R.device)[None])
    layers(SimpleNamespace(layers=model.layers[:max(DEPTHS)], norm=lambda x: x), model.embed_tokens(torch.tensor([before + a + [R.eos] * (w - len(a)) for a in asks], device=R.device)), cos, sin, look=look)
    return states(kept), torch.tensor([[j < len(a) for j in range(w)] for a in asks], device=R.device)


def components(code, flat):
    """The strongest components of a sharp memory [places, WIDE], each about equally strong. flat: its 6,144 numbers per place."""
    return ((flat - code.mean) / code.scale) @ code.axes[:, :WIDE] / code.power[:WIDE] ** 0.5


def spelled(k, ids):
    """The components of a memory's places (or of a question's pieces) with one more column: which word piece stands there. For requests that spell."""
    import torch
    return torch.cat([k.float().cpu(), torch.tensor(ids, dtype=torch.float32)[:, None]], 1)


VOCABULARIES = {"S": "HuggingFaceTB/SmolLM2-360M-Instruct", "Q": "Qwen/Qwen2.5-0.5B-Instruct", "R": "Qwen/Qwen2.5-1.5B-Instruct", "U": "Qwen/Qwen2.5-7B-Instruct"}   # (Qwen has 0.5 billion numbers; R and U are its bigger sisters, U only on a rented card)
SPELLING = {}   # the two models' tables of word vectors, loaded once per device


def chip(args):
    """Where the models run: on a rented card, on the Mac's own, or on the processor."""
    import torch
    return torch.device("cpu" if args.cpu else "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def vocabulary(which, device):
    """A model's table of word vectors, every dimension with mean 0 and spread 1, in half precision."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    if (which, str(device)) not in SPELLING:
        with safe_open(hf_hub_download(VOCABULARIES[which], "model.safetensors"), "pt") as f:
            x = f.get_tensor("model.embed_tokens.weight").float()
        SPELLING[(which, str(device))] = ((x - x.mean(0)) / x.std(0)).half().to(device)
    return SPELLING[(which, str(device))]


def twins(numbers, ridge=0.1):
    """Two matrices that turn the word vectors of either model into the same few numbers for the same word piece, from the pieces that both vocabularies have (canonical correlation)."""
    import torch
    from transformers import AutoTokenizer
    a, b = (AutoTokenizer.from_pretrained(VOCABULARIES[w]).get_vocab() for w in "SQ")
    both = torch.tensor([(i, b[p]) for p, i in a.items() if p in b])
    x, y = vocabulary("S", "cpu")[both[:, 0]].float(), vocabulary("Q", "cpu")[both[:, 1]].float()
    x, y = x - x.mean(0), y - y.mean(0)

    def white(z):
        c = z.T @ z / len(z)
        power, turn = torch.linalg.eigh(c + ridge * c.diagonal().mean() * torch.eye(len(c)))
        return turn @ torch.diag(power ** -0.5) @ turn.T
    wx, wy = white(x), white(y)
    u, _, v = torch.linalg.svd(wx @ (x.T @ y / len(x)) @ wy)
    return wx @ u[:, :numbers], wy @ v[:numbers].T


def roomy(k, device, step=64):
    """A memory's components [1, places, WIDE] with room up to the next multiple of so many places (the GPU keeps some memory for every new size), and which places there are."""
    import torch
    x = torch.zeros(1, len(k) + -len(k) % step, k.shape[1])
    x[0, :len(k)] = k.float()
    return x.to(device), (torch.arange(x.shape[1]) < len(k))[None].to(device)


def around(fit):
    """The best fit within 4 and within 16 places (AROUND) of every place [..., places]: each from the narrower one before, moved to and fro. The same as a running maximum over 9 and 33 places,
    only much faster."""
    import torch
    both = lambda x, by: torch.maximum(x[..., :-2 * by], x[..., 2 * by:])
    x = torch.nn.functional.pad(fit, (16, 16), value=-1e4)
    x = torch.maximum(both(x, 1), x[..., 1:-1])   # within one place
    x = torch.maximum(both(x, 3), x[..., 3:-3])   # within four
    return x[..., 12:-12], both(both(x, 4), 8)


NAMES = ("q", "k", "warm", "v", "f", "g", "loud", "mean", "axes", "a", "b", "h", "back", "aims", "signs", "heed", "hark", "most")


class Want:
    """What the reader asks for, as log-probabilities over the places of a text. near: a place's key is made of so many neighbours on each side, too: a model that reads from left
    to right knows only later what a word was about. A request can also spell: the vector of a question's piece then says as well which word piece it is, and so does the key of a place
    (a, b: from the two models' tables of word vectors; h: how much a piece counts). Names are found by their letters, not by what they mean. And in a second turn it can point back at
    what the first one brought (back: how much that counts): "when was this one born?" The sender knows the places it sent, and looks for their words elsewhere (see backwards).
    And it can speak a language of the two models' own: a few symbols out of a small vocabulary instead of vectors (aims, signs: what the symbols stand for; most: so many pieces are said; see symbols.py)."""

    def __init__(self, device, path=None, size=0, numbers=320, near=0, heads=True, words=0, axes=None, seed=0):
        """words: numbers for every piece of the question; axes: (mean, principal axes) of the reader's states, for them."""
        import torch
        if path:
            z = torch.load(path)
            self.heads, self.free, self.intro, names = z["heads"], z.get("free", False), z.get("intro", 0), [n for n in NAMES if n in z]
            for n in names:
                setattr(self, n, z[n].to(device))
        else:
            r = torch.Generator().manual_seed(seed)
            some = lambda a, b: (torch.randn(a, b, generator=r) / math.sqrt(a)).to(device).requires_grad_()
            self.heads, self.free, self.q, self.k = heads, axes is not None, some(size, numbers), some((2 * near + 1) * WIDE, numbers)   # free: it needs nothing but the question
            self.intro = 0   # so many first places of a text stood before the reader when it learned to go on from there (second.py)
            self.warm = torch.tensor([0.0, 1.0 if heads else 0.0], device=device, requires_grad=True)   # how sharply it tells places apart, how far it goes by the pointing heads
            if words:
                self.v, self.f, self.g = some(MIND, words), some(WIDE, words), torch.zeros(MIND, device=device, requires_grad=True)   # a piece's vector, a place's, how much a piece counts
                self.loud = torch.tensor([0.0, 0.0, -3.0], device=device, requires_grad=True)                                         # and how much its being near does, for every AROUND, and anywhere in the text
                self.mean, self.axes = (x.to(device) for x in axes)
        self.heat = 0.5
        self.words = self.v.shape[1] if hasattr(self, "v") else 0
        self.spells, self.table = hasattr(self, "a"), {}

    def spell(self, loud=0.7):
        """Teaches a request to spell, beginning with what the two vocabularies share."""
        import torch
        dev = self.v.device
        self.a, self.b = ((x * loud).to(dev) for x in twins(self.words))
        self.h, self.spells = torch.zeros(len(self.b), device=dev), True

    def letters(self, which, ids):
        """What word pieces add to the vectors: for a place's key (a), for a question's piece (b), and to how much that counts (h). Unless it is being learned, only the product is kept."""
        x, model = getattr(self, which), "S" if which == "a" else "Q"
        if x.requires_grad:
            return vocabulary(model, ids.device)[ids].float() @ x
        if which not in self.table:
            self.table[which] = (vocabulary(model, "cpu").float() @ x.cpu()).half().to(ids.device)
        return self.table[which][ids].float()

    def said(self, aim, say, count):
        """A request as symbols: what is wanted (aims) and the few pieces that say most (signs), each as the entry of its vocabulary that fits the sender's keys most like it; in several levels, each says what the
        ones before left out. Returns the same three, rounded so (without a vocabulary only the few pieces, as they are); which entries: self.spoken. While it is being learned every entry nearby is taken a little,
        so that thought and vocabulary both feel which one would have been better (self.heat: how far around), and self.dull says how few different ones are in use."""
        import torch
        learning, dull = torch.is_grad_enabled(), []

        def rounded(x, books, ear, much):
            """x: [..., numbers]; much: how much each of them counts (for what is in use)."""
            shape, rest, out, which = x.shape, x.flatten(0, -2), 0, []
            for book in books:
                far = torch.cdist((rest @ ear).float(), (book @ ear).float()).pow(2)
                i = far.argmin(1)
                part = book[i]
                if learning:
                    near = (-far / (self.heat * far.detach().amin(1).mean().clamp(min=1e-6))).softmax(1)
                    soft = near @ book
                    part = part.detach() + soft - soft.detach()
                    use = (near * much.flatten()[:, None]).sum(0) / much.sum().clamp(min=1e-6)
                    dull.append(1 + (use * (use + 1e-9).log()).sum() / math.log(min(len(book), max(2, int((much > 0).sum())))))   # 0: all in use alike, 1: only one
                out, rest = out + part, rest - part
                which.append(i)
            return out.view(shape), torch.stack(which, -1).view(*shape[:-1], -1)
        u = say * count[..., None]
        loud, n = (u @ self.hark).norm(dim=-1).masked_fill(count == 0, -1.0), min(int(self.most) or u.shape[1], u.shape[1])
        least = loud.topk(n, 1).values[:, -1:].detach()
        hard = ((loud >= least) & (count > 0)).float()
        if learning:   # a piece that is nearly said should know what it would have been worth
            soft = torch.sigmoid((loud - least) / (0.2 * least.clamp(min=1e-3)))
            hard = hard + soft - soft.detach()
        if not hasattr(self, "signs"):
            return aim, u, hard * (count > 0)
        a, which_a = rounded(aim, self.aims, self.heed, torch.ones(len(aim), device=aim.device))
        first = loud.topk(n, 1).indices   # only what is said has to be looked up
        at = first[..., None].expand(-1, -1, u.shape[2])
        some, which = rounded(u.gather(1, at), self.signs, self.hark, (count > 0).float().gather(1, first))
        b, which_b = u.scatter(1, at, some), torch.zeros(*u.shape[:2], which.shape[-1], dtype=which.dtype, device=u.device).scatter(1, first[..., None].expand(-1, -1, which.shape[-1]), which)
        self.spoken, self.dull = (which_a, which_b, hard.detach() > 0.5), sum(dull) / max(1, len(dull))
        far = lambda x, y, ear, much: (((x - y) @ ear).pow(2).sum(-1) * much).sum() / ((x @ ear).pow(2).sum(-1) * much).sum().clamp(min=1e-6)
        self.off = far(aim.detach(), a.detach(), self.heed, 1), far(u.detach(), b.detach(), self.hark, hard.detach())   # how much of either is lost
        return a, b, hard * (count > 0)

    def cost(self, ask):
        """How many numbers a question's request is."""
        return self.q.shape[1] * (2 if self.heads else 1) + self.words * (len(ask) - 2 * FRAME)

    def learned(self):
        return [self.q, self.k] + ([self.v, self.f, self.g] if self.words else []) + ([self.a, self.b, self.h] if self.spells else []), [self.warm] + ([self.loud] if self.words else [])

    def save(self, path):
        import torch
        torch.save({n: getattr(self, n).detach().cpu() for n in NAMES if hasattr(self, n)} | {"heads": self.heads, "free": self.free, "intro": self.intro, "depths": DEPTHS}, path)

    def __call__(self, *a, **b):
        """The places' shares of a request, as logarithms; see score."""
        return self.score(*a, **b).log_softmax(-1)

    def keys(self, k, there=None):
        """What the sender makes of a memory once, whatever will be asked: every place's key for what is wanted, and one for the question's words. k: its components [texts, places, WIDE]."""
        import torch.nn.functional as F
        near = (self.k.shape[0] // WIDE - 1) // 2
        k = k if there is None else k * there[..., None]
        k, which = k[..., :WIDE], k[..., WIDE:]
        x = F.pad(k, (0, 0, near, near)).unfold(1, 2 * near + 1, 1).flatten(2) if near else k   # [texts, places, WIDE * neighbours]
        for_words = k @ self.f if self.words else None
        if self.spells:
            for_words = for_words + self.letters("a", which[..., 0].long())
        return x @ self.k, for_words

    def backwards(self, share, for_words, most=16):
        """What a second turn points back at: the places of one text that fit the first request best, with their shares [places], as words of the next one. for_words: the text's keys for words."""
        import torch
        top = share.topk(min(most, len(share)))
        mine, much = torch.zeros(most, for_words.shape[-1]), torch.zeros(most)
        mine[:len(top.indices)], much[:len(top.indices)] = for_words[top.indices].float().cpu(), top.values.float().cpu()
        return mine, much / much.sum()

    def score(self, m, k, point=None, there=None, words=None, also=None):
        """How well every place fits [questions, places]. m: states [questions, size]; k: the memory's components [questions or 1, places, WIDE], or its keys; point: log of the heads'
        own pointing [questions, places]; words: the pieces of the questions [questions, pieces, MIND], and which there are; also: what they point back at [questions, 16, words], and how
        much each of it counts."""
        import torch
        import torch.nn.functional as F
        for_it, for_words = k if isinstance(k, tuple) else self.keys(k, there)
        aim = m @ self.q
        if self.words:
            w, on = words
            say, count = w[..., :MIND] @ self.v, w[..., :MIND] @ self.g
            if self.spells:
                which = w[..., MIND].long()
                say, count = say + self.letters("b", which), count + self.letters("h", which)
            count = torch.sigmoid(count) * on
            if hasattr(self, "most"):
                aim, say, count = self.said(aim, say, count)
        s = (aim[:, None] * for_it).sum(-1) / math.sqrt(self.q.shape[1]) * self.warm[0].exp()
        if self.heads:
            s = s + self.warm[1] * point
        if self.words:
            fit = (say @ for_words.transpose(1, 2)) / math.sqrt(self.words)                        # [questions, pieces, places]
            if there is not None:   # behind the end of a text there is nothing that could fit
                fit = fit.masked_fill(~there[:, None], -1e4)
            for a, far in zip(self.loud, AROUND):
                s = s + a.exp() * (F.max_pool1d(fit, 2 * far + 1, 1, far) * count[..., None]).sum(1) / 4
            if len(self.loud) > 2:   # anywhere in the text: the same for all its places, but it tells one text from another (as in ColBERT)
                s = s + self.loud[2].exp() * (fit.amax(2) * count).sum(1, keepdim=True) / 4
        if also is not None and hasattr(self, "back"):
            mine, much = also
            fit = (mine @ for_words.transpose(1, 2)) / math.sqrt(self.words)                       # [questions, places before, places]
            if there is not None:
                fit = fit.masked_fill(~there[:, None], -1e4)
            for a, far in zip(self.back, AROUND):
                s = s + a.exp() * (F.max_pool1d(fit, 2 * far + 1, 1, far) * much[..., None]).sum(1)
            s = s + self.back[2].exp() * (fit.amax(2) * much).sum(1, keepdim=True)
        return s if there is None else s.masked_fill(~there, -torch.inf)

    def think(self, R, asks):
        """What such a request is made of, for questions that come with nothing else: the last state of each, and its pieces."""
        import torch
        from vote import PROMPTS
        with torch.no_grad():
            return self.made(*questions(R, asks, PROMPTS["one"][0]), asks)

    def made(self, x, on, asks=None):
        """The same from the reader's states at every piece of the questions [questions, pieces, size], and which pieces there are. asks: the questions' word pieces, for a request
        that spells."""
        import torch
        end, at = on.sum(1) - 1, torch.arange(x.shape[1], device=x.device)[None]
        m = x[torch.arange(len(x), device=x.device), end]
        if not self.words:
            return m, None
        w = (x - self.mean) @ self.axes
        if self.spells:
            w = torch.cat([w, torch.tensor([a + [0] * (x.shape[1] - len(a)) for a in asks], device=x.device, dtype=torch.float32)[..., None]], -1)
        return m, (w, ((at >= FRAME) & (at <= end[:, None] - FRAME)).float())

    def alone(self, R, asks, code, flat, ids=None):
        """The request of such questions over a memory: shares of the places [questions, places]. ids: the word pieces of its places, if the request spells."""
        k = components(code, flat)
        m, words = self.think(R, asks)
        return self(m, (spelled(k, ids).to(k.device) if self.spells else k)[None], words=words).exp()

    def shelf(self, kept, device, block=64):
        """The keys of many memories, side by side in blocks of similar length: [(which memories, keys, keys for words, which places there are)]. In half precision on a GPU."""
        import torch
        room = lambda k: len(k) + -len(k) % 64
        order, out, k = sorted(range(len(kept)), key=lambda i: len(kept[i])), [], 0
        while k < len(order):
            P = room(kept[order[k]])
            some = [i for i in order[k:k + block] if room(kept[i]) == P]
            x, there = (torch.cat(z) for z in zip(*(roomy(kept[i], device) for i in some)))
            with torch.no_grad():
                a, b = self.keys(x, there)
            small = lambda z: z if z is None or device == "cpu" or torch.device(device).type == "cpu" else z.half()
            out.append((some, small(a), small(b), there))
            k += len(some)
        return out

    def fits(self, m, words, shelf, also=None):
        """How well the best place of every memory on a shelf fits every question [questions, memories]: what score says, for all of them at once."""
        import torch
        if len(m) > 8:   # a few questions at a time: all pieces against all places take room
            cut = lambda z, c: None if z is None else tuple(x[c:c + 8] for x in z)
            return torch.cat([self.fits(m[c:c + 8], cut(words, c), shelf, cut(also, c)) for c in range(0, len(m), 8)])
        if words is not None:   # pieces that no question of these has need no comparing
            far = int(words[1].amax(0).nonzero().max()) + 1 if words[1].any() else 1
            words = tuple(x[:, :far + -far % 8] for x in words)
        Q, out = len(m), torch.zeros(len(m), sum(len(some) for some, *_ in shelf), device=m.device)
        aim, parts = m @ self.q, []   # parts: (vectors [questions, pieces, words], how much each counts, how loud near and anywhere)
        if self.words:
            w, on = words
            say, count = w[..., :MIND] @ self.v, w[..., :MIND] @ self.g
            if self.spells:
                which = w[..., MIND].long()
                say, count = say + self.letters("b", which), count + self.letters("h", which)
            count = torch.sigmoid(count) * on
            if hasattr(self, "most"):
                aim, say, count = self.said(aim, say, count)
            parts.append((say, count / 4, self.loud))
        if also is not None and hasattr(self, "back"):
            parts.append((*also, self.back))
        for some, a, b, there in shelf:
            n, P = there.shape
            s = torch.einsum("qd,npd->qnp", aim, a.float()) / math.sqrt(self.q.shape[1]) * self.warm[0].exp()
            for say, count, loud in parts:
                fit = (torch.einsum("qwd,npd->qnwp", say, b.float()) / math.sqrt(self.words)).masked_fill(~there[None, :, None], -1e4).flatten(0, 1)   # [questions * memories, pieces, places]
                much = count.repeat_interleave(n, 0)[..., None]
                for x, within in zip(loud, around(fit)):
                    s = s + x.exp() * (within * much).sum(1).view(Q, n, P)
                if len(loud) > 2:
                    s = s + loud[2].exp() * (fit.amax(2) * much[..., 0]).sum(1).view(Q, n, 1)
            out[:, some] = s.masked_fill(~there[None], -torch.inf).amax(2)
        return out

    def search(self, R, asks, kept):
        """How well the best place of every memory fits every question [questions, memories], when a request goes past a whole library. kept: the memories' components."""
        import torch
        with torch.no_grad():
            got, shelf = [], self.shelf(kept, R.device)
            for c in range(0, len(asks), 50):
                got.append(self.fits(*self.think(R, asks[c:c + 50]), shelf).cpu())
        return torch.cat(got).numpy()


def gather_alone(args, out):
    """Texts as the sender remembers them, and questions as the reader has them in mind, each on its own."""
    import torch
    from glance import spots
    from own import Whole, batch
    from sound import Code
    from vote import PROMPTS, Reader, memories
    torch.set_grad_enabled(False)
    key, rng, head = args.memory.split(":")[1], random.Random(52), PROMPTS["one"][0]
    reader = Reader(key, torch.float32, "three")
    reader.R.model.config._attn_implementation = "sdpa"
    m, = memories(args.memory, {key: reader}).values()
    R, dev, code = reader.R, reader.R.device, Code(m, [], Path(f"runs/sound-code-{key}.pt"))
    whole, loud, t0 = Whole(m, code, head), code.power[:WIDE] ** 0.25, time.time()
    held = {e["title"] for e in spread(load("train", 3, 1000), 64, 5, random.Random(13))}   # see gather
    texts = [{"title": e["title"], "text": e["text"], "kind": "squad", "qs": [(q, a[0]) for _, q, a in e["qs"]]} for ps in load("train", 1, 1000).values() for e in ps]
    own = [{"title": e["title"], "text": e["text"], "kind": "abstracts", "qs": [(r["q"], r["a"]) for r in e["rows"] if r["kind"] == "own"]}
           for path in args.asks.split(",") if "abstracts" in path for e in torch.load(path)["items"]]
    rng.shuffle(own)
    held |= {e["title"] for e in own[:200]}
    todo = []
    for e in texts + own:
        ids, covers = pieces(m.S.tok, e["text"])
        e["n"], e["held"], qs = len(ids), e["title"] in held, [(q, spots(e["text"], [a], covers)) for q, a in e.pop("qs")]
        e["asks"], e["at"] = [], []
        for q, at in qs:
            ask = R.ids(reader.ask.format(q=q))
            if at and len(at[0]) <= 24 and len(ask) <= 48:
                e["asks"].append(ask)
                e["at"].append(at)
        if e["asks"] and e["n"] <= 512:
            todo.append(e)
    todo = rng.sample(todo, len(todo))[:args.texts or None]
    print(len(todo), "texts,", sum(len(e["asks"]) for e in todo), "questions;", sum(e["held"] for e in todo), "texts only to watch", flush=True)
    order, none = sorted(range(len(todo)), key=lambda i: todo[i]["n"]), {"ids": [R.eos] * 5, "cut": 3, "top": torch.zeros(5, 32).int(), "p": torch.zeros(5, 32).half()}
    for c in range(0, len(order), 8):
        some = [todo[i] for i in order[c:c + 8]]
        P = some[-1]["n"] + -some[-1]["n"] % 64
        b = batch(m, whole.H, [(e, [none]) for e in some], [1] * len(some), [None] * len(some), [1.0] * len(some), P, P + 128, 8, 4, 1)
        start = (whole.send({k: v.to(dev) for k, v in b.items()})[..., :WIDE] / loud).half().cpu()
        for e, x in zip(some, start):
            e["k"] = x[:e["n"]].clone()
        if c % 800 == 0:
            print(f"{c + len(some)} texts read, {(time.time() - t0) / 60:.1f} minutes", flush=True)
            if dev.type == "mps":
                torch.mps.empty_cache()
    flat = sorted(((e, i) for e in todo for i in range(len(e["asks"]))), key=lambda x: len(x[0]["asks"][x[1]]))
    seen = torch.cat([x[on] for x, on in (questions(R, [e["asks"][i] for e, i in rng.sample(flat, 64)], head) for _ in range(24))]).cpu().double()   # some thousand pieces, for their principal axes
    mean = seen.mean(0)
    power, axes = torch.linalg.eigh((seen - mean).T @ (seen - mean) / len(seen))
    axes = (mean.float(), (axes[:, -MIND:] / power[-MIND:].sqrt()).float())
    print(f"{MIND} components hold {power[-MIND:].sum() / power.sum():.0%} of what moves in {len(seen)} pieces of questions", flush=True)
    torch.save(axes, out / "axes.pt")
    mean, turn = (x.to(dev) for x in axes)
    for e in todo:
        e["m"], e["w"] = [None] * len(e["asks"]), [None] * len(e["asks"])
    for c in range(0, len(flat), 64):
        some = flat[c:c + 64]
        x, on = questions(R, [e["asks"][i] for e, i in some], head)
        last, w = x[range(len(some)), on.sum(1) - 1].half().cpu(), ((x - mean) @ turn).half().cpu()
        for j, (e, i) in enumerate(some):
            e["m"][i], e["w"][i] = last[j].clone(), w[j, :len(e["asks"][i])].clone()
        if c % 12800 == 0:
            print(f"{c + len(some)} questions, {(time.time() - t0) / 60:.1f} minutes", flush=True)
            if dev.type == "mps":
                torch.mps.empty_cache()
    for c in range(0, len(todo), 2000):
        torch.save(todo[c:c + 2000], out / f"kept-{c // 2000:03d}.pt")
    print(f"done, {(time.time() - t0) / 60:.1f} minutes", flush=True)


def gather(args, out):
    import torch
    from glance import spots
    from protocol import Line
    from sound import Code
    from talk import Talk, talk_batch
    from vote import PROMPTS, Reader, memories
    torch.set_grad_enabled(False)
    key, rng = args.memory.split(":")[1], random.Random(51)
    reader = Reader(key, torch.float32, "three")
    reader.R.model.config._attn_implementation = "sdpa"
    m, = memories(args.memory, {key: reader}).values()
    dev, code = reader.R.device, Code(m, [], Path(f"runs/sound-code-{key}.pt"))
    path, n = args.heads.split(":")
    talk = Talk(m, code, PROMPTS["one"][0], [(l, h) for l, h, _ in json.loads(Path(path).read_text())[:int(n)]])   # the beginning that glance.py puts before a memory
    line, glances, loud = Line(code, WIDE, args.line), [int(k) for k in args.glances.split(",")], code.power[:WIDE] ** 0.25
    sizes = {"squad": (256, 384), "abstracts": (512, 640)}
    # the paragraphs on which such things are chosen (glance.py --practice) and all others from the same articles are never learned from
    held = {e["title"] for e in spread(load("train", 3, 1000), 64, 5, random.Random(13))}
    piles = {"squad": [], "abstracts": []}
    for path in args.asks.split(","):
        z = torch.load(path)
        kind = z["config"]["kind"]
        for e in z["items"]:
            ids, covers = pieces(m.S.tok, e["text"])
            rows = [(r, spots(e["text"], [r["a"]], covers)) for r in e["rows"] if r["kind"] == "own" and len(r["ids"]) <= 52]
            rows = [(r, at) for r, at in rows if at and len(at[0]) <= 24]
            if rows and len(ids) <= sizes[kind][0]:
                piles[kind].append({"text": e["text"], "title": e["title"], "rows": rows, "n": len(ids)})
    for kind, pile in piles.items():
        rng.shuffle(pile)
        if kind == "abstracts":
            held |= {e["title"] for e in pile[:80]}
    print({k: (len(v), sum(len(e["rows"]) for e in v)) for k, v in piles.items()}, "texts and questions there are", flush=True)
    todo = [(kind, e) for pair in zip(piles["squad"], piles["abstracts"]) for kind, e in zip(piles, pair)]
    first = [x for x in todo if x[1]["title"] in held]
    todo, name = (first + [x for x in todo if x[1]["title"] not in held])[:args.texts or 6000], "kept"
    if args.more:   # the paragraphs that the maps' training left out; only the places of the answers are needed here, no bets
        had, name, fresh = {e["text"] for e in piles["squad"]}, "more", []
        for e in rng.sample(some := [e for ps in load("train", 1, 1000).values() for e in ps if e["title"] not in held and e["text"] not in had], len(some)):
            ids, covers = pieces(m.S.tok, e["text"])
            rows = []
            for _, q, gold in rng.sample(e["qs"], min(5, len(e["qs"]))):
                ask, say = reader.R.ids(reader.ask.format(q=q)), reader.R.ids(" " + gold[0]) + [reader.R.eos]
                at, none = spots(e["text"], gold[:1], covers), torch.zeros(len(ask) + len(say), 32)
                if at and len(at[0]) <= 24 and len(none) <= 52:
                    rows.append(({"ids": ask + say, "cut": len(ask), "top": none.int(), "p": none.half()}, at))
            if rows and len(ids) <= sizes["squad"][0]:
                fresh.append(("squad", {"text": e["text"], "title": e["title"], "rows": rows, "n": len(ids)}))
            if len(fresh) == args.more:
                break
        todo = fresh
        print(len(todo), "more paragraphs with", sum(len(e["rows"]) for _, e in todo), "questions", flush=True)
    if args.at_once > 1:   # one kind after the other, a few texts at a time
        todo = [x for i in range(0, len(todo), 2 * args.at_once) for x in sorted(todo[i:i + 2 * args.at_once], key=lambda x: x[0])]
    lots, done, kept, t0, c = [rng.choice(glances) for _ in todo], len(list(out.glob(f"{name}-*.pt"))) * 500, [], time.time(), 0
    while c < len(todo):
        until = next((i for i in range(c + 1, len(todo)) if i - c == args.at_once or todo[i][0] != todo[c][0] or i % 500 == 0), len(todo))
        kind, part, c = todo[c][0], [(e, [r for r, _ in e["rows"]], few) for (_, e), few in zip(todo[c:until], lots[c:until])], until
        if c <= done:
            continue
        a, b = talk_batch(m, talk.H, [(e, rows, few, 0.0, None, 1.0) for e, rows, few in part], *sizes[kind], 52, WIDE)
        a, b = ({k: v.to(dev) for k, v in x.items()} for x in (a, b))
        start, seen = talk.send(a), dict.fromkeys(DEPTHS)
        score = talk.request(talk.memory(start @ line.A[:, :WIDE] * b["few"][:, None], line.B)[:, :, b["of"]], b, talk.whole(start)[:, :, b["of"]], seen)
        mind, point, start, of = states(seen).half().cpu(), (score + 1e-6).log().half().cpu(), (start[..., :WIDE] / loud).half().cpu(), b["of"].cpu()
        for i, (e, rows, few) in enumerate(part):
            n = e["n"]
            kept.append({"title": e["title"], "text": e["text"], "asks": [r["ids"][:r["cut"]] for r in rows], "kind": kind, "held": e["title"] in held, "few": few, "k": start[i, :n].clone(), "m": mind[of == i],
                         "point": point[of == i, :n], "at": [at for _, at in e["rows"]]})
        if len(kept) == 500 or c == len(todo):
            torch.save(kept, out / f"{name}-{(c - 1) // 500:03d}.pt")
            print(f"{c} texts, {(time.time() - t0) / 60:.1f} minutes", flush=True)
            kept = []
        if c % 20 < args.at_once and dev.type == "mps":
            torch.mps.empty_cache()
    print("done", flush=True)


def found(score, at, share):
    """Is the whole answer among the places asked for, and how much of it?"""
    from glance import best, widen
    top = set(best(widen(score, "three behind"), math.ceil(share * len(score))).tolist())
    much = max(len(top & set(x)) / len(x) for x in at)
    return much == 1, much


def when_sure(p, at, sure):
    """The same when a question asks for as many places as it takes to be this sure; and the share of the text that this is."""
    from glance import enough
    top = set(enough(p, sure, "three behind").tolist())
    return max(len(top & set(x)) / len(x) for x in at) == 1, len(top) / len(p)


def learn(args, out):
    import torch
    dev = chip(args)
    kept = [e for name in ("kept", "more") for f in sorted(out.glob(f"{name}-*.pt")) for e in torch.load(f)]
    asks = [(e, i) for e in kept if not e["held"] for i in range(len(e["at"]))]
    watch = [(e, i) for e in kept if e["held"] for i in range(len(e["at"]))]
    if len(watch) > 2500:
        watch = random.Random(1).sample(watch, 2500)
    alone = "point" not in kept[0]   # nothing but the question: no glance, and no borrowed heads
    if args.spell:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(VOCABULARIES["S"])
        for e in kept:
            e["ids"] = torch.tensor(pieces(tok, e["text"])[0], dtype=torch.float32)
            assert len(e["ids"]) == len(e["k"])
    print(f"{len(asks)} questions about {sum(not e['held'] for e in kept)} texts to learn from; {len(watch)} about texts of other articles to watch", flush=True)

    def side_by_side(some, words):
        w = max(len(e["k"]) for e, _ in some)
        w += -w % 64
        k, there, more = torch.zeros(len(some), w, WIDE + args.spell), torch.zeros(len(some), w, dtype=torch.bool), {}
        for j, (e, i) in enumerate(some):
            k[j, :len(e["k"]), :WIDE], there[j, :len(e["k"])] = e["k"].float(), True
            if args.spell:
                k[j, :len(e["k"]), WIDE] = e["ids"]
        if not alone:
            more["point"] = torch.full((len(some), w), -20.0)
            for j, (e, i) in enumerate(some):
                more["point"][j, :len(e["k"])] = e["point"][i].float()
        if words:
            many = max(len(e["w"][i]) for e, i in some)
            many += -many % 8
            x, on = torch.zeros(len(some), many, MIND + args.spell), torch.zeros(len(some), many)
            for j, (e, i) in enumerate(some):
                x[j, :len(e["w"][i]), :MIND], on[j, FRAME:len(e["w"][i]) - FRAME] = e["w"][i].float(), 1
                if args.spell:
                    x[j, :len(e["w"][i]), MIND] = torch.tensor(e["asks"][i], dtype=torch.float32)
            more["words"] = (x, on)
        to = lambda x: tuple(y.to(dev) for y in x) if isinstance(x, tuple) else x.to(dev)
        return to(torch.stack([e["m"][i] for e, i in some]).float()), to(k), to(there), {a: to(b) for a, b in more.items()}

    def loss_of(logp, some):
        """The places of the answer should share the whole request; if it stands there more than once, one of the times is enough."""
        many = max(len(e["at"][i]) for e, i in some)
        on = torch.zeros(len(some), many, logp.shape[1])
        for j, (e, i) in enumerate(some):
            for o, places in enumerate(e["at"][i]):
                on[j, o, places] = 1 / len(places)
        on = on.to(dev)
        each = (on * logp.clamp(min=-50)[:, None]).sum(-1).masked_fill(on.sum(-1) == 0, -torch.inf)
        return -each.logsumexp(1)

    def look(want):
        """On the other articles: (question, the pointing heads' own request, the learned one)."""
        got = []
        with torch.no_grad():
            for c in range(0, len(watch), 64):
                some = watch[c:c + 64]
                m, k, there, more = side_by_side(some, want.words)
                logp = want(m, k, there=there, **more)
                far = loss_of(logp, some).tolist()
                heads = more["point"].exp().cpu().double().numpy() if "point" in more else [None] * len(some)
                got += [(e, i, None if h is None else h[:len(e["k"])], np.exp(s[:len(e["k"])]), f) for (e, i), h, s, f in zip(some, heads, logp.cpu().double().numpy(), far)]
        return got

    def shelf(want):
        """How often a question finds its own one among 300 texts of the other articles, first and among the first three."""
        one = list({id(e): (e, i) for e, i in watch}.values())[:300]
        with torch.no_grad():
            keys, asked, there = [], [], []
            for c in range(0, len(one), 50):
                m, k, on, more = side_by_side(one[c:c + 50], want.words)
                keys += [k[j, :int(on[j].sum())] for j in range(len(k))]
                asked.append((m, more.get("words")))
            keys = want.shelf(keys, dev)
            fits = torch.cat([want.fits(m, w, keys) for m, w in asked])
            place = (fits > fits.diagonal()[:, None]).sum(1)
        return f"its own text among {len(one)}: first {100 * (place < 1).float().mean():.1f}%, among three {100 * (place < 3).float().mean():.1f}%"

    def report(got, which, title):
        row = [f"{100 * np.mean([found(x[which], x[0]['at'][x[1]], share)[0] for x in got]):.1f}" for share in (0.05, 0.1, 0.2)]
        return f"{title}: the whole answer among 5 / 10 / 20% asked for: {' / '.join(row)}%"
    table = {}
    for name, opts in [(x, dict(o.split("=") for o in x.split(",") if o)) for x in args.tries.split(";")]:
        torch.manual_seed(0)
        rng, steps, drop = random.Random(0), int(opts.get("steps", args.steps)), float(opts.get("drop", args.drop))
        want = Want(dev, size=len(asks[0][0]["m"][0]), numbers=int(opts.get("numbers", args.numbers)), near=int(opts.get("near", args.near)), heads=not alone and opts.get("heads", "1") == "1",
                    words=int(opts.get("words", args.words)), axes=torch.load(out / "axes.pt") if alone else None)
        if args.start:   # goes on from what was learned before
            want = Want(dev, args.start)
            if want.words and len(want.loud) == 2:   # learned without "anywhere in the text"
                want.loud = torch.cat([want.loud, want.loud.new_tensor([-3.0])])
        if args.spell and not want.spells:
            want.spell()
        for x in sum(want.learned(), []):
            x.requires_grad_()
        wide, small = want.learned()
        opt = torch.optim.AdamW([{"params": wide, "weight_decay": float(opts.get("decay", 0.01))}, {"params": small, "weight_decay": 0.0}], lr=float(opts.get("lr", args.lr)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
        t0, mean, thin, among, by = time.time(), None, lambda x: torch.nn.functional.dropout(x, drop), int(opts.get("among", args.among)), {}
        for e, i in asks:
            by.setdefault(e["kind"], {}).setdefault(e["title"], {}).setdefault(id(e), []).append((e, i))
        by = [[list(x.values()) for x in y.values()] for y in by.values()]
        if among > 1:
            print("   before: " + shelf(want), flush=True)
        for step in range(1, steps + 1):
            if among > 1:   # half paragraphs, some of an article side by side, half abstracts; a question about each
                some = [x for kind in by for x in [rng.choice(x) for y in rng.sample(kind, min(32, len(kind))) for x in rng.sample(y, min(args.mates, len(y)))][:32]]
            else:
                some = rng.sample(asks, min(64, len(asks)))
            m, k, there, more = side_by_side(some, want.words)
            if want.words:
                w, on = more["words"]
                more["words"] = (torch.cat([torch.nn.functional.dropout(w[..., :MIND], drop / 2), w[..., MIND:]], -1), on)
            m, k = thin(m), torch.cat([thin(k[..., :WIDE]), k[..., WIDE:]], -1)
            if among > 1:   # the places of so many texts compete, its own and the next ones
                a, b = want.keys(k, there)
                loss = loss_of(torch.cat([want.score(m, (a.roll(-r, 0), None if b is None else b.roll(-r, 0)), there=there.roll(-r, 0), **more) for r in range(among)], 1).log_softmax(-1), some).mean()
            else:
                loss = loss_of(want(m, k, there=there, **more), some).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            mean = loss.detach() if mean is None else 0.98 * mean + 0.02 * loss.detach()
            if step % 25 == 0 and dev.type == "mps":
                torch.mps.empty_cache()
            if step % args.look == 0 or step == steps:
                got = look(want)
                if among > 1:
                    print("   " + shelf(want), flush=True)
                print(f"[{name or 'as it is'}] step {step}: loss {mean.item():.3f}, on other articles {np.mean([x[4] for x in got]):.3f}; {report(got, 3, 'the learned request')}; {(time.time() - t0) / step * 1000:.0f} ms per step", flush=True)
        if not table and not alone:
            print("   " + report(got, 2, "the pointing heads alone"), flush=True)
            for few in sorted({x[0]["few"] for x in got}):
                part = [x for x in got if x[0]["few"] == few]
                print(f"   over a glance of {few} tracks ({len(part)} questions): {report(part, 2, 'heads')}; {report(part, 3, 'learned')}", flush=True)
        for kind in ("squad", "abstracts"):
            part = [x for x in got if x[0]["kind"] == kind]
            print(f"   {kind} ({len(part)}): {report(part, 3, 'learned')}", flush=True)
        for sure in (0.5, 0.7, 0.9):
            f = [when_sure(x[3], x[0]["at"][x[1]], sure) for x in got]
            print(f"   as many places as it takes to be {100 * sure:.0f}% sure: the whole answer among them in {100 * np.mean([a for a, _ in f]):.1f}%, {100 * np.mean([b for _, b in f]):.1f}% of the text asked for", flush=True)
        table[name] = np.mean([found(x[3], x[0]["at"][x[1]], 0.1)[0] for x in got])
        want.save(out / ("want.pt" if len(table) == 1 else f"want-{len(table)}.pt"))
        print(f"   sharpness {want.warm[0].exp().item():.2f}" + (f", weight of the pointing heads {want.warm[1].item():.2f}" if want.heads else "")
              + (f", of the question's words within {' / '.join(map(str, AROUND))} places and anywhere {' / '.join(f'{x:.2f}' for x in want.loud.exp().tolist())}" if want.words else ""), flush=True)
    (out / "learned.json").write_text(json.dumps({"config": vars(args), "whole answer among 10%": table}, indent=1))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--gather", action="store_true")
    p.add_argument("--learn", action="store_true")
    p.add_argument("--alone", action="store_true", help="with --gather: the question comes without a glance")
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--asks", default="runs/asks/squad-c.pt,runs/asks/abstracts-c0.pt,runs/asks/abstracts-c1.pt,runs/asks/abstracts-c2.pt")
    p.add_argument("--line", default="runs/talk/line.pt", help="the line that the glances come over")
    p.add_argument("--glances", default="8,16,32,64", help="tracks of the glance, by lot for every text; 0: no glance")
    p.add_argument("--at-once", type=int, default=1, help="with --gather: texts that go through together")
    p.add_argument("--heads", default="runs/glance/heads.json:5")
    p.add_argument("--texts", type=int, default=0, help="with --gather: only so many texts (0: 6,000, half of them SQuAD paragraphs, half study abstracts; with --alone all there are)")
    p.add_argument("--more", type=int, default=0, help="with --gather: so many further paragraphs of SQuAD's training half")
    p.add_argument("--start", default="", help="with --learn: a request to go on from (its sizes count)")
    p.add_argument("--spell", action="store_true", help="with --learn after --alone, and --words: the vectors of the question's pieces also say which word pieces they are")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--look", type=int, default=1000)
    p.add_argument("--numbers", type=int, default=320, help="how many say what is wanted")
    p.add_argument("--words", type=int, default=0, help="and how many go with every piece of the question (only with --alone)")
    p.add_argument("--near", type=int, default=2, help="a place's key is made of so many neighbours on each side, too")
    p.add_argument("--drop", type=float, default=0.5)
    p.add_argument("--among", type=int, default=1, help="with --learn after --alone: the places of so many texts compete, to find the text, too")
    p.add_argument("--mates", type=int, default=4, help="with --among: up to so many paragraphs of the same article")
    p.add_argument("--tries", default="", help="ways to learn, separated by ;: options like heads=0,numbers=64,drop=0.3 instead of the ones above (the first one is kept as want.pt)")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cpu:
        import run
        import torch
        run.pick_device = lambda: torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.gather:
        (gather_alone if args.alone else gather)(args, out)
    if args.learn:
        learn(args, out)


if __name__ == "__main__":
    main()
