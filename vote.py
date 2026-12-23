"""Votes: every model keeps its own source, and they write one answer together, letter by letter. Nothing is trained.

The rival to handing over memories (real.py). A question goes to every reader; nobody is told whose source it is about.
For each next byte of the answer, a reader gives two sets of probabilities: with its source, and with "No text is
available." in its place. How much the source changes them (context-aware decoding, https://arxiv.org/abs/2305.14739)
says how much the reader knows here. The models cut text into different pieces (" Zürich" is one piece for LFM2, three for
Qwen), so they vote on bytes, which they share: a byte's probability is the sum over every way the model could have
spelled the answer so far (https://arxiv.org/abs/2506.14123; ways below 0.1% are dropped).

Rules (--rules): how the readers' probabilities become one
  mean       the average
  product    the average of the logarithms
  evidence   each reader's log(with / without), summed, plus the average without: Bayes' rule for independent sources
  effect     the average, weighted by how far the source moved each reader (Jensen-Shannon divergence) at this byte
  trust:b:e  the average, weighted by how much better each source explains the question (to the power b) and the answer so
             far than no source does; a share e of the weight is spread evenly again at every byte, so the lead can change

Sources are SQuAD paragraphs (real.py's, with its questions), in groups as large as the team, one source per reader. With
--topic mixed, a group's sources come from different articles; with --topic same, each scored paragraph is mixed with
others of its own article, as in a review of one topic. Rotations swap who reads what. Compared with:
  right reader    the one that read the paragraph the question is about, answering alone: the ceiling for any vote
  wrong readers   the others, alone: what guessing from an unrelated source is worth
  surest          a router: everyone answers alone, the most probable answer wins
  question        a router: the reader whose source makes the question itself most likely, against no source
  question+answer a router: the same, with the reader's own answer counted too
  keywords        a router without any model: the source sharing the rarest words with the question
  one reads all   (--all) one model gets all the group's sources as one text
  memories        (--memory) one model answers behind another's memories of all the group's sources, each read on its own;
                  "the team's": behind the memory of each reader of --team (maps for all of them needed), one source each
  picks a memory  the same memories kept apart: the one that makes the question most likely answers (rule trust:1:0 with one
                  place behind each memory, all the same model), and names the source

    python3 -I vote.py --out runs/vote-check --check
    python3 -I vote.py --out runs/vote-prompts --try-prompts one,three,chat,chat3
    python3 -I vote.py --out runs/vote-ql --team QL --all QLS --split test
"""
import argparse, json, math, random, sys, time
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import DEMO, NOTHING, grade, load, norm, spread

END = 256   # after the 256 byte values: the answer ends (a line break or a special piece)
SIZES = (8, 32, 64)   # rows per GPU call
STAY = 4   # a reader keeps its place after the question and after every 4 pieces of the answer
DROP = {"below": 1e-3}   # ways of spelling the answer so far with less than this share are dropped
TOWER = DEMO.split("Question:")[0].removeprefix("Message:").strip()
SHOTS = [("Who is the tower named after?", "Gustave Eiffel"), ("How tall is the tower?", "330 metres"),
         ("In which city is the tower?", "Paris")]
SYSTEM = "You answer questions about a message with a few words copied from the message."
TURN = "<|im_start|>{}\n{}<|im_end|>\n"
PROMPTS = {   # before the text, after it
    "one": (DEMO + "Message:", "\nQuestion: {q}\nAnswer:"),   # real.py's
    "three": (f"Message: {TOWER}\n" + "\n".join(f"Question: {q}\nAnswer: {a}" for q, a in SHOTS) + "\n\nMessage:",
              "\nQuestion: {q}\nAnswer:"),
    "chat": (TURN.format("system", SYSTEM) + "<|im_start|>user\nMessage:",
             "\n\nQuestion: {q}<|im_end|>\n<|im_start|>assistant\nAnswer:"),
    "chat3": (TURN.format("system", SYSTEM)
              + "".join(TURN.format("user", f"Message: {TOWER}\n\nQuestion: {q}") + TURN.format("assistant", f"Answer: {a}")
                        for q, a in SHOTS) + "<|im_start|>user\nMessage:",
              "\n\nQuestion: {q}<|im_end|>\n<|im_start|>assistant\nAnswer:"),
}


class Spelling:
    """A model's pieces as bytes, in byte order, so that the pieces starting with given bytes are one slice."""

    def __init__(self, tok):
        printable = [*range(33, 127), *range(161, 173), *range(174, 256)]   # GPT-2's letters for bytes
        table = {chr(b): b for b in printable}
        table |= {chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in printable)}
        special = set(tok.added_tokens_decoder)
        pieces = sorted((bytes(table[c] for c in s), i) for s, i in tok.get_vocab().items() if i not in special)
        self.bytes, self.ids, self.nodes = [b for b, _ in pieces], np.array([i for _, i in pieces]), {}
        assert self.bytes[0] and all(a != b for a, b in zip(self.bytes, self.bytes[1:]))

    def node(self, x):
        """The place of the piece that is exactly x (or None), and for the longer pieces starting with x: their next bytes,
        and where each next byte's slice starts and ends."""
        if x not in self.nodes:
            i = bisect_left(self.bytes, x)
            exact = i if i < len(self.bytes) and self.bytes[i] == x else None
            i += exact is not None
            nexts, starts, ends = [], [], []
            while i < len(self.bytes) and self.bytes[i].startswith(x):
                b = self.bytes[i][len(x)]
                if b < 255:
                    j = bisect_left(self.bytes, x + bytes([b + 1]))
                else:
                    j = next((j for j in range(i, len(self.bytes)) if not self.bytes[j].startswith(x + b"\xff")), len(self.bytes))
                nexts.append(b), starts.append(i), ends.append(j)
                i = j
            self.nodes[x] = exact, np.array(nexts, int), np.array(starts, int), np.array(ends, int)
        return self.nodes[x]


NOW = {"step": None}   # the step being computed (Reader.go)


def patch():
    """Two changes to transformers, for this process only.

    Attention ("texts"): the rows of a step stand behind texts that were read before, many rows behind the same text. Each
    row looks at its text's keys and values, at its own later pieces, and at the new ones, without a copy of the text per
    row (transformers makes one for every row, and again for every head that shares keys).

    LFM2's convolutions: with a cache, transformers continues them one piece at a time only (given more, every new position
    gets the last one's output). These look back over the stored inputs, whatever the number of new pieces, and keep each
    row's own last inputs, not the padding's."""
    import torch
    import torch.nn.functional as F
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.lfm2.modeling_lfm2 import Lfm2ShortConv
    plain, wait = ALL_ATTENTION_FUNCTIONS["sdpa"], torch.mps.synchronize if torch.backends.mps.is_available() else (lambda: None)

    def texts(module, query, key, value, attention_mask, scaling=1.0, **more):
        now, (B, H, W, d), G = NOW["step"], query.shape, key.shape[1]
        if now is None:
            if B * H * W * key.shape[2] > 1e7:
                wait()   # what the layers before left behind is only freed once the GPU is done with it
            return plain(module, query, key, value, attention_mask, scaling=scaling, **more)
        n, layer = H // G * W, len(now.fresh)   # the heads that share keys, side by side
        now.fresh.append(torch.stack((key, value), 1))
        q = (query * scaling).reshape(B, G, n, d)
        kt, vt = now.shelf.kv[layer].index_select(1, now.slots)
        S, R, P = len(now.slots), len(now.arrange) // len(now.slots), kt.shape[2]   # slots of one text each, rows per slot
        if layer % max(1, int(2e8 / (20 * H * W * (S * R * P + B * W)))) == 0:
            wait()
        by_slot = lambda x: x[now.arrange].view(S, R, G, n, -1).transpose(1, 2).reshape(S, G, R * n, -1)
        by_row = lambda x: x.view(S, G, R, n, -1).transpose(1, 2).reshape(S * R, G, n, -1)[now.back]
        parts = [by_row((by_slot(q) @ kt.transpose(-1, -2)).masked_fill(now.hide, -torch.inf))]
        if now.tail is not None:
            k, v = now.tail[:, layer, 0], now.tail[:, layer, 1]
            parts.append((q @ k.transpose(-1, -2)).masked_fill(now.hide_tail, -torch.inf))
        parts.append((q @ key.transpose(-1, -2)).masked_fill(now.later.repeat(H // G, 1), -torch.inf))
        weights = torch.cat(parts, -1).softmax(-1).split([x.shape[-1] for x in parts], -1)
        out = by_row(by_slot(weights[0]) @ vt) + weights[-1] @ value
        if now.tail is not None:
            out = out + weights[1] @ v
        return out.reshape(B, H, W, d).transpose(1, 2), None

    def forward(self, hidden_states, past_key_values=None, attention_mask=None):
        gate, out, x = self.in_proj(hidden_states).transpose(-1, -2).chunk(3, dim=-2)
        x, k, now = gate * x, self.L_cache - 1, NOW["step"]
        x = torch.cat([x.new_zeros(*x.shape[:2], k) if now is None else now.conv[:, len(now.inputs)][..., -k:], x], -1)
        if now is not None:
            last = now.lens[:, None] - 1 + torch.arange(self.L_cache, device=x.device)
            now.inputs.append(x.gather(-1, last[:, None].expand(-1, x.shape[1], -1)))
        elif past_key_values is not None:
            past_key_values.update_conv_state(x[..., -self.L_cache:], self.layer_idx)
        y = out * F.conv1d(x, self.conv.weight, self.conv.bias, groups=self.conv.groups)
        return self.out_proj(y.transpose(-1, -2).contiguous())

    ALL_ATTENTION_FUNCTIONS.register("texts", texts)
    Lfm2ShortConv.forward = forward


class Shelf:
    """Texts as a reader left them: keys and values [layers, 2, texts, heads, pieces, size] in one block (many small ones take
    the GPU four times the room), the convolutions' last inputs [texts, layers, size, 3], how many pieces of each text are
    real, and which places to hide."""

    def __init__(self, kv, conv, lens, hide=None):
        import torch
        self.kv, self.conv, self.lens = kv, conv, lens
        self.hide = (torch.arange(kv.shape[4])[None] >= torch.tensor(lens)[:, None])[:, None, None].to(kv.device) if hide is None else hide

    @classmethod
    def of(cls, cache, lens):
        """From transformers' cache."""
        import torch
        conv = [l.conv_states for l in cache.layers if getattr(l, "conv_states", None) is not None]
        return cls(torch.stack([torch.stack((l.keys, l.values)) for l in cache.layers if getattr(l, "keys", None) is not None]),
                   torch.stack(conv, 1) if conv else None, lens)


def side_by_side(places):
    """The same places on fewer shelves (they may come from several), so that one GPU call can serve many. Only shelves of similar
    length are joined, because the shorter texts get filled up to the longest."""
    import torch
    import torch.nn.functional as F
    piles = []
    for s in sorted({id(p.shelf): p.shelf for p in places}.values(), key=lambda s: s.kv.shape[4]):
        if piles and s.kv.shape[4] <= 1.5 * piles[-1][0].kv.shape[4]:
            piles[-1].append(s)
        else:
            piles.append([s])
    at = {}
    for shelves in piles:
        P, first = shelves[-1].kv.shape[4], 0
        one = shelves[0] if len(shelves) == 1 else Shelf(
            torch.cat([F.pad(s.kv, (0, 0, 0, P - s.kv.shape[4])) for s in shelves], 2),
            torch.cat([s.conv for s in shelves]) if shelves[0].conv is not None else None, [n for s in shelves for n in s.lens],
            torch.cat([F.pad(s.hide, (0, P - s.hide.shape[3]), value=True) for s in shelves]))
        for s in shelves:
            at[id(s)], first = (one, first), first + len(s.lens)
    return [Place(at[id(p.shelf)][0], at[id(p.shelf)][1] + p.row) for p in places]


class Place:
    """Where a reader stands: at the end of a text (a row of its shelf), or `count` pieces further on."""
    __slots__ = ("shelf", "row", "count", "tail", "conv")

    def __init__(self, shelf, row, count=0, tail=None, conv=None):
        self.shelf, self.row, self.count = shelf, row, count
        self.tail, self.conv = tail, conv   # keys and values of those pieces [layers, 2, heads, room, size]; the convolutions' last inputs


class Reader:
    """One frozen model: reads a text once, then says what may come next after any question and beginning of an answer."""

    def __init__(self, key, dtype, prompt):
        from hub import Party
        self.key, self.R = key, Party(key, 0.5, dtype)
        self.R.model.config._attn_implementation = "texts"
        self.spell, self.order, self.heads = Spelling(self.R.tok), None, {}
        self.use(prompt)

    def use(self, prompt):
        self.head, self.ask = PROMPTS[prompt]

    def go(self, shelf, rows, part, w, real=None, tail=None, counts=None, conv=None):
        """New pieces through the model. Row i stands behind text rows[i] of the shelf and behind the counts[i] pieces in tail[i],
        and takes in part[i], filled up to w. Rows from `real` on only fill the batch. Returns the final states, and the new keys
        and values [rows, layers, 2, heads, w, size] and convolutions' last inputs."""
        import torch
        dev, behind = self.R.device, {}
        for i in range(len(part) if real is None else real):
            behind.setdefault(rows[i], []).append(i)
        _, R = min((sum(-(-len(v) // r) for v in behind.values()) * (r + 1), r) for r in (1, 2, 4, 8, 16))
        slots = [(c, v[i:i + R]) for c, v in behind.items() for i in range(0, len(v), R)]
        slots += [(slots[0][0], [])] * (next(z for z in (2, 4, 8, 16, 32, 64) if z >= len(slots)) - len(slots))
        arrange, back = [], [0] * len(part)
        for s, (_, v) in enumerate(slots):
            for r in range(R):
                arrange.append(v[r] if r < len(v) else 0)
                if r < len(v):
                    back[v[r]] = s * R + r
        T = lambda x: torch.tensor(x, device=dev)
        now = SimpleNamespace(shelf=shelf, slots=T([c for c, _ in slots]), arrange=T(arrange), back=T(back), tail=tail, conv=conv, fresh=[], inputs=[],
                              lens=T([len(r) for r in part]), later=torch.ones(w, w, dtype=torch.bool, device=dev).triu(1))
        now.hide = shelf.hide[now.slots]
        counts = counts or [0] * len(part)
        if tail is not None:
            now.hide_tail = (torch.arange(tail.shape[4])[None] >= torch.tensor(counts)[:, None])[:, None, None].to(dev)
        if conv is None and shelf.conv is not None:
            now.conv = shelf.conv[T(rows)]
        first = torch.tensor([shelf.lens[c] + n for c, n in zip(rows, counts)])
        NOW["step"] = now
        h = self.R.model.model(input_ids=T([r + [self.R.eos] * (w - len(r)) for r in part]), position_ids=(first[:, None] + torch.arange(w)[None]).to(dev),
                               use_cache=False).last_hidden_state
        NOW["step"] = None
        return h, torch.stack(now.fresh, 1), torch.stack(now.inputs, 1) if now.inputs else None

    def read(self, texts, heads=None):
        """One Place per text, each behind the reader's head (what comes before a text) or its own. Heads are only read once."""
        import torch
        import torch.nn.functional as F
        heads = heads or [self.head] * len(texts)
        kinds = tuple(dict.fromkeys(heads))
        with torch.no_grad():
            if kinds not in self.heads:
                ids = [self.R.bos + self.R.ids(h) for h in kinds]
                caches = [self.R.model.model(input_ids=torch.tensor([r], device=self.R.device), use_cache=True).past_key_values for r in ids]
                one, w = [Shelf.of(c, [len(r)]) for c, r in zip(caches, ids)], max(map(len, ids))
                self.heads[kinds] = Shelf(torch.cat([F.pad(x.kv, (0, 0, 0, w - x.kv.shape[4])) for x in one], 2),
                                          torch.cat([x.conv for x in one]) if one[0].conv is not None else None, [len(r) for r in ids])
            before, ids = self.heads[kinds], [self.R.ids(" " + t) for t in texts]
            order, W = sorted(range(len(texts)), key=lambda i: len(ids[i])), max(map(len, ids))
            W += -W % 128
            H = before.kv.shape[4]
            kv, conv = before.kv.new_zeros(*before.kv.shape[:2], len(texts), before.kv.shape[3], H + W, before.kv.shape[5]), [None] * len(texts)
            while order:
                longest = len(ids[order[-1]])
                n = max(1, min(8, 3000 // (longest + 63))) if longest <= 1024 else 1
                part, order = order[-n:], order[:-n]   # texts of similar length together
                w = max(len(ids[i]) for i in part)
                w += -w % 128
                rows = [kinds.index(heads[i]) for i in part]
                if longest <= 1024:
                    _, fresh, last = self.go(before, rows, [ids[i] for i in part], w)
                else:   # a long text, 512 pieces at a time: attention's table grows with the square of the length
                    fresh = last = None
                    for s in range(0, w, 512):
                        _, new, last = self.go(before, rows, [ids[part[0]][s:s + 512]], min(512, w - s), None, fresh, [s], last)
                        fresh = new if fresh is None else torch.cat([fresh, new], 4)
                at = torch.tensor(part, device=kv.device)
                kv[:, :, at, :, :H] = before.kv[:, :, torch.tensor(rows, device=kv.device)]
                kv[:, :, at, :, H:H + w] = fresh.permute(1, 2, 0, 3, 4, 5)
                for j, i in enumerate(part):
                    conv[i] = None if last is None else last[j]
        hide = torch.tensor([[p >= before.lens[kinds.index(h)] if p < H else p - H >= len(r) for p in range(H + W)] for h, r in zip(heads, ids)])
        shelf = Shelf(kv, torch.stack(conv) if conv[0] is not None else None, [before.lens[kinds.index(h)] + len(r) for h, r in zip(heads, ids)],
                      hide[:, None, None].to(kv.device))
        return [Place(shelf, i) for i in range(len(texts))]

    def explain(self, places, asks, chunk=32):
        """How likely each question (its pieces from the second on) is behind each place: log-probabilities [places, asks]. The same numbers as ahead()
        gives when it scores the pieces, several times faster: nothing else is computed, and rows behind the same text go together."""
        import torch
        dev, out = self.R.device, np.zeros((len(places), len(asks)))
        order = sorted(range(len(asks)), key=lambda i: len(asks[i]))   # questions of the same length together
        with torch.no_grad():
            for k in range(0, len(order), chunk):
                some = order[k:k + chunk]
                part = [asks[i] for i in some]
                part += part[-1:] * (chunk - len(part))   # few distinct sizes: the GPU keeps memory for every new one
                w = max(map(len, part))
                w += -w % 16
                at, to, y = (torch.tensor(v, device=dev) for v in zip(*[(i, j, r[j + 1]) for i, r in enumerate(part) for j in range(len(r) - 1)]))
                for p, place in enumerate(places):
                    h, _, _ = self.go(place.shelf, [place.row] * chunk, part, w)
                    lp = []
                    for s in range(0, len(y), 256):
                        z = self.R.model.lm_head(h[at[s:s + 256], to[s:s + 256]]).float()
                        lp.append(z.gather(1, y[s:s + 256, None])[:, 0] - z.logsumexp(-1))
                    out[p, some] = torch.zeros(chunk, device=dev).index_add_(0, at, torch.cat(lp)).cpu().numpy()[:len(some)]
        return out

    def ahead(self, asks, chunk=SIZES[-1]):
        """asks: [(place, pieces that follow, whether to stay there, whether to score the pieces)]. For each: the next piece's
        probabilities (a running sum in byte order), the probability of ending here, the pieces' own log-probability (from the
        second on; else None) and the new place (else None)."""
        import torch
        import torch.nn.functional as F
        out, model, dev, piles = [None] * len(asks), self.R.model, self.R.device, {}
        if self.order is None:
            self.order = torch.tensor(self.spell.ids, device=dev)
        for i, (place, pieces, *_) in enumerate(asks):
            piles.setdefault((id(place.shelf), place.tail is None, len(pieces) > STAY), []).append(i)
        for which in [pile[c:c + n] for (_, _, long), pile in piles.items() for n in [16 if long else chunk] for c in range(0, len(pile), n)]:
            # few distinct sizes: the GPU keeps memory for every new one (5 GB within minutes)
            at = which + which[-1:] * (next(z for z in SIZES if z >= len(which)) - len(which))
            places, part, real = [asks[i][0] for i in at], [asks[i][1] for i in at], len(which)
            w, lens = max(map(len, part)), [len(r) for r in part]
            w = STAY if w <= STAY else w + -w % 32
            with torch.no_grad():
                room = max(0 if q.tail is None else q.tail.shape[3] for q in places)
                tail = torch.stack([F.pad(q.tail, (0, 0, 0, room - q.tail.shape[3])) for q in places]) if room else None
                h, fresh, last = self.go(places[0].shelf, [q.row for q in places], part, w, real, tail, [q.count for q in places],
                                         None if places[0].conv is None else torch.stack([q.conv for q in places]))
                p = model.lm_head(h[torch.arange(len(part), device=dev), torch.tensor(lens, device=dev) - 1]).float().softmax(-1)[:, self.order]
                p = p.cpu().double().numpy()[:real]
                lls = [0.0 if asks[i][3] else None for i in which]
                cells = [(i, j, r[j + 1]) for i, r in enumerate(part[:real]) if asks[which[i]][3] for j in range(len(r) - 1)]
                for s in range(0, len(cells), 64):
                    b, t, y = (torch.tensor(v + v[-1:] * (64 - len(v)), device=dev) for v in zip(*cells[s:s + 64]))
                    lp = model.lm_head(h[b, t]).float().log_softmax(-1).gather(1, y[:, None])[:, 0].cpu().tolist()
                    for (i, _, _), v in zip(cells[s:s + 64], lp):
                        lls[i] += v
                stay = [i for i in range(real) if asks[which[i]][2]]
                if stay:   # what these rows now know after their texts, without gaps
                    fresh = fresh if tail is None else torch.cat([tail, fresh], 4)
                    full = max(places[i].count + lens[i] for i in stay)
                    full += -full % 64
                    take = torch.tensor([[*range(places[i].count), *range(room, room + lens[i]), *[0] * (full - places[i].count - lens[i])] for i in stay], device=dev)
                    fresh = fresh[torch.tensor(stay, device=dev)].gather(4, take[:, None, None, None, :, None].expand(-1, *fresh.shape[1:4], -1, fresh.shape[5]))
            sums = np.concatenate([np.zeros((real, 1)), np.cumsum(p, 1)], 1)
            for i, a in enumerate(which):
                q, new = places[i], None
                if asks[a][2]:
                    new = Place(q.shelf, q.row, q.count + lens[i], fresh[stay.index(i)], None if last is None else last[i])
                out[a] = (sums[i], max(0.0, 1.0 - sums[i, -1]), lls[i], new)
        return out


class Walk:
    """Every way one reader could have spelled the answer so far, in one context: (pieces, weight, bytes of the next piece
    already written). Weights are set so that all continuations together have probability 1."""

    def __init__(self, spell, memo, key):
        self.spell, self.memo, self.key = spell, memo, key
        self.ways, self.text, self.ll = [((), 1.0, b"")], b"", 0.0

    def wants(self):
        return [(*self.key, t) for t, *_ in self.ways if (*self.key, t) not in self.memo]

    def dist(self):
        """The next byte's probabilities [257]; a line break counts as the end."""
        p = np.zeros(257)
        for t, w, x in self.ways:
            sums, end, *_ = self.memo[(*self.key, t)]
            _, nexts, starts, ends = self.spell.node(x)
            p[nexts] += w * (sums[ends] - sums[starts])
            if not x:
                p[END] += w * end
        p[END] += p[10]
        p[10] = 0.0
        return p

    def push(self, c, p):
        """The answer goes on with byte c, which had probability p."""
        self.ll += math.log(max(p, 1e-12))
        if c == END:
            return
        self.text += bytes([c])
        new = []
        for t, w, x in self.ways:
            sums, x = self.memo[(*self.key, t)][0], x + bytes([c])
            exact, nexts, starts, ends = self.spell.node(x)
            if len(nexts):
                new.append((w * (sums[ends[-1]] - sums[starts[0]]), t, w, x))
            if exact is not None:
                m = w * (sums[exact + 1] - sums[exact])
                new.append((m, t + (int(self.spell.ids[exact]),), m, b""))
        total = sum(m for m, *_ in new)
        if total < 1e-12:   # the others chose a byte this reader thinks impossible: start again from its usual spelling
            self.ways = [(None, 1.0, b"")]
            return
        new = [v for v in new if v[0] >= DROP["below"] * total]
        total = sum(m for m, *_ in new)
        self.ways = [(t, w / total, x) for _, t, w, x in new]


def mix(rule, P, N, w):
    """The team's probabilities for the next byte, from each reader's with its source (P) and without (N) [readers, 257]."""
    kind = rule.split(":")[0]
    if kind == "solo":
        return P[0]
    if kind == "mean":
        return P.mean(0)
    if kind == "trust":
        return w @ P
    if kind == "effect":
        mid = (P + N) / 2 + 1e-12
        d = 0.5 * (P * np.log((P + 1e-12) / mid) + N * np.log((N + 1e-12) / mid)).sum(1).clip(0) + 1e-9
        return d @ P / d.sum()
    A, B = np.log(P + 1e-6), np.log(N + 1e-6)
    s = A.mean(0) if kind == "product" else (A - B).sum(0) + B.mean(0)
    s = np.exp(s - s.max())
    return s / s.sum()


def write(jobs, contexts, memo, max_bytes, keep=1000):
    """Answers, written byte by byte. jobs: [{"rule", "team": [(reader, context name with its source, without)], "q"}] (one
    writer alone may leave out the context without: its evidence is then 0), or
    "ask" in place of "q": the words between the source and the answer; contexts: {name: Place}, a name being
    (reader key, source). A job's own "max" replaces max_bytes; memo holds the last `keep` predictions (a megabyte each) for
    jobs that go the same way. Each job gets "said", and per reader "asked" (how much
    better its source explains the question than none, in nats), "wrote" (the same for the answer) and "ll" (the answer's
    log-probability with its source)."""
    for j in jobs:
        j["walks"] = [[Walk(r.spell, memo, (name, j.get("ask") or r.ask.format(q=j["q"]))) for name in names] for r, *names in j["team"]]
        j["w"], j["text"] = None, b""
    live, readers = list(jobs), {r.key: r for j in jobs for r, *_ in j["team"]}

    def fill():
        need = {}
        if len(memo) > keep:
            used = {(*w.key, u) for j in live for ws in j["walks"] for w in ws for t, *_ in w.ways if t is not None for u in (t, t[:(len(t) - 1) // STAY * STAY])}
            for key in [key for key in list(memo)[:len(memo) - keep // 2] if key not in used]:
                del memo[key]
        for j in live:
            for (r, *_), ws in zip(j["team"], j["walks"]):
                for w in ws:
                    if w.ways[0][0] is None:   # see Walk.push
                        w.ways = [(tuple(r.R.ids(w.text.decode("utf-8", "ignore"))), 1.0, b"")]
                    for key in w.wants():
                        need.setdefault(key[0][0], {}).setdefault(key, None)   # (True, if another job wants its question scored)
                    if j["w"] is None and len(ws) > 1:   # a vote starts: how likely was the question?
                        key = (*w.key, ())
                        if key in need.get(key[0][0], {}) or memo[key][2] is None:
                            need.setdefault(key[0][0], {})[key] = True
        for k, keys in need.items():
            r, asks = readers[k], []
            for (name, ask, t), score in keys.items():
                cut = (len(t) - 1) // STAY * STAY   # from the last place it kept, if that is still in memory
                kept = memo.get((name, ask, t[:cut])) if t else None
                asks.append((*((kept[3], list(t[cut:])) if kept else (contexts[name], r.R.ids(ask) + list(t))), len(t) % STAY == 0, bool(score)))
            for key, got in zip(keys, r.ahead(asks)):
                memo[key] = got

    while live:
        fill()
        for j in live:
            if j["w"] is None:
                j["asked"] = [memo[(*ws[0].key, ())][2] - memo[(*ws[1].key, ())][2] if len(ws) > 1 else 0.0 for ws in j["walks"]]
                s = np.array(j["asked"]) * (float(j["rule"].split(":")[1]) if j["rule"].startswith("trust") else 0.0)
                j["w"] = np.exp(s - s.max()) / np.exp(s - s.max()).sum()
            while all(w.ways[0][0] is not None and not w.wants() for ws in j["walks"] for w in ws):
                P, N = (np.stack([ws[k].dist() for ws in j["walks"]]) for k in (0, -1))
                c = int(mix(j["rule"], P, N, j["w"]).argmax()) if len(j["text"]) < j.get("max", max_bytes) else END
                for m, ws in enumerate(j["walks"]):
                    for w, p in zip(ws, (P, N)):
                        w.push(c, p[m, c])
                if j["rule"].startswith("trust"):
                    share = float(j["rule"].split(":")[2])
                    w = j["w"] * (P[:, c] + 1e-4) / (N[:, c] + 1e-4)
                    j["w"] = (1 - share) * w / w.sum() + share / len(w)
                if c == END:
                    j["said"] = j["text"].decode("utf-8", "replace").strip()
                    j["wrote"], j["ll"] = [ws[0].ll - ws[-1].ll for ws in j["walks"]], [ws[0].ll for ws in j["walks"]]
                    break
                j["text"] += bytes([c])
        live = [j for j in live if "said" not in j]
    for j in jobs:
        del j["walks"]
    return jobs


def memories(spec, readers):
    """{route name: Memories} for --memory. A sender that is not among the readers is loaded in half precision, as in training."""
    import torch
    from hub import Party
    from memory import Memories
    out, senders = {}, {}
    for s, r, path in (v.split(":") for v in spec.split(",") if v):
        if s not in senders:
            senders[s] = readers[s].R if s in readers else Party(s, 0.5, torch.bfloat16)
        out[f"{r} from {s}'s memories"] = Memories(readers[r], senders[s], path)
    return out


def team_memories(recall, team):
    """{"<reader> from the team's memories": [each reader's Memories]}, for every answering model that can read the whole team."""
    out = {}
    for r in dict.fromkeys(m.reader.key for m in recall.values()):
        by = {m.S.key: m for m in recall.values() if m.reader.key == r}
        if len(set(team)) > 1 and set(team) <= set(by):
            out[f"{r} from the team's memories"] = [by[x] for x in team]
    return out


def choose(rows, level=None, letters=0):
    """The answer to give, out of one per memory (or text): the one that is most likely together with the question. rows: each with
    "asked" (how much better its source explains the question than no source does, in nats), "ll" (the answer's log-probability
    behind the source), "said" and "who" (whose memory). level: {who: "asked" behind an unrelated memory, on average}. It differs between
    the senders by more than right and wrong memories do (every model's memories disturb the reader in their own way), so it is
    taken off before memories of different senders are compared.
    letters: count every answer's log-probability as if it had this many letters. Without it (0: as it is) a long right answer loses against a short
    wrong one from another source, simply because every letter costs something."""
    said = lambda r: r["ll"] * letters / max(1, len(r["said"])) if letters else r["ll"]
    return max(rows, key=lambda r: r["asked"] - (level or {}).get(r["who"], 0.0) + said(r))


def levels(spec):
    """"S=-9.4,L=-28.5" as {who: nats}."""
    return {k: float(v) for k, v in (x.split("=") for x in spec.split(",") if x)}


class Log:
    """Answers, written a whole batch at a time; a run that stopped (the GPU keeps some memory for every new array size, for as
    long as the process lives) picks up after its last whole batch when started again with the same settings."""

    def __init__(self, out, args):
        old = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
        free = {"batch": 0, "level": ""}   # settings that change nothing in the answers
        self.path, same = out / "answers.jsonl", {**old, **free} == {**vars(args), **free}
        self.rows, self.new, self.done = {}, [], -1
        if self.path.exists() and same:
            for line in open(self.path):
                self.add(json.loads(line))
            self.new, self.done = [], max((r["group"] for rows in self.rows.values() for r in rows), default=-1)
            print(f"continues after group {self.done + 1}", flush=True)
        else:
            self.path.write_text("")
        (out / "config.json").write_text(json.dumps(vars(args), indent=1))

    def add(self, row):
        self.rows.setdefault(row["route"], []).append(row)
        self.new.append(row)

    def save(self):
        with open(self.path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in self.new))
        self.new = []


def spans(rows, route, against=None, key="right", n=4000, seed=0):
    """The mean of rows[route] (minus another route's), and its 95% interval, resampling whole groups of sources."""
    per = {}
    for at, name in ((0, route), (2, against)):
        for r in rows.get(name, []):
            g = per.setdefault(r["group"], [0.0, 0, 0.0, 0])
            g[at] += r[key]
            g[at + 1] += 1
    a = np.array(list(per.values()))
    mean = lambda s: s[..., 0] / s[..., 1] - (s[..., 2] / s[..., 3] if against else 0.0)
    pick = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
    lo, hi = np.percentile(mean(a[pick].sum(1)), [2.5, 97.5])
    return float(mean(a.sum(0))), float(lo), float(hi)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--team", default="QL", help="one letter per source: Q Qwen, S SmolLM2, L LFM2 (QQ: two contexts of one Qwen)")
    p.add_argument("--all", default="", help="models that also read all of a group's sources as one text, e.g. QLS")
    p.add_argument("--memory", default="", help="sender:reader:maps file (real.py's), comma-separated: see memories")
    p.add_argument("--only-memory", action="store_true", help="only the memory routes (and --all): --team then just says who reads which source")
    p.add_argument("--together", default="", help="with --only-memory and one source: all memories of it answer together by these rules, e.g. mean,product")
    p.add_argument("--level", default="", help="with --only-memory: S=-9.4,L=-28.5, see choose (printed by a run on --split watch)")
    p.add_argument("--rules", default="mean,product,evidence,effect,trust:1:0")
    p.add_argument("--prompt", default="Q=one,S=one,L=one", help="each model's prompt (PROMPTS)")
    p.add_argument("--split", default="watch", choices=["watch", "test"], help="watch: train articles, to choose with; test: real.py's 404 questions")
    p.add_argument("--watch", type=int, default=48, help="watch paragraphs (of 12 train articles)")
    p.add_argument("--rotations", type=int, default=0, help="who reads what: this many shifts (0: all; one model alone needs one)")
    p.add_argument("--topic", default="mixed", choices=["mixed", "same"], help="a group's sources: different articles, or one article")
    p.add_argument("--groups", type=int, default=0, help="only the first groups")
    p.add_argument("--batch", type=int, default=4, help="groups at a time")
    p.add_argument("--try-prompts", default="", help="score each model of --team alone on its paragraph, with each of these prompts")
    p.add_argument("--check", action="store_true", help="test the caches and the byte probabilities")
    p.add_argument("--max-bytes", type=int, default=80)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--bf16", action="store_true", help="half precision (rounds the probabilities coarsely)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    import torch
    if args.cpu:
        torch.backends.mps.is_available = lambda: False
        torch.cuda.is_available = lambda: False
    patch()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out, args)
    prompts = dict(v.split("=") for v in args.prompt.split(","))
    readers = {k: Reader(k, torch.bfloat16 if args.bf16 else torch.float32, prompts[k]) for k in dict.fromkeys(("" if args.only_memory else args.team) + args.all + "".join(v.split(":")[1] for v in args.memory.split(",") if v))}
    dev = next(iter(readers.values())).R.device
    sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)
    empty = torch.mps.empty_cache if dev.type == "mps" else (lambda: None)

    train = load("train", 1, 1000)
    titles = set(random.Random(args.seed + 5).sample(sorted(train), 12))   # as real.py's
    arts = load("dev", 3, 1000) if args.split == "test" else {t: train[t] for t in titles}
    texts = spread(arts, 96 if args.split == "test" else args.watch, 5, random.Random(args.seed + (6 if args.split == "test" else 7)))

    if args.check:
        return check(readers, texts, args, out)

    recall = memories(args.memory, readers)
    crew = team_memories(recall, args.team)
    k = len(args.team)
    picks = {name.replace(" from ", " picks from "): [name] * k for name in recall if k > 1}
    for name, ms in crew.items():
        picks[name.replace(" from ", " picks from ")] = [next(n for n, m in recall.items() if m is x) for x in ms]

    if args.try_prompts:
        res = {}
        for k, r in readers.items():
            for name in args.try_prompts.split(","):
                r.use(name)
                got, t0 = [], time.time()
                for b in range(0, len(texts), 8):
                    part = range(b, min(b + 8, len(texts)))
                    ctx = {(k, i): c for i, c in zip(part, r.read([texts[i]["text"] for i in part]))}
                    asked = [(i, q, g) for i in part for _, q, g in texts[i]["qs"]]
                    jobs = write([{"rule": "solo", "team": [(r, (k, i))], "q": q} for i, q, _ in asked], ctx, {}, args.max_bytes)
                    got += [(*grade(j["said"], g), j["said"]) for j, (_, _, g) in zip(jobs, asked)]
                    empty()
                row = {"right": np.mean([g[0] for g in got]), "f1": np.mean([g[1] for g in got]), "em": np.mean([g[2] for g in got]),
                       "questions": len(got), "most said": Counter(g[3] for g in got).most_common(3)}
                res[f"{k} {name}"] = row
                print(f"{k} {name}: " + ", ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items())
                      + f"  ({time.time() - t0:.0f} s)", flush=True)
                (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
        return

    # keywords: how rare each word is in the train paragraphs
    seen = Counter(w for ps in train.values() for e in ps for w in set(norm(e["text"]).split()))
    total = sum(map(len, train.values()))
    rare = lambda w: math.log((total + 1) / (seen[w] + 1))
    k = len(args.team)
    groups = []   # (the sources, [(the source it is about, question id, question, accepted answers)])
    if args.topic == "mixed":
        for g in range(0, len(texts) - k + 1, k):
            groups.append((texts[g:g + k], [(j, *q) for j, e in enumerate(texts[g:g + k]) for q in e["qs"]]))
        assert all(len({e["title"] for e in g}) == k for g, _ in groups), "two sources of one article in a group"
    else:
        rng = random.Random(args.seed + 9)
        more = load("dev" if args.split == "test" else "train", 1, 1000)   # an article short of k - 1 others: its paragraphs with fewer
        for e in texts:                                                    # questions too, then paragraphs of other articles
            others = [o for o in arts[e["title"]] if o["text"] != e["text"]]
            for spare in ([o for o in more[e["title"]]], [o for t in sorted(more) if t != e["title"] for o in more[t][:1]]):
                if len(others) < k - 1:
                    others += [o for o in spare if o["text"] not in {x["text"] for x in [e, *others]}]
            others = rng.sample(others, k - 1) if len(others) > k - 1 else others[:k - 1]
            j = rng.randrange(k)
            groups.append((others[:j] + [e] + others[j:], [(j, *q) for q in e["qs"]]))
    groups = groups[:args.groups or None]
    turns = args.rotations or (k if len(set(args.team)) > 1 else 1)
    rules, rows, t0, spent = [r for r in args.rules.split(",") if r], log.rows, time.time(), Counter()
    own = "" if args.only_memory else args.team
    if args.only_memory:
        rules = []
    print(f"team {args.team}, {len(groups)} groups of {k} sources ({args.topic} topics), {turns} rotations, {sum(len(q) for _, q in groups)} "
          f"questions, on {dev}; prompts {args.prompt}", flush=True)
    def note(route, it, said, named=None, **more):
        gi, turn, _, j, qid, _, gold = it
        right, f1, em = grade(said, gold)
        row = {"route": route, "group": gi, "turn": turn, "id": qid, "said": said, "right": right, "f1": round(f1, 3), "em": em,
               "named": None if named is None else bool(named == j), **more}
        log.add(row)

    for b in range(log.done + 1, len(groups), args.batch):
        batch, t = range(b, min(b + args.batch, len(groups))), time.time()
        contexts, jobs = {}, []
        for x in dict.fromkeys(own):
            at = [(gi, j) for gi in batch for j in range(k)]
            contexts |= {(x, a): c for a, c in zip([*at, "none"], readers[x].read([groups[gi][0][j]["text"] for gi, j in at] + [NOTHING]))}
        for x in args.all:
            at = [(gi, turn) for gi in batch for turn in range(turns)]
            whole = readers[x].read(["\n".join(groups[gi][0][(m + turn) % k]["text"] for m in range(k)) for gi, turn in at])
            contexts |= {(x, ("all", *a)): c for a, c in zip(at, whole)}
        for name, m in recall.items():
            at = [(gi, turn) for gi in batch for turn in range(1 if args.only_memory else turns)]
            behind = m.read([[groups[gi][0][(i + turn) % k]["text"] for i in range(k)] for gi, turn in at], PROMPTS["one"][0])   # as in training
            contexts |= {(m.reader.key, (name, *a)): c for a, c in zip(at, behind)}
        for name, ms in crew.items():   # reader m has the group's source (m + turn) % k
            at = [(gi, turn) for gi in batch for turn in range(turns)]
            behind = ms[0].read([[groups[gi][0][(i + turn) % k]["text"] for i in range(k)] for gi, turn in at], PROMPTS["one"][0], [ms] * len(at))
            contexts |= {(ms[0].reader.key, (name, *a)): c for a, c in zip(at, behind)}
        for name, m in recall.items():   # each memory on its own
            at = [(gi, j) for gi in batch for j in range(k)]
            contexts |= {(m.reader.key, (name, "alone", *a)): c for a, c in zip(at, m.read([[groups[gi][0][j]["text"]] for gi, j in at], PROMPTS["one"][0]))}
            if (m.reader.key, "no memory") not in contexts:   # (needed even for one source: a vote compares with it)
                contexts[(m.reader.key, "no memory")] = m.reader.read([NOTHING], [PROMPTS["one"][0]])[0]
        for m in recall.values():
            m.known.clear()
        for x in readers:
            names = [n for n in contexts if n[0] == x]
            contexts |= dict(zip(names, side_by_side([contexts[n] for n in names])))
        sync()
        spent["read"], t = spent["read"] + time.time() - t, time.time()
        for gi in batch:
            for turn in range(turns):
                reads = [(m + turn) % k for m in range(k)]   # reader m's source
                team = [(readers[x], (x, (gi, reads[m])), (x, "none")) for m, x in enumerate(own)]
                for it in [(gi, turn, reads, *q) for q in groups[gi][1]]:
                    if args.only_memory:   # every memory's own answer (the picks are made from them at the end), and all at once
                        put = lambda route, r, *names, **more: jobs.append({"route": route, "it": it, "q": it[5], "rule": "solo", "team": [(r, *((r.key, n) for n in names))], **more})
                        for x in args.all if turn == 0 else "":
                            put(f"{x} reads all", readers[x], ("all", gi, turn))
                        for name, m in recall.items() if turn == 0 else ():
                            put(name, m.reader, (name, gi, turn))
                            for j in range(k) if k > 1 else ():
                                put(f"{name}, alone", m.reader, (name, "alone", gi, j), "no memory", src=j)
                        for name, ms in crew.items():
                            put(name, ms[0].reader, (name, gi, turn))
                        for x in readers if turn == 0 and k == 1 and args.together else "":   # several memories of the same source vote
                            own_ = [(m.reader, (x, (name, gi, turn)), (x, "no memory")) for name, m in recall.items() if m.reader.key == x]
                            jobs += [{"route": f"{x} from {len(own_)} memories of the source, {rule}", "it": it, "q": it[5], "rule": rule, "team": own_}
                                     for rule in args.together.split(",") if len(own_) > 1]
                        continue
                    jobs += [{"it": it, "q": it[5], "rule": "solo", "team": [s]} for s in team]
                    jobs += [{"it": it, "q": it[5], "rule": rule, "team": team} for rule in rules]
                    jobs += [{"it": it, "q": it[5], "rule": "solo", "team": [(readers[x], (x, ("all", gi, turn)))]} for x in args.all]
                    jobs += [{"it": it, "q": it[5], "rule": "solo", "team": [(m.reader, (m.reader.key, (name, gi, turn)))]} for name, m in [*recall.items(), *((n, ms[0]) for n, ms in crew.items())]]
                    for name, whose in picks.items():   # whose: the route whose memory of its source each slot uses
                        x = recall[whose[0]].reader
                        jobs.append({"it": it, "q": it[5], "rule": "trust:1:0", "team": [(x, (x.key, (whose[m], "alone", gi, reads[m])), (x.key, "no memory")) for m in range(k)]})
        write(jobs, contexts, {}, args.max_bytes, 400 if args.only_memory else 1000)
        spent["write"] += time.time() - t
        for j in jobs if args.only_memory else ():
            note(j["route"], j["it"], j["said"], j.get("src"), src=j.get("src"), **{a: round(j[a][0], 3) for a in ("ll", "asked", "wrote")})
        per = len(own) + len(rules) + len(args.all) + len(recall) + len(crew) + len(picks)
        for n in range(0, 0 if args.only_memory else len(jobs), per):
            it, mine, whole = jobs[n]["it"], jobs[n:n + len(own)], jobs[n + len(own) + len(rules):n + per]
            votes = jobs[n + len(own):n + len(own) + len(rules)]
            reads, words = it[2], [set(norm(e["text"]).split()) for e in groups[it[0]][0]]
            for m, s in enumerate(mine):
                note("right reader" if reads[m] == it[3] else "wrong readers", it, s["said"], who=args.team[m],
                     ll=round(s["ll"][0], 3), asked=round(s["asked"][0], 3), wrote=round(s["wrote"][0], 3))
            pick = own and {"surest": [s["ll"][0] for s in mine], "question": [s["asked"][0] for s in mine],
                    "question+answer": [s["asked"][0] + s["wrote"][0] for s in mine],
                    "keywords": [sum(rare(w) for w in set(norm(it[5]).split()) & words[reads[m]]) for m in range(k)]}
            for route, s in pick.items() if own else ():
                m = int(np.argmax(s))
                note(route, it, mine[m]["said"], reads[m], who=args.team[m])
            for v in votes:
                m = int(np.argmax(np.array(v["asked"]) + v["wrote"]))
                note("vote " + v["rule"], it, v["said"], reads[m], asked=[round(z, 2) for z in v["asked"]], wrote=[round(z, 2) for z in v["wrote"]])
            for name, v in zip([*(f"{x} reads all" for x in args.all), *recall, *crew, *picks], whole):
                named = reads[int(np.argmax(np.array(v["asked"]) + v["wrote"]))] if name in picks else None
                note(name, it, v["said"], named)
        del contexts, jobs
        empty()
        log.save()
        print(f"{batch[-1] + 1} groups, {time.time() - t0:.0f} s: " + ", ".join(f"{r} {np.mean([v['right'] for v in vs]):.3f}" for r, vs in rows.items()), flush=True)
    if args.only_memory and k > 1:   # one memory is picked for each question; "own level": with --level
        own = {name: {} for name in recall}   # {route: {question: [its answer behind each source's memory]}}
        for name, m in recall.items():
            for r in rows[f"{name}, alone"]:
                own[name].setdefault((r["group"], r["id"]), []).append({**r, "who": m.S.key})
        usual = {m.S.key: float(np.mean([r["asked"] for rs in own[name].values() for r in rs if not r["named"]])) for name, m in recall.items()}
        print("asked behind an unrelated memory, on average: " + ",".join(f"{a}={b:.1f}" for a, b in usual.items()), flush=True)
        for name in recall:
            rows[name.replace(" from ", " picks from ")] = [choose(rs) for rs in own[name].values()]
        for name, ms in crew.items():
            whose = [next(n for n, m in recall.items() if m is x) for x in ms]
            for tag, level in {"": {}, **({", own level": levels(args.level)} if args.level else {})}.items():
                rows[name.replace(" from ", " picks from ") + tag] = [{**choose([own[whose[(j - turn) % k]][q][j] for j in range(k)], level), "turn": turn}
                                                                      for q in own[whose[0]] for turn in range(turns)]
        picks = {r: None for r in rows if " picks from " in r}
    res = {} if not args.only_memory or k == 1 else {"usual level": usual}
    for route, vs in rows.items():
        r, lo, hi = spans(rows, route)
        res[route] = {"right": r, "right 95%": [round(lo, 3), round(hi, 3)], "f1": np.mean([v["f1"] for v in vs]), "em": np.mean([v["em"] for v in vs]),
                      "answers": len(vs)}
        if vs[0]["named"] is not None:
            res[route]["names the source"] = np.mean([v["named"] for v in vs])
        for x in dict.fromkeys(args.team):
            of = [v["right"] for v in vs if v.get("who") == x]
            if of and route in ("right reader", "wrong readers") and len(set(args.team)) > 1:
                res[route][f"right, {x}"] = np.mean(of)
        for other in ("right reader", "surest", "question+answer", *(f"{x} reads all" for x in args.all), *recall, *crew):
            if (route.startswith("vote") or route in recall or route in crew or route in picks) and other in rows and other != route:
                res[route][f"minus {other}"] = [round(100 * v, 1) for v in spans(rows, route, other)]
        print(f"  {route}: " + ", ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in res[route].items()), flush=True)
    res["seconds"] = dict(spent)
    res["done"] = True
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("done", flush=True)


def check(readers, texts, args, out):
    """The caches and the byte probabilities against slower, simpler ways to the same numbers."""
    import torch
    res = {}
    for k, r in readers.items():
        R, far, sums, ways, same, n, steps = r.R, 0.0, [], [], 0, 0, 0
        none = r.read([NOTHING])[0]
        shelf = r.read([e["text"] for e in texts[:6]])   # texts of different lengths in one batch
        _, nexts, starts, ends = r.spell.node(b"")
        line = nexts.tolist().index(10)   # the pieces that start with a line break
        for i, e in enumerate(texts[:6]):
            ctx1 = r.read([e["text"]])[0]
            head = R.bos + R.ids(r.head) + R.ids(" " + e["text"])
            rows = [R.ids(r.ask.format(q=q)) + R.ids(" " + g[0]) for _, q, g in e["qs"]]
            for row, (cum, end, ll, _) in zip(rows * 2, r.ahead([(c, row, True, True) for c in (ctx1, shelf[i]) for row in rows])):
                with torch.no_grad():   # the same without a cache
                    lp = R.model(input_ids=torch.tensor([head + row], device=R.device)).logits[0].float().log_softmax(-1).cpu().double().numpy()
                p = np.diff(cum)
                want = sum(lp[len(head) + t - 1, row[t]] for t in range(1, len(row)))
                far = max(far, np.abs(np.exp(lp[-1])[r.spell.ids] - p).max(), abs(end + p.sum() - 1), abs(want - ll) / len(row))
            memo, ctx = {}, {(k, i): shelf[i], (k, "none"): none}
            jobs = write([{"rule": "solo", "team": [(r, (k, i), (k, "none"))], "q": q} for _, q, _ in e["qs"]], ctx, memo, args.max_bytes)
            for (name, ask, t), (cum, *_) in memo.items():   # every prediction made on the way, without a cache
                begin = R.bos + R.ids(r.head) + R.ids(" " + (NOTHING if name[1] == "none" else e["text"]))
                with torch.no_grad():
                    q = R.model(input_ids=torch.tensor([begin + R.ids(ask) + list(t)], device=R.device)).logits[0, -1].float().softmax(-1).cpu().double().numpy()
                far, steps = max(far, np.abs(q[r.spell.ids] - np.diff(cum)).max()), steps + 1
            for j, (_, q, g) in zip(jobs, e["qs"]):   # greedy by pieces, without caches or bytes
                ask, said = R.ids(r.ask.format(q=q)), []
                for _ in range(24):
                    with torch.no_grad():
                        t = int(R.model(input_ids=torch.tensor([head + ask + said], device=R.device)).logits[0, -1].argmax())
                    if t in R.tok.added_tokens_decoder or "\n" in R.tok.decode([t]):
                        break
                    said.append(t)
                plain = R.tok.decode(said).strip()
                same, n = same + (plain == j["said"]), n + 1
                if plain != j["said"]:
                    print(f"  {k}: by pieces {plain!r}, by bytes {j['said']!r} (accepted {g[:2]})", flush=True)
                # one fixed answer by bytes: at least as likely as its usual spelling, and hardly more
                w = Walk(r.spell, memo, ((k, i), r.ask.format(q=q)))
                for c in [*(" " + g[0]).encode(), END]:
                    while w.wants():
                        for name, a, t in w.wants():
                            memo[(name, a, t)] = r.ahead([(shelf[i], R.ids(a) + list(t), True, True)])[0]
                    d = w.dist()
                    sums.append(d.sum())
                    w.push(c, d[c])
                whole, start = r.ahead([(shelf[i], ask + R.ids(" " + g[0]), True, True), (shelf[i], ask, True, True)])
                stop = whole[1] + whole[0][ends[line]] - whole[0][starts[line]]
                ways.append(w.ll - (whole[2] - start[2] + math.log(stop)))
        res[k] = {"largest gap, cached against whole": float(far), "predictions compared": steps, "byte probabilities sum to": [min(sums), max(sums)],
                  "bytes minus usual spelling, nats": [min(ways), float(np.median(ways)), max(ways)], "same answer by pieces and by bytes": f"{same}/{n}"}
        print(k, json.dumps(res[k]), flush=True)
    (out / "results.json").write_text(json.dumps({"check": res}, indent=1, default=float))


if __name__ == "__main__":
    main()
