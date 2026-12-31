"""What it says has to stand there.

The thinker that never reads (borrow.py) knows from SmolLM2's memory which passage has the answer, as often as when it reads by itself. But it cannot spell what it has never seen: "Samuel Bryan" for Samuel Brannan, "Matt Landis"
for Matt Bennett, "Parmatra River" for Parramatta River. A third of its wrong answers from the right passage do not stand in that passage at all; when Qwen reads, it is 3 of 100. The text itself is at hand, only nobody has read it to the
thinker. So here an answer has to be a piece of the passage, word for word: only that may follow which goes on with something that stands there, and the end may come only behind a whole word. ("nothing" may always be said.)

That costs no reading and needs no practice. Those who read may have it just as well: threads.py --quotes, solo.py --quotes. And who practises with it (alone.py --quotes) learns to choose, where an answer begins and where it ends, and not
to spell.
"""
import re
from collections import OrderedDict

import numpy as np


def titled(text):
    """The title of a passage, if it has one ("Samuel Brannan: Samuel Brannan was ..."), and the rest."""
    title, _, rest = text.partition(": ")
    return (title, rest) if rest.strip() and len(title) <= 100 and title.count("(") == title.count(")") and not re.search(r"[a-z]{3}[.!?]\s", title) else ("", text)


def around(text, said, many):
    """What somebody reads who only looks where another one points: the title of a passage and the sentences in which these answers stand, so many at most. If they are fewer, the one before and the one behind the first, too."""
    from real import norm
    title, rest = titled(text)
    s = re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", rest)
    hit = [next((i for i, x in enumerate(s) if norm(a) and f" {norm(a)} " in f" {norm(x)} "), 0) for a in said or [""]]
    at = set(hit[:1])
    for i in hit + [hit[0] - 1, hit[0] + 1]:
        if len(at) < many and 0 <= i < len(s):
            at.add(i)
    return f"{title}: " * bool(title) + " ".join(s[i] for i in sorted(at))


def guess(text, rng):
    """Something in a passage that somebody could take for an answer: a name or a number that stands there, but not in the title."""
    some = re.findall(r"[^\W\d_a-z][\w'-]*(?: [^\W\d_a-z][\w'-]*)*|\d[\d,.]*\d|\d", titled(text)[1])
    return rng.choice(some) if some else ""


class Quotes:
    """For one vocabulary: what may be said from a text. also: what may be said besides; then: what may stand between several answers (then each of them is a piece of the text by itself)."""

    def __init__(self, tok, eos, also="", then="", most=20, keep=4000):
        self.tok, self.eos, self.most, self.kept, self.keep = tok, eos, most, OrderedDict(), keep
        self.also = self.pieces([f" {also}"]) if also else None
        self.then = tok(then, add_special_tokens=False)["input_ids"][0] if then else None

    def pieces(self, words):
        """The pieces of these beginnings, one row each (-1: none is left), and behind which of them a word ends."""
        got = self.tok(words, add_special_tokens=False, return_offsets_mapping=True)
        ids, ends = np.full((len(words), self.most), -1, dtype=np.int32), np.zeros((len(words), self.most), dtype=bool)
        for r, (w, x, at) in enumerate(zip(words, got["input_ids"], got["offset_mapping"])):
            for j, (k, (_, e)) in enumerate(zip(x[:self.most], at)):
                ids[r, j] = k
                ends[r, j] = (j + 1 == len(x) or at[j + 1][1] > e) and (e >= len(w) or not (w[e - 1].isalnum() and w[e].isalnum()))   # (some letters are made of several pieces)
        return ids, ends

    def table(self, text):
        """For every word of a text (or of several) what stands from there on. It does not depend on the question."""
        text = " ".join(text) if isinstance(text, tuple) else text
        if text not in self.kept:
            words = []
            for m in re.finditer(r"(?<!\w)\S", text):   # (every place at which no word is under way)
                e = min(m.start() + 6 * self.most, len(text))
                while e < len(text) and text[e - 1].isalnum() and text[e].isalnum():
                    e += 1
                words.append(" " + text[m.start():e])
            ids, ends = self.pieces(list(dict.fromkeys(words)) or [" "])
            self.kept[text] = tuple(np.concatenate(x) for x in zip((ids, ends), self.also)) if self.also else (ids, ends)
        self.kept.move_to_end(text)
        while len(self.kept) > self.keep:
            self.kept.popitem(last=False)
        return self.kept[text]

    def begin(self, texts):
        """Where every row is: its table, the places that still go with what it has said, and how many pieces it has said."""
        return [(t, np.arange(len(t[0])), 0) for t in map(self.table, texts)]

    def may(self, row):
        """What may come next."""
        (ids, ends), live, j = row
        if live is None:   # (it has ended)
            return [self.eos]
        next_ = {int(k) for k in ids[live, j] if k >= 0} if j < self.most else set()
        if j and ends[live, j - 1].any():
            next_ |= {self.eos} | ({self.then} if self.then is not None else set())
        return sorted(next_) or [self.eos]

    def due(self, s, goal, rows):
        """In practice: for every piece that is due (goal; in the order of the rows, each of them [(text, its pieces), …]) the logarithm of how likely it is among those that may come, and whether it is the likeliest of them. Where the
        answer does not stand in the text like this, all pieces count, as ever."""
        import torch
        may = []
        for text, said in rows:
            here = self.begin([text])
            for k in said:
                some = self.may(here[0]) if here else []
                here = here and k in some and self.go(here, [k])
                may.append(some if here else [])
        assert len(may) == len(goal)
        w = 2 ** int(np.ceil(np.log2(max(map(len, may), default=1) or 1)))   # (few sizes)
        ids, free = torch.tensor([x + [-1] * (w - len(x)) for x in may], device=s.device), torch.tensor([not x for x in may], device=s.device)
        some, own = s.gather(1, ids.clamp(min=0)).masked_fill(ids < 0, -float("inf")), s.gather(1, goal[:, None])[:, 0]
        among = own - torch.where(free, 0.0, some.masked_fill(free[:, None], 0.0).logsumexp(1))
        return among, own >= torch.where(free, s.detach().max(1).values, some.detach().max(1).values)

    def best(self, share, rows, many=1):
        """The likeliest pieces out of those that may come, and the logarithm of how likely they are (among all pieces, so it shows when it would rather have said something else)."""
        import torch
        may = [self.may(r) for r in rows]
        w = 2 ** int(np.ceil(np.log2(max(max(map(len, may)), many))))   # (few sizes)
        ids = torch.tensor([x + [-1] * (w - len(x)) for x in may], device=share.device)
        v, k = share.gather(1, ids.clamp(min=0)).masked_fill(ids < 0, -float("inf")).topk(many, 1)
        k = ids.gather(1, k)
        return v.clamp(min=-50.0), torch.where(k < 0, self.eos, k)

    def go(self, rows, said):
        """The same rows, one piece further."""
        out = []
        for ((ids, ends), live, j), k in zip(rows, said):
            if live is None or k == self.eos:
                out.append(((ids, ends), None, j))
            elif k == self.then and j and ends[live, j - 1].any() and not (j < self.most and (ids[live, j] == k).any()):
                out.append(((ids, ends), np.arange(len(ids)), 0))
            else:
                out.append(((ids, ends), live[ids[live, j] == k], j + 1))
        return out
