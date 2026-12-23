"""Another model's memories in the place of texts, for vote.py and two.py.

As in real.py: the sender reads each text on its own; its normalized residual stream goes through trained maps and becomes
the reader's keys and values. New here:
- They are written straight into the reader's working memory (keys turned to their positions, as the reader does itself). The
  reader computes nothing: every layer's keys and values are given, and nothing else of those positions is ever used.
  real.py pushed as many " the" pieces through the reader and replaced their keys and values on the way (slow=True: the same).
- Entry numbers. A model seems to number the entries of a list while it reads ("person 1, person 2"), and it finds who has what by
  that number; the maps carry the numbers over. Memories of texts that were read separately all start at 1, so side by side
  they clash. With count=True the sender reads each further text behind a few throwaway entries, which are not passed on: its
  numbers start where the last text's ended.
- Several memories side by side, also from different senders. The reader then stands behind them like behind any text it
  has read (vote.Place), so the same questions and the same byte-by-byte answers follow.

    python3 -I memory.py runs/real-qq/maps-trained.pt     # both ways compared, and timed against reading the text
"""
import sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import BOOK, at_depth, depths_of, open_book, pieces, seen_at
from vote import Place, Shelf


FILLERS = ("Adam is tall. Eve is short. Noah is old. Ada is young. Cain is loud. Lea is calm. Abel is quick. Mona is slow. Saul is rich. Dora is "
           "poor. Amos is proud. Ella is shy. Enoch is kind. Nina is strict. Jonah is tired. Tess is awake. Silas is brave. Uma is funny.").split(". ")


class Memories:
    def __init__(self, reader, sender, path):
        """reader: a vote.Reader; sender: a hub.Party (may be the reader's own); path: real.py's maps for this pair."""
        saved = torch.load(path)
        assert (saved.get("sender"), saved.get("receiver")) == (sender.key, reader.key), f"{path} maps {saved.get('sender')} to {saved.get('receiver')}"
        self.reader, self.R, self.S, self.kd = reader, reader.R, sender, saved["kd"]
        self.maps = [{"depth": m["depth"], "W": m["W"].to(self.R.device), "b": m["b"].to(self.R.device)} for m in saved["layers"]]
        self.depths, self.cuts = depths_of(self.maps), reader.R.tok if saved.get("cuts") == "reader" else None
        if max(self.depths) >= BOOK:
            open_book(sender, reader.R, self.cuts is not None)
        self.rows, self.at, self.known = None, 0, {}
        from real import DEMO   # what the sender saw before a text when the maps were fitted
        self.before = sender.bos + sender.ids(DEMO + "Message:")
        for l, layer in enumerate(self.R.model.model.layers):
            layer.self_attn.k_proj.register_forward_hook(self.hook(l, 0))
            layer.self_attn.v_proj.register_forward_hook(self.hook(l, 1))

    def hook(self, l, w):
        def put(mod, inp, out):
            if self.rows is None:
                return None
            out = out.clone()
            for b, kv in enumerate(self.rows):
                out[b, self.at:self.at + kv[l][w].shape[0]] = kv[l][w].to(out.dtype)
            return out
        return put

    @torch.no_grad()
    def states(self, text, skip=0):
        """The sender's normalized residual stream over the text, at the depths the maps read: what it has after its own reading.
        skip: how many throwaway entries it reads first."""
        before = self.before + (self.S.ids(" " + ". ".join(FILLERS[:skip]).rstrip(".") + ".") if skip else [])
        ids, P = before + pieces(self.S.tok, text, self.cuts is not None)[0], len(before)
        n = len(ids)
        x = self.S.model.model(input_ids=torch.tensor([ids + [self.S.eos] * (-n % 32)], device=self.S.device), use_cache=False,
                               output_hidden_states=True).hidden_states
        return seen_at(x, P, n, self.depths, self.S.tok, text, reader=self.cuts)[0]

    @torch.no_grad()
    def translate(self, x):
        """The reader's keys and values (before positions) from those states: [(pieces, keys), (pieces, values)] per layer."""
        y = [at_depth(x, m["depth"]) @ m["W"] + m["b"] for m in self.maps]
        return [(v[:, :self.kd], v[:, self.kd:]) for v in y]

    def remember(self, text, skip=0):
        if (text, skip) not in self.known:
            self.known[(text, skip)] = self.translate(self.states(text, skip))
        return self.known[(text, skip)]

    @torch.no_grad()
    def read(self, groups, head=None, by=None, slow=False, count=False):
        """One Place per group of texts: the reader's own head (or another), then the memory of each text, one after another.
        by: whose memories, a Memories per text of a group (all for this reader), else this one's."""
        head = head or self.reader.head
        kvs = [[tuple(torch.cat([m[l][w] for m in ms]) for w in (0, 1)) for l in range(len(self.maps))]
               for ms in ([(b[i] if b else self).remember(t, sum(x.count(".") for x in g[:i]) if count else 0) for i, t in enumerate(g)]
                          for g, b in zip(groups, by or [None] * len(groups)))]
        if slow:
            return self.read_slowly(kvs, head)
        if (head,) not in self.reader.heads:
            self.reader.read(["x"], [head])   # reads the head, once
        before = self.reader.heads[(head,)]
        L, _, _, G, H, d = before.kv.shape
        lens = [kv[0][0].shape[0] for kv in kvs]
        W = max(lens) + -max(lens) % 64
        kv = before.kv.new_zeros(L, 2, len(groups), G, H + W, d)
        kv[:, :, :, :, :H] = before.kv
        for i, layers in enumerate(kvs):
            both = torch.stack([torch.stack(pair) for pair in layers]).view(L, 2, lens[i], G, d).transpose(2, 3).to(kv.dtype)
            cos, sin = self.R.model.model.rotary_emb(both, torch.arange(H, H + lens[i], device=both.device)[None])
            k = both[:, 0]
            kv[:, 0, i, :, H:H + lens[i]] = k * cos + torch.cat((-k[..., d // 2:], k[..., :d // 2]), -1) * sin
            kv[:, 1, i, :, H:H + lens[i]] = both[:, 1]
        shelf = Shelf(kv, None, [H + n for n in lens])
        return [Place(shelf, i) for i in range(len(groups))]

    def read_slowly(self, kvs, head):
        """The same through the reader: " the" pieces whose keys and values are replaced in every layer."""
        head = self.R.bos + self.R.ids(head)
        the, = self.R.ids(" the")
        lens = [len(head) + kv[0][0].shape[0] for kv in kvs]
        w = max(lens) + -max(lens) % 128
        self.rows, self.at = kvs, len(head)
        cache = self.R.model.model(input_ids=torch.tensor([head + [the] * (n - len(head)) + [self.R.eos] * (w - n) for n in lens], device=self.R.device),
                                   use_cache=True).past_key_values
        self.rows = None
        shelf = Shelf.of(cache, lens)
        return [Place(shelf, i) for i in range(len(lens))]


def main():
    import random
    from hub import Party
    from real import load, spread
    from vote import PROMPTS, Reader, patch
    patch()
    saved = torch.load(sys.argv[1])
    reader = Reader(saved["receiver"], torch.float32, "one")
    sender = reader.R if saved["sender"] == saved["receiver"] else Party(saved["sender"], 0.5, torch.bfloat16)
    m = Memories(reader, sender, sys.argv[1])
    texts = [e["text"] for e in spread(load("dev", 3, 1000), 24, 5, random.Random(6))]
    sync = torch.mps.synchronize if reader.R.device.type == "mps" else (lambda: None)
    ask = reader.R.ids(reader.ask.format(q="What is this text about?"))
    fast, slow = m.read([[a, b] for a, b in zip(texts[:6], texts[6:12])]), m.read([[a, b] for a, b in zip(texts[:6], texts[6:12])], slow=True)
    gap = 0.0
    for a, b in zip(fast, slow):
        n = a.shelf.lens[a.row]
        assert n == b.shelf.lens[b.row]
        gap = max(gap, (a.shelf.kv[:, :, a.row, :, :n] - b.shelf.kv[:, :, b.row, :, :n]).abs().max().item())
    p, q = ([r[0] for r in reader.ahead([(x, ask, False, False) for x in xs])] for xs in (fast, slow))
    print(f"written straight in against pushed through: keys and values differ by at most {gap:.1e}, the next piece's probabilities by "
          f"{max(abs(a - b).max() for a, b in zip(p, q)):.1e}")
    took = {"the reader reads the text": [], "the sender reads the text": [], "handing the memory over": []}
    for t in texts:
        sync(); t0 = time.perf_counter()
        reader.read([t]); sync(); t1 = time.perf_counter()
        x = m.states(t); sync(); t2 = time.perf_counter()
        m.known = {(t, 0): m.translate(x)}
        m.read([[t]]); sync(); t3 = time.perf_counter()
        for name, v in zip(took, (t1 - t0, t2 - t1, t3 - t2)):
            took[name].append(1000 * v)
    print("milliseconds per paragraph, median: " + ", ".join(f"{k} {sorted(v)[len(v) // 2]:.1f}" for k, v in took.items()))


if __name__ == "__main__":
    main()
