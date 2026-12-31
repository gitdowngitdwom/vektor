"""The one that thinks never reads: SmolLM2 has read all passages, and Qwen answers from its memory of them.

One Qwen that does everything by itself (alone.py) is at least as good as the two. But it has to read every passage that it finds. For the small Qwen that is cheap; for a big model reading is most of the work, and that is where a tiny one could
help. In the first half of this project Qwen answered from SmolLM2's memory of one text, through one trained map per layer, about as well as from the text. Here the same is tried inside a whole plan: Qwen has the question, makes its plan from
one look and answers at every step, with the whole question and what is known in front of it, exactly as alone.py does. Only the passages are missing. In its working memory (the keys and values of every layer) stands in their place what the
maps make of SmolLM2's states, one place for every piece that SmolLM2 has read. No word of a passage reaches Qwen, and Qwen computes nothing for it, neither when it answers nor when it practises.

    python3 -I alone.py --out runs/borrowed --start runs/alone --step --steps 1500 --memory S:Q:runs/soup-book/maps-trained.pt --maps-learn 2e-4     # Qwen practises with such memories, and what was wrong goes back into small additions to the maps, too
    python3 -I threads.py --out runs/threads-borrowed --alone runs/borrowed --step --with-words --modes plan --width 1 --ways "names and signs"

The rivals are the same Qwen that reads the passages itself, and SmolLM2, which has read them and answers itself (threads.py --knows).
"""
import math, sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reply import LONGEST, Answerer


def reads(key, dev, cpu):
    """The one that has read the passages. It stays as it was downloaded."""
    import torch
    from hub import NEEDS_BOS
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from want import VOCABULARIES
    name = VOCABULARIES[key]
    tok, model = AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if cpu else torch.bfloat16).to(dev).eval()
    model.requires_grad_(False)
    return SimpleNamespace(key=key, tok=tok, model=model, device=dev, eos=tok.eos_token_id, bos=[tok.bos_token_id] if key in NEEDS_BOS else [], ids=lambda t: tok(t, add_special_tokens=False)["input_ids"])


class Borrowing(Answerer):
    """The reader that does everything by itself, but another model's memory stands in the place of every passage."""

    def __init__(self, args, z, state, memory, front=""):
        super().__init__(args, z, state)
        import torch
        from real import BOOK, DEMO, depths_of, open_book
        sender, receiver, path = memory.split(":", 2)
        saved = torch.load(path)
        assert (saved["sender"], saved["receiver"], receiver) == (sender, args.who, args.who) and saved.get("cuts") != "reader", f"{path} maps {saved['sender']} to {saved['receiver']}"
        self.memory, self.S, self.kd, self.depths = memory, reads(sender, self.dev, args.cpu), saved["kd"], depths_of(saved["layers"])
        self.maps, self.mapped = [{"depth": [m["depth"]] if isinstance(m["depth"], int) else list(m["depth"]), "W": m["W"].float().to(self.dev), "b": m["b"].float().to(self.dev)} for m in saved["layers"]], []   # (mapped: what is learned of them, see learns)
        self.last, self.earlier = {d: l for l, m in enumerate(self.maps) for d in m["depth"]}, list((state or {}).get("maps") or [])   # the last layer that needs each depth; and what the maps have learned before, in one practice after the other
        for some in self.earlier:
            for l, m in enumerate(self.maps):
                A, B, c = (some[f"{l}.{k}"].float().to(self.dev) for k in "ABc")
                m["W"] += A @ B
                m["b"] += c
        if max(self.depths) >= BOOK:
            open_book(self.S, SimpleNamespace(tok=self.tok, emb=self.model.get_input_embeddings()))
        self.before = lambda q: self.S.bos + self.S.ids(DEMO + (f"Question: {q}\n" if q else "") + "Message:")   # (what it saw before a text when the maps were made; or the question, too)
        self.front, self.short, self.begun = self.enc(front or "Message:"), {}, None   # (without anything in front it only stammers: attention needs a first piece to rest on)

    def learns(self, lr, rank=16):
        """From now on the maps learn, too: what was wrong with an answer goes back through the memory into small additions to them (never into the one that has read). All of their numbers at once were too many: what a single step says is
        mostly chance, and ten million numbers that follow it blur the memory. What is always added learns ten times as fast: with it a layer turns its memory up or down, and in a crowd of passages the early layers have to turn it down.
        Returns the groups of numbers for the optimizer."""
        import torch
        g = torch.Generator().manual_seed(0)
        for m in self.maps:
            size, wide = m["W"].shape
            m["A"], m["B"], m["c"] = (x.to(self.dev).requires_grad_() for x in (torch.randn(size, rank, generator=g) / size ** 0.5, torch.zeros(rank, wide), torch.zeros(wide)))
        self.mapped = [m[k] for m in self.maps for k in "ABc"]
        return [{"params": [m[k] for m in self.maps for k in some], "lr": lr * faster, "weight_decay": 0.0} for some, faster in (("AB", 1), ("c", 10))]

    def added(self):
        """What the maps have learned, for whoever keeps it."""
        return self.earlier + ([{f"{l}.{k}": m[k].detach().cpu() for l, m in enumerate(self.maps) for k in "ABc"}] if self.mapped else [])

    def whole(self, t):
        """The passage as far as it is read (up to LONGEST pieces of the one that reads), its pieces there, and for each of them the last one of its word."""
        if t not in self.short:
            from real import pieces, places
            ids, spans = pieces(self.S.tok, t)
            if len(ids) > LONGEST:
                t_ = (" " + t)[1:spans[LONGEST - 1][1]]
                ids = pieces(self.S.tok, t_)[0]
            else:
                t_ = t
            self.short[t] = t_, ids, places(self.S.tok, t_)[1]
            assert max(self.short[t][2]) + 1 == len(ids), "the text is cut in another way"
        return self.short[t]

    def cut(self, t):
        """So many places a passage, or several in a row (a tuple), take in the thinker's working memory (only their number counts)."""
        return self.front + [i for x in ((t,) if isinstance(t, str) else t) for i in self.whole(x)[1]]

    def begins(self, asked):
        """What stands in front of every passage, read once and for all; or once for every question, if the one that reads knows them."""
        import torch
        from transformers import DynamicCache
        if asked is None and self.begun is not None:
            return self.begun
        rows = [self.before(q) for q in asked or [""]]
        w = max(map(len, rows))
        w += -w % 16 if asked else 0
        on, seen = torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in rows], device=self.dev), DynamicCache()
        with torch.no_grad():
            self.S.model.model(input_ids=torch.tensor([[self.S.eos] * (w - len(x)) + x for x in rows], device=self.dev), attention_mask=on, position_ids=(on.cumsum(1) - 1).clamp(min=0), past_key_values=seen, use_cache=True)
        if asked is None:
            self.begun = seen, on
        return seen, on

    def read(self, part, begun, which):
        """The one that reads takes in these passages, each by itself, behind what stands in front of it: its states at every depth, [passages, pieces, size]."""
        import torch
        from transformers import DynamicCache
        (before, on), seen, which = begun, DynamicCache(), torch.tensor(which, device=self.dev)
        with torch.no_grad():
            for l, x in enumerate(before.layers):
                seen.update(x.keys[which], x.values[which], l)
            ids = torch.tensor(part, device=self.dev)
            on = torch.cat([on[which], torch.ones_like(ids)], 1)
            return self.S.model.model(input_ids=ids, attention_mask=on, position_ids=(on.cumsum(1) - 1)[:, -ids.shape[1]:], past_key_values=seen, use_cache=True, output_hidden_states=True).hidden_states

    def lend(self, texts, width=0, asked=None):
        """The one that has read these texts lends its memory of them. A text is one passage, or several in a row (a tuple), each of them read by itself. Returns how many pieces there are in each row, and keys and values for every layer:
        [rows, W, size]. All of this goes in blocks of few sizes: the card keeps memory for every size that it has ever seen, and when every passage had its own, that was more than two gigabytes. (width: so many places, if it is given.)
        asked: a question for every row, and the one that reads knows it while it reads. That can only be done when the question is there; without it everything can have been read long before."""
        import torch
        import torch.nn.functional as F
        from real import AHEAD, BOOK, BOOKS
        from torch.utils.checkpoint import checkpoint
        on_dev, up, many = lambda v: torch.tensor(v, device=self.dev), lambda n: n + -n % (64 if n <= 512 else 256), lambda p: len(self.whole(p[1])[1])
        rows = [[(r if asked else 0, p) for p in ((t,) if isinstance(t, str) else t)] for r, t in enumerate(texts)]   # (behind which question, which passage)
        those, read, kv, seen, begun = sorted(dict.fromkeys(p for t in rows for p in t), key=many), [], [], {}, self.begins(asked)
        parts, nth, u = [], {}, 0
        for p in those:   # (passages of similar length are read together)
            if not parts or len(parts[-1]) == 16 or up(many(p)) > max(128, 1.5 * up(many(parts[-1][0]))):
                parts.append([])
            parts[-1].append(p)
        for part in parts:
            nth.update({p: u + r for r, p in enumerate(part)})
            part += part[-1:] * (2 ** math.ceil(math.log2(len(part))) - len(part))
            u += len(part)
            fill = lambda some, v, w=up(max(map(many, part))): [x + [v] * (w - len(x)) for x in some]
            ids = fill([self.whole(t)[1] for _, t in part], self.S.eos)
            read.append((self.read(ids, begun, [q for q, _ in part]), on_dev(ids), on_dev(fill([self.whole(t)[2] for _, t in part], 0))[..., None]))
        size, W, n = read[0][0][0].shape[-1], read[-1][1].shape[1], [sum(map(many, t)) for t in rows]

        def state(d):
            """Its states at one depth, as the maps read them (real.py, seen_at), at every place of the rows: [rows, places, size]."""
            some = []
            for hidden, ids, ends in read:
                if d >= BOOK:
                    x = BOOKS[(id(self.S.tok), False)][ids][..., (d - BOOK) * size:(d - BOOK + 1) * size].float()
                    x = F.pad(x, (0, size - x.shape[-1]))
                else:
                    assert d < 2 * AHEAD, "only for memories that are cut as the reader cuts"
                    x = F.layer_norm(hidden[d % AHEAD].float(), (size,))
                    x = x.gather(1, ends.expand(-1, -1, size)) if d >= AHEAD else x
                some.append(F.pad(x, (0, 0, 0, W - x.shape[1])))
            return (torch.cat(some) if len(some) > 1 else some[0]).flatten(0, 1)[spots]

        def kept(d):
            if d not in seen:
                seen[d] = state(d)
            return seen[d]

        def mapped(m, state):
            y, z = m["b"], 0.0
            for i, d in enumerate(m["depth"]):
                x, part = state(d), slice(i * size, (i + 1) * size)
                y = y + x @ m["W"][part]
                z = z + x @ m["A"][part] if "A" in m else z
            return y + z @ m["B"] + m["c"] if "A" in m else y
        learning = bool(self.mapped) and torch.is_grad_enabled()
        long = width or up(max(n))
        assert long >= max(n), f"{max(n)} pieces do not fit into {long} places"
        spots = on_dev([v + [0] * (long - len(v)) for t in rows for v in [[nth[p] * W + j for p in t for j in range(many(p))]]])   # where every place of a row comes from
        for l, m in enumerate(self.maps):
            if learning:   # (only what was read is kept until the way back, everything else is computed once more there)
                y = checkpoint(mapped, m, state, use_reentrant=False)
            else:
                y = mapped(m, kept)
                for d in [d for d in seen if self.last[d] == l]:
                    del seen[d]
            y = y.to(self.emb.dtype)
            kv.append((y[..., :self.kd], y[..., self.kd:]))
        return on_dev(n), kv

    def remembers(self, texts, width=0, asked=None):
        """The thinker's working memory as if it had read these texts, one per row, and where something stands in it (filled up behind, to this width if it is given)."""
        import torch
        from transformers import DynamicCache
        n, kv = self.lend(texts, width and width - len(self.front), asked)
        opening, seen, (R, W, _), f = DynamicCache(), DynamicCache(), kv[0][0].shape, len(self.front)
        self.model.model(input_ids=torch.tensor([self.front], device=self.dev), past_key_values=opening, use_cache=True)
        at = torch.arange(W, device=self.dev)[None]
        cos, sin = (x[:, None] for x in self.model.model.rotary_emb(kv[0][0], f + at))
        for l, (k, v) in enumerate(kv):
            k, v = (x.view(R, W, -1, self.model.model.layers[l].self_attn.head_dim).transpose(1, 2) for x in (k, v))
            half, first = k.shape[-1] // 2, opening.layers[l]
            k = k * cos + torch.cat((-k[..., half:], k[..., :half]), -1) * sin   # (every key is turned by its place, as in the layer itself)
            seen.update(torch.cat([first.keys.expand(R, -1, -1, -1), k], 2), torch.cat([first.values.expand(R, -1, -1, -1), v], 2), l)
        return seen, torch.cat([torch.ones(R, f, dtype=torch.long, device=self.dev), (at < n[:, None]).long()], 1)

    def handed(self, texts, asked=None):
        """The same for every text by itself, just as long as it is (for the stopwatch). One DynamicCache per text."""
        import torch
        from transformers import DynamicCache
        out = []
        with torch.no_grad():
            seen, on = self.remembers(texts, asked=asked)
            for r, n in enumerate(on.sum(1).tolist()):
                out.append(DynamicCache())
                for l, x in enumerate(seen.layers):
                    out[-1].update(x.keys[r:r + 1, :, :n].clone(), x.values[r:r + 1, :, :n].clone(), l)
        return out

    def answers(self, *_, **__):
        raise NotImplementedError("threads.py's several() asks the one that never reads")

    def packed(self, part, side, drop=0.0):
        """As in reply.py: behind the text every way of asking with its answer, and none of them sees another. But the text is already in mind, and only what stands behind it is computed."""
        import torch
        self.model.eval()   # (taking the steps twice on the way back would lose the memory, and with rows this short nobody needs that)
        rows, block, place, at, goal = [], [], [], [], []
        seen, on = self.remembers([t for _, t, _ in part])
        for r, ((x, _, answer), n) in enumerate(zip(part, on.sum(1).tolist())):
            ids, b, p, g = [], [], [], self.enc(f" {answer}") + [self.eos]
            for k, way in enumerate(self.ways):
                a = self.said(way, x, side)
                at += [(r, len(ids) + len(a) - 1 + j, k) for j in range(len(g))]
                goal += g
                ids, b, p = ids + a + g[:-1], b + [k + 1] * (len(a) + len(g) - 1), p + list(range(n, n + len(a) + len(g) - 1))
            rows, block, place = rows + [ids], block + [b], place + [p]
        w = max(map(len, rows))
        w += -w % self.grid
        ids, b, p = (torch.tensor([x + [v] * (w - len(x)) for x in some], device=self.dev) for some, v in ((rows, self.eos), (block, -9), (place, 0)))
        own = torch.ones(w, w, dtype=torch.bool, device=self.dev).tril() & (b[:, None] == b[:, :, None])
        h = self.model.model(inputs_embeds=self.embedded(ids, {})[0].to(self.emb.dtype), attention_mask=torch.cat([on.bool()[:, None].expand(-1, w, -1), own], 2)[:, None], position_ids=p, past_key_values=seen, use_cache=True).last_hidden_state
        i, j, k = (torch.tensor(v, device=self.dev) for v in zip(*at))
        return self.model.lm_head(h[i, j]).float().log_softmax(-1), torch.tensor(goal, device=self.dev), i, k, 0.0
