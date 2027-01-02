"""A really big model joins the conversation, and nothing in it changes.

Qwen2.5-7B has never practised with SmolLM2. It gets the question with the same few words around it as the small Qwen ("Question: ... Known: #1 Next:"), looks at it once, and what it has in mind stands in its states. Small maps read from there what the small Qwen would send: which words
it points at (learned from the same taught words; a small reader looks at its states at all words of the question and at the end together), and the numbers of the 40 signs (a straight map to what the small Qwen sends for the same question, as in newcomer.py). They learn in
minutes, from four thousand questions. SmolLM2 does not notice that somebody else is speaking.

    python3 -I joins.py --prepare --out runs/joins                                     # the questions, and what the small Qwen sends for them (a few minutes)
    ../mlx-env/bin/python -I joins.py --look --out runs/joins                          # the big one looks at each of them once (some forty minutes)
    python3 -I joins.py --learn --out runs/joins                                       # the maps; what they say to all questions of the tests is kept in said.pt
    python3 -I threads.py --says runs/joins/said.pt ...                                # and SmolLM2 goes through the texts with that

So far it only says what the small Qwen would have said, less exactly. 2 January 2027: with --practise the map for the sixteen signs that SmolLM2 feels goes on by what helps. SmolLM2 answers from a passage with the words that the big one points at and with its signs, and
what was wrong goes back through SmolLM2 and the signs into the map. Neither of the two models changes, SmolLM2 still hears the small Qwen as before.

    python3 -I joins.py --practise --out runs/joins                                    # some twenty minutes; said-practised.pt
"""
import argparse, gc, json, math, random, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
TESTS = ("converse-3", "converse-other", "converse-fresh", "converse-fresh-other")
marks = lambda n: [f"#{j}" for j in range(1, n + 1)]


def prepare(args, out):
    import torch
    from converse import WAYS, Asker, planned
    rng, z = random.Random(0), torch.load(Path(args.run) / "chains.pt", weights_only=False)
    turn = lambda q, t: {k: v for k, v in planned({"q": q, **t}).items() if k in ("words", "names")}
    mine = lambda chains, side, whose: [{"q": c["q"], "side": side, "whose": whose, "most": len(c["turns"]), "turns": [turn(c["q"], t) for t in c["turns"]]} for c in chains]
    some = [c for n in (2, 3, 4) for those in [[c for c in z["practice"] if len(c["turns"]) == n]] for c in rng.sample(those, min(len(those), args.chains // 3))]
    theirs = torch.load(Path(args.people) / "chains.pt", weights_only=False)
    rows = mine(some, "learn", "put") + mine(theirs["practice"], "learn", "people") + mine(z["watched"], "watch", "put") + mine(theirs["watched"], "watch", "people")
    for run in TESTS:
        rows += [{"q": c["q"], "side": "speak", "whose": run, "most": args.most, "turns": []} for c in torch.load(f"runs/{run}/chains.pt", weights_only=False)["test"]]
    rows += [{"q": c["q"], "side": "speak", "whose": "watched", "most": args.most, "turns": []} for c in z["watched"]]
    del z, theirs
    if args.few:
        rows = [x for s in ("learn", "watch", "speak") for w in ("put", "people", *TESTS) for x in [y for y in rows if (y["side"], y["whose"]) == (s, w)][:args.few]]
    A = Asker(SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)}), torch.load(args.asker, weights_only=False))
    front = [(i, n) for i, x in enumerate(rows) for n in range(x["most"] + 1)]
    looks = A.looks([(rows[i]["q"], marks(n)) for i, n in front])
    for x in rows:   # (what the big one will have in front of it: the same pieces, both have the same vocabulary)
        x["ids"] = [A.context(x["q"], marks(n))[1:3] for n in range(x["most"] + 1)]
    (out / "questions.json").write_text(json.dumps(rows))
    torch.save({"front": front, "wanted": torch.stack([g["wanted"] for g in looks]).half(), "sought": torch.stack([g["sought"] for g in looks]).half(), "names": [g["names"] for g in looks], "words": [g["words"] for g in looks], "done": [g["done"] for g in looks]}, out / "small.pt")
    print(f"{len(rows)} questions, {len(front)} looks: " + ", ".join(f"{sum(x['side'] == s for x in rows)} to {s}" for s in ("learn", "watch", "speak")) + "\ndone", flush=True)


def look(args, out):
    """The big one: its states at the end of what it has in front of it (four depths), and at the last piece of every word (two of them). What is the same for all steps of a question it reads once."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import KVCache
    rows, t0 = json.loads((out / "questions.json").read_text()), time.time()
    model, _ = load(args.model)
    M, n = model.model, len(model.model.layers)
    deep = [round(n * f) for f in (0.5, 0.67, 0.75, 0.83)]
    size = M.embed_tokens.weight.shape[-1] if not hasattr(M.embed_tokens, "bits") else model.args.hidden_size

    def states(ids, cache):
        h, kept = M.embed_tokens(ids), []
        mask = create_attention_mask(h, cache[0])
        for i, (layer, c) in enumerate(zip(M.layers, cache), 1):
            h = layer(h, mask, c)
            if i in deep:
                kept.append(h)
            if i == deep[-1]:
                return mx.stack(kept, 2)   # [rows, places, depths, size]
    many, words = sum(len(x["ids"]) for x in rows), sum(len({w for w in x["ids"][-1][1] if w >= 0}) + sum(len({w for w in of if w >= 0}) for _, of in x["ids"]) for x in rows)
    ends = np.lib.format.open_memmap(out / "ends.npy", "w+", np.float16, (many, 4, size))
    each, where, e, w = np.lib.format.open_memmap(out / "words.npy", "w+", np.float16, (words, 2, size)), [], 0, 0
    for r, x in enumerate(rows):
        ids = [v for v, _ in x["ids"]]
        same = next((j for j, v in enumerate(zip(*ids)) if len(set(v)) > 1), min(map(len, ids)) - 1) if len(ids) > 1 else len(ids[0]) - 1
        same = min(same, min(map(len, ids)) - 1)
        cache = [KVCache() for _ in range(deep[-1])]
        first = states(mx.array([ids[0][:same]]), cache)
        long = max(len(v) - same for v in ids)
        for c in cache:
            c.keys, c.values = mx.repeat(c.keys, len(ids), 0), mx.repeat(c.values, len(ids), 0)
        rest = states(mx.array([v[same:] + [0] * (long - len(v) + same) for v in ids]), cache)
        first, rest = np.array(first.astype(mx.float16))[0], np.array(rest.astype(mx.float16))
        last = {}
        for p, v in enumerate(x["ids"][0][1][:same]):   # the words of the question
            if v >= 0:
                last[v] = p
        shared = {}
        for v, p in last.items():
            each[w], shared[v], w = first[p][[1, 3]], w, w + 1
        for k, (v, of) in enumerate(x["ids"]):
            ends[e + k] = rest[k, len(v) - 1 - same]
            own = dict(shared)
            for p in range(same, len(v)):   # and those behind it: #1, #2
                if of[p] >= 0:
                    each[w] = rest[k, p - same][[1, 3]]
                    own[of[p]], w = w, w + 1
            where.append([own[i] for i in sorted(own)])
        e += len(ids)
        if r % 250 == 249:
            mx.clear_cache()
            print(f"  {r + 1} of {len(rows)} questions; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    ends.flush(), each.flush()
    (out / "where.json").write_text(json.dumps({"where": where, "words": w, "deep": deep}))
    print(f"{e} looks, {w} words; {(time.time() - t0) / 60:.1f} minutes\ndone", flush=True)


def pointer(size, wide, deep, drop):
    """A small reader of the big one's states: at every word of the question (two depths) and at the end (four). Two or three layers that look at all of them together say for every word whether it is one of the names, or of the other words, that are needed next, and whether anything is missing at all."""
    import torch
    import torch.nn as nn

    class Pointer(nn.Module):
        def __init__(self):
            super().__init__()
            self.word, self.end, self.place, self.drop = nn.Linear(2 * size, wide), nn.Linear(4 * size, wide), nn.Embedding(128, wide), nn.Dropout(drop)
            self.mix = nn.TransformerEncoder(nn.TransformerEncoderLayer(wide, 4, 4 * wide, drop, "gelu", batch_first=True, norm_first=True), deep, enable_nested_tensor=False)
            self.norm, self.out, self.done = nn.LayerNorm(wide), nn.Linear(wide, 2), nn.Linear(wide, 1)

        def forward(self, W, E, on):
            x = torch.cat([self.end(self.drop(E))[:, None], self.word(self.drop(W)) + self.place(torch.arange(W.shape[1], device=W.device).clamp(max=127))], 1)
            x = self.norm(self.mix(x, src_key_padding_mask=~torch.cat([on.new_ones(len(on), 1), on], 1)))
            return self.out(x[:, 1:]).permute(2, 0, 1), self.done(x[:, 0])[:, 0]
    return Pointer()


class Voice:
    """What small maps read from the states of the big one at every look: which words it points at, how clearly it believes that it is done, and the numbers of its signs."""

    def __init__(self, out, dev, state=None):
        import torch
        from converse import WORD
        self.rows, self.small, at = json.loads((out / "questions.json").read_text()), torch.load(out / "small.pt", weights_only=False), json.loads((out / "where.json").read_text())
        self.where, self.front, self.deep, self.dev = at["where"], self.small["front"][:len(at["where"])], at["deep"], dev
        self.ends, self.each = np.load(out / "ends.npy", mmap_mode="r"), np.load(out / "words.npy", mmap_mode="r")
        self.size, self.side = self.ends.shape[-1], [self.rows[i]["side"] for i, _ in self.front]
        self.texts, self.spans = [f"Question: {self.rows[i]['q']}\nKnown: {'; '.join(marks(n)) or 'nothing yet'}\nNext:" for i, n in self.front], []
        for t, (i, n) in zip(self.texts, self.front):
            first, behind = len("Question: "), len("Question: ") + len(self.rows[i]["q"])
            self.spans.append([m.span() for m in WORD.finditer(t) if first <= m.start() < behind or n and behind + len("\nKnown: ") <= m.start() < len(t) - len("\nNext:")])
        assert all(len(a) == len(b) for a, b in zip(self.spans, self.where)), "the words do not fit"
        self.mean, self.std, self.maps, self.pointer = None, None, {}, None
        if state:
            self.mean, self.std, self.maps, self.pointer = state["mean"], state["std"], state["maps"], pointer(self.size, *state["built"])
            self.pointer.load_state_dict(state["pointer"])
            self.pointer.to(dev).eval()

    def even(self, v):
        import torch
        return torch.nn.functional.layer_norm(torch.tensor(np.asarray(v, np.float32)), (self.size,))

    def due(self, j):
        """What is taught for this look: the words and names, or None, if nothing is missing any more."""
        x = self.rows[self.front[j][0]]
        return x["turns"][self.front[j][1]] if self.front[j][1] < len(x["turns"]) else None

    def state(self, js):
        """Its states at the end of these looks, as the maps for the signs take them."""
        return (self.even(self.ends[js]).flatten(1) - self.mean) / self.std

    def far(self, js, name):
        return self.state(js) @ self.maps[name][0] + self.maps[name][1]

    def points(self, js):
        """[kinds, rows, words]: the logarithm of the odds for every word, which of them count, and how clearly it believes that it is done."""
        import torch
        w, where = max(len(self.where[j]) for j in js), self.where
        at = np.array([where[j] + [where[j][0]] * (w - len(where[j])) for j in js])
        on = torch.tensor([[1] * len(where[j]) + [0] * (w - len(where[j])) for j in js], device=self.dev).bool()
        s, done = self.pointer(self.even(self.each[at.ravel()]).flatten(1).view(len(js), w, -1).to(self.dev), self.even(self.ends[js]).flatten(1).to(self.dev), on)
        return s, on, done

    def says(self, js):
        import torch
        from converse import Asker
        out = []
        with torch.no_grad():
            for c in range(0, len(js), 64):
                s, on, done = self.points(js[c:c + 64])
                s, done = s.cpu().numpy(), done.sigmoid().tolist()
                for n, j in enumerate(js[c:c + 64]):
                    p = [s[k, n, :len(self.where[j])] > 0 for k in (0, 1)]
                    out.append({"names": Asker.pointed(self.texts[j], self.spans[j], p[0]), "words": Asker.pointed(self.texts[j], self.spans[j], p[0] | p[1]), "done": done[n]})
        return out


def learn(args, out):
    import torch
    import torch.nn.functional as F
    from converse import plain
    dev, t0 = torch.device("cpu" if args.cpu else "mps"), time.time()
    V = Voice(out, dev)
    rows, small, front, due, size = V.rows, V.small, V.front, V.due, V.size
    of = {s: [j for j, v in enumerate(V.side) if v == s] for s in ("learn", "watch", "speak")}
    # the signs: a straight map from its states at the end to the numbers of the small one (closed form)
    X = V.even(V.ends[of["learn"]]).flatten(1)
    V.mean, V.std = X.mean(0), X.std(0).clamp(min=1e-6)
    X = (X - V.mean) / V.std
    K = X @ X.T
    for name in ("wanted", "sought"):
        Y = small[name][of["learn"]].float()
        V.maps[name] = X.T @ torch.linalg.solve(K + args.ridge * torch.eye(len(X)), Y - Y.mean(0)), Y.mean(0)
    fits = {name: float(1 - ((V.far(of["watch"], name) - small[name][of["watch"]].float()) ** 2).sum() / ((small[name][of["watch"]].float() - V.maps[name][1]) ** 2).sum()) for name in V.maps}
    del X, K
    # where it points
    rng = random.Random(0)
    asked = sorted({front[j][0] for j in of["learn"]})
    rng.shuffle(asked)
    apart = set(asked[:len(asked) // 20])   # (a twentieth of the questions says when to stop)
    held, practice = ([j for j in of["learn"] if due(j) is not None and (front[j][0] in apart) == side] for side in (True, False))
    torch.manual_seed(0)
    built = args.wide, args.deep, args.drop
    V.pointer = pointer(size, *built).to(dev)
    opt = torch.optim.AdamW(V.pointer.parameters(), lr=args.lr, weight_decay=0.05)

    def lost(js):
        s, on, done = V.points(js)
        want = torch.zeros_like(s)
        for n, j in enumerate(js):
            t, x = V.texts[j], due(j)
            for k, name in enumerate(("names", "words")):
                for w, (u, v) in enumerate(V.spans[j]):
                    want[k, n, w] = float(x is not None and t[u:v].lower() in x[name])
        real = torch.tensor([due(j) is not None for j in js], device=dev)
        v = F.binary_cross_entropy_with_logits(s, want, reduction="none").mean(0) * on
        return (v.sum(1) / on.sum(1))[real].mean() + 0.1 * F.binary_cross_entropy_with_logits(done, (~real).float())
    ends_too = [j for j in of["learn"] if due(j) is None and front[j][0] not in apart]
    steps, best, kept = args.rounds * len(practice) // 48, (9e9, 0), None
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))

    def exact(js, said):
        """Exactly the taught names and words, each kind of question for itself; and how often it knows that it is done, or not yet."""
        res = {}
        for who in ("put", "people"):
            those = [(j, x) for j, x in zip(js, said) if rows[front[j][0]]["whose"] == who]
            for k in ("names", "words"):
                res[f"{who}, {k}"] = float(np.mean([set(plain(x[k])) == set(due(j)[k]) for j, x in those if due(j) is not None]))
            res[f"{who}, done"] = float(np.mean([(x["done"] > 0.5) == (due(j) is None) for j, x in those]))
        return res
    for step in range(1, steps + 1):
        V.pointer.train()
        opt.zero_grad()
        loss = lost(rng.sample(practice, 40) + rng.sample(ends_too, 8))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(V.pointer.parameters(), 1.0)
        opt.step(), sched.step()
        if step % 200 == 0 or step == steps:
            V.pointer.eval()
            with torch.no_grad():
                v = float(np.mean([lost(held[c:c + 48]).item() for c in range(0, len(held), 48)]))
            if v < best[0]:
                best, kept = (v, step), {k: x.detach().cpu().clone() for k, x in V.pointer.state_dict().items()}
            print(f"  step {step} of {steps}: {loss.item():.3f}, on those kept apart {v:.3f}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    V.pointer.load_state_dict(kept)
    V.pointer.eval()
    res = {"the big one": exact(of["watch"], V.says(of["watch"])), "the small one": exact(of["watch"], [{k: small[k][j] for k in ("names", "words", "done")} for j in of["watch"]]), "signs, share of what differs": fits, "kept from step": best[1]}
    for k, v in res.items():
        print(k, {a: round(b, 3) for a, b in v.items()} if isinstance(v, dict) else v, flush=True)
    said, js = {}, [*of["watch"], *of["speak"]]
    for j, x, a, b in zip(js, V.says(js), V.far(js, "wanted"), V.far(js, "sought")):
        i, n = front[j]
        said[rows[i]["q"], n] = {**x, "wanted": a.half(), "sought": b.half()}
    torch.save(said, out / "said.pt")
    torch.save({"maps": V.maps, "mean": V.mean, "std": V.std, "pointer": kept, "built": built, "deep": V.deep}, out / "maps.pt")
    (out / "results.json").write_text(json.dumps({**res, "numbers learned": int(sum(v.numel() for v in kept.values()) + sum(a.numel() for a, _ in V.maps.values()))}, indent=1))
    print(f"{len(said)} looks are kept; {(time.time() - t0) / 60:.1f} minutes\ndone", flush=True)


def practise(args, out):
    """The signs that SmolLM2 feels practise by what helps it. What learns is the straight map, and beside it one that bends (at first it says nothing)."""
    import torch
    import torch.nn.functional as F
    from converse import filled
    from knows import KNOWING, reader
    from people import steps as steps_of
    from real import norm
    from reply import NOTHING
    dev, t0, rng = torch.device("cpu" if args.cpu else "mps"), time.time(), random.Random(0)
    V, z = Voice(out, dev, torch.load(out / "maps.pt", weights_only=False)), torch.load(Path(args.run) / "chains.pt", weights_only=False)
    mine, texts, step_of = {x["q"] for x in V.rows if x["side"] != "speak"}, z["texts"], {}
    passage = lambda t: texts[t["text"]] if t["text"] >= 0 else t["passage"]
    for side in ("practice", "watched"):   # the steps with their passages, as in onelook.py
        for c in z[side]:
            for t in c["turns"] if c["q"] in mine else ():
                p, a = passage(t), norm(t["a"])
                step_of[c["q"], len(t["known"])] = {"q": c["q"], **t, "passage": p, "hard": [v for v in map(passage, c["turns"]) if v != p and a not in norm(v)], "wrong": [texts[i] for i in t["wrong"]], "whose": "put"}
        for x in steps_of(args.people, side):
            step_of[x["q"], len(x["known"])] = {**x, "whose": "people"}
    del z
    whole = lambda j: (V.rows[V.front[j][0]]["q"], V.front[j][1])
    of = {s: [j for j, v in enumerate(V.side) if v == s and V.due(j) is not None and whole(j) in step_of] for s in ("learn", "watch")}
    said = dict(zip([*of["learn"], *of["watch"]], V.says([*of["learn"], *of["watch"]])))
    B = reader(args, torch.load(args.answers, weights_only=False), KNOWING[:2])
    B.grid, size = 32, V.small["wanted"][of["learn"]].float().std(0).to(dev)
    for v in (*B.learned.values(), *B.felt.values(), B.signs.turn):
        v.requires_grad_(False)

    def blurred(words, x):
        """(as in onelook.py: with questions that it has practised on it points more exactly than with new ones)"""
        w, more = words.split(), [v for v in re.findall(r"[^\W_]{4,}", " ".join([x["q"], *x["known"]])) if v not in words]
        if rng.random() >= args.blur:
            return words
        if len(w) > 1 and rng.random() < 0.6:
            w.pop(rng.randrange(len(w)))
        elif more:
            w.insert(rng.randrange(len(w) + 1), rng.choice(more))
        return " ".join(w)

    def row(j, numbers, who=None, blur=False):
        """What SmolLM2 gets: the whole question, what is known, the words, and the numbers of the signs."""
        x, g = step_of[whole(j)], who or said[j]
        words = filled(g["words"], x["known"])
        words = blurred(words, x) if blur else words
        return {"q": x["ask"], "whole": x["q"], "known": x["known"], "name": words, "short": words, "beside": words, "numbers": numbers}
    straight, always = (v.clone().to(dev).requires_grad_() for v in V.maps["wanted"])
    g = torch.Generator().manual_seed(0)
    bend = [(torch.randn(len(straight), args.bend, generator=g) / len(straight) ** 0.5).to(dev).requires_grad_(), torch.zeros(args.bend, straight.shape[1], device=dev).requires_grad_()] if args.bend else []
    numbers = lambda x: x @ straight + always + (F.gelu(F.dropout(x, args.drop, torch.is_grad_enabled()) @ bend[0]) @ bend[1] if bend else 0.0)
    opt = torch.optim.AdamW([{"params": [straight, always], "lr": args.lr_signs}, {"params": bend, "lr": args.lr_bend}], weight_decay=0.0)
    rng.shuffle(of["learn"])
    held, practice, hands = of["learn"][:args.apart], of["learn"][args.apart:], []
    for _ in range(args.rounds_signs):
        order = rng.sample(practice, len(practice))
        for c in range(0, len(order), 16 * args.turns):   # (passages of similar length together, in chance order)
            some = sorted(order[c:c + 16 * args.turns], key=lambda j: len(step_of[whole(j)]["passage"]))
            some = [some[k:k + args.turns] for k in range(0, len(some) - args.turns + 1, args.turns)]
            hands += rng.sample(some, len(some))
    hands = hands[:args.hands or None]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / len(hands))))))

    def wrong(x):
        return rng.choice(x["hard"] if x["hard"] and rng.random() < 0.5 else x["wrong"] or x["hard"])

    def reads(part, ways):
        """part: [(row, passage, answer)]. The loss of every piece of an answer, whether it is the likeliest one, and whose it is."""
        B.ways = list(ways)
        s, goal, i, k, _ = B.packed(part, "practice")
        return F.nll_loss(s, goal, reduction="none"), s.argmax(1) == goal, i, k

    def look(js, who):
        """Word for word right behind the right passage, each kind of question for itself: with words and signs (and with the words alone). who: whose words and whose numbers."""
        right, order, res = np.zeros((2, len(js))), sorted(range(len(js)), key=lambda i: len(step_of[whole(js[i])]["passage"])), {}
        with torch.no_grad():
            for c in range(0, len(order), 12):
                at = order[c:c + 12]
                _, hit, i, k = reads([(row(js[a], who[1][a], who[0][a]), step_of[whole(js[a])]["passage"], step_of[whole(js[a])]["a"]) for a in at], KNOWING[:2])
                right[:, at] = torch.zeros(2, len(at), device=dev).index_put_((k, i), (~hit).float(), accumulate=True).cpu().numpy() == 0
                if dev.type == "mps" and c % 120 == 0:
                    torch.mps.empty_cache()
        for w in ("put", "people"):
            at = [a for a, j in enumerate(js) if step_of[whole(j)]["whose"] == w]
            if at:
                res[w] = [round(100 * float(right[k, at].mean()), 1) for k in (0, 1)]
        return res, right

    def own(js):
        with torch.no_grad():
            return torch.cat([numbers(V.state(js[c:c + 512]).to(dev)) for c in range(0, len(js), 512)])
    watch = of["watch"][::max(1, len(of["watch"]) // args.watched)]
    words = [said[j] for j in watch]
    small = [{k: V.small[k][j] for k in ("names", "words")} for j in watch], V.small["wanted"][watch].float().to(dev)
    res = {}
    for name, who in (("the small Qwen", small), ("the big one, copied", (words, own(watch))), ("the words of the big one, the signs of the small one", (words, small[1])), ("the words of the small one, the signs of the big one, copied", (small[0], own(watch)))):
        res[name], res[name, "each"] = look(watch, who)
        print(f"{name}: with words and signs, with the words alone: {res[name]}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    print(f"{len(practice)} steps to practise with, {len(held)} kept apart, {len(watch)} watched; {len(hands)} hands of {args.turns}; {sum(v.numel() for v in (straight, always, *bend)):,} numbers", flush=True)

    def kept_apart():
        """The loss on the steps that are kept apart, always behind the same passages."""
        r, out_, n = random.Random(3), 0.0, 0
        with torch.no_grad():
            for c in range(0, len(held), 12):
                js, part = held[c:c + 12], []
                z_ = own(js)
                for a, j in enumerate(js):
                    x = step_of[whole(j)]
                    astray = r.random() < args.astray and (x["hard"] or x["wrong"])
                    part.append((row(j, z_[a]), r.choice(x["hard"] or x["wrong"]) if astray else x["passage"], NOTHING if astray else x["a"]))
                v, *_ = reads(part, KNOWING[:1])
                out_, n = out_ + float(v.sum()), n + len(v)
        return out_ / n
    best, kept, mean, save = (kept_apart(), 0), None, None, lambda: [v.detach().clone() for v in (straight, always, *bend)]
    print(f"  before: {best[0]:.4f} on those kept apart", flush=True)
    kept, begin = save(), time.time()
    for step, js in enumerate(hands, 1):
        opt.zero_grad()
        z_, part = numbers(V.state(js).to(dev)), []
        z_ = z_ + args.noise * size * torch.randn_like(z_)
        for a, j in enumerate(js):
            x = step_of[whole(j)]
            astray = rng.random() < args.astray and (x["hard"] or x["wrong"])
            part.append((row(j, z_[a], blur=True), wrong(x) if astray else x["passage"], NOTHING if astray else x["a"]))
        v, *_ = reads(part, KNOWING[:1])
        v.mean().backward()
        torch.nn.utils.clip_grad_norm_([straight, always, *bend], 1.0)
        opt.step(), sched.step()
        mean = float(v.mean()) if mean is None else 0.98 * mean + 0.02 * float(v.mean())
        if step % 10 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % args.tell == 0 or step == len(hands):
            now = kept_apart()
            if now < best[0]:
                best, kept = (now, step), save()
            print(f"  step {step} of {len(hands)}: {mean:.4f}, on those kept apart {now:.4f}; {(time.time() - begin) / step:.2f} s per step", flush=True)
    for v, k in zip((straight, always, *bend), kept):
        v.data.copy_(k)
    name = "the big one, practised"
    res[name], res[name, "each"] = look(watch, (words, own(watch)))
    print(f"{name} (from step {best[1]}): {res[name]}", flush=True)
    speak = torch.load(out / "said.pt", weights_only=False)
    js = [j for j, v in enumerate(V.side) if v == "speak"]
    for j, v in zip(js, own(js).cpu()):
        speak[whole(j)] = {**speak[whole(j)], "wanted": v.half()}
    torch.save(speak, out / f"said-{args.name}.pt")
    torch.save({"kept": [v.cpu() for v in kept], "from step": best[1]}, out / f"maps-{args.name}.pt")
    (out / f"results-{args.name}.json").write_text(json.dumps({**{k: v for k, v in res.items() if isinstance(k, str)}, "kept from step": best[1], "on those kept apart": best[0], "config": vars(args)}, indent=1))
    np.savez(out / f"each-{args.name}.npz", **{k[0].replace(" ", "_"): v for k, v in res.items() if isinstance(k, tuple)}, groups=np.array([whole(j)[0] for j in watch]))
    print(f"{(time.time() - t0) / 60:.1f} minutes\ndone", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    for step in ("prepare", "look", "learn", "practise"):
        p.add_argument(f"--{step}", action="store_true")
    p.add_argument("--run", default="runs/converse-3", help="questions that were put together from single ones, to practise on")
    p.add_argument("--people", default="runs/people", help="and some that people wrote (people.py)")
    p.add_argument("--asker", default="runs/people-both/asker.pt", help="the small Qwen whose signs are the example")
    p.add_argument("--chains", type=int, default=3000)
    p.add_argument("--most", type=int, default=5, help="so many steps at most in the plans for the tests (threads.py --most)")
    p.add_argument("--model", default="../qwen7b/four-bit")
    p.add_argument("--ridge", type=float, default=10000.0)
    p.add_argument("--wide", type=int, default=256, help="how wide the small reader of its states is")
    p.add_argument("--deep", type=int, default=2)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--drop", type=float, default=0.3)
    p.add_argument("--answers", default="runs/people-both/answerer.pt", help="with --practise: the SmolLM2 that hears it")
    p.add_argument("--name", default="practised", help="with --practise: how the result is called")
    p.add_argument("--bend", type=int, default=256, help="with --practise: so wide is the map that bends (0: none)")
    p.add_argument("--lr-signs", type=float, default=6e-6, help="for the straight map: fourteen thousand numbers go into every one that comes out")
    p.add_argument("--lr-bend", type=float, default=1e-4)
    p.add_argument("--rounds-signs", type=int, default=2, help="so many times through all steps")
    p.add_argument("--turns", type=int, default=12, help="so many steps at once")
    p.add_argument("--astray", type=float, default=0.35)
    p.add_argument("--blur", type=float, default=0.35)
    p.add_argument("--noise", type=float, default=0.35)
    p.add_argument("--tell", type=int, default=150)
    p.add_argument("--apart", type=int, default=360, help="so many steps say when to stop")
    p.add_argument("--watched", type=int, default=2000, help="so many of the watched steps are looked at, at most")
    p.add_argument("--hands", type=int, default=0, help="stop after so many")
    p.add_argument("--few", type=int, default=0, help="with --prepare: only so many questions of every kind")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"config-{'prepare' if args.prepare else 'look' if args.look else 'practise' if args.practise else 'learn'}.json").write_text(json.dumps(vars(args), indent=1))
    (prepare if args.prepare else look if args.look else practise if args.practise else learn)(args, out)


if __name__ == "__main__":
    main()
