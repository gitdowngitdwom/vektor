"""The really big one never reads. SmolLM2 reads a text, and what it has in mind becomes the memory of Qwen2.5-7B.

real.py did that in December for readers of 0.5 and 1.5 billion parameters, on rented cards. This is the same for the big one, rounded to four bits, on a Mac with 16 GB (mlx). Reading is what takes the big one so long: two seconds for a few places, ten for a folder. SmolLM2 reads the same in
a tenth of that, and for every layer of the big one a straight map makes keys and values of its states. The big one sees only the question. So it is cheap to practise, too: the text never runs through the big one, only questions and answers do.

    ../mlx-env/bin/python -I big_memory.py --fit 600 --out runs/big-memory                  # the maps in closed form: from SmolLM2's states to the keys and values that the big one would have had itself (half an hour)
    ../mlx-env/bin/python -I big_memory.py --practise 1500 --out runs/big-memory             # they practise on the answers to questions about other texts
    ../mlx-env/bin/python -I big_memory.py --ask --maps practised --out runs/big-memory      # the 404 questions of December: from the text, from the memory, from that of another text, and with nothing
    ../mlx-env/bin/python -I big_memory.py --exam runs/scout-fresh,runs/scout-fresh-other --every 4 --maps practised --out runs/big-memory      # questions of several steps: what SmolLM2 has found (scout.py), as text and as memory
    ... --ask or --exam with --spelled 4      # and SmolLM2, who has the text in front of it, sees to the spelling: the big one says only what stands there

Each map reads SmolLM2 at several depths side by side, at the same piece and at the last piece of its word, and in a dictionary: the big one's own vector for the same letters (real.py --wide). What is found in closed form stays as it is; what practice adds is small (--rank).
The two cut 7% of the pieces differently, names above all. With --cuts big the memory has a place for every piece that the big one itself would make of the text, and in the dictionary stands its own vector for it (as real.py --cuts reader).
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import DEMO, grade, load as squad, pieces, places, spread

PRE, POST, TINY = "Message:", "\nQuestion: {q}\nAnswer:", "HuggingFaceTB/SmolLM2-360M-Instruct"
AGAIN, END = "\nThe message says:", "\n\n"   # an answer ends as in the example. (Its special end piece costs the big one 22.6 even behind the text itself, this one 0.9. The first practice, on 2 January, asked for the special one, and the big one unlearned everything else.)


class Kept:
    """What a model has in mind already: keys (turned to their places) and values. What it reads next stands behind them."""

    def __init__(self, k=None, v=None):
        self.k, self.v, self.offset, self.now = k, v, 0 if k is None else k.shape[2], None

    def update_and_fetch(self, k, v):
        import mlx.core as mx
        if self.k is not None:
            many = lambda a: mx.broadcast_to(a, (len(k), *a.shape[1:])).astype(k.dtype)
            k, v = mx.concatenate([many(self.k), k], 2), mx.concatenate([many(self.v), v], 2)
        self.now = k, v
        return k, v


def runs(M, ids, front=None, states=False, own=False):
    """M reads rows of pieces behind what it has in mind (front: keys and values per layer). Its state behind the last layer, its states in front of every layer, the keys and values that it makes of these pieces (not turned yet), and all that it has in mind then."""
    h, seen, made, now = M.model.embed_tokens(ids), [], [], []
    for i, layer in enumerate(M.model.layers):
        if states:
            seen.append(h)
        if own:
            x = layer.input_layernorm(h)
            made.append((layer.self_attn.k_proj(x), layer.self_attn.v_proj(x)))
        c = Kept(*front[i]) if front else Kept()
        h = layer(h, "causal", c)
        now.append(c.now)
    return M.model.norm(h), seen, made, now


def even(x):
    """Every state on the same scale (layer norm without weights, as everywhere here)."""
    import mlx.core as mx
    x = x.astype(mx.float32)
    x = x - x.mean(-1, keepdims=True)
    return x / mx.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)


class Spelled:
    """The big one answers from memory, and what it remembers of names and numbers is sometimes a little off: "Wizeman's View". SmolLM2 has the text in front of it, so it can see to the spelling: the big one may only say what stands there, from the beginning of one word to the end of another.
    The big one still sees nothing of the text. Everything is counted in bytes, so it does not matter into which pieces a text is cut."""

    def __init__(self, tok, longest=24):
        odd = [b for b in range(256) if not (33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255)]
        back = {**{chr(b): b for b in range(256) if b not in odd}, **{chr(256 + i): b for i, b in enumerate(odd)}}   # (how the letters of these dictionaries stand for bytes)
        known = {bytes(back[c] for c in t): i for t, i in tok.get_vocab().items() if all(c in back for c in t)}
        self.ends = np.array([i for b, i in known.items() if b"\n" in b] + [tok.eos_token_id])   # all pieces with which an answer is over
        self.known, self.longest = {b: i for b, i in known.items() if b"\n" not in b and len(b) <= longest}, longest

    def take(self, text, lead=" "):
        """The text in which an answer has to stand: where one can begin and where one can end. (lead: what stands in front of every answer.)"""
        at = np.cumsum([0] + [len(c.encode()) for c in text]).tolist()
        letter = [c.isalnum() for c in text] + [False]
        self.text = text.encode()
        self.stop = {at[i] for i in range(1, len(text) + 1) if not (letter[i - 1] and letter[i])}
        self.first = {}
        for i, c in enumerate(text):
            if not c.isspace() and not (i and letter[i - 1] and letter[i]):
                for t, p in self.on(lead.encode() + self.text[at[i]:at[i] + self.longest], at[i] - len(lead)):
                    self.first.setdefault(t, set()).add(p)
        return self

    def on(self, here, p):
        """Every piece with which it can go on from a place, and where it is then."""
        line = here.split(b"\n")[0]
        return [(self.known[line[:n]], p + n) for n in range(1, min(self.longest, len(line)) + 1) if line[:n] in self.known]

    def next(self, places):
        if places is None:
            return self.first
        out = {}
        for p in places:
            for t, q in self.on(self.text[p:p + self.longest], p):
                out.setdefault(t, set()).add(q)
        return out


class Team:
    """SmolLM2, who reads, and the big one, who remembers."""

    def __init__(self, args):
        import mlx.core as mx
        from mlx_lm import load
        (self.S, s), (self.U, u) = load(TINY), load(args.model, **({"adapter_path": args.practised} if getattr(args, "practised", "") else {}))
        self.s, self.u = getattr(s, "_tokenizer", s), getattr(u, "_tokenizer", u)
        self.ids = lambda tok, t: tok(t, add_special_tokens=False)["input_ids"]
        # the words in front of the memory, those behind it, what an answer begins and ends with, and how the big one is asked to say the text again
        self.before, self.post, self.lead, self.end, self.again, self.talk = DEMO + PRE, POST, " ", END, AGAIN, False
        if getattr(args, "shots", "") == "short":   # (a chat in which everything that is always the same stands in front of the texts: it is read once, and in practice only the question itself goes through the big one. As scout.py and study.py --short)
            from scout import SHORT
            whole = self.u.apply_chat_template([{"role": "user", "content": SHORT + "\n\n@@@\n\nQuestion: {q}"}], add_generation_prompt=True, tokenize=False)
            (self.before, self.post), self.lead, self.end, self.talk = whole.split("@@@"), "", self.u.eos_token, True
            self.again = self.post.format(q="What do the texts say here?")
        elif getattr(args, "shots", ""):   # (a chat with six worked examples, word for word as in scout.py --with-shots; or with none, as the big one practises: study.py)
            from scout import ASKS, SURE, shown
            talk = [] if args.shots == "none" else [m for e in json.loads(Path(args.shots).read_text()) for m in ({"role": "user", "content": shown(e, "example")}, {"role": "assistant", "content": e["a"]})]
            whole = self.u.apply_chat_template([*talk, {"role": "user", "content": "Read these texts and answer the question at the end.\n\n@@@\n\n" + ASKS + SURE * bool(talk)}], add_generation_prompt=True, tokenize=False)
            (self.before, self.post), self.lead, self.end, self.talk = whole.split("@@@"), "", self.u.eos_token, True
            self.again = self.post.format(q="What do the texts say here, word for word?")
        self.first = len(self.ids(self.u, self.before))   # where the memory begins
        self.cuts = getattr(args, "cuts", "") or "tiny"
        self.eos, self.layers, far = self.u.eos_token_id, len(self.U.model.layers), len(self.S.model.layers)
        near = [round(l * far / self.layers) for l in range(self.layers)]
        cut = lambda d: max(0, min(far - 1, d))
        self.depths = [[1, cut(n - 5), n, cut(n + 5)] for n in near]   # at the piece itself
        self.ends = [[n, cut(n + 5)] for n in near]   # and at the last piece of its word
        self.front_s, self.front_u = (runs(M, mx.array([self.ids(tok, words)]))[3] for M, tok, words in ((self.S, self.s, DEMO + PRE), (self.U, self.u, self.before)))
        f = Path(args.out) / "book.npy"   # the dictionary: for every piece of SmolLM2's the big one's own vector for the same letters
        if self.cuts == "tiny" and not f.exists():
            said = self.s.batch_decode([[i] for i in range(len(self.s))])
            cuts = [x if "�" not in t else [] for t, x in zip(said, self.ids(self.u, said))]
            book = np.zeros((len(cuts), self.U.args.hidden_size), np.float16)
            for c in range(0, len(cuts), 2048):
                part = cuts[c:c + 2048]
                w = max(1, max(map(len, part)))
                e = self.U.model.embed_tokens(mx.array([x + [0] * (w - len(x)) for x in part])).astype(mx.float32) * mx.array([[1.0] * len(x) + [0.0] * (w - len(x)) for x in part])[:, :, None]
                book[c:c + len(part)] = np.array(even(e.sum(1)).astype(mx.float16))
            np.save(f, book)
        self.book = mx.array(np.load(f)) if self.cuts == "tiny" else None
        mx.eval(self.front_s, self.front_u, *([] if self.book is None else [self.book]))

    def sheets(self, texts, far=1):
        """Many texts, each as it stands among the others: in the chat every one has its number."""
        return [("\n\n" if i > far else "") + f"[{i}] {t}" for i, t in enumerate(texts, far)] if self.talk else texts

    def one(self, texts):
        """Several texts as a single one."""
        return ("" if self.talk else "\n").join(self.sheets(texts))

    def found(self, x):
        """What SmolLM2 has found for a question (scout.py), as one text."""
        return self.one([t for t, _ in x["finds"]]) or found(x)

    def reads(self, text):
        """What SmolLM2 has in mind about a text: its states at every piece in front of every layer, where the last piece of each word is, and the pieces."""
        import mlx.core as mx
        ids = pieces(self.s, text, self.cuts == "big")[0]
        _, seen, *_ = runs(self.S, mx.array([ids]), self.front_s, states=True)
        seen = even(mx.stack([h[0] for h in seen]))
        if self.cuts == "tiny":
            return seen, mx.array(places(self.s, text)[1]), mx.array(ids)
        own, last, _ = places(self.s, text, self.u)   # for every piece of the big one's: SmolLM2's piece in which it ends, and the last one of its word
        at = {p: j for j, p in enumerate(own)}
        return seen[:, mx.array(own)], mx.array([at.get(p, j) for j, p in enumerate(last)]), mx.array(pieces(self.u, text)[0])

    def words(self, ids):
        """The dictionary: the big one's own vector for every piece."""
        import mlx.core as mx
        return self.book[ids].astype(mx.float32) if self.cuts == "tiny" else even(self.U.model.embed_tokens(ids))

    def inputs(self, x, l):
        """What the map of layer l reads, a row for every piece."""
        import mlx.core as mx
        seen, ends, ids = x
        return mx.concatenate([*(seen[d] for d in self.depths[l]), *(seen[d][ends] for d in self.ends[l]), self.words(ids)], 1)

    def memory(self, maps, x, at, spare=False):
        """SmolLM2's states as keys and values of the big one, from place `at` on. (spare: in practice, what the maps read is not kept for the way back but made once more; for long texts it would be gigabytes.)"""
        import mlx.core as mx

        def made(l, own, m):
            X = self.inputs(x, l)
            y = X @ m["W"].astype(mx.float32) + own["b"]
            if "A" in own:
                y = y + X @ own["A"] @ own["B"]
            a = self.U.model.layers[l].self_attn
            k, v = (z.reshape(len(X), a.n_kv_heads, -1).transpose(1, 0, 2)[None] for z in mx.split(y, 2, 1))
            return a.rope(k, offset=at), v
        out = []
        for l, m in enumerate(maps):
            f = lambda own, l=l, m=m: made(l, own, m)
            out.append((mx.checkpoint(f) if spare else f)({k: v for k, v in m.items() if k != "W"}))
        return out

    def behind(self, *parts):
        """What the big one has in mind: the example, and the memory behind it (or several, one behind the other)."""
        import mlx.core as mx
        return [tuple(mx.concatenate([a, *(b.astype(a.dtype) for b in more)], 2) for a, *more in zip(f, *(m[l] for m in parts))) for l, f in enumerate(self.front_u)]

    def folder(self, maps, texts, first):
        """SmolLM2's memory of many texts, each read by itself; and where each of them begins."""
        import mlx.core as mx
        parts, begins = [], [first]
        for t in texts:
            x = self.reads(t)
            parts.append(self.memory(maps, x, begins[-1]))
            begins.append(begins[-1] + len(x[2]))
            mx.eval(parts[-1])
        return self.behind(*parts), begins

    def looks(self, front, question, begins):
        """At which of the texts that it has in mind does the big one look while it takes in a question? For every layer and every head: the shares of the texts, seen from the last piece and from all pieces of the question on average."""
        import mlx.core as mx
        ids, out = self.ids(self.u, self.post.format(q=question)), []
        h = self.U.model.embed_tokens(mx.array([ids]))
        for i, layer in enumerate(self.U.model.layers):
            a, c = layer.self_attn, Kept(*front[i])
            q = a.q_proj(layer.input_layernorm(h)).reshape(1, len(ids), a.n_heads, -1).transpose(0, 2, 1, 3)
            h = layer(h, "causal", c)
            q, k = a.rope(q, offset=c.offset)[0].astype(mx.float32), mx.repeat(c.now[0][0], a.n_heads // a.n_kv_heads, 0).astype(mx.float32)
            w = mx.softmax((q @ k[:, :begins[-1]].transpose(0, 2, 1)) * a.scale, -1)   # (only what stood in mind before the question)
            each = mx.stack([w[:, :, b:e].sum(-1) for b, e in zip(begins, begins[1:])], -1)   # heads x pieces x texts
            out.append(mx.stack([each[:, -1], each.mean(1)]))
        return mx.stack(out)   # layers x 2 x heads x texts

    def says(self, h):
        return self.U.lm_head(h) if hasattr(self.U, "lm_head") else self.U.model.embed_tokens.as_linear(h)

    def answer(self, front, question, most=16):
        """Its likeliest answer, piece by piece, until the end of the line."""
        import mlx.core as mx
        ids, said = self.ids(self.u, self.post.format(q=question)), []
        for _ in range(most):
            h, _, _, front = runs(self.U, mx.array([ids]), front)
            t = int(self.says(h[:, -1]).argmax(-1).item())
            if t == self.eos or "\n" in self.u.decode([t]):
                break
            said.append(t)
            ids = [t]
        return self.u.decode(said).strip()

    def spelled(self, front, question, text, beam=4, most=32):
        """The likeliest of all answers that stand in the text, as far as `beam` ways side by side can tell, and how likely it is (the sum over its pieces and its end). And the same for what it would say freely."""
        import mlx.core as mx
        logs = lambda h: np.array(mx.log(mx.softmax(self.says(h[:, -1]).astype(mx.float32), -1) + 1e-30))
        over = lambda row: float(np.log(np.exp(row[self.spell.ends]).sum() + 1e-30))
        self.spell = getattr(self, "spell", None) or Spelled(self.u)
        self.spell.take(text, self.lead)
        h, _, _, then = runs(self.U, mx.array([self.ids(self.u, self.post.format(q=question))]), front)
        start = logs(h)
        s, now, alive, done = start, then, [(0.0, [], None)], [(-1e9, [])]
        for _ in range(most):
            new = []
            for r, (c, said, at) in enumerate(alive):
                if said and at & self.spell.stop and any(x.isalnum() for x in self.u.decode(said)):
                    done.append((c + over(s[r]), said))
                new += [(c + float(s[r, t]), [*said, t], to, r) for t, to in self.spell.next(at).items()]
            best = max(done)[0]
            new = sorted((x for x in new if x[0] > best), key=lambda x: -x[0])[:beam]   # (an answer only gets less likely the longer it is)
            if not new:
                break
            rows = mx.array([x[3] for x in new])
            h, _, _, now = runs(self.U, mx.array([[x[1][-1]] for x in new]), [(k[rows], v[rows]) for k, v in now])
            s, alive = logs(h), [x[:3] for x in new]
        s, now, free, c = start, then, [], 0.0   # and freely, as in answer()
        for _ in range(most):
            t = int(s[0].argmax())
            if t == self.eos or "\n" in self.u.decode([t]):
                c += over(s[0])
                break
            free, c = [*free, t], c + float(s[0, t])
            h, _, _, now = runs(self.U, mx.array([[t]]), now)
            s = logs(h)
        return {"spelled": self.u.decode(max(done)[1]).strip(), "sure": round(max(done)[0], 3), "free": round(c, 3)}


def texts_of(args):
    """The same texts as in December (real.py): those to fit and practise on, some that are only watched, and the 404 questions about other articles."""
    dev, train = squad("dev", 3, 1000), squad("train", 1, 1000)
    watched = set(random.Random(5).sample(sorted(train), 12))
    test = spread(dev, args.test, args.per, random.Random(6))
    watch = spread({t: train[t] for t in watched}, args.watch, args.per, random.Random(7))
    return [p for t, ps in sorted(train.items()) if t not in watched for p in ps], watch, test


def found(x):
    """What SmolLM2 has found for a question (scout.py), as one text."""
    return "\n".join(t for t, _ in x["finds"]) or "No text is available."


def studied(dirs):
    """Practice questions of several steps, each with what SmolLM2 has found for it (study.py). None of them is in a test."""
    return [{"finds": x["finds"], "text": found(x), "qs": [("", x["q"], x["gold"])], "folder": x["folder"], "right": x["right"]} for d in dirs.split(",") if d for x in map(json.loads, (Path(d) / "see.jsonl").read_text().splitlines())]


def fit(args, out):
    """The maps in closed form. First the big one reads every text, and its own keys and values are kept (that is what takes the time); then SmolLM2 does; then one layer after another is solved."""
    import mlx.core as mx
    T, (pool, watch, _), t0 = Team(args), texts_of(args), time.time()
    some = random.Random(1).sample(pool, args.fit)
    every, size = [*some, *watch[:12]], 2 * T.U.model.layers[0].self_attn.k_proj(mx.zeros((1, T.U.args.hidden_size))).shape[-1]
    mine = [pieces(T.s if T.cuts == "tiny" else T.u, e["text"]) for e in every]
    starts = np.cumsum([0] + [len(i) for i, _ in mine])
    n, rows = int(starts[-1]), int(starts[len(some)])
    far, wide = len(T.S.model.layers), T.S.args.hidden_size
    goal = np.lib.format.open_memmap(out / "goal.npy", "w+", np.float16, (T.layers, n, size))
    seen = np.lib.format.open_memmap(out / "seen.npy", "w+", np.float16, (far, n, wide))
    ends, ids = np.zeros(n, np.int64), np.concatenate([i for i, _ in mine])
    for i, (e, (_, spans)) in enumerate(zip(every, mine)):
        a, b = starts[i], starts[i + 1]
        x = T.reads(e["text"])
        got = T.u(" " + e["text"], add_special_tokens=False, return_offsets_mapping=True)
        holds = {c: j for j, (s, t) in enumerate(got["offset_mapping"]) for c in range(s, t)}
        at = mx.array([holds.get(t - 1, 0) for _, t in spans])   # the big one's piece in which SmolLM2's piece ends
        _, _, made, _ = runs(T.U, mx.array([got["input_ids"]]), T.front_u, own=True)
        kv = mx.stack([mx.concatenate([k[0], v[0]], 1)[at] for k, v in made]).astype(mx.float16)
        mx.eval(kv, x)
        goal[:, a:b], seen[:, a:b], ends[a:b] = np.array(kv), np.array(x[0].astype(mx.float16)), a + np.array(x[1])
        if i % 50 == 49:
            mx.clear_cache()
            print(f"  {i + 1} of {len(every)} texts, {b} places; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    if T.cuts == "tiny":
        book = np.load(out / "book.npy", mmap_mode="r")
    else:
        kinds, ids = np.unique(ids, return_inverse=True)
        book = np.concatenate([np.array(T.words(mx.array(kinds[a:a + 2048])).astype(mx.float16)) for a in range(0, len(kinds), 2048)])
    del T.U, T.S
    mx.clear_cache()
    fits = []
    for l in range(goal.shape[0]):
        def X(a, b):
            look = lambda d, at: np.asarray(seen[d][at], np.float32)
            return mx.array(np.concatenate([*(look(d, slice(a, b)) for d in T.depths[l]), *(look(d, ends[a:b]) for d in T.ends[l]), np.asarray(book[ids[a:b]], np.float32)], 1))
        XX, XY, sx, sy = 0.0, 0.0, 0.0, 0.0
        for a in range(0, rows, 8192):
            x, y = X(a, min(rows, a + 8192)), mx.array(np.asarray(goal[l, a:min(rows, a + 8192)], np.float32))
            XX, XY, sx, sy = XX + x.T @ x, XY + x.T @ y, sx + x.sum(0), sy + y.sum(0)
            mx.eval(XX, XY, sx, sy)
        XX, XY, mean, my = np.array(XX, np.float64), np.array(XY, np.float64), np.array(sx, np.float64) / rows, np.array(sy, np.float64) / rows
        C, D = XX - rows * np.outer(mean, mean), XY - rows * np.outer(mean, my)
        x, y, best = np.array(X(rows, n), np.float64), np.asarray(goal[l, rows:n], np.float64), None
        for r in [float(v) for v in args.rels.split(",")]:
            W = np.linalg.solve(C + r * np.trace(C) / len(C) * np.eye(len(C)), D)
            b = my - mean @ W
            good = 1 - ((x @ W + b - y) ** 2).sum() / ((y - my) ** 2).sum()
            if best is None or good > best[0]:
                best = good, r, W, b
        fits.append((round(float(best[0]), 3), best[1]))
        np.savez(out / f"map-{l}.npz", W=best[2].astype(np.float16), b=best[3].astype(np.float32))
        print(f"  layer {l}: explains {best[0]:.1%} of the big one's keys and values (ridge {best[1]}); {(time.time() - t0) / 60:.1f} minutes", flush=True)
    (out / "fit.json").write_text(json.dumps({"cuts": T.cuts, "texts": args.fit, "places": rows, "explained": fits}, indent=1))
    for f in ("goal.npy", "seen.npy"):
        (out / f).unlink()   # (eleven gigabytes)
    print(f"on average {np.mean([v for v, _ in fits]):.1%}\ndone", flush=True)


def maps_of(out, name="", ready=False):
    """The maps of all layers. Ready to be used only (ready): as they are multiplied, so that they are not converted anew for every text, and what has been used is given back soon: otherwise many texts one after another fill the 16 GB."""
    import mlx.core as mx
    maps = []
    if ready:
        mx.set_cache_limit(2 ** 30)
    while (out / f"map-{len(maps)}.npz").exists():
        z = np.load(out / f"map-{len(maps)}.npz")
        maps.append({"W": mx.array(z["W"].astype(np.float32) if ready else z["W"]), "b": mx.array(z["b"])})
    if name:
        z = np.load(out / f"{name}.npz")
        for l, m in enumerate(maps):
            m.update({k: mx.array(z[f"{k}{l}"]) for k in ("A", "B", "b")})
    mx.eval(maps)
    return maps


def practise(args, out):
    """What was wrong with the big one's answers goes back through it and through its memory into the maps. Only questions and answers run through it."""
    import mlx.core as mx
    import mlx.optimizers as O
    from mlx.utils import tree_map
    T, (pool, watch, _), t0 = Team(args), texts_of(args), time.time()
    base, (rows, size) = maps_of(out), np.load(out / "map-0.npz")["W"].shape
    g = np.random.default_rng(0)
    before = np.load(out / f"{args.start}.npz") if args.start else None
    P = {"A": [mx.array(g.normal(0, 1 / math.sqrt(rows), (rows, args.rank)).astype(np.float32)) for _ in base], "B": [mx.zeros((args.rank, size)) for _ in base], "b": [mx.zeros(size) for _ in base]}
    first = T.first
    if args.start:   # (practice goes on from maps that have practised: what these add stays as it is, and new additions come on top of it)
        base = [{"W": (m["W"].astype(mx.float32) + mx.array(before[f"A{l}"]) @ mx.array(before[f"B{l}"])).astype(mx.float16), "b": mx.array(before[f"b{l}"])} for l, m in enumerate(base)]
        mx.eval(base)
    # What practice adds is measured against what is there already: every input of the addition has mean 0 and width 1, and what comes out of it counts in widths of that key or value. (Without this all places move the same way at once. In 30 steps of 3e-4 the big one had lost everything.)
    some, scale = [T.reads(e["text"]) for e in watch[:16]], []
    for l, m in enumerate(base):
        X = mx.concatenate([T.inputs(x, l) for x in some])
        scale.append((X.mean(0), 1 / mx.maximum(mx.sqrt(X.var(0)), 0.05), mx.sqrt((X @ m["W"].astype(mx.float32)).var(0)) + 1e-4))
        mx.eval(scale[-1])

    def put(P):
        """The maps as they stand now."""
        out = []
        for l, (m, (mean_, narrow, wide)) in enumerate(zip(base, scale)):
            A, B = P["A"][l] * narrow[:, None], P["B"][l] * wide
            out.append({"W": m["W"], "A": A, "B": B, "b": m["b"] + P["b"][l] * wide - mean_ @ A @ B})
        return out

    def costs(P, x, block, at, want):
        """One text (or a folder: some of its texts, and the finished memory of the others): what every piece costs that the big one should say behind its memory."""
        m = put(P)
        parts = [T.memory(m, t, begin, True) if mine else t for t, begin, mine in x] if isinstance(x, list) else [T.memory(m, x, first, True)]
        h, *_ = runs(T.U, block, T.behind(*parts))
        s = T.says(h[at[0], at[1]]).astype(mx.float32)
        return mx.logsumexp(s, 1) - s[mx.arange(len(want)), want]

    loss = lambda P, x, block, at, want, share: (costs(P, x, block, at, want) * share).sum()

    def block_of(e, rng, again=args.again):
        """The questions about a text with their answers, and some places of the text that have to be said again: rows of pieces, where something has to be said, what, and how much it counts."""
        end = T.ids(T.u, T.end)
        rows = [(T.ids(T.u, T.post.format(q=q)), T.ids(T.u, T.lead + a[0]) + end) for _, q, a in e["qs"]]
        lines = [t for t in re.split(r"(?<=[.!?])\s+|\n", e["text"]) if t]
        begins = [" ".join(lines[i:]) for i in range(len(lines)) if len(" ".join(lines[i:])) > 60] or [e["text"]]
        said = [T.ids(T.u, T.lead + t)[:args.window] for t in rng.sample(begins, min(again, len(begins)))]
        rows += [(T.ids(T.u, T.again) + t[:3], t[3:]) for t in said if len(t) > 6]   # (with its first three pieces it knows where to begin)
        n, w = len(e["qs"]), max(len(q) + len(a) for q, a in rows)
        words = sum(len(a) for _, a in rows[n:])
        at = [(i, len(q) - 1 + j, t, 1 / len(a) / n if i < n else args.weigh / words) for i, (q, a) in enumerate(rows) for j, t in enumerate(a)]
        i, j, want, share = zip(*at)
        kind = ["end" if i_ < n and j_ == len(rows[i_][0]) - 2 + len(rows[i_][1]) else "answer" if i_ < n else "again" for i_, j_ in zip(i, j)]
        return (mx.array([(q + a + end * w)[:w] for q, a in rows]), (mx.array(i), mx.array(j)), mx.array(want), mx.array(share)), kind
    def laid(e, P, rng):
        """A folder in chance order, every text read by itself. Practice goes back into the right ones and two others, the memory of the rest is finished before."""
        texts, m, begin, out = rng.sample(e["folder"], len(e["folder"])), put(P), first, []
        sheets = T.sheets(texts)
        others = [t for t in texts if t not in e["right"]]
        learn = [*e["right"], *rng.sample(others, min(2, len(others)))]
        for t, sheet in zip(texts, sheets):
            x, mine = T.reads(sheet), t in learn
            out.append((x if mine else T.memory(m, x, begin), begin, mine))
            begin += len(x[2])
            mx.eval(out[-1][0])
        return out, {"text": rng.choice(learn), "qs": e["qs"]}   # (and a place of one of them is said again)

    warm = max(1, min(30, args.practise // 4))
    grad, opt = mx.value_and_grad(loss), O.AdamW(learning_rate=O.join_schedules([O.linear_schedule(1e-6, args.lr, warm), O.cosine_decay(args.lr, args.practise - warm, args.lr / 10)], [warm]), weight_decay=0.0)
    order, more = random.Random(2), studied(args.study)
    if T.talk:   # (as it will stand there in the test)
        more, watch = [{**e, "text": T.found(e)} for e in more], [{**e, "text": T.one([e["text"]])} for e in watch]
    fixed, places_ = random.Random(3), random.Random(4)
    kinds = {"Wikipedia": [(T.reads(e["text"]), *block_of(e, fixed, 1), e) for e in watch], **({"found": [(T.reads(e["text"]), *block_of(e, fixed, 1), e) for e in more[:args.watch_found]]} if more else {})}
    far_ = more[:args.watch_folders] if args.folders else []
    more = more[args.watch_found:]

    def watched(answers=False):
        """What the answers, their ends and the text itself cost the big one behind the memory of texts that nobody practises with; and how many questions it answers right."""
        res = {}
        for k, v in kinds.items():
            each, right = {}, []
            for x, b, kind, e in v:
                for c, n in zip(costs(P, x, *b[:3]).tolist(), kind):
                    each.setdefault(n, []).append(c)
                if answers:
                    f = T.behind(T.memory(put(P), x, first))
                    right += [grade(T.answer(f, q), gold)[0] for _, q, gold in e["qs"]]
            res[k] = {n: round(float(np.mean(c)), 3) for n, c in each.items()} | ({"right": round(float(np.mean(right)), 3)} if answers else {})
            mx.clear_cache()
        if far_:   # whole folders
            each, right, rng = {}, [], random.Random(11)
            for e in far_:
                x, one = laid(e, P, rng)
                b, kind = block_of(one, rng, 1)
                for c, n in zip(costs(P, x, *b[:3]).tolist(), kind):
                    each.setdefault(n, []).append(c)
                if answers:
                    f, _ = T.folder(put(P), T.sheets(rng.sample(e["folder"], len(e["folder"]))), first)
                    right += [grade(T.answer(f, q), gold)[0] for _, q, gold in e["qs"]]
                mx.clear_cache()
            res["folder"] = {n: round(float(np.mean(c)), 3) for n, c in each.items()} | ({"right": round(float(np.mean(right)), 3)} if answers else {})
        x, m, w = some[0], put(P), 0.0   # how far the keys and values have moved, in their own widths
        for l, n in enumerate(m):
            X = T.inputs(x, l)
            w += mx.sqrt((((X @ n["A"] @ n["B"] + n["b"] - base[l]["b"]) / scale[l][2]) ** 2).mean()).item() / len(m)
        return res | {"moved": round(w, 3)}
    log = [(0, watched(args.answers <= args.practise))]
    print(f"{len(pool)} texts to practise with, and {len(more)} times what SmolLM2 has found; what the answers to the watched questions cost: {log[0][1]}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    costs_all = lambda w: sum(v[n] for v in w.values() if isinstance(v, dict) for n in ("answer", "end"))   # what decides which maps are kept
    todo, left, mean, steep, begin = [], [], None, None, time.time()
    best, gentle = (costs_all(log[0][1]), 0, P), 1.0
    for step in range(1, args.practise + 1):
        total, got, hand = 0.0, None, []
        for _ in range(args.texts):   # (paragraphs that stand one behind the other are mostly of one article; what the big one has to do stays the same)
            todo = todo or order.sample(range(len(pool)), len(pool))
            i, n = todo.pop(), order.randint(1, args.join)
            qs = [q for e in pool[i:i + n] for q in e["qs"]]
            hand.append({"text": T.one([e["text"] for e in pool[i:i + n]]), "qs": order.sample(qs, min(len(qs), args.rows))})
        for _ in range(args.finds if more else 0):
            left = left or order.sample(more, len(more))
            hand.append(left.pop())
        for _ in range(args.folders if more else 0):
            left = left or order.sample(more, len(more))
            hand.append({**left.pop(), "whole": True})
        for e in hand:
            x, e = laid(e, P, places_) if e.get("whole") else (T.reads(e["text"]), e)
            v, d = grad(P, x, *block_of(e, places_)[0])
            got = d if got is None else tree_map(lambda a, b: a + b, got, d)
            mx.eval(v, got)
            total += v.item() / len(hand)
        norm = mx.sqrt(sum((a * a).sum() for k in got.values() for a in k)) / len(hand)
        most = mx.minimum(1.0, args.clip / (norm + 1e-6)) / len(hand)
        new = opt.apply_gradients(tree_map(lambda a: a * most, got), P)
        P = new if gentle == 1 else tree_map(lambda a, b: a + gentle * (b - a), P, new)
        mx.eval(P, opt.state)
        mean, steep = (total, norm.item()) if mean is None else (0.98 * mean + 0.02 * total, 0.98 * steep + 0.02 * norm.item())
        if step % args.tell == 0 or step == args.practise:
            log.append((step, watched(step % args.answers == 0 or step == args.practise)))
            now = costs_all(log[-1][1])
            if now < best[0]:
                best = now, step, P
            elif now > best[0] + 0.5 or now != now:
                P, gentle = best[2], gentle / 2
                print(f"  the cost has jumped: back to step {best[1]}, and steps of half the size from here on", flush=True)
            now_ = put(best[2])
            if args.start:   # one addition out of both, side by side
                now_ = [{"A": mx.concatenate([mx.array(before[f"A{l}"]), m["A"]], 1), "B": mx.concatenate([mx.array(before[f"B{l}"]), m["B"]]), "b": m["b"]} for l, m in enumerate(now_)]
            np.savez(out / f"{args.name or 'practised'}.npz", **{f"{k}{l}": np.array(m[k]) for l, m in enumerate(now_) for k in ("A", "B", "b")})
            (out / f"{args.name or 'practised'}.json").write_text(json.dumps({"config": vars(args), "watched": log, "kept step": best[1], "minutes": (time.time() - begin) / 60}, indent=1))
            print(f"  step {step}: {mean:.3f} (gradient {steep:.2f}), watched {log[-1][1]}; {(time.time() - begin) / step:.2f} s per step, {mx.get_peak_memory() / 2**30:.1f} GB at most", flush=True)
            mx.clear_cache()
    print(f"kept: step {best[1]}\ndone", flush=True)


def ask(args, out):
    """Every question from the text, from SmolLM2's memory of it, from that of another text, and with nothing; and how long it takes until the big one knows what stands there."""
    import mlx.core as mx
    T, (_, _, test), maps, t0 = Team(args), texts_of(args), maps_of(out, args.maps, True), time.time()
    first, res = T.first, {}
    nothing = runs(T.U, mx.array([T.ids(T.u, T.lead + "No text is available.")]), T.front_u)[3]
    for i, e in enumerate(test):
        front, took = {}, {}
        for way in args.ways.split(","):
            t = time.perf_counter()
            if way == "text":
                front[way] = runs(T.U, mx.array([T.ids(T.u, T.lead + T.one([e["text"]]))]), T.front_u)[3]
            elif way == "nothing":
                front[way] = nothing
            else:
                x = T.reads(T.one([test[(i + len(test) // 2) % len(test)]["text"] if way == "other" else e["text"]]))
                front[way] = T.behind(T.memory(maps, x, first))
            mx.eval(front[way])
            took[way] = time.perf_counter() - t
        for way, f in front.items():
            for q, asked, gold in e["qs"]:
                a = T.answer(f, asked)
                res.setdefault(way, []).append({"id": q, "answer": a, "right": bool(grade(a, gold)[0]), "f1": grade(a, gold)[1], "seconds to take in": took[way]} | (T.spelled(f, asked, e["text"], args.spelled) if args.spelled and way in ("text", "memory") else {}))
        mx.clear_cache()
        if i % 20 == 19 or i == len(test) - 1:
            print(f"  {i + 1} of {len(test)} texts: " + ", ".join(f"{w} {np.mean([x['right'] for x in v]):.1%} ({1000 * np.median([x['seconds to take in'] for x in v]):.0f} ms)" for w, v in res.items()) + f"; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    if args.spelled:
        gold = [g for e in test for _, _, g in e["qs"]]
        for w, v in res.items():
            if "spelled" in v[0]:
                s = [grade(x["spelled"], g) for x, g in zip(v, gold)]
                print(f"  {w}, and it may only say what stands there: {np.mean([a[0] for a in s]):.1%}, half right counts half {np.mean([a[1] for a in s]):.1%}", flush=True)
    (out / f"asked-{args.maps or 'closed'}{'-spelled' * (args.spelled > 0)}.json").write_text(json.dumps({"config": vars(args), "right": {w: float(np.mean([x["right"] for x in v])) for w, v in res.items()}, "f1": {w: float(np.mean([x["f1"] for x in v])) for w, v in res.items()}, "each": res}, indent=1))
    print("done", flush=True)


def say(args, out):
    """The big one says texts again that it has never read: word for word, from SmolLM2's memory of them. It is given the first three pieces, as in practice, and goes on until the text is over. And for comparison the same with the memory of another text."""
    import difflib
    import mlx.core as mx
    T, (_, _, test), maps, res = Team(args), texts_of(args), maps_of(out, args.maps, True), []
    for i, e in enumerate(test[:args.say]):
        for way in ("memory", "other"):
            x = T.reads(T.one([test[(i + len(test) // 2) % len(test)]["text"] if way == "other" else e["text"]]))
            now, whole = T.behind(T.memory(maps, x, T.first)), T.ids(T.u, T.lead + e["text"])
            ids, said, t = T.ids(T.u, T.again) + whole[:3], whole[:3], time.perf_counter()
            while len(said) < len(whole) * 1.15:
                h, _, _, now = runs(T.U, mx.array([ids]), now)
                p = int(T.says(h[:, -1]).argmax(-1).item())
                if p == T.eos or "\n\n" in T.u.decode([p]):
                    break
                said.append(p)
                ids = [p]
            a, b = e["text"].split(), T.u.decode(said).split()
            same = sum(m.size for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
            res.append({"way": way, "text": e["text"], "said": T.u.decode(said).strip(), "words right": same / len(a), "pieces": len(whole), "seconds": time.perf_counter() - t})
        mx.clear_cache()
    for way in ("memory", "other"):
        some = [x for x in res if x["way"] == way]
        print(f"{way}: {np.mean([x['words right'] for x in some]):.1%} of the words of {len(some)} texts at the right place, in the median {np.median([x['words right'] for x in some]):.1%}; {sum(x['words right'] == 1 for x in some)} without any mistake", flush=True)
    (out / f"said-again-{args.maps or 'closed'}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("done", flush=True)


def chosen(w, which):
    """One number for every text of a folder: how much the chosen heads look at it, each head's looks sharing out one point."""
    return sum(v / (v.sum() + 1e-9) for v in (w[l, a, h] for l, a, h in which))


def heads(args, out):
    """Which heads of the big one look at the right texts of a folder, when it has SmolLM2's memory of all of them? From practice questions; and how many right ones are among the texts that they like best, for questions that they were not chosen from."""
    import mlx.core as mx
    T, maps, t0 = Team(args), maps_of(out, args.maps, True), time.time()
    first, seen = T.first, []
    for d in args.heads.split(","):
        for x in map(json.loads, (Path(d) / "see.jsonl").read_text().splitlines()[:args.first]):
            front, begins = T.folder(maps, T.sheets(x["folder"]), first)
            seen.append((np.array(T.looks(front, x["q"], begins)), np.array([t in x["right"] for t in x["folder"]])))
            if len(seen) % 25 == 0:
                mx.clear_cache()
                print(f"  {len(seen)} questions; {(time.time() - t0) / 60:.1f} minutes; {mx.get_peak_memory() / 2**30:.1f} GB at most", flush=True)

    def pick(some):
        good = np.mean([(w / (w.sum(-1, keepdims=True) + 1e-9))[..., r].sum(-1) - r.mean() for w, r in some], 0)
        best = np.argsort(-good.ravel())[:args.many]
        return [[int(v) for v in np.unravel_index(b, good.shape)] for b in best], [round(float(good.ravel()[b]), 4) for b in best]   # layer, from where (0: the last piece, 1: all), head
    hits = {k: [] for k in (3, 4, 5, 6)}
    for half in (0, 1):
        which, _ = pick(seen[half::2])
        for w, r in seen[1 - half::2]:
            order = np.argsort(-chosen(w, which))
            for k, v in hits.items():
                v.append(r[order[:k]].sum() / r.sum())
    which, more = pick(seen)
    res = {"from": args.heads, "questions": len(seen), "heads": which, "more than their share": more, "right texts among the first": {k: float(np.mean(v)) for k, v in hits.items()}, "all of them": {k: float(np.mean(np.array(v) == 1)) for k, v in hits.items()}}
    (out / "heads.json").write_text(json.dumps(res, indent=1))
    print(f"the best {args.many}: {which[:12]} ..., {more[0]:.1%} to {more[-1]:.1%} more than their share; right texts among the first (heads from the other half of the questions): " + ", ".join(f"{k}: {res['right texts among the first'][k]:.1%} (all {res['all of them'][k]:.1%})" for k in hits) + "\ndone", flush=True)


def exam(args, out):
    """Questions of several steps. What SmolLM2 has found for them stands in front of the big one as text, or SmolLM2 has read it, and the big one takes over its memory (memory).
    Or SmolLM2 has read the whole folder, and the big one has nothing but its memory of that (folder), or the finds as text behind it (eye: sharp in the middle, dim all around), or it looks at the texts in this memory and then reads those at which it looks most (glance)."""
    import mlx.core as mx
    T, maps, t0 = Team(args), maps_of(out, args.maps, True), time.time()
    first = T.first
    which = json.loads((out / "heads.json").read_text())["heads"] if "glance" in args.ways else []

    def front_of(way, x, all_, begins):
        """What the big one has in mind before the question, how many pieces of it it has read itself, and what it chose."""
        read = lambda text, front: (runs(T.U, mx.array([T.ids(T.u, text)]), front)[3], len(T.ids(T.u, text)))
        if way == "text":
            return *read(T.lead + T.found(x), T.front_u), None
        if way == "all":   # (the rival: the whole folder as text)
            return *read(T.lead + T.one(x["folder"]), T.front_u), None
        if way == "memory":
            return T.behind(T.memory(maps, T.reads(T.found(x)), first)), 0, None
        if way == "folder":
            return all_, 0, None
        if way == "eye":
            return *read(("\n\n" if T.talk else "\n") + T.found(x), all_), None
        w = chosen(np.array(T.looks(all_, x["q"], begins)), which)
        return *read(T.lead + T.one([x["folder"][i] for i in np.argsort(-w)[:args.read]]), T.front_u), w
    for d in args.exam.split(","):
        rows, res = [json.loads(x) for x in (Path(d) / "see.jsonl").read_text().splitlines()][args.offset::args.every], {}
        for i, x in enumerate(rows):
            before, all_, begins = time.perf_counter(), None, None
            if set(args.ways.split(",")) & {"folder", "eye", "glance"}:
                all_, begins = T.folder(maps, T.sheets(x["folder"]), first)
                mx.eval(all_)
            before = time.perf_counter() - before   # (taken in once, and counted for everyone who needs it)
            for way in args.ways.split(","):
                t = time.perf_counter() - (before if way in ("folder", "eye", "glance") else 0)
                front, many, looked = front_of(way, x, all_, begins)
                mx.eval(front)
                took = time.perf_counter() - t
                a = T.answer(front, x["q"], 24)
                took_all = time.perf_counter() - t
                more = {}
                if args.spelled:
                    t = time.perf_counter()
                    more = T.spelled(front, x["q"], "\n".join(x["folder"]) if way in ("folder", "eye", "all") else found(x) if way != "glance" else "\n".join(x["folder"][i] for i in np.argsort(-looked)[:args.read]), args.spelled) | {"seconds for it": time.perf_counter() - t}
                res.setdefault(way, []).append({"q": x["q"], "answer": a, "pieces": many, "taken in": took, "seconds": took_all} | more | ({} if looked is None else {"looks": [round(float(v), 4) for v in looked], "right ones": [int(t in x["right"]) for t in x["folder"]]}))
            mx.clear_cache()
            if i % 50 == 49 or i == len(rows) - 1:
                good = {w: [grade(y["answer"], z["gold"]) for y, z in zip(v, rows)] for w, v in res.items()}
                if args.spelled:
                    print("  only what stands there: " + ", ".join(f"{w} {np.mean([grade(y['spelled'], z['gold'])[0] for y, z in zip(v, rows)]):.1%}" for w, v in res.items()), flush=True)
                print(f"  {d}: {i + 1} of {len(rows)}: " + ", ".join(f"{w} {np.mean([g[0] for g in v]):.1%}, half right counts half {np.mean([g[1] for g in v]):.1%}, {np.mean([y['seconds'] for y in res[w]]):.2f} s ({np.mean([y['taken in'] for y in res[w]]):.2f} to take it in)" for w, v in good.items()) + f"; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        for w, v in res.items():
            (Path(d) / f"said{f'-every{args.every}' * (args.every > 1)}{f'-from{args.offset}' * (args.offset > 0)}-7B-{args.name or args.maps or 'closed'}-{w}.jsonl").write_text("".join(json.dumps(y, ensure_ascii=False) + "\n" for y in v))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/big-memory")
    p.add_argument("--model", default="../qwen7b/four-bit")
    p.add_argument("--fit", type=int, default=0, help="the maps in closed form, from so many texts")
    p.add_argument("--cuts", default="tiny", choices=["tiny", "big"], help="with --fit: the memory has a place for every piece of SmolLM2's, or for every piece that the big one would make of the text")
    p.add_argument("--rels", default="1e-3,1e-2", help="how strongly they are held back")
    p.add_argument("--practise", type=int, default=0, help="so many steps")
    p.add_argument("--ask", action="store_true")
    p.add_argument("--shots", default="", help="these worked examples stand in front, in a chat (runs/scout-shots.json), or none at all (none; short: and the task in front of the texts); otherwise one short one")
    p.add_argument("--practised", default="", help="what the big one has learned in practice (mlx_lm lora, study.py --mlx): the folder")
    p.add_argument("--maps", default="", help="with --ask: practised (nothing: those in closed form)")
    p.add_argument("--say", type=int, default=0, help="the big one says so many texts again, word for word, that it has never read")
    p.add_argument("--exam", default="", help="what scout.py --make has written, with commas between")
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--offset", type=int, default=0, help="with --exam --every: begin with this one (other questions than those that somebody has seen before)")
    p.add_argument("--heads", default="", help="which heads look at the right texts: practice questions (study.py), with commas between; then --exam --ways glance")
    p.add_argument("--first", type=int, default=75, help="with --heads: so many questions of each")
    p.add_argument("--many", type=int, default=16, help="with --heads: so many heads")
    p.add_argument("--spelled", type=int, default=0, help="with --ask and --exam: it may only say what stands in the text, so many ways side by side")
    p.add_argument("--read", type=int, default=4, help="with --exam --ways glance: so many texts are read")
    p.add_argument("--name", default="", help="with --exam: how these answers are called; with --practise: the maps")
    p.add_argument("--study", default="", help="with --practise: practice questions of several steps, with what SmolLM2 has found (study.py), with commas between")
    p.add_argument("--finds", type=int, default=3, help="and so many of these in every step")
    p.add_argument("--folders", type=int, default=0, help="and so many whole folders in every step, in chance order, every text read by itself")
    p.add_argument("--watch-folders", type=int, default=16)
    p.add_argument("--start", default="", help="with --practise: go on from these maps")
    p.add_argument("--ways", default="text,memory,other,nothing")
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--texts", type=int, default=2, help="so many texts in every step")
    p.add_argument("--rows", type=int, default=4, help="and so many questions for each")
    p.add_argument("--join", type=int, default=1, help="up to so many paragraphs in each of them")
    p.add_argument("--again", type=int, default=0, help="and so many places of every text that the big one has to say again")
    p.add_argument("--window", type=int, default=48, help="so many pieces of each")
    p.add_argument("--weigh", type=float, default=1.0, help="how much saying it again counts next to the answers")
    p.add_argument("--tell", type=int, default=100)
    p.add_argument("--answers", type=int, default=500, help="after so many steps it also answers the watched questions")
    p.add_argument("--watch-found", type=int, default=60)
    p.add_argument("--test", type=int, default=96)
    p.add_argument("--per", type=int, default=5)
    p.add_argument("--watch", type=int, default=24)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.fit and (out / "fit.json").exists():   # (the maps know how the text was cut for them)
        args.cuts = json.loads((out / "fit.json").read_text()).get("cuts", "tiny")
    fit(args, out) if args.fit else practise(args, out) if args.practise else heads(args, out) if args.heads else exam(args, out) if args.exam else say(args, out) if args.say else ask(args, out)


if __name__ == "__main__":
    main()
