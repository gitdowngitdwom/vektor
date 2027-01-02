"""The really big one never reads. SmolLM2 reads a text, and what it has in mind becomes the memory of Qwen2.5-7B.

real.py did that in December for readers of 0.5 and 1.5 billion parameters, on rented cards. This is the same for the big one, rounded to four bits, on a Mac with 16 GB (mlx). Reading is what takes the big one so long: two seconds for a few places, ten for a folder. SmolLM2 reads the same in
a tenth of that, and for every layer of the big one a straight map makes keys and values of its states. The big one sees only the question. So it is cheap to practise, too: the text never runs through the big one, only questions and answers do.

    ../mlx-env/bin/python -I big_memory.py --fit 600 --out runs/big-memory                  # the maps in closed form: from SmolLM2's states to the keys and values that the big one would have had itself (half an hour)
    ../mlx-env/bin/python -I big_memory.py --practise 1500 --out runs/big-memory             # they practise on the answers to questions about other texts
    ../mlx-env/bin/python -I big_memory.py --ask --maps practised --out runs/big-memory      # the 404 questions of December: from the text, from the memory, from that of another text, and with nothing
    ../mlx-env/bin/python -I big_memory.py --exam runs/scout-fresh,runs/scout-fresh-other --every 4 --maps practised --out runs/big-memory      # questions of several steps: what SmolLM2 has found (scout.py), as text and as memory

Each map reads SmolLM2 at several depths side by side, at the same piece and at the last piece of its word, and in a dictionary: the big one's own vector for the same letters (real.py --wide). What is found in closed form stays as it is; what practice adds is small (--rank).
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import DEMO, grade, load as squad, pieces, places, spread

PRE, POST, TINY = "Message:", "\nQuestion: {q}\nAnswer:", "HuggingFaceTB/SmolLM2-360M-Instruct"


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


class Team:
    """SmolLM2, who reads, and the big one, who remembers."""

    def __init__(self, args):
        import mlx.core as mx
        from mlx_lm import load
        (self.S, s), (self.U, u) = load(TINY), load(args.model)
        self.s, self.u = getattr(s, "_tokenizer", s), getattr(u, "_tokenizer", u)
        self.ids = lambda tok, t: tok(t, add_special_tokens=False)["input_ids"]
        self.eos, self.layers, far = self.u.eos_token_id, len(self.U.model.layers), len(self.S.model.layers)
        near = [round(l * far / self.layers) for l in range(self.layers)]
        cut = lambda d: max(0, min(far - 1, d))
        self.depths = [[1, cut(n - 5), n, cut(n + 5)] for n in near]   # at the piece itself
        self.ends = [[n, cut(n + 5)] for n in near]   # and at the last piece of its word
        self.front_s, self.front_u = (runs(M, mx.array([self.ids(tok, DEMO + PRE)]))[3] for M, tok in ((self.S, self.s), (self.U, self.u)))
        f = Path(args.out) / "book.npy"   # the dictionary: for every piece of SmolLM2's the big one's own vector for the same letters
        if not f.exists():
            said = self.s.batch_decode([[i] for i in range(len(self.s))])
            cuts = [x if "�" not in t else [] for t, x in zip(said, self.ids(self.u, said))]
            book = np.zeros((len(cuts), self.U.args.hidden_size), np.float16)
            for c in range(0, len(cuts), 2048):
                part = cuts[c:c + 2048]
                w = max(1, max(map(len, part)))
                e = self.U.model.embed_tokens(mx.array([x + [0] * (w - len(x)) for x in part])).astype(mx.float32) * mx.array([[1.0] * len(x) + [0.0] * (w - len(x)) for x in part])[:, :, None]
                book[c:c + len(part)] = np.array(even(e.sum(1)).astype(mx.float16))
            np.save(f, book)
        self.book = mx.array(np.load(f))
        mx.eval(self.front_s, self.front_u, self.book)

    def reads(self, text):
        """What SmolLM2 has in mind about a text: its states at every piece in front of every layer, where the last piece of each word is, and the pieces."""
        import mlx.core as mx
        ids = pieces(self.s, text)[0]
        _, seen, *_ = runs(self.S, mx.array([ids]), self.front_s, states=True)
        return even(mx.stack([h[0] for h in seen])), mx.array(places(self.s, text)[1]), mx.array(ids)

    def inputs(self, x, l):
        """What the map of layer l reads, a row for every piece."""
        import mlx.core as mx
        seen, ends, ids = x
        return mx.concatenate([*(seen[d] for d in self.depths[l]), *(seen[d][ends] for d in self.ends[l]), self.book[ids].astype(mx.float32)], 1)

    def memory(self, maps, x, at):
        """SmolLM2's states as keys and values of the big one, from place `at` on."""
        import mlx.core as mx
        out = []
        for l, layer in enumerate(self.U.model.layers):
            X, m = self.inputs(x, l), maps[l]
            y = X @ m["W"].astype(mx.float32) + m["b"]
            if "A" in m:
                y = y + X @ m["A"] @ m["B"]
            k, v = (a.reshape(len(X), layer.self_attn.n_kv_heads, -1).transpose(1, 0, 2)[None] for a in mx.split(y, 2, 1))
            out.append((layer.self_attn.rope(k, offset=at), v))
        return out

    def behind(self, part):
        """What the big one has in mind: the example, and the memory behind it."""
        import mlx.core as mx
        return [tuple(mx.concatenate([a, b.astype(a.dtype)], 2) for a, b in zip(f, m)) for f, m in zip(self.front_u, part)]

    def says(self, h):
        return self.U.lm_head(h) if hasattr(self.U, "lm_head") else self.U.model.embed_tokens.as_linear(h)

    def answer(self, front, question, most=16):
        """Its likeliest answer, piece by piece, until the end of the line."""
        import mlx.core as mx
        ids, said = self.ids(self.u, POST.format(q=question)), []
        for _ in range(most):
            h, _, _, front = runs(self.U, mx.array([ids]), front)
            t = int(self.says(h[:, -1]).argmax(-1).item())
            if t == self.eos or "\n" in self.u.decode([t]):
                break
            said.append(t)
            ids = [t]
        return self.u.decode(said).strip()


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
    return [{"text": found(x), "qs": [("", x["q"], x["gold"])]} for d in dirs.split(",") if d for x in map(json.loads, (Path(d) / "see.jsonl").read_text().splitlines())]


def fit(args, out):
    """The maps in closed form. First the big one reads every text, and its own keys and values are kept (that is what takes the time); then SmolLM2 does; then one layer after another is solved."""
    import mlx.core as mx
    T, (pool, watch, _), t0 = Team(args), texts_of(args), time.time()
    some = random.Random(1).sample(pool, args.fit)
    every, size = [*some, *watch[:12]], 2 * T.U.model.layers[0].self_attn.k_proj(mx.zeros((1, T.U.args.hidden_size))).shape[-1]
    mine = [pieces(T.s, e["text"]) for e in every]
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
    del T.U, T.S
    mx.clear_cache()
    book, fits = np.load(out / "book.npy", mmap_mode="r"), []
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
    (out / "fit.json").write_text(json.dumps({"texts": args.fit, "places": rows, "explained": fits}, indent=1))
    for f in ("goal.npy", "seen.npy"):
        (out / f).unlink()   # (eleven gigabytes)
    print(f"on average {np.mean([v for v, _ in fits]):.1%}\ndone", flush=True)


def maps_of(out, name=""):
    import mlx.core as mx
    maps = []
    while (out / f"map-{len(maps)}.npz").exists():
        z = np.load(out / f"map-{len(maps)}.npz")
        maps.append({"W": mx.array(z["W"]), "b": mx.array(z["b"])})
    if name:
        z = np.load(out / f"{name}.npz")
        for l, m in enumerate(maps):
            m.update({k: mx.array(z[f"{k}{l}"]) for k in ("A", "B", "b")})
    return maps


def practise(args, out):
    """What was wrong with the big one's answers goes back through it and through its memory into the maps. Only questions and answers run through it."""
    import mlx.core as mx
    import mlx.optimizers as O
    from mlx.utils import tree_map
    T, (pool, watch, _), t0 = Team(args), texts_of(args), time.time()
    base, (rows, size) = maps_of(out), np.load(out / "map-0.npz")["W"].shape
    g = np.random.default_rng(0)
    P = {"A": [mx.array(g.normal(0, 1 / math.sqrt(rows), (rows, args.rank)).astype(np.float32)) for _ in base], "B": [mx.zeros((args.rank, size)) for _ in base], "b": [m["b"] for m in base]}
    first = len(T.ids(T.u, DEMO + PRE))

    def loss(P, x, block, at, want, share):
        """One text: the answers to some questions behind its memory."""
        maps = [{"W": m["W"], "A": P["A"][l], "B": P["B"][l], "b": P["b"][l]} for l, m in enumerate(base)]
        h, *_ = runs(T.U, block, T.behind(T.memory(maps, x, first)))
        s = T.says(h[at[0], at[1]]).astype(mx.float32)
        return ((mx.logsumexp(s, 1) - s[mx.arange(len(want)), want]) * share).sum()

    def block_of(e):
        qa = [(T.ids(T.u, POST.format(q=q)), T.ids(T.u, " " + a[0]) + [T.eos]) for _, q, a in e["qs"]]
        w = max(len(q) + len(a) for q, a in qa)
        at = [(i, len(q) - 1 + j, t, 1 / len(a) / len(qa)) for i, (q, a) in enumerate(qa) for j, t in enumerate(a)]
        i, j, want, share = zip(*at)
        return mx.array([(q + a + [T.eos] * w)[:w] for q, a in qa]), (mx.array(i), mx.array(j)), mx.array(want), mx.array(share)
    warm = max(1, min(30, args.practise // 4))
    grad, opt = mx.value_and_grad(loss), O.AdamW(learning_rate=O.join_schedules([O.linear_schedule(1e-6, args.lr, warm), O.cosine_decay(args.lr, args.practise - warm, args.lr / 10)], [warm]), weight_decay=0.0)
    order, more = random.Random(2), studied(args.study)
    kinds = {"Wikipedia": [(T.reads(e["text"]), block_of(e)) for e in watch], **({"found": [(T.reads(e["text"]), block_of(e)) for e in more[:60]]} if more else {})}
    more = more[60:]
    watched = lambda: {k: round(float(np.mean([loss(P, x, *b).item() for x, b in v])), 4) for k, v in kinds.items()}
    log = [(0, watched())]
    print(f"{len(pool)} texts to practise with, and {len(more)} times what SmolLM2 has found; what the answers to the watched questions cost: {log[0][1]}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    todo, left, mean, begin = [], [], None, time.time()
    for step in range(1, args.practise + 1):
        total, got, hand = 0.0, None, []
        for _ in range(args.texts):
            todo = todo or order.sample(pool, len(pool))
            e = todo.pop()
            hand.append({**e, "qs": order.sample(e["qs"], min(len(e["qs"]), args.rows))})
        for _ in range(args.finds if more else 0):
            left = left or order.sample(more, len(more))
            hand.append(left.pop())
        for e in hand:
            v, d = grad(P, T.reads(e["text"]), *block_of(e))
            got = d if got is None else tree_map(lambda a, b: a + b, got, d)
            mx.eval(v, got)
            total += v.item() / len(hand)
        norm = mx.sqrt(sum((a * a).sum() for k in got.values() for a in k)) / len(hand)
        scale = mx.minimum(1.0, 1.0 / (norm + 1e-6)) / len(hand)
        P = opt.apply_gradients(tree_map(lambda a: a * scale, got), P)
        mx.eval(P, opt.state)
        mean = total if mean is None else 0.98 * mean + 0.02 * total
        if step % args.tell == 0 or step == args.practise:
            log.append((step, watched()))
            np.savez(out / "practised.npz", **{f"{k}{l}": np.array(a) for k, v in P.items() for l, a in enumerate(v)})
            (out / "practise.json").write_text(json.dumps({"config": vars(args), "watched": log}, indent=1))
            print(f"  step {step}: {mean:.3f}, watched {log[-1][1]}; {(time.time() - begin) / step:.2f} s per step, {mx.get_peak_memory() / 2**30:.1f} GB at most", flush=True)
            mx.clear_cache()
    print("done", flush=True)


def ask(args, out):
    """Every question from the text, from SmolLM2's memory of it, from that of another text, and with nothing; and how long it takes until the big one knows what stands there."""
    import mlx.core as mx
    T, (_, _, test), maps, t0 = Team(args), texts_of(args), maps_of(out, args.maps), time.time()
    first, res, kept = len(T.ids(T.u, DEMO + PRE)), {}, {}
    nothing = runs(T.U, mx.array([T.ids(T.u, " No text is available.")]), T.front_u)[3]
    for i, e in enumerate(test):
        front, took = {}, {}
        for way in args.ways.split(","):
            t = time.perf_counter()
            if way == "text":
                front[way] = runs(T.U, mx.array([T.ids(T.u, " " + e["text"])]), T.front_u)[3]
            elif way == "nothing":
                front[way] = nothing
            else:
                x = T.reads(test[(i + len(test) // 2) % len(test)]["text"] if way == "other" else e["text"])
                front[way] = T.behind(T.memory(maps, x, first))
            mx.eval(front[way])
            took[way] = time.perf_counter() - t
        for way, f in front.items():
            for q, asked, gold in e["qs"]:
                a = T.answer(f, asked)
                res.setdefault(way, []).append({"id": q, "answer": a, "right": bool(grade(a, gold)[0]), "f1": grade(a, gold)[1], "seconds to take in": took[way]})
        mx.clear_cache()
        if i % 20 == 19 or i == len(test) - 1:
            print(f"  {i + 1} of {len(test)} texts: " + ", ".join(f"{w} {np.mean([x['right'] for x in v]):.1%} ({1000 * np.median([x['seconds to take in'] for x in v]):.0f} ms)" for w, v in res.items()) + f"; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    (out / f"asked-{args.maps or 'closed'}.json").write_text(json.dumps({"config": vars(args), "right": {w: float(np.mean([x["right"] for x in v])) for w, v in res.items()}, "f1": {w: float(np.mean([x["f1"] for x in v])) for w, v in res.items()}, "each": res}, indent=1))
    print("done", flush=True)


def exam(args, out):
    """Questions of several steps. What SmolLM2 has found for them stands in front of the big one as text, or SmolLM2 has read it, and the big one takes over its memory."""
    import mlx.core as mx
    T, maps, t0 = Team(args), maps_of(out, args.maps), time.time()
    first = len(T.ids(T.u, DEMO + PRE))
    for d in args.exam.split(","):
        rows, res = [json.loads(x) for x in (Path(d) / "see.jsonl").read_text().splitlines()][::args.every], {}
        for i, x in enumerate(rows):
            for way in args.ways.split(","):
                t = time.perf_counter()
                front = runs(T.U, mx.array([T.ids(T.u, " " + found(x))]), T.front_u)[3] if way == "text" else T.behind(T.memory(maps, T.reads(found(x)), first))
                mx.eval(front)
                took = time.perf_counter() - t
                a = T.answer(front, x["q"], 24)
                res.setdefault(way, []).append({"q": x["q"], "answer": a, "pieces": len(T.ids(T.u, " " + found(x))) if way == "text" else 0, "taken in": took, "seconds": time.perf_counter() - t})
            mx.clear_cache()
            if i % 50 == 49 or i == len(rows) - 1:
                good = {w: [grade(y["answer"], z["gold"]) for y, z in zip(v, rows)] for w, v in res.items()}
                print(f"  {d}: {i + 1} of {len(rows)}: " + ", ".join(f"{w} {np.mean([g[0] for g in v]):.1%}, half right counts half {np.mean([g[1] for g in v]):.1%}, {np.mean([y['seconds'] for y in res[w]]):.2f} s ({np.mean([y['taken in'] for y in res[w]]):.2f} to take it in)" for w, v in good.items()) + f"; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        for w, v in res.items():
            (Path(d) / f"said{f'-every{args.every}' * (args.every > 1)}-7B-{args.name or args.maps or 'closed'}-{w}.jsonl").write_text("".join(json.dumps(y, ensure_ascii=False) + "\n" for y in v))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/big-memory")
    p.add_argument("--model", default="../qwen7b/four-bit")
    p.add_argument("--fit", type=int, default=0, help="the maps in closed form, from so many texts")
    p.add_argument("--rels", default="1e-3,1e-2", help="how strongly they are held back")
    p.add_argument("--practise", type=int, default=0, help="so many steps")
    p.add_argument("--ask", action="store_true")
    p.add_argument("--maps", default="", help="with --ask: practised (nothing: those in closed form)")
    p.add_argument("--exam", default="", help="what scout.py --make has written, with commas between")
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--name", default="", help="with --exam: how these answers are called")
    p.add_argument("--study", default="", help="with --practise: practice questions of several steps, with what SmolLM2 has found (study.py), with commas between")
    p.add_argument("--finds", type=int, default=3, help="and so many of these in every step")
    p.add_argument("--ways", default="text,memory,other,nothing")
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--texts", type=int, default=2, help="so many texts in every step")
    p.add_argument("--rows", type=int, default=4, help="and so many questions for each")
    p.add_argument("--tell", type=int, default=100)
    p.add_argument("--test", type=int, default=96)
    p.add_argument("--per", type=int, default=5)
    p.add_argument("--watch", type=int, default=24)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fit(args, out) if args.fit else practise(args, out) if args.practise else exam(args, out) if args.exam else ask(args, out)


if __name__ == "__main__":
    main()
