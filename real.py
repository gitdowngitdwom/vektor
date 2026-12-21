"""Real text: a model answers questions about Wikipedia paragraphs it never sees, from another model's memory of them.

Step 1 of the "silent research team". Until here every text was a card of eight invented facts; these are SQuAD 2.0's
paragraphs (data/squad/, CC BY-SA 4.0, https://rajpurkar.github.io/SQuAD-explorer/) with the questions people wrote
about them. The scored paragraphs come from the dev split's 35 articles. The maps only see the train split's articles;
--watch paragraphs of 12 other train articles pick the best maps.

Each route puts something in the place of the paragraph for the reader (--receiver, SmolLM2), then asks:
  none         "No text is available.": what the reader knew before
  text         the paragraph as text
  text sender  the sender (Qwen) reads the paragraph and answers itself
  note         a note on the paragraph written by the sender (greedy, its chat template, at most --note-tokens)
  memory       the sender's residual stream over the paragraph, mapped to the reader's keys and values (stitch.py's maps,
               --positions sender): the reader gets one " the" piece per sender piece, all keys and values replaced,
               so it never sees the text, not even how its own pieces would split it
  other        the same, for a paragraph of another article (through the last maps): the control
  sibling      the same, for another paragraph of the same article: what knowing the topic alone is worth
An answer (greedy, at most --max-new pieces, up to a line break) is right when it contains one of SQuAD's accepted
answers, compared as SQuAD does (lower case, no punctuation or articles). F1 and exact match are SQuAD's.

--maps a.pt,b.pt scores existing maps, each as "memory <run>". --fit N fits new ones in closed form on N train paragraphs
(as stitch.py), --train-steps then trains them on the reader's answers to train questions (as stitch.py; --noise too).
--sender S --receiver S with --fit and --train-steps is the fair text baseline: the reader's own memory of the paragraph,
through maps that got the same training.
--check only tests the plumbing: the reader's own keys and values put back through the hooks, and answering with a cache,
must give the answers it gives from the text without either.

Writes config.json, results.json (scores and median handoff times per route), answers.jsonl (question ids, not texts),
notes.jsonl, log.jsonl, maps.pt and maps-trained.pt.

    python3 -I real.py --out runs/real-a --maps runs/stitch-dc/maps-trained.pt
"""
import argparse, json, math, random, re, statistics, string, sys, time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "squad"
DEMO = ("Message: The Eiffel Tower is a wrought-iron tower in Paris, France. It was completed in 1889 for the World's Fair "
        "and is 330 metres tall. It is named after the engineer Gustave Eiffel, whose company built it.\n"
        "Question: When was the tower completed?\nAnswer: 1889\n\n")
NOTE_PROMPT = ("Here is a text:\n{text}\n\nA colleague who has not seen the text will be asked questions about it. "
               "Write them a short note with the facts they will need. Only the facts: no greeting, no comments.")
NOTHING = "No text is available."


def norm(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def grade(said, gold):
    """(right: contains an accepted answer, F1, exact match), the best over the accepted answers."""
    s, golds = norm(said), [g for g in map(norm, gold) if g]
    right = any(f" {g} " in f" {s} " for g in golds)
    f1 = 0.0
    for g in golds:
        a, b = s.split(), g.split()
        same = sum(min(a.count(w), b.count(w)) for w in set(a))
        if same:
            f1 = max(f1, 2 * same / (len(a) + len(b)))
    return right, f1, s in golds


def load(split, min_q, max_chars):
    """{article title: [{"title", "text", "qs": [(id, question, accepted answers)]}]}: paragraphs of at most max_chars
    characters with at least min_q answerable questions whose first accepted answer has at most five words. No model's
    pieces decide, so every run scores the same questions."""
    arts = {}
    for a in json.load(open(DATA / f"{split}-v2.0.json"))["data"]:
        for p in a["paragraphs"]:
            qs = [(q["id"], " ".join(q["question"].split()), list(dict.fromkeys(x["text"].strip() for x in q["answers"])))
                  for q in p["qas"] if not q["is_impossible"]]
            qs = [q for q in qs if len(q[2][0].split()) <= 5]
            text = " ".join(p["context"].split())
            if len(qs) >= min_q and len(text) <= max_chars:
                arts.setdefault(a["title"], []).append({"title": a["title"], "text": text, "qs": qs})
    return arts


def spread(arts, n, per, rng):
    """n paragraphs, one article after another in a fixed random order, each with at most `per` of its questions."""
    piles = {t: rng.sample(ps, len(ps)) for t, ps in sorted(arts.items())}
    order, out = rng.sample(sorted(piles), len(piles)), []
    while len(out) < n and any(piles.values()):
        for t in order:
            if piles[t] and len(out) < n:
                p = piles[t].pop()
                out.append({**p, "qs": rng.sample(p["qs"], min(per, len(p["qs"])))})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--sender", default="Q", choices=["Q", "S", "L"], help="who reads the paragraph: Qwen, SmolLM2 or LFM2")
    p.add_argument("--receiver", default="S", choices=["Q", "S"], help="who answers from the sender's memory")
    p.add_argument("--maps", help="score these maps (comma-separated files); with --train-steps, start from the first")
    p.add_argument("--fit", type=int, default=0, help="fit new maps in closed form on this many train paragraphs")
    p.add_argument("--rels", default="1e-3,1e-2,1e-1", help="ridge strengths to try (relative to the mean eigenvalue)")
    p.add_argument("--train-steps", type=int, default=0, help="then train the maps on the reader's answers")
    p.add_argument("--noise", type=float, default=0.0, help="noise on the sender's states while training (as stitch.py)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--routes", default="none,text,text sender,note,memory,other,sibling")
    p.add_argument("--test", type=int, default=96, help="scored paragraphs, spread over the dev articles")
    p.add_argument("--watch", type=int, default=24, help="paragraphs of 12 held-out train articles that pick the maps")
    p.add_argument("--per", type=int, default=5, help="questions per paragraph, at most")
    p.add_argument("--max-chars", type=int, default=1000, help="longest paragraph, in characters")
    p.add_argument("--max-new", type=int, default=16)
    p.add_argument("--note-tokens", type=int, default=120)
    p.add_argument("--check", action="store_true", help="only test the hooks and the cached answering (needs S to S)")
    p.add_argument("--cpu", action="store_true", help="float32 on the CPU instead of bfloat16 on the GPU")
    p.add_argument("--float32", action="store_true", help="float32 on the GPU (for training: bfloat16 gradients were poor)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    import torch
    if args.cpu:
        torch.backends.mps.is_available = lambda: False
        torch.cuda.is_available = lambda: False
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch.nn.functional as F
    import pack
    from bridge import answer_ce
    from hub import Party
    from run import POST, PRE

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    torch.manual_seed(args.seed)
    dtype = torch.float32 if args.cpu or args.float32 else torch.bfloat16
    RS = Party(args.receiver, 0.5, dtype)
    RQ = RS if args.sender == args.receiver else Party(args.sender, 0.5, dtype)
    for R in {id(RS): RS, id(RQ): RQ}.values():
        R.demo_pre_ids = R.bos + R.ids(DEMO + PRE)
    dev, nQ, nS, D = RS.device, len(RQ.model.model.layers), len(RS.model.model.layers), RQ.dim
    kd = RS.model.model.layers[0].self_attn.k_proj.out_features
    sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)
    dev_arts, train_arts = load("dev", 3, args.max_chars), load("train", 1, args.max_chars)
    watch_titles = set(random.Random(args.seed + 5).sample(sorted(train_arts), 12))
    test = spread(dev_arts, args.test, args.per, random.Random(args.seed + 6))
    watch = spread({t: train_arts[t] for t in watch_titles}, args.watch, args.per, random.Random(args.seed + 7))
    pool = [q for t, ps in sorted(train_arts.items()) if t not in watch_titles for q in ps]
    print(f"{args.sender} reads, {args.receiver} answers, on {dev}. Scored: {len(test)} paragraphs of {len({q['title'] for q in test})} "
          f"dev articles, {sum(len(q['qs']) for q in test)} questions. Train: {len(pool)} paragraphs of {len(train_arts) - 12} articles",
          flush=True)

    # the reader's hooks: capture its keys and values, or replace them at the card positions
    hs = {"cap": None, "rows": None, "at": None}

    def make(l, w):
        def hook(mod, inp, o):
            if hs["cap"] is not None:
                hs["cap"][(l, w)] = o.detach()
            if hs["rows"] is not None:
                o = o.clone()
                for b, kv in enumerate(hs["rows"]):
                    if kv is not None:
                        o[b, hs["at"]:hs["at"] + kv[l][w].shape[0]] = kv[l][w].to(o.dtype)
            return o
        return hook
    for l, layer in enumerate(RS.model.model.layers):
        layer.self_attn.k_proj.register_forward_hook(make(l, 0))
        layer.self_attn.v_proj.register_forward_hook(make(l, 1))

    fills = {}

    def fill(n):
        """A text of n plain " the" pieces: positions whose keys and values all get replaced."""
        if n not in fills:
            f = "the" + " the" * (n - 1)
            assert len(RS.ids(" " + f)) == n
            fills[n] = f
        return fills[n]

    @torch.no_grad()
    def states(R, text, depths):
        """R's residual stream over the text's pieces at the given depths (layer norm without weights), after the example."""
        hs_ = R.model.model(inputs_embeds=R.embed(R.demo_pre_ids + R.ids(" " + text))[None], use_cache=False,
                            output_hidden_states=True).hidden_states
        P = len(R.demo_pre_ids)
        return {d: F.layer_norm(hs_[d][0, P:].float(), (R.dim,)) for d in depths}

    @torch.no_grad()
    def own_kv(text):
        """The reader's own keys and values over the text's pieces, per layer."""
        hs["cap"] = {}
        RS.model.model(inputs_embeds=RS.embed(RS.demo_pre_ids + RS.ids(" " + text))[None], use_cache=False)
        cap, hs["cap"] = hs["cap"], None
        P = len(RS.demo_pre_ids)
        return [(cap[(l, 0)][0, P:].float(), cap[(l, 1)][0, P:].float()) for l in range(nS)]

    def through(M, x, noise=0.0):
        """The reader's keys and values from the sender's states x {depth: [n, D]} through the maps M."""
        if noise:
            x = {d: F.layer_norm(v + noise ** 0.5 * torch.randn_like(v), (D,)) for d, v in x.items()}
        kv = []
        for m in M:
            y = x[m["depth"]] @ m["W"] + m["b"]
            kv.append((y[:, :kd], y[:, kd:]))
        return kv

    @torch.no_grad()
    def ask(R, text, kv, questions):
        """R's greedy answers to questions about the text, or about kv in its place; and the milliseconds it took to take
        the text (or kv) in. One pass over the example and the text fills a cache that all questions share."""
        body = R.ids(" " + text) if kv is None else RS.ids(" " + fill(kv[0][0].shape[0]))
        ids = R.demo_pre_ids + body
        sync()
        t = time.perf_counter()
        hs["rows"], hs["at"] = (None if kv is None else [kv]), len(R.demo_pre_ids)
        cache = R.model.model(inputs_embeds=R.embed(ids)[None], use_cache=True).past_key_values
        hs["rows"] = None
        sync()
        took = 1000 * (time.perf_counter() - t)
        q = [R.ids(POST.format(q=x)) for x in questions]
        w, n, P = max(map(len, q)), len(q), len(ids)
        cache.batch_repeat_interleave(n)
        cur = torch.tensor([[R.eos] * (w - len(x)) + x for x in q], device=R.device)
        mask = torch.tensor([[1] * P + [0] * (w - len(x)) + [1] * len(x) for x in q], device=R.device)
        pos = torch.tensor([[P] * (w - len(x)) + list(range(P, P + len(x))) for x in q], device=R.device)
        said, live = [[] for _ in q], [True] * n
        for _ in range(args.max_new):
            o = R.model(input_ids=cur, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
            nxt = o.logits[:, -1].argmax(-1).tolist()
            for i, tok in enumerate(nxt):
                if live[i]:
                    live[i] = tok != R.eos and "\n" not in R.tok.decode([tok])
                    if live[i]:
                        said[i].append(tok)
            if not any(live):
                break
            cur = torch.tensor(nxt, device=R.device)[:, None]
            mask = torch.cat([mask, mask.new_ones(n, 1)], 1)
            pos = pos[:, -1:] + 1
        return [R.tok.decode(s).strip() for s in said], took

    if args.check:
        assert RS is RQ, "--check compares the reader with itself: --sender S --receiver S"
        same_kv = same_cache = n = 0
        for e in test[:8]:
            qs = [q for _, q, _ in e["qs"]]
            plain = pack.answers(RS, [(e["text"], qs)], lambda rows: pack.batch(RS, rows, None, "card"), args.max_new)[0]
            cached, _ = ask(RS, e["text"], None, qs)
            put, _ = ask(RS, None, own_kv(e["text"]), qs)
            same_cache += sum(a == b for a, b in zip(plain, cached))
            same_kv += sum(a == b for a, b in zip(cached, put))
            n += len(qs)
            print(f"{e['title']}: {qs[0]} -> {cached[0]!r} (accepted: {e['qs'][0][2]})", flush=True)
        print(f"check: of {n} answers, {same_cache} the same with and without the cache, {same_kv} the same from its own "
              f"memory put back through the hooks", flush=True)
        (out / "results.json").write_text(json.dumps({"check": {"questions": n, "same with cache": same_cache,
                                                                "same through hooks": same_kv}}, indent=1))
        return

    @torch.no_grad()
    def write_note(text):
        enc = RQ.tok.apply_chat_template([{"role": "user", "content": NOTE_PROMPT.format(text=text)}],
                                         add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids, mask = enc["input_ids"].to(RQ.device), enc["attention_mask"].to(RQ.device)
        got = RQ.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=args.note_tokens, do_sample=False,
                                pad_token_id=RQ.tok.eos_token_id)
        return " ".join(RQ.tok.decode(got[0, ids.shape[1]:], skip_special_tokens=True).split())

    def timed(f, *a):
        """f(*a), and the milliseconds it took."""
        sync()
        t = time.perf_counter()
        r = f(*a)
        sync()
        return r, 1000 * (time.perf_counter() - t)

    # the maps: loaded, fitted, trained
    def load_maps(path):
        saved = torch.load(path)
        assert saved["kd"] == kd and saved["layers"][0]["W"].shape[0] == D, f"{path}: maps for another pair"
        return [{"depth": m["depth"], "W": m["W"].to(dev), "b": m["b"].to(dev)} for m in saved["layers"]]

    sets = {f"memory {Path(f).parent.name}": load_maps(f) for f in args.maps.split(",")} if args.maps else {}
    res, n_fit, rel = {"train paragraphs": len(pool)}, 0, None
    near = [round(l * nQ / nS) for l in range(nS)]
    cand = {l: sorted({max(0, min(nQ, near[l] + o)) for o in (-2, -1, 0, 1, 2)}) for l in range(nS)}
    if args.fit:
        depths, f64, t0 = sorted(set(sum(cand.values(), []))), dict(dtype=torch.float64), time.time()

        def pairs(text):
            """The sender's states, and the reader's own keys and values at the piece holding each sender piece's last character."""
            oq, os_ = [R.tok(" " + text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"] for R in (RQ, RS)]
            owner = {c: j for j, (s, e) in enumerate(os_) for c in range(s, e)}
            t = [owner.get(e - 1, 0) for s, e in oq]
            x = {d: v.cpu().double() for d, v in states(RQ, text, depths).items()}
            assert len(t) == len(x[depths[0]])
            return x, [torch.cat(kv, 1)[t].cpu().double() for kv in own_kv(text)]

        XtX, Sx = {d: torch.zeros(D, D, **f64) for d in depths}, {d: torch.zeros(D, **f64) for d in depths}
        XtY = {(l, d): torch.zeros(D, 2 * kd, **f64) for l in range(nS) for d in cand[l]}
        Sy, rng = [torch.zeros(2 * kd, **f64) for _ in range(nS)], random.Random(args.seed + 1)
        for i, e in enumerate(rng.sample(pool, args.fit)):
            X, Y = pairs(e["text"])
            for d, x in X.items():
                XtX[d] += x.T @ x
                Sx[d] += x.sum(0)
            for l in range(nS):
                Sy[l] += Y[l].sum(0)
                for d in cand[l]:
                    XtY[(l, d)] += X[d].T @ Y[l]
            n_fit += len(Y[0])
            if (i + 1) % 100 == 0:
                print(f"fit paragraph {i + 1}: {n_fit} positions, {time.time() - t0:.0f} s", flush=True)
        val = [pairs(e["text"]) for e in watch[:12]]
        best, report = None, {}
        for r_ in [float(r) for r in args.rels.split(",")]:
            got, r2 = [], []
            for l in range(nS):
                my, tries = Sy[l] / n_fit, []
                sst = sum(((y[l] - my) ** 2).sum().item() for _, y in val)
                for d in cand[l]:
                    mx = Sx[d] / n_fit
                    C = XtX[d] - n_fit * torch.outer(mx, mx)
                    W = torch.linalg.solve(C + r_ * C.trace() / D * torch.eye(D, **f64), XtY[(l, d)] - n_fit * torch.outer(mx, my))
                    b = my - mx @ W
                    tries.append((1 - sum(((x[d] @ W + b - y[l]) ** 2).sum().item() for x, y in val) / sst, d, W, b))
                r, d, W, b = max(tries, key=lambda z: z[0])
                got.append({"depth": d, "W": W.float().to(dev), "b": b.float().to(dev)})
                r2.append(r)
            report[str(r_)] = {"mean R2": sum(r2) / nS, "R2 by layer": [round(r, 3) for r in r2], "depth": [m["depth"] for m in got]}
            print(f"ridge {r_}: R2 of keys and values on watch paragraphs, mean {sum(r2) / nS:.3f}; by layer "
                  + " ".join(f"{r:.2f}" for r in r2), flush=True)
            if best is None or sum(r2) / nS > best[0]:
                best = (sum(r2) / nS, r_, got)
        _, rel, sets["memory, fit only"] = best
        del XtX, XtY, Sx, Sy, val, tries, got, X, Y
        pack.free(RS)   # the fit's GPU pools would leave training too little room
        res["fit"] = {"paragraphs": args.fit, "positions": n_fit, "ridge": rel, "validation": report}
        print(f"ridge {rel}; sender depth for each reader layer: {[m['depth'] for m in sets['memory, fit only']]}", flush=True)

    def save(M, path, **extra):
        torch.save({"kd": kd, "rel": rel, "fit positions": n_fit, "sender": args.sender, "receiver": args.receiver, **extra,
                    "layers": [{"depth": m["depth"], "W": m["W"].cpu(), "b": m["b"].cpu()} for m in M]}, path)
    if args.fit:
        save(sets["memory, fit only"], out / "maps.pt")

    if args.train_steps:
        start = sets["memory, fit only"] if args.fit else next(iter(sets.values()))
        M = [{"depth": m["depth"], "W": torch.nn.Parameter(m["W"].clone()), "b": torch.nn.Parameter(m["b"].clone())} for m in start]
        params, depths = [m[k] for m in M for k in ("W", "b")], sorted({m["depth"] for m in M})
        opt = torch.optim.Adam(params, lr=args.lr)
        warm = min(50, args.train_steps)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / warm) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(st, args.train_steps) / args.train_steps))))

        def batch_loss(exs, noise=0.0):
            """The reader's answer loss (each question's first accepted answer), paragraphs read through the maps."""
            rows = [(e["text"], [(RS.ids(POST.format(q=q)), RS.ids(" " + g[0]) + [RS.eos]) for _, q, g in e["qs"]]) for e in exs]
            kvs = [through(M, states(RQ, t, depths), noise) for t, _ in rows]
            hs["rows"], hs["at"] = kvs, len(RS.demo_pre_ids)
            emb, mask, pos, starts = pack.batch(RS, [(fill(kv[0][0].shape[0]), [q + a for q, a in bl]) for kv, (_, bl) in zip(kvs, rows)],
                                                None, "card")
            h = pack.hidden(RS, emb, mask, pos)
            hs["rows"] = None
            return answer_ce(RS, h, starts, [bl for _, bl in rows])

        def watch_loss():
            with torch.no_grad():
                got = sum(batch_loss(watch[m:m + 4]).item() * len(watch[m:m + 4]) for m in range(0, len(watch), 4)) / len(watch)
            pack.free(RS)
            return got

        log = open(out / "log.jsonl", "a")

        def show(row):
            print(" ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items()), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        copy = lambda: [{"depth": m["depth"], "W": m["W"].detach().clone(), "b": m["b"].detach().clone()} for m in M]
        row = {"step": 0, "held-out answer loss": watch_loss()}
        best = (row["held-out answer loss"], 0, copy())
        show(row)
        rng, t1, seen = random.Random(args.seed + 3), time.time(), []
        for step in range(1, args.train_steps + 1):
            exs = [{**e, "qs": rng.sample(e["qs"], min(args.per, len(e["qs"])))} for e in rng.sample(pool, args.batch)]
            opt.zero_grad()
            total = 0.0
            for m in range(0, len(exs), args.micro):
                part = exs[m:m + args.micro]
                loss = batch_loss(part, args.noise) * len(part) / len(exs)
                loss.backward()
                total += loss.item()
            gn = torch.nn.utils.clip_grad_norm_(params, args.clip).item() if args.clip > 0 else None
            opt.step()
            sched.step()
            seen.append(total)
            if step % 5 == 0:   # rows of many lengths: the GPU's pools grow until it runs out
                pack.free(RS)
            if step % 25 == 0 or step == args.train_steps:
                row = {"step": step, "answer loss": sum(seen) / len(seen), "s_per_step": (time.time() - t1) / step}
                if gn is not None:
                    row["gradient norm"] = gn
                if step % args.eval_every == 0 or step == args.train_steps:
                    row["held-out answer loss"] = watch_loss()
                    if row["held-out answer loss"] < best[0]:
                        best = (row["held-out answer loss"], step, copy())
                        save(best[2], out / "maps-trained.pt", **{"trained steps": step, "kept step": step})   # crash insurance
                show(row)
                seen = []
                pack.free(RS)
        print(f"kept the maps of step {best[1]} (held-out answer loss {best[0]:.3f})", flush=True)
        res["kept step"] = best[1]
        sets["memory, trained"] = best[2]
        save(best[2], out / "maps-trained.pt", **{"trained steps": args.train_steps, "kept step": best[1]})
        del opt, M, params

    # the routes
    names = []
    for r in filter(None, args.routes.split(",")):   # --routes "": no scoring
        names += list(sets) if r == "memory" else [list(sets)[-1].replace("memory", r, 1)] if r in ("other", "sibling") else [r]
    foreign = {i: next(j for j in [*range(i + 1, len(test)), *range(i)] if test[j]["title"] != test[i]["title"]) for i in range(len(test))}
    srng = random.Random(args.seed + 8)
    sibling = [srng.choice([q for q in dev_arts[e["title"]] if q["text"] != e["text"]] or [e]) for e in test]
    assert all(q["text"] != e["text"] for q, e in zip(sibling, test)), "an article with one paragraph"
    sink, notes, t0 = open(out / "answers.jsonl", "w"), {}, time.time()
    for name in names:
        got, took = [], []
        for i, e in enumerate(test):
            qs = [q for _, q, _ in e["qs"]]
            if name.startswith(("memory", "other", "sibling")):
                M = sets[re.sub("^(other|sibling)", "memory", name)]
                src = e if name.startswith("memory") else test[foreign[i]] if name.startswith("other") else sibling[i]
                need = sorted({m["depth"] for m in M})
                kv, before = timed(lambda: through(M, states(RQ, src["text"], need)))
                said, t_in = ask(RS, None, kv, qs)
            elif name == "note":
                if i not in notes:
                    notes[i] = timed(write_note, e["text"])
                before = notes[i][1]
                said, t_in = ask(RS, notes[i][0], None, qs)
            else:
                before = 0.0
                said, t_in = ask(RQ if name == "text sender" else RS, NOTHING if name == "none" else e["text"], None, qs)
            took.append(before + t_in)
            for (qid, _, gold), s in zip(e["qs"], said):
                right, f1, em = grade(s, gold)
                got.append((right, f1, em))
                sink.write(json.dumps({"route": name, "id": qid, "title": e["title"], "said": s, "right": right,
                                       "f1": round(f1, 3), "em": em}) + "\n")
            if (i + 1) % 32 == 0:
                pack.free(RS)
        sink.flush()
        n = len(got)
        res[name] = {"right": sum(g[0] for g in got) / n, "f1": sum(g[1] for g in got) / n, "em": sum(g[2] for g in got) / n,
                     "questions": n, "handoff ms, median": statistics.median(took)}
        print(f"  {name}: right {res[name]['right']:.3f}, F1 {res[name]['f1']:.3f}, exact {res[name]['em']:.3f}; "
              f"handoff {res[name]['handoff ms, median']:.0f} ms  ({time.time() - t0:.0f} s)", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))
    if notes:
        kept = {i: [norm(g[0]) in norm(note) for _, _, g in test[i]["qs"]] for i, (note, _) in notes.items()}
        res["notes keep answers"] = sum(map(sum, kept.values())) / sum(map(len, kept.values()))
        with open(out / "notes.jsonl", "w") as f:
            for i, (note, t) in notes.items():
                f.write(json.dumps({"title": test[i]["title"], "first question": test[i]["qs"][0][0], "note": note, "ms": round(t),
                                    "answers kept": sum(kept[i]) / len(kept[i])}) + "\n")
    res["done"] = True
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
