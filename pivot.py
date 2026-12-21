"""Pivot: Qwen's residual stream as a common format. A newcomer writes it; Qwen and SmolLM2 both read it.

stitch-c's maps let SmolLM2 read Qwen's memory of a card (Qwen's normalized residual stream, one depth per
SmolLM2 layer) at 83.6%. So Qwen's residual stream can be a format between models: a newcomer that learns to
write it is read by Qwen (through Qwen's own input norms and key and value projections) and by SmolLM2
(through stitch-c's maps), although the newcomer and SmolLM2 never trained together.

The writer: for each of Qwen's 24 layers l, a ridge map from the newcomer's residual stream (layer norm without
weights, at the best of the three depths around the same relative depth) to Qwen's residual stream at the input
of layer l, divided by its root mean square, piece by piece (each Qwen piece paired with the newcomer's piece
holding its last character). Fitted in closed form; with --train-steps, then trained on Qwen's answers alone
(Qwen reads the written states through its own input_layernorm, k_proj and v_proj; forward hooks put the keys
and values at the card's positions, RoPE turns them after). The written states sit at Qwen's pieces; SmolLM2
takes, for each of its pieces, the Qwen piece holding its last character, as stitch-c does.

--positions sender (the default) keeps the message at the newcomer's own pieces: one written state per newcomer
piece, and each reader gets exactly that many card positions, filled with plain " the" pieces whose keys and
values are all replaced, so no reader sees the card's text or how its own pieces would split it. (The fit pairs
each newcomer piece with the Qwen piece holding its last character.) --positions receiver aligns through the text.
--positions pivot writes in the common format's own pieces: the newcomer reads the card cut at Qwen's piece
boundaries (each Qwen piece's text through the newcomer's tokenizer alone, so LFM2 reads "23" as "2", "3"), and
its state at the last of its pieces inside each Qwen piece is written as that piece's state: one per Qwen piece,
the layout SmolLM2's maps were trained on. No reader sees the text.

On pack.py's 64 held-out-word cards, each question in its own wording and in REWORDED's two:
  text Q, text S   each model reads the card as text
  own Q            Qwen's own states through its own projections: must equal text Q (checks the hooks)
  Q via maps       Qwen's own states read by SmolLM2 through stitch-c's maps: must equal stitch-c
  written to Q     the newcomer's written states, read by Qwen
  written to S     the same states, read by SmolLM2 through stitch-c's maps (a pair that never trained)
  other card       the next card's written states (cut or stretched), read by Qwen: the control
  noisy Q via maps Qwen's own states plus Gaussian noise of variance --noise, read by SmolLM2
  written to Q via maps, own Q via maps
                   the written states, or Qwen's own, read by Qwen through --self-maps (maps from Qwen's format to its
                   own keys and values, trained to tolerate noise) instead of its own projections
  error inside Qwen's view, error outside Qwen's view
                   Qwen's own states plus only the part of the writer's error inside (or outside) the 256 of 896
                   directions Qwen's input norm, key and value projections read at that layer, read by SmolLM2
The best writer by held-out answer loss on 16 other held-out-word cards is kept (never the scored ones).

Phase 1 holds the newcomer and Qwen (fit, training, Qwen's scores, and the states SmolLM2 will need); phase 2
lets the newcomer go and loads SmolLM2, so that three models never sit in memory at once.

Writes <out>/writer.pt ({"sender", "rel", "fit positions", "layers": [{"depth", "W" [d, 896], "b" [896]}] per
Qwen layer}), writer-trained.pt (the same, trained), results.json, answers.jsonl and log.jsonl.

    python3 -I pivot.py --out runs/pivot-a --cpu --sender L --train-steps 300
"""
import argparse, gc, json, math, random, sys, time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--sender", default="L", choices=["L", "S"], help="the newcomer that writes Qwen's format")
    p.add_argument("--maps", default="runs/stitch-c/maps-trained.pt", help="SmolLM2's reading maps (stitch.py's)")
    p.add_argument("--self-maps", help="Qwen's own reading maps (stitch.py --sender Q --receiver Q), for the conditions "
                                       "'written to Q via maps' and 'own Q via maps'")
    p.add_argument("--fit-cards", type=int, default=400)
    p.add_argument("--fit-values", default="drill", choices=["train", "drill"])
    p.add_argument("--val-cards", type=int, default=20)
    p.add_argument("--test-cards", type=int, default=64)
    p.add_argument("--rels", default="1e-3,1e-2,1e-1", help="ridge strengths to try (relative to the mean eigenvalue)")
    p.add_argument("--writer", help="start from this writer.pt instead of fitting")
    p.add_argument("--train-steps", type=int, default=0, help="then train the writer on Qwen's answers alone")
    p.add_argument("--state-weight", type=float, default=0.0,
                   help="while training, add this times the mean squared error between the written states and Qwen's "
                        "own (root-mean-square normalized) states at the paired pieces, so that the writer keeps the "
                        "whole format and not only what Qwen's own projections use")
    p.add_argument("--noise", type=float, default=0.185,
                   help="for the 'noisy Q via maps' condition: per-element variance of the Gaussian noise added to "
                        "Qwen's own (root-mean-square normalized) states before SmolLM2's maps read them (0.185: the "
                        "state error of pivot-a's trained writer at those depths)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--conds-q", default="text Q,own Q,written to Q,other card")
    p.add_argument("--conds-s", default="text S,Q via maps,written to S")
    p.add_argument("--positions", default="sender", choices=["sender", "receiver", "pivot"],
                   help="sender: the message keeps the newcomer's pieces and no reader sees the text; receiver: aligned "
                        "to each reader's pieces through the text; pivot: the newcomer reads the card cut at Qwen's piece "
                        "boundaries and writes one state per Qwen piece, and no reader sees the text")
    p.add_argument("--cpu", action="store_true", help="float32 on the CPU (fast for these sizes)")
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
    from cram import WORDINGS, card_questions
    from hub import Party
    from open_hub import drill_words, eval_set, make_ex, vocab
    from run import POST

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    torch.manual_seed(args.seed)
    vals = vocab()
    dtype = torch.float32 if args.cpu else torch.bfloat16
    RQ, RW = Party("Q", 0.5, dtype), Party(args.sender, 0.5, dtype)
    nQ, nW, D, Dw = len(RQ.model.model.layers), RW.model.config.num_hidden_layers, RQ.dim, RW.dim
    near = [round(l * nW / nQ) for l in range(nQ)]
    cand = {l: sorted({max(0, min(nW, near[l] + o)) for o in (-1, 0, 1)}) for l in range(nQ)}
    wdepths = sorted(set(sum(cand.values(), [])))
    fit_vals = vals["train"]
    if args.fit_values == "drill":
        pool = drill_words([RQ, RW])
        fit_vals = {"city": [w.capitalize() for w in pool], "color": pool, "word": pool, "number": vals["train"]["number"]}
    mapsS = torch.load(args.maps)
    mapsQ = torch.load(args.self_maps) if args.self_maps else None
    assert mapsQ is None or (mapsQ["layers"][0]["W"].shape[1] == 2 * mapsQ["kd"] and len(mapsQ["layers"]) == nQ
                             and max(m["depth"] for m in mapsQ["layers"]) < nQ), "--self-maps must be Qwen to Qwen"
    s_depths = sorted({m["depth"] for m in mapsS["layers"]})
    test = eval_set(vals["test"], 300, 2, 10_000)
    test, watch = test[:args.test_cards], test[args.test_cards:args.test_cards + 16]
    t0 = time.time()
    print(f"sender {args.sender} ({nW} layers, width {Dw}); Qwen depths SmolLM2's maps read: {s_depths}", flush=True)

    def hooks(R):
        """Forward hooks on R's k_proj and v_proj: with state["rows"] set, row b's keys and values at positions
        state["at"]... are replaced by state["rows"][b][layer][0 or 1]."""
        state = {"rows": None, "at": None}

        def make(l, w):
            def hook(mod, inp, o):
                if state["rows"] is not None:
                    o = o.clone()
                    for b, kv in enumerate(state["rows"]):
                        if kv is not None:
                            o[b, state["at"]:state["at"] + kv[l][w].shape[0]] = kv[l][w].to(o.dtype)
                return o
            return hook
        for l, layer in enumerate(R.model.model.layers):
            layer.self_attn.k_proj.register_forward_hook(make(l, 0))
            layer.self_attn.v_proj.register_forward_hook(make(l, 1))
        return state

    hq = hooks(RQ)

    def align(card, src, dst):
        """For each of dst's card pieces, the index of src's card piece that holds its last character."""
        t = " " + card
        o_src, o_dst = [R.tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"] for R in (src, dst)]
        owner = {c: j for j, (s, e) in enumerate(o_src) for c in range(s, e)}
        return [owner[e - 1] for s, e in o_dst]

    clean = args.positions in ("sender", "pivot")
    cuts = {}

    def cut(card):
        """--positions pivot: the newcomer's ids for the card cut at Qwen's piece boundaries (each Qwen piece's text,
        with any characters its offsets leave out before it, through the newcomer's tokenizer alone), and for each
        Qwen piece the index of the last newcomer id inside it."""
        if card not in cuts:
            t = " " + card
            spans = RQ.tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            ids, last, done = [], [], 0
            for s, e in spans:
                if e > done:
                    ids += RW.ids(t[done:e])
                    done = e
                last.append(len(ids) - 1)
            assert done == len(t) and min(last) >= 0
            cuts[card] = (ids, last)
        return cuts[card]

    def fill(R, n):
        """A card text of n plain " the" pieces in R's tokenizer: positions whose keys and values get replaced."""
        f = "the" + " the" * (n - 1)
        assert len(R.ids(" " + f)) == n
        return f

    def w_rows(card):
        """The newcomer's pieces that the message carries, in order (all of them, or one per Qwen piece)."""
        if args.positions == "pivot":
            return cut(card)[1]
        return list(range(len(RW.ids(" " + card)))) if clean else align(card, RW, RQ)

    def q_rows(card):
        """Qwen's pieces whose states the fit pairs with those rows."""
        if args.positions == "pivot":
            return list(range(len(RQ.ids(" " + card))))
        return align(card, RQ, RW) if clean else list(range(len(RQ.ids(" " + card))))

    @torch.no_grad()
    def states(R, card, depths, ids=None):
        """R's residual stream over the card's pieces at the given depths, float32 [n, d] each."""
        hs = R.model.model(inputs_embeds=R.embed(R.demo_pre_ids + (R.ids(" " + card) if ids is None else ids))[None], use_cache=False,
                           output_hidden_states=True).hidden_states
        P = len(R.demo_pre_ids)
        return {d: hs[d][0, P:].float() for d in depths}

    def w_states(card):
        return {d: F.layer_norm(x, (Dw,)) for d, x in states(RW, card, wdepths, cut(card)[0] if args.positions == "pivot" else None).items()}

    def q_target(card):
        """Qwen's residual stream at each layer's input over the card, divided by its root mean square."""
        x = states(RQ, card, range(nQ))
        return [x[l] / x[l].pow(2).mean(-1, keepdim=True).sqrt() for l in range(nQ)]

    def q_kv(ys):
        """Qwen's keys and values from states in its format, through its own input norms and projections."""
        kv = []
        for l, layer in enumerate(RQ.model.model.layers):
            h = layer.input_layernorm(ys[l].to(RQ.dtype))
            kp, vp = layer.self_attn.k_proj, layer.self_attn.v_proj
            kv.append((F.linear(h, kp.weight, kp.bias), F.linear(h, vp.weight, vp.bias)))
        return kv

    # the writer: closed form
    if args.writer:
        saved = torch.load(args.writer)
        choice = {l: m["depth"] for l, m in enumerate(saved["layers"])}
        maps = {l: (m["W"], m["b"]) for l, m in enumerate(saved["layers"])}
        rel, report, n = saved["rel"], {"from": str(args.writer)}, saved["fit positions"]
    else:
        f64 = dict(dtype=torch.float64)
        XtX = {d: torch.zeros(Dw, Dw, **f64) for d in wdepths}
        Sx = {d: torch.zeros(Dw, **f64) for d in wdepths}
        XtY = {(l, d): torch.zeros(Dw, D, **f64) for l in range(nQ) for d in cand[l]}
        Sy = [torch.zeros(D, **f64) for _ in range(nQ)]
        n, rng = 0, random.Random(args.seed + 1)
        for i in range(args.fit_cards):
            card = make_ex(rng, fit_vals, 2, 0.0).card
            a, t = w_rows(card), q_rows(card)
            X = {d: x[a].cpu().double() for d, x in w_states(card).items()}
            Y = [y[t].cpu().double() for y in q_target(card)]
            for d, x in X.items():
                XtX[d] += x.T @ x
                Sx[d] += x.sum(0)
            for l in range(nQ):
                Sy[l] += Y[l].sum(0)
                for d in cand[l]:
                    XtY[(l, d)] += X[d].T @ Y[l]
            n += len(a)
            if (i + 1) % 100 == 0:
                print(f"fit card {i + 1}: {n} positions, {time.time() - t0:.0f} s", flush=True)

        def fit(rel):
            got = {}
            for l in range(nQ):
                my = Sy[l] / n
                for d in cand[l]:
                    mx = Sx[d] / n
                    C = XtX[d] - n * torch.outer(mx, mx)
                    W = torch.linalg.solve(C + rel * C.trace() / Dw * torch.eye(Dw, **f64), XtY[(l, d)] - n * torch.outer(mx, my))
                    got[(l, d)] = (W.float(), (my - mx @ W).float())
            return got

        vrng, val = random.Random(args.seed + 2), []
        for _ in range(args.val_cards):
            card = make_ex(vrng, vals["train"], 2, 0.0).card
            a, t = w_rows(card), q_rows(card)
            val.append(({d: x[a].cpu() for d, x in w_states(card).items()}, [y[t].cpu() for y in q_target(card)]))
        best, report = None, {}
        for rel in [float(r) for r in args.rels.split(",")]:
            got, ch, r2 = fit(rel), {}, []
            for l in range(nQ):
                sst = sum(((y[l] - Sy[l].float() / n) ** 2).sum().item() for _, y in val)
                score = {d: 1 - sum(((x[d] @ got[(l, d)][0] + got[(l, d)][1] - y[l]) ** 2).sum().item()
                                    for x, y in val) / sst for d in cand[l]}
                ch[l] = max(score, key=score.get)
                r2.append(score[ch[l]])
            report[str(rel)] = {"mean R2": sum(r2) / nQ, "R2 by layer": [round(r, 3) for r in r2],
                                "depth": [ch[l] for l in range(nQ)]}
            print(f"ridge {rel}: validation R2 of Qwen's states, mean {sum(r2) / nQ:.3f}; by layer "
                  + " ".join(f"{r:.2f}" for r in r2), flush=True)
            if best is None or sum(r2) / nQ > report[str(best[0])]["mean R2"]:
                best = (rel, {l: got[(l, ch[l])] for l in range(nQ)}, ch)
        rel, maps, choice = best
        del XtX, XtY, Sx, Sy, val
        gc.collect()
        print(f"ridge {rel}; {args.sender} depth for each Qwen layer: {[choice[l] for l in range(nQ)]}", flush=True)
        torch.save({"sender": args.sender, "rel": rel, "fit cards": args.fit_cards, "fit positions": n,
                    "layers": [{"depth": choice[l], "W": maps[l][0], "b": maps[l][1]} for l in range(nQ)]},
                   out / "writer.pt")

    dev = RQ.device
    Wp = torch.nn.ParameterList([torch.nn.Parameter(maps[l][0].clone().to(dev)) for l in range(nQ)])
    bp = torch.nn.ParameterList([torch.nn.Parameter(maps[l][1].clone().to(dev)) for l in range(nQ)])

    def write(card):
        """The newcomer's reading of the card, written in Qwen's format: per Qwen layer [Qwen pieces, 896]."""
        a, x = w_rows(card), w_states(card)
        return [x[choice[l]][a] @ Wp[l] + bp[l] for l in range(nQ)]

    def text_for(R, card, n):
        """What R's card positions hold when n of them carry a message: the card itself unless clean."""
        return fill(R, n) if clean else card

    def build_with(R, state, src):
        """src(card) -> per layer (keys, values) for the card positions; None: R reads the card as text."""
        def build(rows):
            state["rows"] = None
            kvs = [src(key[0].card) for key, _ in rows] if src else None
            state["rows"], state["at"] = kvs, len(R.demo_pre_ids)
            texts = [key[0].card if kv is None else text_for(R, key[0].card, kv[0][0].shape[0])
                     for (key, _), kv in zip(rows, kvs or [None] * len(rows))]
            return pack.batch(R, [(t, blocks) for t, (_, blocks) in zip(texts, rows)], None, "card")
        return build

    def qa_rows(R, exs, wordings=None, rng=None):
        rows = []
        for e in exs:
            qs = [(rng.choice(wordings[kind]).format(n=nm) if wordings else q, a) for q, a, kind, nm in card_questions(e)]
            rows.append((e.card, [(R.ids(POST.format(q=q)), R.ids(" " + a) + [R.eos]) for q, a in qs]))
        return rows

    def batch_loss(rows):
        """Qwen's answer loss, each card read through the written states."""
        hq["rows"] = None
        kvs = [q_kv(write(c)) for c, _ in rows]
        hq["rows"], hq["at"] = kvs, len(RQ.demo_pre_ids)
        emb, mask, pos, starts = pack.batch(RQ, [(text_for(RQ, c, kv[0][0].shape[0]), [q + a for q, a in bl])
                                                 for (c, bl), kv in zip(rows, kvs)], None, "card")
        h = pack.hidden(RQ, emb, mask, pos)
        hq["rows"] = None
        return answer_ce(RQ, h, starts, [bl for _, bl in rows])

    def state_loss(cards):
        """Mean squared error between the written states and Qwen's own states (root-mean-square normalized) at
        the Qwen piece each written row is paired with, averaged over Qwen's layers and the cards."""
        tot = 0.0
        for c in cards:
            ys, t, b = write(c), q_target(c), q_rows(c)
            tot = tot + sum(F.mse_loss(ys[l], t[l][b].to(ys[l].device, ys[l].dtype)) for l in range(nQ)) / nQ
        return tot / len(cards)

    def watch_state():
        """Held-out state error of the written states (as in state_loss), over all of Qwen's layers and over the
        depths SmolLM2's maps read."""
        allq, sq = 0.0, 0.0
        with torch.no_grad():
            for e in watch:
                ys, t, b = write(e.card), q_target(e.card), q_rows(e.card)
                err = [F.mse_loss(ys[l], t[l][b].to(ys[l].device, ys[l].dtype)).item() for l in range(nQ)]
                allq += sum(err) / nQ
                sq += sum(err[d] for d in s_depths) / len(s_depths)
        return {"held-out state error": allq / len(watch), "held-out state error, SmolLM2's depths": sq / len(watch)}

    watch_rows = qa_rows(RQ, watch)

    def watch_loss():
        with torch.no_grad():
            got = sum(batch_loss(watch_rows[m:m + 4]).item() * len(watch_rows[m:m + 4])
                      for m in range(0, len(watch_rows), 4)) / len(watch_rows)
        pack.free(RQ)
        return got

    log = open(out / "log.jsonl", "a")
    show = lambda row: print(" ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items()),
                             flush=True)
    res = {"sender": args.sender, "fit positions": n, "ridge": rel, "validation": report, "trained steps": args.train_steps,
           "state weight": args.state_weight}
    row = {"step": 0, "held-out answer loss, written to Q": watch_loss(), **watch_state()}
    show(row)
    log.write(json.dumps(row) + "\n")
    log.flush()
    res["start"] = row
    if args.train_steps:
        opt = torch.optim.Adam(list(Wp) + list(bp), lr=args.lr)
        warm = min(50, args.train_steps)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / warm) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(st, args.train_steps) / args.train_steps))))
        best = (row["held-out answer loss, written to Q"], 0,   # the starting writer counts too
                ([w.detach().clone() for w in Wp], [b.detach().clone() for b in bp]))
        trng, t1, seen, sseen = random.Random(args.seed + 3), time.time(), [], []
        for step in range(1, args.train_steps + 1):
            rows = qa_rows(RQ, [make_ex(trng, vals["train"], 2, 0.0) for _ in range(args.batch)], WORDINGS, trng)
            opt.zero_grad()
            total, stotal = 0.0, 0.0
            for m in range(0, len(rows), args.micro):
                part = rows[m:m + args.micro]
                loss = batch_loss(part) * len(part) / len(rows)
                total += loss.item()
                if args.state_weight:
                    sl = state_loss([c for c, _ in part]) * len(part) / len(rows)
                    stotal += sl.item()
                    loss = loss + args.state_weight * sl
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(Wp) + list(bp), args.clip).item() if args.clip > 0 else None
            opt.step()
            sched.step()
            seen.append(total)
            sseen.append(stotal)
            if step % 25 == 0 or step == args.train_steps:
                row = {"step": step, "answer loss, written to Q": sum(seen) / len(seen), "s_per_step": (time.time() - t1) / step}
                if args.state_weight:
                    row["state loss"] = sum(sseen) / len(sseen)
                if norm is not None:
                    row["gradient norm"] = norm
                if step % args.eval_every == 0 or step == args.train_steps:
                    row["held-out answer loss, written to Q"] = watch_loss()
                    row.update(watch_state())
                    if row["held-out answer loss, written to Q"] < best[0]:
                        best = (row["held-out answer loss, written to Q"], step,
                                ([w.detach().clone() for w in Wp], [b.detach().clone() for b in bp]))
                show(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                seen, sseen = [], []
                pack.free(RQ)
        for l in range(nQ):
            Wp[l].data.copy_(best[2][0][l])
            bp[l].data.copy_(best[2][1][l])
        print(f"kept the writer of step {best[1]} (held-out answer loss {best[0]:.3f})", flush=True)
        res["kept step"] = best[1]
        torch.save({"sender": args.sender, "rel": rel, "fit positions": n, "trained steps": args.train_steps,
                    "kept step": best[1], "layers": [{"depth": choice[l], "W": Wp[l].detach().float().cpu(),
                                                      "b": bp[l].detach().float().cpu()} for l in range(nQ)]},
                   out / "writer-trained.pt")

    # phase 1 scores: Qwen reads
    for w in Wp.parameters():
        w.requires_grad_(False)
    cache = {}

    def written(card):
        if card not in cache:
            with torch.no_grad():
                cache[card] = [y.detach() for y in write(card)]
        return cache[card]

    def own(card):
        return q_kv(q_target(card))

    def other(card):
        i = [e.card for e in test].index(card)
        ys, m = written(test[(i + 1) % len(test)].card), len(w_rows(card))
        fit_len = lambda t: t[:m] if t.shape[0] >= m else torch.cat([t, t[-1:].expand(m - t.shape[0], -1)])
        return q_kv([fit_len(y) for y in ys])

    def q_maps_kv(ys):
        """Qwen's keys and values from states in its format, through trained maps instead of its own projections."""
        kv = []
        for m in mapsQ["layers"]:
            y = F.layer_norm(ys[m["depth"]].float(), (D,)) @ m["W"].to(ys[0].device) + m["b"].to(ys[0].device)
            y = y.to(RQ.dtype)
            kv.append((y[:, :mapsQ["kd"]], y[:, mapsQ["kd"]:]))
        return kv

    conds_q = {"text Q": None, "own Q": own, "written to Q": lambda c: q_kv(written(c)), "other card": other,
               "written to Q via maps": lambda c: q_maps_kv(written(c)), "own Q via maps": lambda c: q_maps_kv(q_target(c))}
    sink = open(out / "answers.jsonl", "w")

    def score(R, state, name, src):
        with torch.no_grad():
            acc = pack.score(R, test, build_with(R, state, src), name, 0, sink)
        state["rows"] = None
        res[f"{name}, original"], res[f"{name}, reworded"] = acc
        print(f"  {name}: original {acc[0]:.3f}, reworded {acc[1]:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))

    for name in [c for c in args.conds_q.split(",") if c]:
        score(RQ, hq, name, conds_q[name])

    # the states SmolLM2 will read: the written ones and Qwen's own, at the depths its maps use, at Qwen's pieces
    keep = {}
    for e in test:
        keep[e.card] = ({d: written(e.card)[d].cpu() for d in s_depths},
                        {d: y.cpu() for d, y in zip(range(nQ), q_target(e.card)) if d in s_depths})

    # Qwen reads a written state at layer d only through its input norm (a weight per dimension) and its key and
    # value projections: 2 x 128 of its 896 directions, "Qwen's view". Answer training sees nothing else. The
    # writer's error (written minus Qwen's own state) split there: SmolLM2 reads Qwen's own states plus one part.
    split = {}
    if any(c.startswith("error ") for c in args.conds_s.split(",")):
        view, err_in, err_all = {}, {d: 0.0 for d in s_depths}, {d: 0.0 for d in s_depths}
        for d in s_depths:
            layer = RQ.model.model.layers[d]
            A = (torch.cat([layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight]).double().cpu()
                 * layer.input_layernorm.weight.double().cpu())
            view[d] = (A.T @ torch.linalg.solve(A @ A.T, A)).float()   # orthogonal projector onto the rows of A
        rank = int(torch.linalg.matrix_rank(A).item())
        for e in test:
            w, r = keep[e.card][0], {d: y[q_rows(e.card)] for d, y in keep[e.card][1].items()}
            inside = {d: (w[d] - r[d]) @ view[d] for d in s_depths}
            split[e.card] = ({d: r[d] + inside[d] for d in s_depths}, {d: w[d] - inside[d] for d in s_depths})
            for d in s_depths:
                err_in[d] += inside[d].pow(2).sum().item()
                err_all[d] += (w[d] - r[d]).pow(2).sum().item()
        shares = {str(d): round(err_in[d] / err_all[d], 4) for d in s_depths}
        res["share of the written error inside Qwen's view"] = shares
        res["share of the dimensions inside Qwen's view"] = rank / D
        print(f"share of the written error inside Qwen's view ({rank} of {D} directions, {rank / D:.3f}), by depth: "
              + " ".join(f"{d}:{s:.3f}" for d, s in shares.items())
              + f"; overall {sum(err_in.values()) / sum(err_all.values()):.3f}", flush=True)
    pack.free(RQ)

    # phase 2: SmolLM2 reads, the newcomer lets go
    if args.sender == "S":
        RS = RW
    else:
        RW.model = RW.emb = None
        gc.collect()
        RS = Party("S", 0.5, dtype)
    hs_ = hooks(RS)
    tok_q = RQ   # only the tokenizer is needed from here on

    def s_kv(src_states, card):
        a = list(range(next(iter(src_states.values())).shape[0])) if clean else align(card, tok_q, RS)
        kv = []
        for m in mapsS["layers"]:
            x = F.layer_norm(src_states[m["depth"]][a].to(RS.device), (D,))
            y = x @ m["W"].to(RS.device) + m["b"].to(RS.device)
            kv.append((y[:, :mapsS["kd"]], y[:, mapsS["kd"]:]))
        return kv

    noisy = {}

    def noisy_q(c):
        """Qwen's own states plus Gaussian noise (fixed per card), read by SmolLM2 through the maps."""
        if c not in noisy:
            g = torch.Generator().manual_seed(args.seed * 1000 + [e.card for e in test].index(c))
            noisy[c] = {d: y + args.noise ** 0.5 * torch.randn(y.shape, generator=g) for d, y in keep[c][1].items()}
        return s_kv(noisy[c], c)

    res["noise"] = args.noise
    conds_s = {"text S": None, "Q via maps": lambda c: s_kv(keep[c][1], c), "written to S": lambda c: s_kv(keep[c][0], c),
               "noisy Q via maps": noisy_q,
               "error inside Qwen's view": lambda c: s_kv(split[c][0], c),     # Qwen's own states + that part only
               "error outside Qwen's view": lambda c: s_kv(split[c][1], c)}
    for name in [c for c in args.conds_s.split(",") if c]:
        score(RS, hs_, name, conds_s[name])
    res["done"] = True
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
