"""Stitch: SmolLM2 reads Qwen's working memory of a card, through maps fitted in closed form.

Both models read the same card as text (each after its own one-shot example and "Message:"). For each of
SmolLM2's 32 layers, a ridge regression maps Qwen's residual stream at one depth (normalized, layer norm
without weights) to SmolLM2's own keys and values in that layer (k_proj and v_proj outputs, before RoPE),
position by position: each of SmolLM2's card pieces is paired with the Qwen piece that holds its last
character. The depth for each layer is the one, among the five around the same relative depth, whose map
does best on validation cards. Fitted on training-word cards; no gradient, no training run.

Then SmolLM2 answers questions about held-out-word cards with its memory of the card replaced, in every layer,
by the mapped copy of Qwen's: forward hooks on k_proj and v_proj put the mapped keys and values at the card's
positions (RoPE turns them after, at those positions), and SmolLM2's own reading of the card is never used.
On pack.py's 64 held-out-word cards, every question in its own wording and in REWORDED's two:
  text S        SmolLM2 reads the card as text
  own S         SmolLM2's own keys and values put back through the hooks (must equal text S: checks the hooks)
  stitched      Qwen's memory of the card, mapped
  other card    Qwen's memory of the next card, mapped (cut or stretched to this card's length): the control

stitch-a (the prototype of this script, runs/stitch-a/prototype.py: 400 training-word fit cards): validation R2
0.774; text S 51.0% / 44.9%, stitched 17.8% / 15.9%, other card 0.4% / 0.2%. stitch-b (--fit-values drill, 1,000
fit cards): R2 0.773, stitched 15.6% / 14.5%. Numbers cross (40.9%; text 49.0%), words almost never (1.6%).

--sender and --receiver pick the pair (default Qwen to SmolLM2; S to S is the control for trained maps: SmolLM2's
own memory through maps trained the same way). --maps starts from an earlier maps.pt; --train-steps then trains
the maps on the receiver's answers (each training-word card read whole through them; clipped Adam, the maps
with the lowest held-out answer loss are kept, in maps-trained.pt) and scores those.

--positions sender gives the receiver one position per sender piece (each mapped from that piece's states)
instead of one per receiver piece, and fills them with plain " the" pieces whose keys and values are all
replaced: the receiver never sees the card's text, not even how its own pieces would split the words.

--fit-values drill fits on cards whose values come from open_hub.drill_words (no held-out word), so the maps see
far more pieces than the training words have; --test-values train scores cards of training words instead.

Writes <out>/maps.pt ({"kd": key width, "rel", "fit cards", "fit positions", "layers": [{"depth", "W" [896, 2kd],
"b" [2kd]}] per SmolLM2 layer}; bridge.py --stitch starts its bridge there), results.json and answers.jsonl.

    python3 -I stitch.py --out runs/stitch-a --cpu      (CPU float32, about 20 minutes)
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--fit-cards", type=int, default=400)
    p.add_argument("--val-cards", type=int, default=20)
    p.add_argument("--test-cards", type=int, default=64)
    p.add_argument("--rels", default="1e-3,1e-2,1e-1", help="ridge strengths to try (relative to the mean eigenvalue)")
    p.add_argument("--conds", default="text S,stitched,other card")
    p.add_argument("--fit-values", default="train", choices=["train", "drill"],
                   help="the fit cards' values: the training words, or open_hub.drill_words (every alphabetic piece of "
                        "both models, GeoNames cities, common words, xkcd colors and blends of them; no held-out word)")
    p.add_argument("--test-values", default="test", choices=["test", "train"],
                   help="the scored cards' values: held-out words, or training words (other cards than the fit's)")
    p.add_argument("--sender", default="Q", choices=["Q", "S", "L"], help="whose memory is read: Qwen, SmolLM2 or LFM2")
    p.add_argument("--receiver", default="S", choices=["Q", "S"], help="who reads it, through hooks on its keys and values")
    p.add_argument("--positions", default="receiver", choices=["receiver", "sender"],
                   help="receiver: one position per receiver piece of the card, aligned by characters through the text; "
                        "sender: one position per sender piece, and the receiver never sees the card's text")
    p.add_argument("--maps", help="start from this maps.pt (stitch.py's) instead of fitting")
    p.add_argument("--train-steps", type=int, default=0,
                   help="then train the maps (W and b of every layer) on SmolLM2's answers, each training-word card read "
                        "whole through them; the trained maps go to maps-trained.pt and are the ones scored")
    p.add_argument("--noise", type=float, default=0.0,
                   help="while training (--train-steps), add Gaussian noise of this variance per element to Qwen's "
                        "normalized states at each depth, then normalize again, so that the maps learn to read "
                        "imperfect states such as another model's writing; held-out losses and scores stay clean")
    p.add_argument("--lr", type=float, default=1e-4, help="Adam, the maps (--train-steps)")
    p.add_argument("--clip", type=float, default=1.0, help="clip the maps' gradient norm (--train-steps); 0: no clipping")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--cpu", action="store_true", help="run on the CPU in float32 (leaves the GPU to gpu_lock's queue)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    import torch
    if args.cpu:
        torch.backends.mps.is_available = lambda: False
        torch.cuda.is_available = lambda: False
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch.nn.functional as F
    import pack
    from hub import Party
    from open_hub import drill_words, eval_set, make_ex, vocab

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    torch.manual_seed(args.seed)
    vals = vocab()
    dtype = torch.float32 if args.cpu else torch.bfloat16
    # RQ: the sender (Qwen unless --sender), RS: the receiver (SmolLM2 unless --receiver); one model when they are the same
    RS = Party(args.receiver, 0.5, dtype)
    RQ = RS if args.sender == args.receiver else Party(args.sender, 0.5, dtype)
    print(f"sender {args.sender}, receiver {args.receiver}", flush=True)
    nQ, nS, D = len(RQ.model.model.layers), len(RS.model.model.layers), RQ.dim
    near = [round(l * nQ / nS) for l in range(nS)]
    cand = {l: sorted({max(0, min(nQ, near[l] + o)) for o in (-2, -1, 0, 1, 2)}) for l in range(nS)}
    depths = sorted(set(sum(cand.values(), [])))
    kd = RS.model.model.layers[0].self_attn.k_proj.out_features
    if args.fit_values == "drill":
        pool = drill_words([RQ, RS])
        fit_vals = {"city": [w.capitalize() for w in pool], "color": pool, "word": pool, "number": vals["train"]["number"]}
        print(f"fit values: {len(pool)} drill strings", flush=True)
    else:
        fit_vals = vals["train"]
    hook_state = {"cap": None, "rows": None, "at": None}

    def make(l, w):
        def hook(mod, inp, o):
            if hook_state["cap"] is not None:
                hook_state["cap"][(l, w)] = o.detach()
            if hook_state["rows"] is not None:
                o = o.clone()
                for b, kv in enumerate(hook_state["rows"]):
                    if kv is not None:
                        o[b, hook_state["at"]:hook_state["at"] + kv[l][w].shape[0]] = kv[l][w].to(o.dtype)
            return o
        return hook
    for l, layer in enumerate(RS.model.model.layers):
        layer.self_attn.k_proj.register_forward_hook(make(l, 0))
        layer.self_attn.v_proj.register_forward_hook(make(l, 1))

    def align(card):
        """For each of SmolLM2's card pieces, the index of Qwen's card piece that holds its last character."""
        t = " " + card
        oq, os_ = [R.tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"] for R in (RQ, RS)]
        assert len(oq) == len(RQ.ids(t)) and len(os_) == len(RS.ids(t))
        owner = {c: j for j, (s, e) in enumerate(oq) for c in range(s, e)}
        return [owner[e - 1] for s, e in os_]

    def align_rev(card):
        """For each of the sender's card pieces, the index of the receiver's card piece that holds its last character."""
        t = " " + card
        oq, os_ = [R.tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"] for R in (RQ, RS)]
        owner = {c: j for j, (s, e) in enumerate(os_) for c in range(s, e)}
        return [owner[e - 1] for s, e in oq]

    def src_rows(card):
        """The sender's pieces that feed the receiver's card positions, in order."""
        return align(card) if args.positions == "receiver" else list(range(len(RQ.ids(" " + card))))

    def tgt_rows(card):
        """The receiver's own pieces whose keys and values a fit pairs with those rows."""
        return list(range(len(RS.ids(" " + card)))) if args.positions == "receiver" else align_rev(card)

    def recv_card(card):
        """What fills the receiver's card positions when its keys and values come from the sender: the card itself
        (receiver positions), or as many plain " the" pieces as the sender has (sender positions: only the count
        shows, since every key and value there is replaced, and nothing else of a position reaches the others)."""
        if args.positions == "receiver":
            return card
        n = len(RQ.ids(" " + card))
        f = "the" + " the" * (n - 1)
        assert len(RS.ids(" " + f)) == n
        return f

    @torch.no_grad()
    def qwen_states(card):
        hs = RQ.model.model(inputs_embeds=RQ.embed(RQ.demo_pre_ids + RQ.ids(" " + card))[None], use_cache=False,
                            output_hidden_states=True).hidden_states
        P = len(RQ.demo_pre_ids)
        return {dq: F.layer_norm(hs[dq][0, P:].float(), (D,)) for dq in depths}

    @torch.no_grad()
    def s_kv(card):
        hook_state["cap"] = {}
        RS.model.model(inputs_embeds=RS.embed(RS.demo_pre_ids + RS.ids(" " + card))[None], use_cache=False)
        cap, hook_state["cap"] = hook_state["cap"], None
        P = len(RS.demo_pre_ids)
        return [torch.cat([cap[(l, 0)][0, P:], cap[(l, 1)][0, P:]], 1).float() for l in range(nS)]

    if args.maps:   # the maps of an earlier fit
        saved = torch.load(args.maps)
        choice = {l: m["depth"] for l, m in enumerate(saved["layers"])}
        maps = {(l, m["depth"]): (m["W"], m["b"]) for l, m in enumerate(saved["layers"])}
        rel, report, n, t0 = saved["rel"], {"from": str(args.maps)}, saved["fit positions"], time.time()
    else:
        # the fit's sums, in float64
        f64 = dict(dtype=torch.float64)
        XtX = {dq: torch.zeros(D, D, **f64) for dq in depths}
        Sx = {dq: torch.zeros(D, **f64) for dq in depths}
        XtY = {(l, dq): torch.zeros(D, 2 * kd, **f64) for l in range(nS) for dq in cand[l]}
        Sy = [torch.zeros(2 * kd, **f64) for _ in range(nS)]
        n, t0 = 0, time.time()
        rng = random.Random(args.seed + 1)
        for i in range(args.fit_cards):
            card = make_ex(rng, fit_vals, 2, 0.0).card
            a, t = src_rows(card), tgt_rows(card)
            X = {dq: x[a].cpu().double() for dq, x in qwen_states(card).items()}
            Y = [y[t].cpu().double() for y in s_kv(card)]
            for dq, x in X.items():
                XtX[dq] += x.T @ x
                Sx[dq] += x.sum(0)
            for l in range(nS):
                Sy[l] += Y[l].sum(0)
                for dq in cand[l]:
                    XtY[(l, dq)] += X[dq].T @ Y[l]
            n += len(a)
            if (i + 1) % 100 == 0:
                print(f"fit card {i + 1}: {n} positions, {time.time() - t0:.0f} s", flush=True)

        def fit(rel):
            maps = {}
            for l in range(nS):
                my = Sy[l] / n
                for dq in cand[l]:
                    mx = Sx[dq] / n
                    C = XtX[dq] - n * torch.outer(mx, mx)
                    W = torch.linalg.solve(C + rel * C.trace() / D * torch.eye(D, **f64), XtY[(l, dq)] - n * torch.outer(mx, my))
                    maps[(l, dq)] = (W.float(), (my - mx @ W).float())
            return maps

        vrng = random.Random(args.seed + 2)
        val = []
        for _ in range(args.val_cards):
            card = make_ex(vrng, vals["train"], 2, 0.0).card
            a, t = src_rows(card), tgt_rows(card)
            val.append(({dq: x[a].cpu() for dq, x in qwen_states(card).items()}, [y[t].cpu() for y in s_kv(card)]))
        best, report = None, {}
        for rel in [float(r) for r in args.rels.split(",")]:
            maps, choice, r2 = fit(rel), {}, []
            for l in range(nS):
                sst = sum(((y[l] - Sy[l].float() / n) ** 2).sum().item() for _, y in val)
                score = {dq: 1 - sum(((x[dq] @ maps[(l, dq)][0] + maps[(l, dq)][1] - y[l]) ** 2).sum().item()
                                     for x, y in val) / sst for dq in cand[l]}
                choice[l] = max(score, key=score.get)
                r2.append(score[choice[l]])
            report[str(rel)] = {"mean R2": sum(r2) / nS, "R2 by layer": [round(r, 3) for r in r2],
                                "depth": [choice[l] for l in range(nS)]}
            print(f"ridge {rel}: validation R2 of keys and values, mean {sum(r2) / nS:.3f}; by layer "
                  + " ".join(f"{r:.2f}" for r in r2), flush=True)
            if best is None or sum(r2) / nS > report[str(best[0])]["mean R2"]:
                best = (rel, maps, choice)
        rel, maps, choice = best
        print(f"ridge {rel}; Qwen depth for each SmolLM2 layer: {[choice[l] for l in range(nS)]}", flush=True)
        torch.save({"kd": kd, "rel": rel, "fit cards": args.fit_cards, "fit positions": n,
                    "layers": [{"depth": choice[l], "W": maps[(l, choice[l])][0], "b": maps[(l, choice[l])][1]}
                               for l in range(nS)]}, out / "maps.pt")

    test = eval_set(vals[args.test_values], 300, 2, 10_000)
    test, watch = test[:args.test_cards], test[args.test_cards:args.test_cards + 16]   # watch: never scored
    if args.train_steps:
        from bridge import answer_ce
        from cram import WORDINGS, card_questions
        from run import POST
        dev = RS.device
        Wp = torch.nn.ParameterList([torch.nn.Parameter(maps[(l, choice[l])][0].clone().to(dev)) for l in range(nS)])
        bp = torch.nn.ParameterList([torch.nn.Parameter(maps[(l, choice[l])][1].clone().to(dev)) for l in range(nS)])
        opt = torch.optim.Adam(list(Wp) + list(bp), lr=args.lr)
        warm = min(50, args.train_steps)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / warm) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(st, args.train_steps) / args.train_steps))))

        def through_maps(card):
            a, x = src_rows(card), qwen_states(card)
            if args.noise and torch.is_grad_enabled():   # training steps only: watch_loss runs without gradients
                x = {d: F.layer_norm(v + args.noise ** 0.5 * torch.randn_like(v), (D,)) for d, v in x.items()}
            kv = []
            for l in range(nS):
                y = x[choice[l]][a] @ Wp[l] + bp[l]
                kv.append((y[:, :kd], y[:, kd:]))
            return kv

        def batch_loss(rows):
            """rows: (card, [(question ids, answer ids)]) -> SmolLM2's answer loss, each card read through the maps."""
            hook_state["rows"], hook_state["at"] = [through_maps(c) for c, _ in rows], len(RS.demo_pre_ids)
            emb, mask, pos, starts = pack.batch(RS, [(recv_card(c), [q + a_ for q, a_ in bl]) for c, bl in rows], None, "card")
            h = pack.hidden(RS, emb, mask, pos)
            hook_state["rows"] = None
            return answer_ce(RS, h, starts, [bl for _, bl in rows])


        def watch_loss():
            rows = [(e.card, [(RS.ids(POST.format(q=q)), RS.ids(" " + a_) + [RS.eos]) for q, a_, _, _ in card_questions(e)])
                    for e in watch]
            with torch.no_grad():
                got = sum(batch_loss(rows[m:m + 4]).item() * len(rows[m:m + 4]) for m in range(0, len(rows), 4)) / len(rows)
            pack.free(RS)
            return got

        log = open(out / "log.jsonl", "a")
        show = lambda row: print(" ".join(f"{a_} {b_:.3f}" if isinstance(b_, float) else f"{a_} {b_}" for a_, b_ in row.items()),
                                 flush=True)
        row = {"step": 0, "held-out answer loss, stitched": watch_loss()}
        # (loss, step, maps): the maps with the lowest held-out loss, the starting maps included (until 21 Dec 2026
        # the starting maps were not stored here, so a run in which no step beat the start kept and saved its last
        # maps while reporting step 0: stitch-dn4)
        best = (row["held-out answer loss, stitched"], 0,
                ([w.detach().float().cpu().clone() for w in Wp], [b.detach().float().cpu().clone() for b in bp]))
        show(row)
        log.write(json.dumps(row) + "\n")
        trng, t1, seen = random.Random(args.seed + 3), time.time(), []
        for step in range(1, args.train_steps + 1):
            rows = []
            for _ in range(args.batch):
                ex = make_ex(trng, vals["train"], 2, 0.0)
                rows.append((ex.card, [(RS.ids(POST.format(q=trng.choice(WORDINGS[kind]).format(n=nm))),
                                        RS.ids(" " + a_) + [RS.eos]) for _, a_, kind, nm in card_questions(ex)]))
            opt.zero_grad()
            total = 0.0
            for m in range(0, len(rows), args.micro):
                part = rows[m:m + args.micro]
                loss = batch_loss(part) * len(part) / len(rows)
                loss.backward()
                total += loss.item()
            if args.clip > 0:
                row_norm = torch.nn.utils.clip_grad_norm_(list(Wp) + list(bp), args.clip).item()
            opt.step()
            sched.step()
            seen.append(total)
            if step % 25 == 0 or step == args.train_steps:
                row = {"step": step, "answer loss, stitched": sum(seen) / len(seen), "s_per_step": (time.time() - t1) / step}
                if args.clip > 0:
                    row["gradient norm"] = row_norm
                if step % args.eval_every == 0 or step == args.train_steps:
                    row["held-out answer loss, stitched"] = watch_loss()
                    if row["held-out answer loss, stitched"] < best[0]:
                        best = (row["held-out answer loss, stitched"], step,
                                ([w.detach().float().cpu().clone() for w in Wp], [b.detach().float().cpu().clone() for b in bp]))
                show(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                seen = []
                pack.free(RS)
        maps = {(l, choice[l]): (best[2][0][l], best[2][1][l]) for l in range(nS)}   # the best held-out maps, not necessarily the last
        print(f"kept the maps of step {best[1]} (held-out answer loss {best[0]:.3f})", flush=True)
        trained_best = best[1]
        torch.save({"kd": kd, "rel": rel, "fit positions": n, "trained steps": args.train_steps, "kept step": best[1],
                    "layers": [{"depth": choice[l], "W": maps[(l, choice[l])][0], "b": maps[(l, choice[l])][1]}
                               for l in range(nS)]}, out / "maps-trained.pt")
        hook_state["rows"] = None
    cache = {}

    def mapped(card):
        if card not in cache:
            a, x = src_rows(card), qwen_states(card)
            kv = []
            for l in range(nS):
                W, b = maps[(l, choice[l])]
                y = x[choice[l]][a] @ W.to(x[choice[l]].device) + b.to(x[choice[l]].device)
                kv.append((y[:, :kd], y[:, kd:]))
            cache[card] = kv
        return cache[card]

    def own(card):
        assert args.positions == "receiver", "own S needs the receiver's own positions"
        return [(t[:, :kd], t[:, kd:]) for t in s_kv(card)]

    def other(card):
        i = [e.card for e in test].index(card)
        kv, m = mapped(test[(i + 1) % len(test)].card), len(RS.ids(" " + recv_card(card)))
        fit_len = lambda t: t[:m] if t.shape[0] >= m else torch.cat([t, t[-1:].expand(m - t.shape[0], -1)])
        return [(fit_len(k_), fit_len(v_)) for k_, v_ in kv]

    def build_with(src):
        def build(rows):
            hook_state["rows"] = None
            kvs = [src(key[0].card) for key, _ in rows] if src else None
            hook_state["rows"], hook_state["at"] = kvs, len(RS.demo_pre_ids)
            return pack.batch(RS, [(key[0].card if src is None else recv_card(key[0].card), blocks)
                                   for key, blocks in rows], None, "card")
        return build

    conds = {f"text {args.receiver}": None, f"own {args.receiver}": own, "stitched": mapped, "other card": other}
    res = {"fit cards": args.fit_cards, "fit positions": n, "ridge": rel, "validation": report,
           "trained steps": args.train_steps}
    if args.train_steps:
        res["kept step"] = trained_best
    sink = open(out / "answers.jsonl", "w")
    for name in args.conds.split(","):
        with torch.no_grad():
            acc = pack.score(RS, test, build_with(conds[name]), name, 0, sink)
        hook_state["rows"] = None
        res[f"{name}, original"], res[f"{name}, reworded"] = acc
        print(f"  {name}: original {acc[0]:.3f}, reworded {acc[1]:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))
    res["done"] = True
    (out / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
