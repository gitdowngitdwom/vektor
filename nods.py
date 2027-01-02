"""SmolLM2 says "this, and it stands here", and Qwen nods or shakes its head.

With a finger (fingers.py) Qwen looks at the place where SmolLM2 is surest, and then writes an answer of its own, piece by piece. For a big model that is slow: every piece is one more pass through all of its layers. But SmolLM2 has an answer already, mostly
several. So Qwen could do without writing: it looks at the place with SmolLM2's answer behind its own question, once, and what comes out is how likely it would have said the same. That is a nod. How sure SmolLM2 was and how clearly Qwen nods decide
together (learned on nine tenths of the 180 watched questions, tried on the rest, as in skim.py). Nothing practises for this.

    python3 -I nods.py runs/ten-knows --reads runs/ten-reads --out runs/nods        # some five minutes; inside whole plans: threads.py --nods
"""
import argparse, gc, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def nod(C, jobs, way):
    """jobs: [(question and so on, what it sees, somebody else's answer)]. For each of them: how clearly there is something to say at all, the logarithm of how likely Qwen would have begun like this, and of all of it, per piece. One pass, side by side."""
    import torch
    from reply import NOTHING
    from room import share_heads
    share_heads()
    none, out, rows = C.enc(f" {NOTHING}")[0], [None] * len(jobs), []
    for x, text, a in jobs:
        front, said = C.cut(text) + C.said(way, x, "test"), C.enc(f" {a}") + [C.eos]
        rows.append((front, said))
    C.pieces = getattr(C, "pieces", 0) + sum(len(f) + len(s) - 1 for f, s in rows)
    order, many = sorted(range(len(jobs)), key=lambda i: len(rows[i][0]) + len(rows[i][1])), 8 if C.dev.type == "mps" and C.model.config.hidden_size > 1000 else 24   # (this Mac has no room for so many rows of a bigger Qwen at once)
    if C.dev.type == "mps":
        torch.mps.empty_cache()
    with torch.no_grad():
        for c in range(0, len(order), many):
            some = order[c:c + many]
            some = some + [some[-1]] * (2 ** math.ceil(math.log2(len(some))) - len(some))
            w = max(len(rows[i][0]) + len(rows[i][1]) - 1 for i in some)
            w += -w % 32
            ids = torch.tensor([[C.eos] * (w - len(f) - len(s) + 1) + f + s[:-1] for f, s in (rows[i] for i in some)], device=C.dev)
            on = torch.tensor([[0] * (w - len(f) - len(s) + 1) + [1] * (len(f) + len(s) - 1) for f, s in (rows[i] for i in some)], device=C.dev)
            h = C.model.model(input_ids=ids, attention_mask=on, position_ids=(on.cumsum(1) - 1).clamp(min=0), use_cache=False).last_hidden_state
            at = [(r, w - len(rows[i][1]) + j, k) for r, i in enumerate(some) for j, k in enumerate(rows[i][1])]
            r, j, k = (torch.tensor(v, device=C.dev) for v in zip(*at))
            share = C.model.lm_head(h[r, j]).float().log_softmax(-1)
            v, silent, n = share.gather(1, k[:, None])[:, 0].tolist(), share[:, none].exp().tolist(), 0
            for i in some:
                m = len(rows[i][1])
                out[i] = float(np.clip(np.log(max(1 - silent[n], 1e-9) / max(silent[n], 1e-9)), -8, 8)), max(v[n], -8.0), max(sum(v[n:n + m]) / m, -5.0)
                n += m
            if C.dev.type == "mps":
                torch.mps.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("says", help="what SmolLM2 offers from its ten best passages (jobs/skim-mac.sh)")
    p.add_argument("--reads", default="runs/ten-reads", help="what Qwen offers when it reads (to compare)")
    p.add_argument("--nods", default="runs/alone", help="a run of alone.py: the Qwen that nods")
    p.add_argument("--run", default="runs/converse-3")
    p.add_argument("--first", default="5,10", help="so many passages are skimmed")
    p.add_argument("--most", type=int, default=6, help="so many of SmolLM2's answers are looked at, the surest ones")
    p.add_argument("--around", type=int, default=2, help="so many sentences around each of them (0: the whole passage)")
    p.add_argument("--out", required=True)
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from alone import lone, practised
    from converse import NAMES, WAYS, Asker, beside, filled
    from quote import around
    from real import norm
    from skim import Tried, empty
    out, run = Path(args.out), Path(args.run)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    offers = lambda r: [json.loads(x) for x in (Path(r) / "offers-names-and-signs.jsonl").read_text().splitlines()][:args.few or None]
    rows, reads, z, kept = offers(args.says), offers(args.reads), torch.load(run / "chains.pt"), torch.load(run / "places.pt")
    texts, turns, T = [z["texts"][t] for t in kept["at"]], [(c, t) for c in z["watched"] for t in c["turns"]][:len(rows)], Tried([r["q"] for r in rows])
    assert all(r["q"] == c["q"] and r["known"] == t["known"] for r, (c, t) in zip(rows, turns))
    A = Asker(SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)}), torch.load(run / "asker.pt"))
    about = [filled(g["words"], t["known"]) for g, (_, t) in zip(beside(NAMES, A.looks([(c["q"], [f"#{j}" for j in range(1, len(t["known"]) + 1)]) for c, t in turns]), True), turns)]
    del A
    gc.collect()
    C, way = lone(args.nods, args.cpu), practised(args.nods)
    order = [list(dict.fromkeys(p for p, *_ in r["offers"])) for r in rows]
    base = T.takes([[tuple(x) for x in r["offers"] if x[0] in o[:3]] for r, o in zip(reads, order)])
    print(f"Qwen reads the first three passages itself: {base.mean():.1%}", flush=True)
    res = {}
    for n in map(int, args.first.split(",")):
        t0 = time.time()
        mine = [[tuple(x) for x in r["offers"] if x[0] in o[:n]] for r, o in zip(rows, order)]
        sure, some, jobs = T.chances(mine), [], []
        for i, (r, c, (ch, t)) in enumerate(zip(mine, sure, turns)):   # its surest answers, each only once, from where it is surest of it
            best = []
            for x, (u, a, f, g) in sorted(zip(c, r), key=lambda v: -v[0]):
                if not empty(a) and norm(a) not in [norm(b[1]) for b in best] and len(best) < args.most:
                    best.append((u, a, f, g, x))
            some.append(best)
            jobs += [({"name": "", "q": "", "short": about[i], "whole": ch["q"], "known": t["known"], "of": len(ch["turns"])}, around(texts[u], [a], args.around) if args.around else texts[u], a) for u, a, *_ in best]
        alone = T.takes(mine, sure)
        heard, pieces = iter(nod(C, jobs, way)), sum(len(C.cut(t)) + len(C.said(way, x, "test")) + len(C.enc(f" {a}")) for x, t, a in jobs) / len(rows)
        with_ = [[(u, a, [*f, *next(heard), math.log(x / (1 - x))], g) for u, a, f, g, x in b] for b in some]
        for most in [m for m in (1, 2, 3, 4, 6) if m <= args.most]:
            few = [b[:most] for b in with_]
            right, only = T.takes(few), T.takes([[(u, a, f[5:8], g) for u, a, f, g in b] for b in few])
            any_ = np.mean([max([g for *_, g in b], default=0) for b in few])
            res[f"{n} skimmed, {most} answers"] = {"nods": float(right.mean()), "only the nod counts": float(only.mean()), "one of them is right": float(any_), "each": right.tolist()}
            print(f"  of {n} passages, its {most} surest answers: one of them is right in {any_:.1%}; with Qwen's nod {right.mean():.1%} {T.spread(right - base)}, the nod alone {only.mean():.1%}", flush=True)
        res[f"{n} skimmed"] = {"SmolLM2 by itself": float(alone.mean()), "pieces for all of them": pieces}
        print(f"of {n} passages: SmolLM2 by itself {alone.mean():.1%}; {pieces:.0f} pieces for {args.most} answers; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
