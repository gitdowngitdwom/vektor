"""SmolLM2 reads its three best passages together.

So far (threads.py --modes plan --width 1) it answers from each of its three best passages by itself, from each in two ways, and takes the answer that it is surest of. That is six answers for every step, and it never sees two passages side
by side: in 29% of the conversations that break, the first mistake is an answer from a wrong passage although the right one was among the three. Here all three stand in one row, the best first, and behind them the message. SmolLM2 answers
once, and can compare:

    <a passage>

    <a passage>

    <a passage>
    About: <the words that Qwen points at>        (and here it feels the sixteen signs)
    Answer:

Only SmolLM2 practises. Qwen stays as it is, and so does the search: in practice the three passages are those that SmolLM2 really finds with what Qwen really says, now and then without the right one, and then "nothing" is right. The English
sentence and the pointed words alone get the same practice behind the same passages.

    python3 -I three.py --out runs/three --gather      # what Qwen says in every turn of its practice, and what SmolLM2 finds with it (a quarter of an hour)
    python3 -I three.py --out runs/three --learn       # some three hours (a row is three times as long as in onelook.py)
    python3 -I threads.py --out runs/threads-three-names-and-signs --speaks runs/three --together --with-words --modes plan --width 1 --ways "names and signs"
"""
import argparse, gc, json, math, random, re, sys, time
from bisect import bisect
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import DONE, NAMES, WAYS, Asker, Knower, beside, filled
from reply import ASK, NOTHING, SHORT, SIGNS, Answerer
from want import DEPTHS


def says(A, some, plan):
    """What Qwen says in these turns, from one look each: with the answers so far in sight, or as in a plan, and then with the answers in their places."""
    got = A.looks([(x["q"], [f"#{j}" for j in range(1, len(x["known"]) + 1)] if p else x["known"]) for x, p in zip(some, plan)])
    return [{**g, **({k: filled(g[k], x["known"]) for k in ("names", "words")} if p else {})} for g, x, p in zip(got, some, plan)]


def ranked(K, weights, some, there, count, folders, many=6):
    """The best passages of each folder for these messages (names, words and signs), the best first."""
    out = []
    for c in range(0, len(some), 256):
        part = some[c:c + 256]
        look, seen = K.looks_for(NAMES, beside(NAMES, part)), count([x["words"] for x in part])
        for x, v, n, f in zip(part, look, seen, folders[c:c + 256]):
            fit = weights[0] * (there[f].float() @ v).numpy() + weights[1] * n[f]
            out.append(f[np.argsort(-fit, kind="stable")[:many]].tolist())
    return out


def gather(args, out):
    import torch
    from library import Counted
    run, t0, rng = Path(args.run), time.time(), random.Random(0)
    z, kept = torch.load(run / "chains.pt"), torch.load(run / "places.pt")
    about = SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    weights = json.loads((run / "results.json").read_text())["watched"]["one turn"][NAMES]["weights"]
    turns = [{"turn": n, "q": c["q"], "long": len(c["turns"]), **t} for n, (c, t) in enumerate((c, t) for c in z["practice"] for t in c["turns"])]
    old = torch.load(Path(args.first) / "thoughts.pt")["practice"]
    rest = turns + [x for x in turns for _ in range({3: 1, 4: 3}.get(x["long"], 0))]   # (those of longer chains come more often, as in onelook.py)
    if args.few:
        rest = rng.sample(rest, args.few)
    watch = [{"turn": n, "q": c["q"], **t} for n, (c, t) in enumerate((c, t) for c in z["watched"] for t in c["turns"])]
    A = Asker(about, torch.load(run / "asker.pt"))
    said = says(A, rest, [bool(x["known"]) and rng.random() < args.plan for x in rest])
    seen = says(A, watch, [True] * len(watch))
    print(f"{len(rest)} messages to learn from, {len(watch)} watched; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    del A
    gc.collect()
    for x, g in zip(rest, said):   # with the questions of its practice it points at the right words more often than with new ones: half of the time what it pointed at when it had seen each only once
        if rng.random() < 0.5:
            g["names"], g["words"] = old["names"][x["turn"]], old["words"][x["turn"]]
    K, those = Knower(about, torch.load(run / "knower.pt")), sorted({t for x in rest for t in (x["text"], *x["wrong"])})
    there = torch.zeros(len(z["texts"]), 384, dtype=torch.float16)
    there[those] = K.places([z["texts"][t] for t in those]).half()
    where = {t: i for i, t in enumerate(kept["at"])}
    best = {"rest": ranked(K, weights, said, there, Counted(z["texts"]), [np.array(sorted({x["text"], *x["wrong"]})) for x in rest]),
            "watch": [[kept["at"][i] for i in b] for b in ranked(K, weights, seen, kept["watched"], Counted([z["texts"][t] for t in kept["at"]]), [np.array(sorted({where[t] for t in (x["text"], *x["wrong"]) if t in where})) for x in watch])]}
    keep = {k: [{"turn": x["turn"], "known": x["known"], "names": g["names"], "words": g["words"], "wanted": g["wanted"].half(), "best": b, "gold": x["text"]} for x, g, b in zip(some, told, best[k])] for k, some, told in (("rest", rest, said), ("watch", watch, seen))}
    torch.save(keep, out / "found.pt")
    for k, some in keep.items():
        print(f"{k}: the right passage first in {np.mean([x['best'][0] == x['gold'] for x in some]):.1%}, among three in {np.mean([x['gold'] in x['best'][:3] for x in some]):.1%}", flush=True)
    print(f"{(time.time() - t0) / 60:.1f} minutes\ndone", flush=True)


def learn(args, out):
    import torch
    import torch.nn.functional as F
    from onelook import numbers_of
    from real import grade, norm
    from threads import several
    run, rng, t0 = Path(args.run), random.Random(0), time.time()
    z, found = torch.load(run / "chains.pt"), torch.load(out / "found.pt")
    texts, at = z["texts"], {k: [(c["q"], t) for c in z[side] for t in c["turns"]] for k, side in (("rest", "practice"), ("watch", "watched"))}
    B = Answerer(SimpleNamespace(who="S", ways=f"{SIGNS};{SHORT};{ASK}", into="20,22,24", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * 896)}]}, torch.load(Path(args.speaks) / "answerer.pt"))
    dev, B.grid, many = B.dev, 64, len(B.ways)
    wrote = torch.load(args.wrote)   # what Qwen wrote when it had seen each question only once
    for x in found["rest"]:
        _, t = at["rest"][x["turn"]]
        said = wrote.get(x["turn"], "")
        x |= {"a": t["a"], "ask": t["ask"], "wrote": t["ask"] if norm(said) in ("", DONE) else said}
    for x in found["watch"]:
        x |= {"a": at["watch"][x["turn"]][1]["a"], "ask": at["watch"][x["turn"]][1]["ask"]}
    rest, watch = found["rest"], found["watch"][::args.every]
    whole = numbers_of(SimpleNamespace(out=args.speaks, speaks=args.speaks, many_whole=args.many_whole), B, dev)
    size = torch.stack([x["wanted"] for x in rest]).float().std(0).to(dev)
    B.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    groups = [{"params": list(B.learned.values()), "lr": args.lr}, {"params": list(B.felt.values()), "lr": args.lr_ear}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(1, args.steps))))))
    long = {}

    def pieces(t):
        if t not in long:
            long[t] = len(B.cut(texts[t] if isinstance(t, int) else t))
        return long[t]

    def blurred(said, more):
        """With new questions Qwen points at exactly the right words less often than with those of its practice. So now and then a word is missing here, or one from the question too much."""
        if rng.random() >= args.blur:
            return said
        w, more = said.split(), [v for v in re.findall(r"[^\W_]{4,}", more) if v not in said]
        if len(w) > 1 and rng.random() < 0.6:
            w.pop(rng.randrange(len(w)))
        elif more:
            w.insert(rng.randrange(len(w) + 1), rng.choice(more))
        return " ".join(w)

    def shown(x):
        """The three passages that it gets to see: the best ones that it found, now and then without the right one; and now and then in another order."""
        b = [t for t in x["best"] if t != x["gold"]] if rng.random() < args.astray else list(x["best"])
        b = b[:3] if x["gold"] in b[:3] or x["gold"] not in b or rng.random() < 0.5 else [*b[:2], x["gold"]]
        return rng.sample(b, len(b)) if rng.random() < args.mixed else b

    def deal():
        """For one time through all turns, in hands of three; passages of similar length together, in chance order."""
        jobs = sorted((j for j in ((i, shown(rest[i])) for i in rng.sample(range(len(rest)), len(rest))) if sum(map(pieces, j[1])) <= args.longest), key=lambda j: sum(map(pieces, j[1])) // 24)
        hands = [jobs[c:c + args.turns] for c in range(0, len(jobs) - args.turns + 1, args.turns)]
        return rng.sample(hands, len(hands))
    shelf = sorted((sum(map(pieces, t)), i, t, a) for i, x in enumerate(whole) if len(x["wrong"]) > 2 for w in [rng.sample(x["wrong"], 3)]
                   for t, a in [(tuple(w), NOTHING) if rng.random() < args.astray else (tuple([x["text"], *w[:2]] if rng.random() < 0.6 else [w[0], x["text"], w[1]] if rng.random() < 0.6 else [*w[:2], x["text"]]), x["gold"])])

    def beside_(n):
        """A whole question with three passages of about so many pieces in all."""
        a = max(0, min(bisect(shelf, (n - 40,)), len(shelf) - 60))
        _, i, t, a = shelf[rng.randrange(a, min(len(shelf), max(a + 60, bisect(shelf, (n + 16,)))))]
        return {**whole[i], "numbers": whole[i]["numbers"].to(dev)}, t, a

    def look():
        """The watched turns as in a plan: how often its one answer from its three best passages is right, for every way of asking."""
        B.model.eval()
        if dev.type == "mps":
            torch.mps.empty_cache()
        jobs = [(way, {"q": x["ask"], "name": x["names"], "short": x["words"], "numbers": x["wanted"].float(), "beside": x["words"]}, tuple(texts[t] for t in x["best"][:3])) for way in B.ways for x in watch]
        got = [a[0][0] for a in several(B, jobs, 1)]
        right = np.array([float(grade(a, [x["a"]])[0]) for a, x in zip(got, watch * many)]).reshape(many, -1)
        silent = np.array([norm(a) in ("", NOTHING) for a in got]).reshape(many, -1)
        has = np.array([x["gold"] in x["best"][:3] for x in watch])
        return {w: {"right": float(right[k].mean()), "right, with the right passage among the three": float(right[k][has].mean()), "nothing, with it": float(silent[k][has].mean()), "nothing, without it": float(silent[k][~has].mean())} for k, w in enumerate(B.ways)}
    tell = lambda told: "; ".join(f"{w}: {v['right']:.1%} ({v['right, with the right passage among the three']:.1%} with the right one; nothing: {v['nothing, with it']:.0%}, {v['nothing, without it']:.0%})" for w, v in told.items())
    log = [{"step": 0, "watched": look()}]
    print(f"{len(rest)} turns and {len(whole)} whole questions to learn from, {args.steps} steps, {sum(v.numel() for g in groups for v in g['params']):,} numbers; {len(watch)} watched\n  before, answers right: {tell(log[0]['watched'])}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    mean, hands, left_out, t0 = {}, deal(), 0, time.time()

    def practise():
        """One step's reading and its way back. All that it makes lives only in here: when the memory does not suffice, nothing of it may stay."""
        nonlocal hands
        for _ in range(args.gather_steps):
            hands = hands or deal()
            hand, rows = hands.pop(), []
            n = max(sum(map(pieces, t)) for _, t in hand)
            B.model.train((n + 110) * (args.turns + args.whole) > args.plain)   # (there is no dropout in it; "train" means only that the steps are not kept but taken again on the way back)
            for i, t in hand:
                x, q = rest[i], at["rest"][rest[i]["turn"]][0]
                short, more = blurred(x["words"], " ".join([q, *x["known"]])), torch.randn(x["wanted"].shape, device=dev)
                rows.append(({"q": x["wrote"] if rng.random() < 0.5 else x["ask"], "name": blurred(x["names"], q), "short": short, "beside": short, "numbers": x["wanted"].float().to(dev) + args.noise * size * more}, tuple(texts[j] for j in t), x["a"] if x["gold"] in t else NOTHING))
            rows += [beside_(n) for _ in range(args.whole)]
            s, goal, _, k, _ = B.packed(rows, "practice")
            loss = F.nll_loss(s, goal, reduction="none")
            (loss.mean() / args.gather_steps).backward()
            B.put = None
            if dev.type == "mps":   # (long rows, large tables: what one hand has needed must not lie about when the next one comes)
                torch.mps.empty_cache()
            for w, v in zip(B.ways, (torch.zeros(many, device=dev).index_add_(0, k, loss.detach()) * many / len(loss)).tolist()):
                mean[w] = v if w not in mean else 0.99 * mean[w] + 0.01 * v
    for step in range(1, args.steps + 1):
        opt.zero_grad()
        short_of = False
        try:
            practise()
        except RuntimeError as e:
            if "out of memory" not in str(e) or left_out >= 40:
                raise
            short_of = True
        if short_of:   # this step is left out (only here, where the error and all that it holds is gone, can its memory be freed)
            left_out, B.put = left_out + 1, None
            opt.zero_grad()
            gc.collect()
            if dev.type == "mps":
                torch.mps.empty_cache()
            print(f"step {step}: too little memory, left out", flush=True)
            continue
        for g in groups:
            torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0:
            print(f"step {step} of {args.steps}: " + ", ".join(f"{w} {v:.3f}" for w, v in mean.items()) + f"; {(time.time() - t0) / step:.2f} s per step" + (f"; {torch.mps.current_allocated_memory() / 2**30:.2f} GB in use, {torch.mps.driver_allocated_memory() / 2**30:.2f} with the rest" if dev.type == "mps" else ""), flush=True)
        if step % args.look == 0 or step == args.steps:
            log.append({"step": step, "loss": dict(mean), "watched": look()})
            print(f"  after {step} steps, answers right: {tell(log[-1]['watched'])}", flush=True)
            torch.save({"lora": {n: v.detach().cpu() for n, v in B.learned.items()}, "signs": B.signs.state(), "felt": {n: v.detach().cpu() for n, v in B.felt.items()}, "ears": {}}, out / "answerer.pt")
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--gather", action="store_true")
    p.add_argument("--learn", action="store_true")
    p.add_argument("--run", default="runs/converse-3", help="the asker, the one that finds, and the questions (converse.py)")
    p.add_argument("--speaks", default="runs/one-look", help="the one that answers, as it is so far (onelook.py)")
    p.add_argument("--first", default="runs/converse", help="what Qwen pointed at after its first practice (converse.py --think)")
    p.add_argument("--wrote", default="runs/one-look/sentences.pt", help="and what it wrote then (onelook.py --write)")
    p.add_argument("--plan", type=float, default=0.7, help="so often a later turn comes as in a plan")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--turns", type=int, default=2, help="so many turns at once")
    p.add_argument("--longest", type=int, default=576, help="three passages of more pieces than this are left out of the practice")
    p.add_argument("--whole", type=int, default=1, help="and so many whole questions")
    p.add_argument("--gather-steps", type=int, default=4, help="so many times per step")
    p.add_argument("--plain", type=int, default=0, help="up to about so many pieces at once every step of its reading stays in memory; with more it takes the steps twice, which is slower, but fits")
    p.add_argument("--many-whole", type=int, default=5000, help="as many as in the run that --speaks comes from (its whole.pt)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-ear", type=float, default=2e-4)
    p.add_argument("--astray", type=float, default=0.2, help="so often the right passage is taken away")
    p.add_argument("--mixed", type=float, default=0.15, help="so often the three come in another order")
    p.add_argument("--blur", type=float, default=0.25, help="so often a word is missing or too much")
    p.add_argument("--noise", type=float, default=0.35, help="so much is added to the numbers of the signs by chance, in parts of how widely they spread")
    p.add_argument("--look", type=int, default=300)
    p.add_argument("--every", type=int, default=1, help="every so-manieth watched turn is looked at")
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("gather", "learn"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
