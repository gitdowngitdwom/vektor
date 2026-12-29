"""Everything from one look, and both practise conversations.

In converse.py a turn in signs takes two looks of two Qwens: one points at names and makes the signs for the search, the other, from together.py, makes those for the answer. The asker that has practised on (converse.py --ask --start
--teach) does it all from one look, by imitation. Here it goes on together with the one that answers: what was wrong with SmolLM2's answer goes back through SmolLM2 and through the signs into Qwen. In every step

  turns of conversations      Qwen has the question and what is known so far. From one and the same look come the names and words in front of SmolLM2 (as it points at them now, mistakes included) and the sixteen signs. SmolLM2 answers
                              behind the right passage, or behind a wrong one of the same folder, and then "nothing" is right. The passages of the other turns of the same question are the hardest to tell apart; they are among the wrong ones
  "nothing"                   now and then the last answer so far is "nothing", as in real conversations: then the same question is due once more
  Qwen's own practice         goes on beside it: the sentence, the pointing, whether it is done, the place of the passage, the signs for the search
  whole questions             from together.py, with the signs that its Qwen made for them: SmolLM2 should not forget what it can do

The pointed words and the question in English get the same practice behind the same passages.

    python3 -I onelook.py --out runs/one-look --run runs/converse-2 --speaks runs/together-three
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import DONE, WAYS, Asker
from reply import ASK, NOTHING, SHORT, SIGNS, Answerer
from want import DEPTHS


def numbers_of(args, B, dev):
    """Whole questions of two steps and of one, with the 64 numbers that the Qwen of together.py has for them."""
    import torch
    from together import Thinker
    f, z = Path(args.out) / "whole.pt", torch.load(Path(args.speaks) / "questions.pt", weights_only=False)
    some = [x for x in z["practice"] if "whole" not in x and not x["watched"]]
    some = random.Random(6).sample(some, min(len(some), args.many_whole))
    if f.exists():
        got = torch.load(f)
    else:
        T = Thinker(dev, 16, torch.load(Path(args.speaks) / "thinker.pt"))
        with torch.no_grad():
            got = B.signs.numbers(T.all(T.rows(some, z["texts"]), 16).float().to(dev)).flatten(1).cpu()
        torch.save(got, f)
    return [{"q": x["q"], "name": x["name"], "short": x["short"], "numbers": v, "text": z["texts"][x["end"]], "gold": x["gold"][0], "wrong": [z["texts"][t] for t in x["wrong"]]} for x, v in zip(some, got)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/converse-2", help="the asker that says everything from one look, and its goals (converse.py --ask --teach)")
    p.add_argument("--speaks", default="runs/together-three", help="the one that answers (together.py)")
    p.add_argument("--rounds", type=float, default=1.0, help="so many times through all turns")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--turns", type=int, default=6, help="so many turns at once")
    p.add_argument("--whole", type=int, default=2, help="and so many whole questions")
    p.add_argument("--gather-steps", type=int, default=2, help="so many times per step")
    p.add_argument("--many-whole", type=int, default=8000)
    p.add_argument("--further", type=float, default=0.33, help="this share of the further chains is among the turns, too (0: none)")
    p.add_argument("--lr", type=float, default=1e-4, help="for the one who asks")
    p.add_argument("--lr-answer", type=float, default=1e-4, help="for the one who answers")
    p.add_argument("--lr-ear", type=float, default=2e-4)
    p.add_argument("--astray", type=float, default=0.35, help="so often the passage is a wrong one")
    p.add_argument("--nothing", type=float, default=0.2, help="so often the last answer so far is nothing")
    p.add_argument("--own", type=float, default=0.5, help="how much Qwen's own practice counts")
    p.add_argument("--point", type=float, default=3.0, help="and in it the pointing")
    p.add_argument("--near", type=float, default=0.1)
    p.add_argument("--blur", type=float, default=0.35, help="so often a word of the names, and of the pointed words, is missing or too much")
    p.add_argument("--noise", type=float, default=0.35, help="so much is added to the numbers of the signs by chance, in parts of how widely they spread")
    p.add_argument("--first", default="runs/converse", help="the asker's first practice (converse.py --think)")
    p.add_argument("--look", type=int, default=300)
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    import torch.nn.functional as F
    from real import norm
    out, run, speaks, rng, t0 = Path(args.out), Path(args.run), Path(args.speaks), random.Random(0), time.time()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"learn": vars(args)}, indent=1))
    z, state = torch.load(run / "chains.pt"), torch.load(speaks / "answerer.pt")
    A = Asker(SimpleNamespace(rank=16, cpu=args.cpu), torch.load(run / "asker.pt"))
    B = Answerer(SimpleNamespace(who="S", ways=f"{SIGNS};{SHORT};{ASK}", into="20,22,24", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * A.size)}]}, state)
    dev, texts, T = A.dev, z["texts"], torch.load(run / "first.pt").float().to(A.dev)

    def blurred(said, x):
        """With questions that it has practised on it points at exactly the right names in 79%, with new ones in 42%. So now and then a word is missing here, or one from the question too much."""
        if rng.random() >= args.blur:
            return said
        w, more = said.split(), [v for v in re.findall(r"[^\W_]{4,}", " ".join([x["q"], *x["known"]])) if v not in said]
        if len(w) > 1 and rng.random() < 0.6:
            w.pop(rng.randrange(len(w)))
        elif more:
            w.insert(rng.randrange(len(w) + 1), rng.choice(more))
        return " ".join(w)
    got, told = torch.load(run / "goals.pt"), {}
    for side, chains in (("rest", z["practice"]), ("watch", z["watched"])):   # what a question of a turn should bring to mind does not depend on what stands around it
        for t, w, s in zip((t for c in chains for t in c["turns"]), got[side, "wanted"], got[side, "sought"]):
            told[t["ask"]] = {"wanted": w, "sought": s}

    def turns(chains):
        """The turns of the chains, with the goals of both kinds of signs where there are some, their passages, the wrong ones of the same folder, and those of the other turns, as far as the answer does not stand there."""
        some, passage = [], lambda t: texts[t["text"]] if t["text"] >= 0 else t["passage"]
        for c in chains:
            for t in c["turns"]:
                mine, a = passage(t), norm(t["a"])
                some.append({"q": c["q"], **t, "passage": mine, "long": len(c["turns"]), "hard": [p for p in map(passage, c["turns"]) if p != mine and a not in norm(p)], "wrong": [texts[i] for i in t["wrong"]], **told.get(t["ask"], {})})
        return some
    more = [c for f, share in (("composed.pt", 1.0), ("further.pt", args.further)) if (run / f).exists() and share for c in torch.load(run / f)[::round(1 / share)]]   # (chains.py; converse.py --further)
    rest, watch = turns(z["practice"]), turns(z["watched"])
    old = torch.load(Path(args.first) / "thoughts.pt")["practice"]   # what the asker pointed at when it had seen every one of these questions only once: more like what it does with new ones
    for x, names, words in zip(rest, old["names"], old["words"]):
        x["once"] = names, words
    rest += [x for x in rest for _ in range({3: 1, 4: 3}.get(x["long"], 0))] + turns(more)
    last = [{"q": c["q"], "known": c["known"], "ask": DONE, "text": -1, "words": [], "names": []} for c in [*z["practice"], *more]]
    whole = numbers_of(args, B, dev)
    if args.few:
        rest, watch, whole, last = rng.sample(rest, args.few), watch[:args.few], whole[:args.few], rng.sample(last, args.few)
    both, size = {"sought": got["rest", "sought"].std(0).to(dev)}, got["rest", "wanted"].std(0).to(dev)
    usual = got["rest", "wanted"]
    now = torch.cat([torch.stack([x["wanted"] if "wanted" in x else usual[rng.randrange(len(usual))] for x in rest]), torch.stack([x["numbers"] for x in whole])]).to(dev)   # what stood in front of the signs when each was last asked: from these their kinds are drawn
    for model in (A.model, B.model):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    heads = [A.x[k] for k in A.x if k not in ("usual", "wide", "wanted", "wanted always", "sought", "sought always")]
    signs = [A.x[k] for k in ("wanted", "wanted always", "sought", "sought always")]
    for k in ("usual", "wide"):
        A.x[k].requires_grad_(False)
    groups = [{"params": list(A.learned.values()), "lr": args.lr}, {"params": heads, "lr": args.lr}, {"params": signs, "lr": 2e-5}, {"params": list(B.learned.values()), "lr": args.lr_answer}, {"params": list(B.felt.values()), "lr": args.lr_ear}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    per = args.turns * args.gather_steps
    steps = args.steps or int(args.rounds * len(rest)) // per
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    none, many = B.enc(f" {NOTHING}")[0], len(B.ways)
    pick = random.Random(5)
    lost = [pick.choice(x["hard"] or x["wrong"]) for x in watch]   # for the watched turns: one of the wrong passages, a hard one if there is any

    def look():
        """The watched turns, everything as Qwen says it now. Behind the right passage: is every piece of the answer the likeliest one? And how often "nothing" is, there and behind a wrong one."""
        A.model.eval(), B.model.eval()
        seen = A.looks([(x["q"], x["known"]) for x in watch])
        some = [{"q": x["ask"], "name": g["names"], "short": g["words"], "numbers": g["wanted"]} for x, g in zip(watch, seen)]
        right, silent, order = np.zeros((len(watch), many)), np.zeros((2, len(watch), many)), sorted(range(len(watch)), key=lambda i: len(watch[i]["passage"]))
        with torch.no_grad():
            for astray in (0, 1):
                for c in range(0, len(order), 8):
                    part = order[c:c + 8]
                    s, goal, i, k, _ = B.packed([(some[j], lost[j] if astray else watch[j]["passage"], watch[j]["a"]) for j in part], "practice")
                    first = torch.ones(len(i), dtype=torch.bool, device=dev)
                    first[1:] = (i[1:] != i[:-1]) | (k[1:] != k[:-1])
                    silent[astray, part] = s[first, none].exp().view(len(part), many).cpu().numpy() > 0.5
                    if not astray:
                        right[part] = torch.zeros(len(part), many, device=dev).index_put_((i, k), (s.argmax(1) != goal).float(), accumulate=True).cpu().numpy() == 0
                if dev.type == "mps":
                    torch.mps.empty_cache()
        told = {w: {"word for word": float(right[:, k].mean()), "nothing, behind the right passage": float(silent[0, :, k].mean()), "behind a wrong one": float(silent[1, :, k].mean())} for k, w in enumerate(B.ways)}
        told["Qwen"] = {f"exactly the right {k}": float(np.mean([set(g[k].lower().split()) == set(x[k]) for g, x in zip(seen, watch)])) for k in ("names", "words")}
        return told
    tell = lambda told: "; ".join(f"{w}: {v['word for word']:.1%} (nothing: {v['nothing, behind the right passage']:.0%}, {v['behind a wrong one']:.0%})" for w, v in told.items() if w in B.ways) + "; Qwen: " + ", ".join(f"{k} {v:.1%}" for k, v in told["Qwen"].items())

    def keep():
        torch.save({"lora": {n: v.detach().cpu() for n, v in B.learned.items()}, "signs": B.signs.state(), "felt": {n: v.detach().cpu() for n, v in B.felt.items()}, "ears": {}}, out / "answerer.pt")
        torch.save({"lora": {n: v.detach().cpu() for n, v in A.learned.items()}, "heads": {n: v.detach().cpu() for n, v in A.x.items()}}, out / "asker.pt")
    log = [{"step": 0, "watched": look()}]
    print(f"{len(rest)} turns and {len(whole)} whole questions to learn from, {steps} steps, {sum(v.numel() for g in groups for v in g['params']):,} numbers; {len(watch)} watched\n  before, word for word: {tell(log[0]['watched'])}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    mean, pile, side, t0 = {}, [], [], time.time()
    for step in range(1, steps + 1):
        opt.zero_grad()
        A.model.train(), B.model.train()   # (there is no dropout in them; only so the steps are not kept)
        for _ in range(args.gather_steps):
            if len(pile) < args.turns:   # passages of similar length together, in chance order
                pile = sorted(rng.sample(range(len(rest)), len(rest)), key=lambda i: len(rest[i]["passage"]) // 128)
                pile = [i for c in rng.sample(range(0, len(pile) - args.turns + 1, args.turns), len(pile) // args.turns) for i in pile[c:c + args.turns]]
            if len(side) < args.whole:
                side = rng.sample(range(len(whole)), len(whole))
            at, pile, more, side = pile[:args.turns], pile[args.turns:], side[:args.whole], side[args.whole:]
            part = [{**rest[i], **({"known": rest[i]["known"] + [NOTHING] * rng.choice((1, 1, 2))} if rng.random() < args.nothing else {})} for i in at] + rng.sample(last, max(1, args.turns // 3))
            own = A.losses(part, T, both)
            z_ = A.now["wanted"][:len(at)]
            now[torch.tensor(at, device=dev)] = z_.detach()
            points, rows = A.now["points"].float().cpu().numpy(), []
            for r, i in enumerate(at):
                x, astray = rest[i], rng.random() < args.astray
                names, words = x["once"] if "once" in x and rng.random() < 0.5 else A.points_at(A.now["front"], points, r)
                names, words = blurred(names, x), blurred(words, x)
                text = rng.choice(x["hard"] if x["hard"] and rng.random() < 0.5 else x["wrong"] or [rest[rng.randrange(len(rest))]["passage"]]) if astray else None
                rows.append(({"q": x["ask"], "name": names, "short": words, "numbers": z_[r]}, text or x["passage"], NOTHING if text else x["a"]))
            for i in more:
                x, astray = whole[i], rng.random() < args.astray
                rows.append(({**x, "numbers": x["numbers"].to(dev)}, rng.choice(x["wrong"]) if astray and x["wrong"] else x["text"], NOTHING if astray and x["wrong"] else x["gold"]))
            if args.noise:   # with new questions its signs are less exact than with those that it has practised on
                for x, *_ in rows[:len(at)]:
                    x["numbers"] = x["numbers"] + args.noise * size * torch.randn_like(x["numbers"])
            s, goal, i, k, far = B.packed(rows, "practice")
            loss = F.nll_loss(s, goal, reduction="none")
            ((loss.mean() + args.near * far + args.own * sum(v * (args.point if n == "pointing" else 1.0) for n, v in own.items())) / args.gather_steps).backward()
            for w, v in [*zip(B.ways, (torch.zeros(many, device=dev).index_add_(0, k, loss.detach()) * many / len(loss)).tolist()), *((n, v.item()) for n, v in own.items())]:
                mean[w] = v if w not in mean else 0.99 * mean[w] + 0.01 * v
        for g in groups:
            torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0:
            B.signs.drawn(None, 2, z=now[torch.randperm(len(now), device=dev)[:8000]])
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % 25 == 0:
            print(f"step {step} of {steps}: " + ", ".join(f"{w} {v:.3f}" for w, v in mean.items()) + f"; {(time.time() - t0) / step:.2f} s per step", flush=True)
        if step % args.look == 0 or step == steps:
            log.append({"step": step, "loss": dict(mean), "watched": look()})
            print(f"  after {step} steps, word for word: {tell(log[-1]['watched'])}", flush=True)
            keep()
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


if __name__ == "__main__":
    main()
