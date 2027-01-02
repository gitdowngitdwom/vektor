"""Everything from one look, and both practise conversations.

In converse.py a turn in signs takes two looks of two Qwens: one points at names and makes the signs for the search, the other, from together.py, makes those for the answer. The asker that has practised on (converse.py --ask --start
--teach) does it all from one look, by imitation. Here it goes on together with the one that answers: what was wrong with SmolLM2's answer goes back through SmolLM2 and through the signs into Qwen. In every step

  turns of conversations      Qwen has the question and what is known so far. From one and the same look come the names and words in front of SmolLM2 (as it points at them now, mistakes included) and the sixteen signs. SmolLM2 answers
                              behind the right passage, or behind a wrong one of the same folder, and then "nothing" is right. The passages of the other turns of the same question are the hardest to tell apart; they are among the wrong ones
  "nothing"                   now and then the last answer so far is "nothing", as in real conversations: then the same question is due once more
  a plan                      a later turn often comes as it would stand in a plan: Qwen does not know the answers before it, only that there will be some (#1, #2). SmolLM2, who has them, puts them into the names. So Qwen can say
                              everything at once, and the conversation needs no turns any more (converse.py --at-once)
  Qwen's own practice         goes on beside it: the sentence, the pointing, whether it is done, the place of the passage, the signs for the search
  whole questions             from together.py, with the signs that its Qwen made for them: SmolLM2 should not forget what it can do

With --with-words all the words that Qwen points at stand beside the signs of a turn, not only the names: they come from the same look, too.

The pointed words and the question in English get the same practice behind the same passages, and in every way SmolLM2 practises with what Qwen really says there: half of the time with what it says now, or with the sentence that
was due, and half of the time with what it had said after its first practice (--write), mistakes included.

    python3 -I onelook.py --out runs/one-look --run runs/converse-2 --write      # the sentences of the first asker, for every second turn
    python3 -I onelook.py --out runs/one-look --run runs/converse-2 --speaks runs/together-three

1 January 2027: with questions that people wrote most plans fail at the first step, and nobody had practised it (first_steps.py). With --people half of the turns are both steps of such questions (people.py), practised like all others. And the whole questions of two
steps, which always came with "nothing yet" in front of them and the last answer as the right one, come with the name that leads there.

    python3 -I onelook.py --out runs/people-both --run runs/converse-3 --speaks runs/knows --knows --with-words --people runs/people --steps 1000

And in the night that followed: nobody tells Qwen any more what to point at. With --success the two try out before the practice what leads to the right answer (success.py), and that is what is practised. It needs no English question for a step, so any question will do
for which it is known what comes out of its steps (--fresh).

    python3 -I onelook.py --out runs/success --run runs/converse-people --speaks runs/people-both --questions runs/one-look --many-whole 5000 --knows --with-words --people runs/people --success 0.3 --fresh runs/people-more:6000:8000 --hears two --steps 2000
"""
import argparse, gc, json, math, random, re, sys, time
from bisect import bisect
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import DONE, WAYS, Asker, filled, plain, planned
from reply import ASK, NOTHING, SHORT, SIGNS, Answerer
from want import DEPTHS


def numbers_of(args, B, dev):
    """Whole questions of two steps and of one, with the 64 numbers that the Qwen of together.py has for them."""
    import torch
    from together import Thinker
    f, z = Path(args.out) / "whole.pt", torch.load(Path(getattr(args, "questions", "") or args.speaks) / "questions.pt", weights_only=False)
    some = [x for x in z["practice"] if "whole" not in x and not x["watched"]]
    some = random.Random(6).sample(some, min(len(some), args.many_whole))
    if f.exists():
        got = torch.load(f)
        if len(got) != len(some):   # (another number of questions is another choice of them: these numbers would belong to other questions)
            raise SystemExit(f"{f} was made with --many-whole {len(got)}")
    else:
        T = Thinker(dev, 16, torch.load(Path(args.speaks) / "thinker.pt"))
        with torch.no_grad():
            got = B.signs.numbers(T.all(T.rows(some, z["texts"]), 16).float().to(dev)).flatten(1).cpu()
        torch.save(got, f)
        del T   # (its gigabyte is needed)
        gc.collect()
        if dev.type == "mps":
            torch.mps.empty_cache()
    return [{"q": x["q"], "name": x["name"], "short": x["short"], "numbers": v, "text": z["texts"][x["end"]], "gold": x["gold"][0], "wrong": [z["texts"][t] for t in x["wrong"]], "two": x["start"] is not None} for x, v in zip(some, got)]


def write(args, out):
    """What the asker wrote in every second turn when it had seen each of these questions only once: more like what it does with new ones than what it writes now."""
    import torch
    z = torch.load(Path(args.run) / "chains.pt")
    A, some, t0 = Asker(SimpleNamespace(rank=16, cpu=args.cpu), torch.load(Path(args.first) / "asker.pt")), [(c["q"], t["known"]) for c in z["practice"] for t in c["turns"]], time.time()
    at = list(range(0, len(some), 2))[:args.few or None]
    got, due = A.writes([some[i] for i in at]), [t["ask"] for c in z["practice"] for t in c["turns"]]
    torch.save({i: w for i, (w, _) in zip(at, got)}, out / "sentences.pt")
    print(f"{len(at)} sentences, {np.mean([w.lower() == due[i].lower() for i, (w, _) in zip(at, got)]):.1%} of them word for word those that were due; {(time.time() - t0) / 60:.1f} minutes; for example {[(w, due[i]) for i, (w, _) in zip(at[:6], got)]}\ndone", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/converse-2", help="the asker that says everything from one look, and its goals (converse.py --ask --teach)")
    p.add_argument("--speaks", default="runs/together-three", help="the one that answers (together.py)")
    p.add_argument("--rounds", type=float, default=1.0, help="so many times through all turns")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--write", action="store_true", help="only the sentences of the first asker (--first)")
    p.add_argument("--turns", type=int, default=3, help="so many turns at once")
    p.add_argument("--whole", type=int, default=1, help="and so many whole questions")
    p.add_argument("--gather-steps", type=int, default=4, help="so many times per step")
    p.add_argument("--plain", type=int, default=1100, help="up to about so many pieces at once SmolLM2 keeps every step of its reading in memory; with more it takes the steps twice, which is slower, but fits")
    p.add_argument("--again", action="store_true", help="the asker, too, takes the steps of its reading twice, instead of keeping them in memory (always so with an asker bigger than the small Qwen)")
    p.add_argument("--many-whole", type=int, default=8000)
    p.add_argument("--composed", type=float, default=0.5, help="this share of the questions of chains.py is among the turns, too (0: none)")
    p.add_argument("--further", type=float, default=0.33, help="and this share of the further chains (0: none)")
    p.add_argument("--lr", type=float, default=1e-4, help="for the one who asks")
    p.add_argument("--lr-answer", type=float, default=1e-4, help="for the one who answers")
    p.add_argument("--lr-ear", type=float, default=2e-4)
    p.add_argument("--astray", type=float, default=0.35, help="so often the passage is a wrong one")
    p.add_argument("--nothing", type=float, default=0.2, help="so often the last answer so far is nothing")
    p.add_argument("--plan", type=float, default=0.5, help="so often a later turn, or the end, comes as in a plan")
    p.add_argument("--own", type=float, default=0.5, help="how much Qwen's own practice counts")
    p.add_argument("--point", type=float, default=3.0, help="and in it the pointing")
    p.add_argument("--near", type=float, default=0.1)
    p.add_argument("--blur", type=float, default=0.35, help="so often a word of the names, and of the pointed words, is missing or too much")
    p.add_argument("--noise", type=float, default=0.35, help="so much is added to the numbers of the signs by chance, in parts of how widely they spread")
    p.add_argument("--first", default="runs/converse", help="the asker's first practice (converse.py --think)")
    p.add_argument("--look", type=int, default=750)
    p.add_argument("--with-words", action="store_true", help="beside the signs of a turn stand all the words that Qwen points at, not only the names")
    p.add_argument("--knows", action="store_true", help="SmolLM2 has the whole question in front of every message (--speaks is a run of knows.py)")
    p.add_argument("--people", default="", help="both practise both steps of questions that people wrote, too (people.py)")
    p.add_argument("--share", type=float, default=0.5, help="with --people: so many of the turns are theirs")
    p.add_argument("--success", type=float, default=0.0, help="with --knows: what Qwen should point at is found by trying (success.py); so much it counts there that Qwen itself would say it like this")
    p.add_argument("--fresh", default="", help="with --success: further questions that people wrote, for which nobody has written down the questions in between. RUN:SKIP:MANY (people.py --make)")
    p.add_argument("--hears", default="all", choices=("all", "two"), help="with --knows: two: SmolLM2 practises only the words with the signs, and the words alone")
    p.add_argument("--questions", default="", help="where the whole questions lie (questions.pt), if not in --speaks")
    p.add_argument("--go-on", action="store_true", help="from the last look in --out, with the hands that are left; only the optimizer starts anew, slowly")
    p.add_argument("--watched", type=int, default=200, help="so many of the watched turns are looked at")
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    import torch.nn.functional as F
    from real import norm
    out, run, speaks, rng, t0 = Path(args.out), Path(args.run), Path(args.speaks), random.Random(0), time.time()
    out.mkdir(parents=True, exist_ok=True)
    if args.write:
        return write(args, out)
    log = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()] if args.go_on else []
    start = log[-1]["step"] if log else 0
    if not start:
        (out / "config.json").write_text(json.dumps({"learn": vars(args)}, indent=1))
    z, state = torch.load(run / "chains.pt"), torch.load((out if start else speaks) / "answerer.pt")
    A = Asker(SimpleNamespace(rank=16, cpu=args.cpu), torch.load((out if start else run) / "asker.pt"))
    if args.knows:
        from knows import KNOWING, reader
    B = reader(args, state, KNOWING[:2] if args.hears == "two" else ()) if args.knows else Answerer(SimpleNamespace(who="S", ways=f"{SIGNS};{SHORT};{ASK}", into="20,22,24", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * A.size)}]}, state)
    dev, texts, T, B.grid = A.dev, z["texts"], torch.load(run / "first.pt").float().to(A.dev), 32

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
    more = [c for f, share in (("composed.pt", args.composed), ("further.pt", args.further)) if (run / f).exists() and share for c in torch.load(run / f)[::round(1 / share)]]   # (chains.py; converse.py --further)
    rest, watch = turns(z["practice"]), turns(z["watched"])
    old = torch.load(Path(args.first) / "thoughts.pt")["practice"]   # what the asker pointed at when it had seen every one of these questions only once: more like what it does with new ones
    wrote = torch.load(out / "sentences.pt") if (out / "sentences.pt").exists() else {}   # (--write)
    for i, (x, names, words) in enumerate(zip(rest, old["names"], old["words"])):
        x["once"] = names, words, x["ask"] if norm(wrote.get(i, "")) in ("", DONE) else wrote[i]
    rest += [x for x in rest for _ in range({3: 1, 4: 3}.get(x["long"], 0))] + turns(more)
    last = [{"q": c["q"], "known": c["known"], "ask": DONE, "text": -1, "words": [], "names": []} for c in [*z["practice"], *more]]
    whole, watch = numbers_of(args, B, dev), [watch[i] for i in sorted(random.Random(7).sample(range(len(watch)), min(len(watch), args.watched)))]   # (by chance: every second one would only be first turns)
    if args.people:
        from people import steps
        need, theirs = (args.steps or 1000) * args.gather_steps * args.turns, steps(args.people, "practice")
        if args.fresh:
            from success import fresh
            run_, skip, many_ = args.fresh.split(":")
            theirs += fresh(run_, int(skip), int(many_), rng)
        mine = min(len(theirs), round(need * args.share))
        rest = rng.sample(rest, min(len(rest), need - mine)) + rng.sample(theirs, mine)
        last += [{"q": x["q"], "known": [*x["known"], x["a"].strip(" .")], "ask": DONE, "text": -1, "words": [], "names": []} for x in theirs if x["known"]]
        watch += steps(args.people, "watched")
        print(f"{mine} of {len(rest)} turns are steps of questions that people wrote", flush=True)
        del theirs
    whose = list(dict.fromkeys(x.get("whose", "") for x in watch))   # (--people: their steps are watched as well, each kind for itself)
    if args.few:
        rest, watch, whole, last = rng.sample(rest, args.few), watch[:: max(1, len(watch) // args.few)], whole[:args.few], rng.sample(last, args.few)
    if args.success:
        from success import searching, told as by_success
        step_of = lambda x: (x["q"], *x["known"])
        once = list({step_of(x): x for x in rest}.values())   # (some steps stand there several times)
        part, search = out / "tried.pt", searching(run)   # (that takes more than an hour; what has been tried stays, if something interrupts it)
        tried = torch.load(part, weights_only=False) if part.exists() else []
        while len(tried) < len(once):
            n = len(tried)
            tried += by_success(A, B, once[n:n + 1000], KNOWING[0], search, args.success, seed=n, tell=n == 0)
            torch.save(tried, part)
            print(f"{len(tried)} of {len(once)} steps are tried out; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        tried = dict(zip(map(step_of, once), tried))
        for x in rest:
            o = tried[step_of(x)]
            x["soft"], x["ways"] = {k: o[k] for k in ("words", "names")}, (o["said"], np.cumsum(o["share"]).tolist())
        torch.save([{"q": x["q"], "known": x["known"], "whose": x.get("whose", ""), **tried[step_of(x)]} for x in once], out / "success.pt")
        del tried, once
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
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, (start + s) / steps)))))
    none, many = B.enc(f" {NOTHING}")[0], len(B.ways)
    pick = random.Random(5)
    lost = [pick.choice(x["hard"] or x["wrong"]) for x in watch]   # for the watched turns: one of the wrong passages, a hard one if there is any

    def look():
        """The watched turns, everything as Qwen says it now, and as it says it in a plan. Behind the right passage: is every piece of the answer the likeliest one? And how often "nothing" is, there and behind a wrong one."""
        A.model.eval(), B.model.eval()
        seen, ahead = A.looks([(x["q"], x["known"]) for x in watch]), A.looks([(x["q"], [f"#{j}" for j in range(1, len(x["known"]) + 1)]) for x in watch])
        exact = {f"exactly the right {k}{', in a plan' * (some is ahead)}{f', {w}' if w else ''}": float(np.mean([set(plain(g[k])) == set((planned(x) if some is ahead else x)[k]) for g, x in zip(some, watch) if x.get("whose", "") == w])) for w in whose for some in (seen, ahead) for k in ("names", "words")}
        ahead = [{**g, **{k: filled(g[k], x["known"]) for k in ("names", "words")}} for x, g in zip(watch, ahead)]
        right, silent, order = np.zeros((2, len(watch), many)), np.zeros((2, len(watch), many)), sorted(range(len(watch)), key=lambda i: len(watch[i]["passage"]))
        with torch.no_grad():
            for plan, astray in ((0, 0), (0, 1), (1, 0)):
                some = [{"q": x["ask"], "whole": x["q"], "known": x["known"], "name": g["names"], "short": g["words"], "numbers": g["wanted"], **({"beside": g["words"]} if args.with_words else {})} for x, g in zip(watch, ahead if plan else seen)]
                for c in range(0, len(order), 8):
                    part = order[c:c + 8]
                    s, goal, i, k, _ = B.packed([(some[j], lost[j] if astray else watch[j]["passage"], watch[j]["a"]) for j in part], "practice")
                    first = torch.ones(len(i), dtype=torch.bool, device=dev)
                    first[1:] = (i[1:] != i[:-1]) | (k[1:] != k[:-1])
                    if not plan:
                        silent[astray, part] = s[first, none].exp().view(len(part), many).cpu().numpy() > 0.5
                    if not astray:
                        right[plan, part] = torch.zeros(len(part), many, device=dev).index_put_((i, k), (s.argmax(1) != goal).float(), accumulate=True).cpu().numpy() == 0
                if dev.type == "mps":
                    torch.mps.empty_cache()
        of = {g: [i for i, x in enumerate(watch) if x.get("whose", "") == g] for g in whose}
        told = {f"{w}, {g}" if g else w: {"word for word": float(right[0, i, k].mean()), "in a plan": float(right[1, i, k].mean()), "nothing, behind the right passage": float(silent[0, i, k].mean()), "behind a wrong one": float(silent[1, i, k].mean())} for g, i in of.items() for k, w in enumerate(B.ways)}
        told["Qwen"] = exact
        return told
    tell = lambda told: "; ".join(f"{w}: {v['word for word']:.1%}, in a plan {v['in a plan']:.1%} (nothing: {v['nothing, behind the right passage']:.0%}, {v['behind a wrong one']:.0%})" for w, v in told.items() if w != "Qwen") + "; Qwen: " + ", ".join(f"{k} {v:.1%}" for k, v in told["Qwen"].items())

    def keep():
        torch.save({"lora": {n: v.detach().cpu() for n, v in B.learned.items()}, "signs": B.signs.state(), "felt": {n: v.detach().cpu() for n, v in B.felt.items()}, "ears": {}}, out / "answerer.pt")
        torch.save(A.kept(), out / "asker.pt")
    size_of = {}

    def pieces(t):
        if t not in size_of:
            size_of[t] = len(B.cut(t))
        return size_of[t]

    def deal():
        """For one time through all turns: behind which passage each of them is asked, often a wrong one; passages of similar length together, in chance order."""
        jobs = []
        for i in rng.sample(range(len(rest)), len(rest)):
            x = rest[i]
            jobs.append((i, rng.choice(x["hard"] if x["hard"] and rng.random() < 0.5 else x["wrong"] or [rest[rng.randrange(len(rest))]["passage"]]) if rng.random() < args.astray else None))
        jobs.sort(key=lambda j: pieces(j[1] or rest[j[0]]["passage"]) // 8)
        hands = [jobs[c:c + args.turns] for c in range(0, len(jobs) - args.turns + 1, args.turns)]
        return rng.sample(hands, len(hands))
    shelf = [sorted((pieces(t), i, t) for i, x in enumerate(whole) for t in ([rng.choice(x["wrong"])] if wrong and x["wrong"] else [] if wrong else [x["text"]])) for wrong in (False, True)]

    def beside(n):
        """A whole question with a passage of about so many pieces, the right one or a wrong one."""
        wrong = rng.random() < args.astray
        a, b = bisect(shelf[wrong], (n - 24,)), bisect(shelf[wrong], (n + 8,))
        a = max(0, min(a, b - 40))
        _, i, t = shelf[wrong][min(len(shelf[wrong]) - 1, rng.randrange(a, max(b, a + 40)))]
        led = [whole[i]["name"]] if args.people and whole[i]["two"] else []   # (what had to be found first is known then)
        return {**whole[i], "whole": whole[i]["q"], "known": led, "numbers": whole[i]["numbers"].to(dev)}, t, NOTHING if wrong else whole[i]["gold"]
    now_at = look()
    log = log or [{"step": 0, "watched": now_at}]
    print(f"{len(rest)} turns and {len(whole)} whole questions to learn from, {steps} steps, {sum(v.numel() for g in groups for v in g['params']):,} numbers; {len(watch)} watched\n  {f'at step {start}, from where it goes on' if start else 'before'}, word for word: {tell(now_at)}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    mean, hands, lost_steps, t0 = dict(log[-1].get("loss", {})), deal(), 0, time.time()
    if start:   # (the same deal as the first time, without the hands that have been played)
        del hands[len(hands) - start * args.gather_steps:]

    def practise():
        """One step's reading and its way back. All that it makes lives only in here: when the memory does not suffice, nothing of it may stay."""
        nonlocal hands
        for _ in range(args.gather_steps):
            hands = hands or deal()
            hand = hands.pop()
            at, n = [i for i, _ in hand], max(pieces(t or rest[i]["passage"]) for i, t in hand)
            B.model.train((n + (230 if args.knows else 100)) * (args.turns + args.whole) > args.plain)   # (there is no dropout in them; "train" means only that the steps are not kept but taken again on the way back)
            part = [planned(x) if x["known"] and ("soft" in x or rng.random() < args.plan) else {**x, "known": x["known"] + [NOTHING] * rng.choice((1, 1, 2))} if rng.random() < args.nothing else x for x in (rest[i] for i in at)]
            part = [{**x, **x.get("soft", {})} for x in part]   # (--success: how much every word is worth, as the step stands in a plan)
            part += [planned(x) if rng.random() < args.plan else x for x in rng.sample(last, max(1, args.turns // 3))]
            own = A.losses(part, T, both)
            z_ = A.now["wanted"][:len(at)]
            now[torch.tensor(at, device=dev)] = z_.detach()
            points, rows = A.now["points"].float().cpu().numpy(), []
            for r, (i, text) in enumerate(hand):
                x, plan = rest[i], bool(part[r]["known"]) and part[r]["known"][0] == "#1"
                if "ways" in x and rng.random() < 0.5:   # (a way of saying it that has led to the right answer, as often as it has)
                    names = words = x["ways"][0][min(bisect(x["ways"][1], rng.random()), len(x["ways"][0]) - 1)]
                    asks = x["ask"]
                else:
                    names, words, asks = x["once"] if "once" in x and "ways" not in x and rng.random() < 0.5 else (*(filled(v, x["known"]) if plan else v for v in A.points_at(A.now["front"], points, r)), x["ask"])
                short = blurred(words, x)
                rows.append(({"q": asks, "whole": x["q"], "known": x["known"], "name": blurred(names, x), "short": short, "numbers": z_[r], **({"beside": short} if args.with_words else {})}, text or x["passage"], NOTHING if text else x["a"]))
            rows += [beside(n) for _ in range(args.whole)]
            if args.noise:   # with new questions its signs are less exact than with those that it has practised on
                for x, *_ in rows[:len(hand)]:
                    x["numbers"] = x["numbers"] + args.noise * size * torch.randn_like(x["numbers"])
            s, goal, i, k, far = B.packed(rows, "practice")
            loss = F.nll_loss(s, goal, reduction="none")
            ((loss.mean() + args.near * far + args.own * sum(v * (args.point if n == "pointing" else 1.0) for n, v in own.items())) / args.gather_steps).backward()
            for w, v in [*zip(B.ways, (torch.zeros(many, device=dev).index_add_(0, k, loss.detach()) * many / len(loss)).tolist()), *((n, v.item()) for n, v in own.items())]:
                mean[w] = v if w not in mean else 0.99 * mean[w] + 0.01 * v
    for step in range(start + 1, steps + 1):
        opt.zero_grad()
        A.model.train(args.again or A.who != "Q")   # (no dropout in it, either)
        short_of = False
        try:
            practise()
        except RuntimeError as e:
            if "out of memory" not in str(e) or lost_steps >= 40:
                raise
            short_of = True
        if short_of:   # this step is left out (only here, where the error and all that it holds is gone, can its memory be freed)
            lost_steps, A.now, B.put, B.along = lost_steps + 1, {}, None, None
            opt.zero_grad()
            gc.collect()
            if dev.type == "mps":
                torch.mps.empty_cache()
            print(f"step {step}: too little memory, left out" + (f"; {torch.mps.current_allocated_memory() / 2**30:.2f} GB still in use" if dev.type == "mps" else ""), flush=True)
            continue
        for g in groups:
            torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0:
            B.signs.drawn(None, 2, z=now[torch.randperm(len(now), device=dev)[:8000]])
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % 25 == 0:
            print(f"step {step} of {steps}: " + ", ".join(f"{w} {v:.3f}" for w, v in mean.items()) + f"; {(time.time() - t0) / (step - start):.2f} s per step" + (f"; {torch.mps.current_allocated_memory() / 2**30:.2f} GB in use, {torch.mps.driver_allocated_memory() / 2**30:.2f} with the rest" if dev.type == "mps" else ""), flush=True)
        if step % args.look == 0 or step == steps:
            log.append({"step": step, "loss": dict(mean), "watched": look()})
            print(f"  after {step} steps, word for word: {tell(log[-1]['watched'])}", flush=True)
            keep()
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


if __name__ == "__main__":
    main()
