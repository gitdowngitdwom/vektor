"""One Qwen does everything by itself, step by step: the toughest rival for the two.

When there are far more texts than one model can read at once, the two are right twice as often as Qwen alone (solo.py --library). But there Qwen alone looks once at twenty passages, and the two search again at every step. One model can
do that, too: it makes its plan, searches, reads its three best passages, answers, and goes on. Nobody has to be asked, so no message is needed; the whole question and all that is known stay in front of it:

    <a passage>
    Question: <the whole question>
    Known: <the answers so far>
    About: <the words that it points at in its plan>
    Answer:

Here Qwen practises what SmolLM2 has practised in onelook.py: to answer single turns of conversations, behind the right passage, or behind a wrong one of the same folder, and then "nothing" is right. In every row stands the same turn once
more as an English sentence, as SmolLM2 gets it. Qwen does not begin from nothing: it goes on from what it learned when it was the reader in reply.py (runs/reader-more). The plan, the search and the way to the surest answer are the same as
for the two:

    python3 -I alone.py --out runs/alone                # some three hours
    python3 -I threads.py --out runs/threads-alone-names-and-signs --alone runs/alone --with-words --modes plan --width 1 --ways "names and signs"      # from one look: it searches with its words and its 24 signs, as the two do
    python3 -I threads.py --out runs/threads-alone-a-sentence --alone runs/alone --modes plan --width 1 --ways "a sentence"                          # with sentences that it writes for itself
    python3 -I alone.py --out runs/alone-step --start runs/alone --step --steps 1500                  # further practice: it is told at which step of its plan it is
    python3 -I alone.py --out runs/people-alone --start runs/alone --people runs/people --steps 1000  # further practice with both steps of questions that people wrote (people.py)
    python3 -I alone.py --out runs/success-alone --run runs/converse-success --start runs/people-alone --people runs/people --success runs/success --fresh runs/people-more:6000:6000 --share 0.67 --steps 2000  # the same further practice as the two (onelook.py --success), with what it points at itself
    python3 -I alone.py --out runs/borrowed --start runs/alone --step --steps 1500 --memory S:Q:runs/soup-book/maps-trained.pt     # the same, but it does not read: SmolLM2's memory stands in the place of every passage (borrow.py)
    python3 -I alone.py --out runs/borrowed-quotes --start runs/borrowed --quotes --step --one-way --steps 1500 --memory …     # what it says has to stand in the passage (quote.py): so it practises to choose, and not to spell
    python3 -I pace_sure.py --out runs/pace-sure-alone --alone runs/alone --with-words --ways "a sentence;names and signs" --sure runs/threads-alone-a-sentence,runs/threads-alone-names-and-signs
"""
import argparse, gc, json, math, random, re, sys, time
from bisect import bisect
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import DONE, WORD, Asker, filled
from quote import around, guess
from reply import ASK, NOTHING, OWN, OWN_STEP, Answerer


def spelled(x, which):
    """The words that it should point at, as they stand in its question and in the answers so far."""
    t, those = f"{x['q']}\n{'; '.join(x['known'])}", set(x["names"]) | set(x[which])
    words = [m.span() for m in WORD.finditer(t)]
    return Asker.pointed(t, words, [t[u:v].lower() in those for u, v in words])


def practised(run):
    """How the one of this run wants to be asked: with the step of its plan in front of it, if it has practised with that."""
    about = Path(run) / "config.json"
    return OWN_STEP if about.exists() and json.loads(about.read_text()).get("learn", {}).get("step") else OWN


def lone(run, cpu=False, memory="", front=""):
    """The one that does everything by itself, as it has practised in this run; which of the Qwens it is stands beside what it has learned. memory: it does not read, another model's memory stands in the place of every passage (borrow.py)."""
    import torch
    state = torch.load(Path(run) / "answerer.pt")
    a, z, memory = SimpleNamespace(who=state.get("who", "Q"), ways=f"{OWN};{ASK}", into="", rank=16, cpu=cpu), {"texts": [], "library": [], "practice": []}, memory or state.get("memory", "")
    if memory:
        from borrow import Borrowing
        return Borrowing(a, z, state, memory, front or state.get("front", ""))
    return Answerer(a, z, state)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/converse-3", help="its plans, and the questions (converse.py)")
    p.add_argument("--who", default="Q", choices=("Q", "R", "U"), help="Qwen2.5-0.5B, or its sisters three and fourteen times as big (--run: with plans of the same one)")
    p.add_argument("--start", default="runs/reader-more", help="what it has learned about reading before (reply.py --who Q; empty: nothing yet, then it needs more steps)")
    p.add_argument("--first", default="runs/converse", help="what it pointed at after its first practice (converse.py --think)")
    p.add_argument("--wrote", default="runs/one-look/sentences.pt", help="and what it wrote then (onelook.py --write)")
    p.add_argument("--more", default="runs/converse-2", help="further chains of questions (chains.py; converse.py --further)")
    p.add_argument("--questions", default="runs/together-three", help="whole questions of one step and of two (together.py)")
    p.add_argument("--step", action="store_true", help="it is told at which step of its plan it is (\"Step: 1 of 2\"); beside that stands the same without it, instead of the English sentence")
    p.add_argument("--one-way", action="store_true", help="with --step: nothing stands beside it (half of what is behind the passage)")
    p.add_argument("--memory", default="", help="sender:receiver:maps. It reads no passage, another model's memory stands in the place of every one (borrow.py)")
    p.add_argument("--apart", action="store_true", help="with --memory: the rows of a step go through in several parts, as those of the one that reads")
    p.add_argument("--maps-learn", type=float, default=0.0, help="with --memory: so fast small additions to the maps learn, too (0: they stay as they are)")
    p.add_argument("--front", default="Message:", help="with --memory: what stands in front of every memory (attention needs a first piece to rest on)")
    p.add_argument("--places", default="", help="it practises to look only where another one points (threads.py --looks-up): so many places in one view and so many sentences at each (0: the whole passage), such as 1:0,1:2,3:2; one of these at a time, in turn")
    p.add_argument("--pointed", default="", help="with --places: a run of pointed.py. Two of three views of single places are such at which SmolLM2 has really pointed, right or wrong")
    p.add_argument("--quotes", action="store_true", help="an answer has to stand in the passage, word for word (quote.py): in practice only what may be said counts, so it learns to choose and not to spell")
    p.add_argument("--people", default="", help="it practises both steps of questions that people wrote, too (people.py)")
    p.add_argument("--share", type=float, default=0.5, help="with --people: so many of the turns are theirs")
    p.add_argument("--success", default="", help="a run of onelook.py --success: what stands beside its question are ways of saying a step that have led to the right answer there")
    p.add_argument("--fresh", default="", help="further questions that people wrote, for which nobody has written down the questions in between. RUN:SKIP:MANY (success.py). Then it does not practise the English sentence")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--turns", type=int, default=3, help="so many turns at once")
    p.add_argument("--whole", type=int, default=1, help="and so many whole questions")
    p.add_argument("--gather-steps", type=int, default=4, help="so many times per step")
    p.add_argument("--plain", type=int, default=2200, help="up to about so many pieces at once every step of its reading stays in memory; with more it takes the steps twice, which is slower, but fits")
    p.add_argument("--composed", type=float, default=0.5, help="this share of the questions of chains.py is among the turns, too")
    p.add_argument("--further", type=float, default=0.33, help="and this share of the further chains")
    p.add_argument("--many-whole", type=int, default=8000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--astray", type=float, default=0.35, help="so often the passage is a wrong one")
    p.add_argument("--nothing", type=float, default=0.1, help="so often one of the answers so far is nothing")
    p.add_argument("--blur", type=float, default=0.35, help="so often a word of the names, and of the pointed words, is missing or too much")
    p.add_argument("--look", type=int, default=500)
    p.add_argument("--watched", type=int, default=200, help="so many of the watched turns are looked at")
    p.add_argument("--resume-every", type=int, default=0, help="save everything every so many steps, and go on from there after an interruption (goes_on.py)")
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    import torch.nn.functional as F
    from real import norm
    torch.manual_seed(0)
    out, rng, t0 = Path(args.out), random.Random(0), time.time()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"learn": vars(args)}, indent=1))
    z = torch.load(Path(args.run) / "chains.pt")
    texts = z["texts"]

    def turns(chains):
        """The turns of the chains with their passages, the wrong ones of the same folder, and those of the other turns, as far as the answer does not stand there."""
        some, passage = [], lambda t: texts[t["text"]] if t["text"] >= 0 else t["passage"]
        for c in chains:
            for t in c["turns"]:
                mine, a = passage(t), norm(t["a"])
                some.append({"q": c["q"], **t, "passage": mine, "long": len(c["turns"]), "hard": [p for p in map(passage, c["turns"]) if p != mine and a not in norm(p)], "wrong": [texts[i] for i in t["wrong"]]})
        return some
    more = [c for f, share in (("composed.pt", args.composed), ("further.pt", args.further)) if share for c in torch.load(Path(args.more) / f)[::round(1 / share)]]
    rest, watch = turns(z["practice"]), turns(z["watched"])
    old, wrote = torch.load(Path(args.first) / "thoughts.pt")["practice"], torch.load(args.wrote)   # what it pointed at and wrote when it had seen every one of these questions only once: more like what it does with new ones
    for i, (x, names, words) in enumerate(zip(rest, old["names"], old["words"])):
        x["once"] = names, words, x["ask"] if norm(wrote.get(i, "")) in ("", DONE) else wrote[i]
    rest += [x for x in rest for _ in range({3: 1, 4: 3}.get(x["long"], 0))] + turns(more)
    watch = [watch[i] for i in sorted(random.Random(7).sample(range(len(watch)), min(len(watch), args.watched)))]
    w = torch.load(Path(args.questions) / "questions.pt", weights_only=False)
    whole = [x for x in w["practice"] if "whole" not in x and not x["watched"]]
    whole = [{"q": x["q"], "name": x["name"], "short": x["short"], "text": w["texts"][x["end"]], "gold": x["gold"][0], "wrong": [w["texts"][t] for t in x["wrong"]], "two": x["start"] is not None} for x in random.Random(6).sample(whole, min(len(whole), args.many_whole))]
    del w, more
    if args.people:
        from people import steps
        need, theirs = args.steps * args.gather_steps * args.turns, steps(args.people, "practice")
        if args.fresh:
            from success import fresh
            run_, skip, many_ = args.fresh.split(":")
            theirs += fresh(run_, int(skip), int(many_), rng)
        mine = min(len(theirs), round(need * args.share))
        rest = rng.sample(rest, min(len(rest), need - mine)) + rng.sample(theirs, mine)
        watch += steps(args.people, "watched")
        print(f"{mine} of {len(rest)} turns are steps of questions that people wrote", flush=True)
        del theirs
    whose = list(dict.fromkeys(x.get("whose", "") for x in watch))   # (--people: their steps are watched as well, each kind for itself)
    if args.few:
        rest, watch, whole = rng.sample(rest, args.few), watch[:: max(1, len(watch) // args.few)], whole[:args.few]
    if args.success:
        tried = {(o["q"], *o["known"]): o for o in torch.load(Path(args.success) / "success.pt", weights_only=False)}
        for x in rest:
            o = tried.get((x["q"], *x["known"]))
            if o:
                x["ways"] = o["said"], np.cumsum(o["share"]).tolist()
        before, rest = len(rest), [x for x in rest if "ways" in x or x["ask"]]
        print(f"{sum('ways' in x for x in rest)} of {len(rest)} steps come as they have led to the right answer, the others as they were taught; {before - len(rest)} that were neither tried nor taught are left out", flush=True)
        del tried
    A = Asker(SimpleNamespace(rank=16, cpu=args.cpu), torch.load(Path(args.run) / "asker.pt"))   # what it points at in its plans for the watched questions; it stays as it is
    for x, g in zip(watch, A.looks([(x["q"], [f"#{j}" for j in range(1, len(x["known"]) + 1)]) for x in watch])):
        x["now"] = {k: filled(g[k], x["known"]) for k in ("names", "words")}
    del A
    gc.collect()
    who, start = SimpleNamespace(who=args.who, ways=(OWN_STEP if args.one_way else f"{OWN_STEP};{OWN}") if args.step else OWN if args.fresh else f"{OWN};{ASK}", into="", rank=16, cpu=args.cpu), torch.load(Path(args.start) / "answerer.pt") if args.start else None
    if args.memory:
        from borrow import Borrowing
        B = Borrowing(who, {"texts": [], "library": [], "practice": []}, start, args.memory, args.front)
    else:
        B = Answerer(who, {"texts": [], "library": [], "practice": []}, start)
    dev, B.grid, many, none = B.dev, 32, len(B.ways), B.enc(f" {NOTHING}")[0]
    if args.quotes:
        from quote import Quotes
        quotes = Quotes(B.tok, B.eos, NOTHING)

    def fares(s, goal, rows):
        """For every piece that is due: how far the one that answers is from it (the loss), and whether it would have said it."""
        if args.quotes:
            v, right = quotes.due(s, goal, [(t, B.enc(f" {a}") + [B.eos]) for _, t, a in rows for _ in B.ways])
            return -v, right
        return F.nll_loss(s, goal, reduction="none"), s.detach().argmax(1) == goal
    if dev.type == "mps":
        torch.mps.empty_cache()
    B.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    groups = B.learns(args.maps_learn) if args.memory and args.maps_learn else []
    maps = [v for g in groups for v in g["params"]]
    opt = torch.optim.AdamW([{"params": list(B.learned.values()), "lr": args.lr}, *groups], lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    pick, size_of = random.Random(5), {}
    lost = [pick.choice(x["hard"] or x["wrong"]) for x in watch]   # for the watched turns: one of the wrong passages, a hard one if there is any
    views = [tuple(map(int, v.split(":"))) for v in args.places.split(",")] if args.places else [(1, 0)]

    def view(k, n, right, wrong, a, rng, slips=0.0):
        """What it sees of these passages when another one points at k of their places, n sentences each, and what is right to say then: the right passage (None: it is not among them) and some wrong ones, in chance order."""
        if (k, n) == (1, 0):
            return right or wrong[0], a if right else NOTHING
        wrong = [t for t in dict.fromkeys(wrong) if t != right]
        some = [around(right, [guess(right, rng) if rng.random() < slips else a], n) if n else right] if right else []   # (now and then the finger is in the right passage, but at a wrong place)
        some += [around(t, [guess(t, rng)], n) if n else t for t in wrong[:k - len(some)]]
        some = "\n\n".join(rng.sample(some, len(some)))
        return some, a if right and norm(a) in norm(some) else NOTHING

    def blurred(said, x):
        """With new questions it points at exactly the right words less often than with those of its practice. So now and then a word is missing here, or one from the question too much."""
        if rng.random() >= args.blur:
            return said
        w, more = said.split(), [v for v in re.findall(r"[^\W_]{4,}", " ".join([x["q"], *x["known"]])) if v not in said]
        if len(w) > 1 and rng.random() < 0.6:
            w.pop(rng.randrange(len(w)))
        elif more:
            w.insert(rng.randrange(len(w) + 1), rng.choice(more))
        return " ".join(w)

    def look():
        """The watched turns, with the words of its own plan, and with the sentence that is due. Behind the right passage: is every piece of the answer the likeliest one? And how often "nothing" is, there and behind a wrong one."""
        B.model.eval()
        if args.places:   # (every view by itself; the same places every time)
            return {f"{w}, {f'{k} place{chr(115) * (k > 1)}, ' if (k, n) != (1, 0) else ''}{f'{n} sentence{chr(115) * (n > 1)}' if n else 'whole passages' if k > 1 else 'the whole passage'}": v for k, n in views for w, v in seen(k, n).items()}
        return seen(1, 0)

    def seen(places, sentences):
        right, silent, order = np.zeros((len(watch), many)), np.zeros((2, len(watch), many)), sorted(range(len(watch)), key=lambda i: len(watch[i]["passage"]))
        shown = [[view(places, sentences, None if astray else x["passage"], [lost[i], *[t for t in x["hard"] + x["wrong"] if t != lost[i]]], x["a"], random.Random(i))[0] for i, x in enumerate(watch)] for astray in (0, 1)]
        with torch.no_grad():
            for astray in (0, 1):
                for c in range(0, len(order), 8):
                    part = order[c:c + 8]
                    rows = [({"q": x["ask"], "name": x["now"]["names"], "short": x["now"]["words"], "whole": x["q"], "known": x["known"], "of": x["long"]}, shown[astray][j], x["a"]) for j in part for x in [watch[j]]]
                    s, goal, i, k, _ = B.packed(rows, "practice")
                    first = torch.ones(len(i), dtype=torch.bool, device=dev)
                    first[1:] = (i[1:] != i[:-1]) | (k[1:] != k[:-1])
                    silent[astray, part] = s[first, none].exp().view(len(part), many).cpu().numpy() > 0.5
                    if not astray:
                        right[part] = torch.zeros(len(part), many, device=dev).index_put_((i, k), (~fares(s, goal, rows)[1]).float(), accumulate=True).cpu().numpy() == 0
                if dev.type == "mps":
                    torch.mps.empty_cache()
        of = {g: i for g in whose if (i := [i for i, x in enumerate(watch) if x.get("whose", "") == g])}
        return {f"{w}, {g}" if g else w: {"word for word": float(right[i, k].mean()), "nothing, behind the right passage": float(silent[0, i, k].mean()), "behind a wrong one": float(silent[1, i, k].mean())} for g, i in of.items() for k, w in enumerate(B.ways)}
    tell = lambda told: "; ".join(f"{w}: {v['word for word']:.1%} (nothing: {v['nothing, behind the right passage']:.0%}, {v['behind a wrong one']:.0%})" for w, v in told.items())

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
    real_ = torch.load(Path(args.pointed) / "pointed.pt") if args.pointed else []

    def pointed(n):
        """A step at which SmolLM2 has really pointed (pointed.py): n sentences around one of its surest answers, and what is right to say to them. In six of ten the right answer stands there, if it has pointed at such a place at all."""
        x = rng.choice(real_)
        seen_ = [around(t, [a], n) for t, a, *_ in x["points"]]
        good = [t for t in seen_ if norm(x["a"]) in norm(t)]
        bad = [t for t in seen_ if t not in good]
        t = rng.choice(good if good and (not bad or rng.random() < 0.6) else bad)
        return {"q": "", "name": x["names"], "short": x["words"], "whole": x["q"], "known": x["known"], "of": x["of"]}, t, x["a"] if t in good else NOTHING
    shelf = [sorted((pieces(t), i, t) for i, x in enumerate(whole) for t in ([rng.choice(x["wrong"])] if wrong and x["wrong"] else [] if wrong else [x["text"]])) for wrong in (False, True)]

    def beside(n, those=(1, 0)):
        """A whole question with a passage of about so many pieces, the right one or a wrong one (or what is seen of it and of others: those)."""
        wrong = rng.random() < args.astray
        a, b = bisect(shelf[wrong], (n - 24,)), bisect(shelf[wrong], (n + 8,))
        a = max(0, min(a, b - 40))
        _, i, t = shelf[wrong][min(len(shelf[wrong]) - 1, rng.randrange(a, max(b, a + 40)))]
        others = rng.sample(whole[i]["wrong"], min(len(whole[i]["wrong"]), those[0] + 1)) if those != (1, 0) else []
        t, a = view(*those, None if wrong else t, [t] * wrong + others, whole[i]["gold"], rng, 0.1)
        led = [whole[i]["name"]] if args.people and whole[i]["two"] else []   # (what had to be found first is known then)
        return {"q": whole[i]["q"], "name": whole[i]["name"], "short": whole[i]["short"], "whole": whole[i]["q"], "known": led, "of": 1 + len(led)}, t, a
    at, begin = None, 0
    if args.resume_every:
        from goes_on import keep_all, kept_all, put_back
        at = kept_all(out / "resume.pt", vars(args))
    log = at["log"] if at else [{"step": 0, "watched": look()}]
    print(f"{len(rest)} turns and {len(whole)} whole questions to learn from, {args.steps} steps, {sum(v.numel() for v in B.learned.values()):,} numbers; {len(watch)} watched\n  before, word for word: {tell(log[0]['watched'])}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    mean, hands, left_out, t0 = {}, deal(), 0, time.time()
    if at:   # (it was interrupted: everything goes back to where it was)
        put_back({**B.learned, **dict(enumerate(maps))}, at["learned"])
        opt.load_state_dict(at["opt"]), sched.load_state_dict(at["sched"]), rng.setstate(at["rng"])
        mean, hands, left_out, begin = at["mean"], at["hands"], at["left_out"], at["step"]
        print(f"  goes on after step {begin}", flush=True)

    def keep():
        torch.save({"who": args.who, **({"memory": args.memory, "front": args.front} if args.memory else {}), **({"maps": B.added()} if args.memory else {}), "lora": {n: v.detach().cpu() for n, v in B.learned.items()}, "signs": None, "felt": {}, "ears": {}}, out / "answerer.pt")

    def practise():
        """One step's reading and its way back. All that it makes lives only in here: when the memory does not suffice, nothing of it may stay."""
        nonlocal hands
        every = []
        for turn in range(args.gather_steps):
            hands = hands or deal()
            hand, rows, those = hands.pop(), [], views[(step + turn) % len(views)]   # (what is seen this time: how many places, how many sentences at each)
            n = max(pieces(t or rest[i]["passage"]) for i, t in hand)
            B.model.train((n + 160) * (args.turns + args.whole) > args.plain)   # (there is no dropout in it; "train" means only that the steps are not kept but taken again on the way back)
            if real_ and those[0] == 1 and those[1] and rng.random() < 2 / 3:
                hands.append(hand)   # (these come another time)
                rows, hand = [pointed(those[1]) for _ in range(args.turns + args.whole)], []
            for i, text in hand:
                x = rest[i]
                if "ways" in x:
                    names = words = x["ways"][0][min(bisect(x["ways"][1], rng.random()), len(x["ways"][0]) - 1)]
                    asks = x["ask"]
                else:
                    names, words, asks = x["once"] if "once" in x and rng.random() < 0.5 else (spelled(x, "names"), spelled(x, "words"), x["ask"])
                known = list(x["known"])
                if known and rng.random() < args.nothing:   # (in a plan nobody asks again when there was nothing: it goes on without)
                    known[rng.randrange(len(known))] = NOTHING
                others = rng.sample(x["hard"] + x["wrong"], min(len(x["hard"] + x["wrong"]), those[0] + 2)) if those != (1, 0) else []
                shown, a = view(*those, None if text else x["passage"], [text] * bool(text) + others, x["a"], rng, 0.1)
                rows.append(({"q": asks, "name": blurred(names, x), "short": blurred(words, x), "whole": x["q"], "known": known, "of": x["long"]}, shown, a))
            rows += [beside(n, those) for _ in range(args.whole if hand else 0)]
            if args.memory and not args.apart:   # (nothing is computed for the passages, so all rows of a step go through at once; what they are, and what each counts, stays the same)
                every += rows
                continue
            if args.step:   # (two ways with the whole question in every row: how long it is has to be counted)
                B.model.train(max(pieces(t) + sum(len(B.said(way, x, "practice")) + len(B.enc(f" {a}")) for way in B.ways) for x, t, a in rows) * len(rows) > args.plain)
            s, goal, _, k, _ = B.packed(rows, "practice")
            loss, _ = fares(s, goal, rows)
            (loss.mean() / args.gather_steps).backward()
            for w, v in zip(B.ways, (torch.zeros(many, device=dev).index_add_(0, k, loss.detach()) * many / len(loss)).tolist()):
                mean[w] = v if w not in mean else 0.99 * mean[w] + 0.01 * v
        if every:
            s, goal, i, k, _ = B.packed(every, "practice")
            loss, group, of = fares(s, goal, every)[0], i // (args.turns + args.whole), lambda v: torch.zeros(args.gather_steps, device=dev).index_add_(0, group, v)
            (of(loss) / of(torch.ones_like(loss))).mean().backward()
            for w, v in zip(B.ways, (torch.zeros(many, device=dev).index_add_(0, k, loss.detach()) * many / len(loss)).tolist()):
                old = 0.99 ** args.gather_steps
                mean[w] = v if w not in mean else old * mean[w] + (1 - old) * v
    for step in range(begin + 1, args.steps + 1):
        opt.zero_grad()
        short_of = False
        try:
            practise()
        except RuntimeError as e:
            if "out of memory" not in str(e) or left_out >= 40:
                keep()   # (what it has learned until here is not lost; but the log does not end with "done", and no test begins with it: gpu_lock.py --after)
                raise
            short_of = True
        if short_of:   # this step is left out (only here, where the error and all that it holds is gone, can its memory be freed)
            left_out += 1
            opt.zero_grad()
            gc.collect()
            if dev.type == "mps":
                torch.mps.empty_cache()
            print(f"step {step}: too little memory, left out", flush=True)
            continue
        torch.nn.utils.clip_grad_norm_(B.learned.values(), 1.0)
        if maps:
            torch.nn.utils.clip_grad_norm_(maps, 1.0)
        opt.step()
        sched.step()
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % 25 == 0:
            print(f"step {step} of {args.steps}: " + ", ".join(f"{w} {v:.3f}" for w, v in mean.items()) + f"; {(time.time() - t0) / (step - begin):.2f} s per step" + (f"; {torch.mps.current_allocated_memory() / 2**30:.2f} GB in use, {torch.mps.driver_allocated_memory() / 2**30:.2f} with the rest" if dev.type == "mps" else ""), flush=True)
        if step % args.look == 0 or step == args.steps:
            log.append({"step": step, "loss": dict(mean), "watched": look()})
            print(f"  after {step} steps, word for word: {tell(log[-1]['watched'])}", flush=True)
            keep()
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
        if args.resume_every and (step % args.resume_every == 0 or step == args.steps):
            keep_all(out / "resume.pt", vars(args), step=step, learned={k: v.detach().cpu() for k, v in {**B.learned, **dict(enumerate(maps))}.items()}, opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.getstate(), mean=mean, hands=hands, left_out=left_out, log=log)
    print("done", flush=True)


if __name__ == "__main__":
    main()
