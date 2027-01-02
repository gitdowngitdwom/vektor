"""SmolLM2 knows the question, too.

In all talks so far only Qwen knows what somebody wants to know in the end. SmolLM2 hears at every step what Qwen says: the words that it points at and sixteen signs, or a sentence. One Qwen that does everything by itself (alone.py) has the
whole question in front of it whenever it reads, and that is worth much: with it, it answers 58% of the single steps right, and 51% with a sentence that it has written for itself. People who work together both know the task. So here SmolLM2
gets the question once, in the beginning, as it was asked, and what has been found so far it knows anyway:

    <a passage>
    Question: <the whole question>
    Known: <the answers so far>
    About: <the words that Qwen points at>        (and here it feels the sixteen signs)
    Answer:

That is the toughest test for the signs, too. If both know the question, are the words that Qwen points at not enough? The same practice, behind the same passages: with the words and signs, with the words alone, and with an English sentence;
and beside them the words and signs without the question, as before, to see what the practice alone is worth. Qwen and the search stay as they are.

    python3 -I knows.py --out runs/knows --gather      # what Qwen says in every turn of its practice (some minutes)
    python3 -I knows.py --out runs/knows --learn       # some three hours
    python3 -I threads.py --out runs/threads-knows-names-and-signs --knows runs/knows --with-words --modes plan --width 1 --ways "names and signs"

And one Qwen by itself (--who Q)? It knows the question, but from its plan to its reading only words are left over; what it had in mind when it planned is gone. Here it gets that back: it feels its own sixteen signs, as SmolLM2 does. It goes on
from what it has learned in alone.py, and to feel the signs it begins with a straight map: from their 64 numbers to what the due sentence, beside the question and the words, would change in its state just before it answers. The same further
practice with the words alone stands beside it.

    python3 -I knows.py --out runs/self --learn --who Q --start runs/alone --says runs/knows --steps 1500

31 December, a rival that costs nothing. Both know how many steps a plan has, but nobody has told SmolLM2 at which one it is. With the whole question in front of it and only words beside it, it often gives the last answer at the first step
already, or at the last one something that would lead on. Is that all that the signs prevent? So with --step it is told ("Step: 1 of 2", in the line above the words), in all three ways alike, and practises that. The words alone without the
step stand beside them, to see what the further practice is worth.

    python3 -I knows.py --out runs/step --learn --step --start runs/knows --says runs/knows --steps 1000
    python3 -I threads.py --out runs/threads-step-words --knows runs/step --step --with-words --modes plan --width 1 --ways words

1 January 2027: with --people half of the turns are both steps of questions that people wrote (people.py). Here only SmolLM2 practises them, with what Qwen says there, which has not practised them; both together: onelook.py --people.

    python3 -I knows.py --out runs/people-knows --learn --start runs/knows --says runs/knows --people runs/people --steps 1000
"""
import argparse, gc, json, math, random, re, sys, time
from bisect import bisect
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import DONE, Asker
from reply import NOTHING, PARTS, SIGNS, WIDE, Answerer, Signs
from want import DEPTHS

WHOLE_SIGNS, WHOLE_WORDS, WHOLE_ASK, STEP_SIGNS, STEP_WORDS, STEP_ASK = KNOWING = ("the whole question, the words and signs", "the whole question and the words", "the whole question and a sentence",
                                                                                   "the whole question, the step, the words and signs", "the whole question, the step and the words", "the whole question, the step and a sentence")
STEPS = {WHOLE_SIGNS: STEP_SIGNS, WHOLE_WORDS: STEP_WORDS, WHOLE_ASK: STEP_ASK}   # (the same, and it is told at which step of the plan it is)
FEELING, PLAIN = (WHOLE_SIGNS, STEP_SIGNS), (WHOLE_WORDS, WHOLE_ASK, STEP_WORDS, STEP_ASK)
SHARED = 99   # (in a row: what the ways without signs that know the question begin with)


class Knowing(Answerer):
    """The answerer with the whole question, and with what has been found so far, in front of every message. The signs are felt as before, in front of the same layers, but by maps of their own."""
    heavy = True   # (its rows are long: see threads.py)

    def __init__(self, args, z, state=None):
        super().__init__(args, z, state)
        import torch
        self.who, self.new = args.who, bool(self.into) and f"{self.into[0]}" not in self.felt   # (new: it has never felt any signs)
        if self.signs is None:
            self.signs = Signs(None, self.dev, state["signs"])
        for l in self.into if self.new else ():
            self.felt[f"{l}"], self.felt[f"{l} always"] = (torch.zeros(*shape, device=self.dev).requires_grad_() for shape in ((PARTS * WIDE, self.model.config.hidden_size), (self.model.config.hidden_size,)))
        for k in [k for k in self.felt if not k.endswith("knows")]:   # (they begin with what it has learned without the question)
            if f"{k} knows" not in self.felt:
                self.felt[f"{k} knows"] = self.felt[k].detach().clone().requires_grad_()

    def feels(self, l):
        """In front of layer l: what the signs say is added where a message with signs ends, and to all of its other pieces, once, before the answer begins. self.put: (rows, where the message ends, the numbers of the signs, whether the
        question stands in front of it); self.along: (rows, the other pieces, which of these messages)"""
        import torch

        def f(module, a, kw):
            h = a[0]
            if self.put is None or h.shape[1] == 1:
                return None
            if self.put == "only looking":
                self.kept[l] = h
                return None
            rows, spots, z, knows = self.put
            says = lambda k: torch.where(knows[:, None], z @ self.felt[f"{k} knows"] + self.felt[f"{k} always knows"], z @ self.felt[k] + self.felt[f"{k} always"]).to(h.dtype)
            if l in self.into:
                h = h.index_put((rows, spots), h[rows, spots] + says(f"{l}"))
            if l in self.through and self.along is not None:
                r, j, which = self.along
                h = h.index_put((r, j), h[r, j] + says(f"{l} through")[which])
            return (h, *a[1:]), kw
        return f

    def felt_by(self, some, spot):
        import torch
        those = [(r, x, way in FEELING) for r, way, x in some if way in (SIGNS, *FEELING)]
        on_dev = lambda v: torch.tensor(v, device=self.dev)
        return (on_dev([r for r, *_ in those]), on_dev([spot] * len(those)), self.signs(None, z=torch.stack([x["numbers"] for _, x, _ in those]).float().to(self.dev))[0], on_dev([k for *_, k in those])) if those else None

    def said(self, way, x, side):
        if way not in KNOWING:
            return super().said(way, x, side)
        cut = lambda t, n: self.tok.decode(self.enc(t)[:n])
        now = len(x["known"]) + 1
        return self.enc(f"\nQuestion: {x['whole']}\nKnown: {'; '.join(x['known']) or 'nothing yet'}" + (f"\nStep: {now} of {max(now, x['of'])}" if way in STEPS.values() else "") + "\nAbout: " + (f"{cut(x['name'], 48)}; {x['q']}" if way in (WHOLE_ASK, STEP_ASK) else cut(x["short"], 96)) + "\nAnswer:")

    def packed(self, part, side, drop=0.0):
        """As in reply.py: the text stands in a row once, behind it every way of asking with the answer, and none of them sees another. But what the ways without signs that know the question begin with (the question itself) stands
        there once, too."""
        import torch
        rows, block, place, at, goal, along, far, on_dev = [], [], [], [], [], [], 0.0, lambda v: torch.tensor(v, device=self.dev)
        plain, feel = [way in PLAIN for way in self.ways], [k for k, way in enumerate(self.ways) if way in (SIGNS, *FEELING)]
        for r, (x, text, answer) in enumerate(part):
            ids, g, asks = self.cut(text), self.enc(f" {answer}") + [self.eos], [self.said(way, x, side) for way in self.ways]
            n, knowing = len(ids), [a for shares, a in zip(plain, asks) if shares]
            same = next((j for j, v in enumerate(zip(*knowing)) if len(set(v)) > 1), min(map(len, knowing)) - 1) if len(knowing) > 1 else 0
            ids, b, p = ids + (knowing[0][:same] if same else []), [0] * n + [SHARED] * same, list(range(n + same))
            for k, (shares, a) in enumerate(zip(plain, asks)):
                begin = same * shares
                a, first = a[begin:], n + begin
                along += [(r, len(ids) + j, feel.index(k) * len(part) + r) for j in range(len(a) - 1)] if k in feel else []
                at += [(r, len(ids) + len(a) - 1 + j, k) for j in range(len(g))]
                goal += g
                ids, b, p = ids + a + g[:-1], b + [k + 1] * (len(a) + len(g) - 1), p + list(range(first, first + len(a) + len(g) - 1))
            rows, block, place = rows + [ids], block + [b], place + [p]
        w = max(map(len, rows))
        w += -w % self.grid
        fill = lambda some, v: on_dev([x + [v] * (w - len(x)) for x in some])
        ids, b, p = fill(rows, self.eos), fill(block, -9), fill(place, 0)
        knows = torch.isin(b, on_dev([k + 1 for k, shares in enumerate(plain) if shares] + [SHARED]))
        on = torch.ones(w, w, dtype=torch.bool, device=self.dev).tril() & ((b[:, None] == 0) | (b[:, None] == b[:, :, None]) | (b[:, None] == SHARED) & knows[:, :, None])
        if feel:   # it stays there until the way back is done
            (z, far), ends = self.signs(None, z=torch.stack([x["numbers"] for x, *_ in part]).float().to(self.dev)), {(r, k): j for r, j, k in reversed(at)}
            self.put = on_dev([r for _ in feel for r in range(len(part))]), on_dev([ends[r, k] for k in feel for r in range(len(part))]), z.repeat(len(feel), 1), on_dev([self.ways[k] in FEELING for k in feel for _ in part])
            self.along = tuple(map(on_dev, zip(*along))) if self.through else None
        h = self.model.model(inputs_embeds=self.emb[ids], attention_mask=on[:, None], position_ids=p, use_cache=False).last_hidden_state
        i, j, k = self.at = tuple(on_dev(v) for v in zip(*at))
        return self.model.lm_head(h[i, j]).float().log_softmax(-1), on_dev(goal), i, k, far


    def begin(self, rows):
        """The straight map of a reader that has never felt the signs: from their numbers to what the due sentence changes in its state where the message ends, beside the question and the words (ridge regression over these rows)."""
        import torch
        ways, self.ways, told, X = self.ways, [WHOLE_WORDS, WHOLE_ASK], {l: [] for l in self.into}, []
        with torch.no_grad():
            for c in range(0, len(rows), 8):
                self.put = "only looking"
                self.packed(rows[c:c + 8], "practice")
                first = {}
                for i, j, k in zip(*(v.tolist() for v in self.at)):   # where every message ends
                    first.setdefault((i, k), j)
                n = len(rows[c:c + 8])
                for l in self.into:
                    h = self.kept[l].float()
                    told[l].append(torch.stack([h[i, first[i, 1]] - h[i, first[i, 0]] for i in range(n)]).cpu())
                X.append(self.signs(None, z=torch.stack([x["numbers"] for x, *_ in rows[c:c + 8]]).float().to(self.dev))[0].cpu())
                if c % 256 == 0 and self.dev.type == "mps":
                    torch.mps.empty_cache()
            X, note = torch.cat(X).double(), []
            mid = X.mean(0)
            for l in self.into:
                Y = torch.cat(told[l]).double()
                W = torch.linalg.solve((X - mid).T @ (X - mid) + 0.03 * len(X) * X.var(0).mean() * torch.eye(X.shape[1], dtype=X.dtype), (X - mid).T @ (Y - Y.mean(0)))
                note.append(1 - float(((Y - Y.mean(0) - (X - mid) @ W) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()))
                self.felt[f"{l} knows"].copy_(W.float()), self.felt[f"{l} always knows"].copy_((Y.mean(0) - mid @ W).float())
        self.ways, self.put, self.kept = ways, None, {}
        print(f"a straight map from {len(X)} turns: the signs explain {', '.join(f'{v:.0%}' for v in note)} of what the due sentence changes in front of the layers {self.into}", flush=True)


def reader(args, state, ways=()):
    """The one that reads, SmolLM2 or Qwen, as it is after the practice in here (or before it, with the state of onelook.py or alone.py)."""
    import torch
    who = state.get("who", "S")
    return Knowing(SimpleNamespace(who=who, ways=";".join(ways or ((WHOLE_SIGNS, WHOLE_WORDS) if who == "Q" else (WHOLE_SIGNS, WHOLE_WORDS, WHOLE_ASK, SIGNS))), into="16,18,20" if who == "Q" else "20,22,24", through="6,10,15" if who == "Q" else "", rank=16, cpu=args.cpu),
                   {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * 896)}]}, state)


def turns_of(args):
    """The turns to learn from and the watched ones with their passages, the wrong ones of the same folder, and those of the other turns, as far as the answer does not stand there (the same as in alone.py)."""
    import torch
    from real import norm
    z = torch.load(Path(args.run) / "chains.pt")
    texts = z["texts"]

    def turns(chains):
        some, passage = [], lambda t: texts[t["text"]] if t["text"] >= 0 else t["passage"]
        for c in chains:
            for t in c["turns"]:
                mine, a = passage(t), norm(t["a"])
                some.append({"q": c["q"], **t, "passage": mine, "long": len(c["turns"]), "hard": [p for p in map(passage, c["turns"]) if p != mine and a not in norm(p)], "wrong": [texts[i] for i in t["wrong"]]})
        return some
    more = [c for f, share in (("composed.pt", args.composed), ("further.pt", args.further)) if share for c in torch.load(Path(args.more) / f)[::round(1 / share)]]
    rest, watch = turns(z["practice"]), turns(z["watched"])
    old, wrote = torch.load(Path(args.first) / "thoughts.pt")["practice"], torch.load(args.wrote)   # what Qwen pointed at and wrote when it had seen every one of these questions only once: more like what it does with new ones
    for i, (x, names, words) in enumerate(zip(rest, old["names"], old["words"])):
        x["once"] = names, words, x["ask"] if norm(wrote.get(i, "")) in ("", DONE) else wrote[i]
    return rest + turns(more), watch


def gather(args, out):
    """What Qwen says in all of these turns, from one look each: now and then with the answers so far in sight, mostly as in a plan, and then with the answers in their places."""
    import torch
    from three import says
    (rest, watch), rng, t0, keep = turns_of(args), random.Random(0), time.time(), {}
    A = Asker(SimpleNamespace(rank=16, cpu=args.cpu), torch.load(Path(args.run) / "asker.pt"))
    if args.few:   # (a trial: the first turns of each)
        rest, watch = rest[:args.few], watch[:args.few]
    for side, some in (("rest", rest), ("watch", watch)):
        got = []
        for c in range(0, len(some), 4096):   # (it has much more in mind than what is kept here)
            part = some[c:c + 4096]
            got += [{"names": g["names"], "words": g["words"], "wanted": g["wanted"].half()} for g in says(A, part, [side == "watch" or bool(x["known"]) and rng.random() < args.plan for x in part])]
        keep[side] = {"names": [g["names"] for g in got], "words": [g["words"] for g in got], "wanted": torch.stack([g["wanted"] for g in got])}
        print(f"{side}: {len(got)} turns; {(time.time() - t0) / 60:.1f} minutes; for example {[(x['q'], x['known'], g['words'], x['ask']) for x, g in list(zip(some, got))[1:3]]}", flush=True)
    torch.save(keep, out / "says.pt")
    print("done", flush=True)


def learn(args, out):
    import torch
    import torch.nn.functional as F
    from onelook import numbers_of
    (rest, watch), said, rng, t0 = turns_of(args), torch.load(Path(args.says or out) / "says.pt"), random.Random(0), time.time()
    if not args.few and (len(rest), len(watch)) != (len(said["rest"]["names"]), len(said["watch"]["names"])):
        raise SystemExit("says.pt belongs to other turns")
    for some, s in ((rest, said["rest"]), (watch, said["watch"])):
        for x, names, words, wanted in zip(some, s["names"], s["words"], s["wanted"]):
            x["now"] = names, words, wanted
    rest = [x for x in rest if "now" in x]
    rest += [x for x in rest if "once" in x for _ in range({3: 1, 4: 3}.get(x["long"], 0))]   # (those of longer chains come more often)
    watch = [x for x in (watch[i] for i in sorted(random.Random(7).sample(range(len(watch)), min(len(watch), args.watched)))) if "now" in x]   # (the same as in onelook.py and alone.py)
    if args.people:
        from people import steps
        need, theirs = args.steps * args.gather_steps * args.turns, steps(args.people, "practice")
        mine = min(len(theirs), round(need * args.share))
        rest = rng.sample(rest, min(len(rest), need - mine)) + rng.sample(theirs, mine)
        watch += steps(args.people, "watched")
        print(f"{mine} of {len(rest)} turns are steps of questions that people wrote", flush=True)
        del theirs
    whose = list(dict.fromkeys(x.get("whose", "") for x in watch))   # (--people: their steps are watched as well, each kind for itself)
    log = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()] if args.go_on else []
    begin = log[-1]["step"] if log else 0
    rng.seed(begin)
    state = {"who": args.who, **torch.load((out if begin else Path(args.start)) / "answerer.pt")}
    B = reader(args, state if state["signs"] else {**state, "signs": torch.load(Path(args.numbers) / "answerer.pt")["signs"]}, (STEP_SIGNS, STEP_WORDS, *(() if args.who == "Q" else (STEP_ASK,)), WHOLE_WORDS) if args.step else ())
    dev, B.grid, many, none = B.dev, 32, len(B.ways), B.enc(f" {NOTHING}")[0]
    whole = numbers_of(SimpleNamespace(out=args.numbers, speaks=args.numbers, many_whole=args.many_whole), B, dev)
    if args.few:
        rest, whole = rng.sample(rest, min(len(rest), args.few)), whole[:args.few]
    size = said["rest"]["wanted"].float().std(0).to(dev)
    if B.new:
        some = rng.sample(rest, min(len(rest), args.straight))
        B.begin([({"q": x["ask"], "name": x["now"][0], "short": x["now"][1], "beside": x["now"][1], "numbers": x["now"][2], "whole": x["q"], "known": x["known"], "of": x["long"]}, x["passage"], x["a"]) for x in sorted(some, key=lambda x: len(x["passage"]))])
    B.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    groups = [{"params": list(B.learned.values()), "lr": args.lr}, {"params": list(B.felt.values()), "lr": args.lr_ear}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    pick, size_of = random.Random(5), {}
    lost = [pick.choice(x["hard"] or x["wrong"]) for x in watch]   # for the watched turns: one of the wrong passages, a hard one if there is any

    def blurred(said, x):
        """With new questions Qwen points at exactly the right words less often than with those of its practice. So now and then a word is missing here, or one from the question too much. (People's questions are new to it: nothing has to be put in there.)"""
        if "whose" in x or rng.random() >= args.blur:
            return said
        w, more = said.split(), [v for v in re.findall(r"[^\W_]{4,}", " ".join([x["q"], *x["known"]])) if v not in said]
        if len(w) > 1 and rng.random() < 0.6:
            w.pop(rng.randrange(len(w)))
        elif more:
            w.insert(rng.randrange(len(w) + 1), rng.choice(more))
        return " ".join(w)

    def look():
        """The watched turns, with what Qwen says in its plan, and with the sentence that is due. Behind the right passage: is every piece of the answer the likeliest one? And how often "nothing" is, there and behind a wrong one."""
        B.model.eval()
        right, silent, order = np.zeros((len(watch), many)), np.zeros((2, len(watch), many)), sorted(range(len(watch)), key=lambda i: len(watch[i]["passage"]))
        with torch.no_grad():
            for astray in (0, 1):
                for c in range(0, len(order), 8):
                    part, rows = order[c:c + 8], []
                    for i in part:
                        x, (names, words, wanted) = watch[i], watch[i]["now"]
                        rows.append(({"q": x["ask"], "name": names, "short": words, "beside": words, "numbers": wanted, "whole": x["q"], "known": x["known"], "of": x["long"]}, lost[i] if astray else x["passage"], x["a"]))
                    s, goal, i, k, _ = B.packed(rows, "practice")
                    first = torch.ones(len(i), dtype=torch.bool, device=dev)
                    first[1:] = (i[1:] != i[:-1]) | (k[1:] != k[:-1])
                    silent[astray, part] = s[first, none].exp().view(len(part), many).cpu().numpy() > 0.5
                    if not astray:
                        right[part] = torch.zeros(len(part), many, device=dev).index_put_((i, k), (s.argmax(1) != goal).float(), accumulate=True).cpu().numpy() == 0
                if dev.type == "mps":
                    torch.mps.empty_cache()
        B.put = B.along = None
        of = {g: [i for i, x in enumerate(watch) if x.get("whose", "") == g] for g in whose}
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
    shelf = [sorted((pieces(t), i, t) for i, x in enumerate(whole) for t in ([rng.choice(x["wrong"])] if wrong and x["wrong"] else [] if wrong else [x["text"]])) for wrong in (False, True)]

    def beside(n):
        """A whole question with a passage of about so many pieces, the right one or a wrong one."""
        wrong = rng.random() < args.astray
        a, b = bisect(shelf[wrong], (n - 24,)), bisect(shelf[wrong], (n + 8,))
        a = max(0, min(a, b - 40))
        _, i, t = shelf[wrong][min(len(shelf[wrong]) - 1, rng.randrange(a, max(b, a + 40)))]
        x = whole[i]
        led = [x["name"]] if args.people and x["two"] else []   # (what had to be found first is known then)
        return {"q": x["q"], "name": x["name"], "short": x["short"], "beside": x["short"], "numbers": x["numbers"].to(dev), "whole": x["q"], "known": led, "of": 1 + len(led)}, t, NOTHING if wrong else x["gold"]
    now_at = look()
    log = log or [{"step": 0, "watched": now_at}]
    print(f"{len(rest)} turns and {len(whole)} whole questions to learn from, {args.steps} steps, {sum(v.numel() for g in groups for v in g['params']):,} numbers; {len(watch)} watched\n  {f'at step {begin}, from where it goes on' if begin else 'before'}, word for word: {tell(now_at)}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    mean, hands, left_out, t0 = dict(log[-1].get("loss", {})), deal(), 0, time.time()

    def keep():
        torch.save({"who": args.who, "lora": {n: v.detach().cpu() for n, v in B.learned.items()}, "signs": B.signs.state(), "felt": {n: v.detach().cpu() for n, v in B.felt.items()}, "ears": {}}, out / "answerer.pt")

    def practise():
        """One step's reading and its way back. All that it makes lives only in here: when the memory does not suffice, nothing of it may stay."""
        nonlocal hands
        for _ in range(args.gather_steps):
            hands = hands or deal()
            hand, rows = hands.pop(), []
            n = max(pieces(t or rest[i]["passage"]) for i, t in hand)
            for i, text in hand:
                x, known = rest[i], list(rest[i]["known"])
                names, words, asks = x["once"] if "once" in x and rng.random() < 0.5 else (*x["now"][:2], x["ask"])
                if known and rng.random() < args.nothing:   # (in a plan nobody asks again when there was nothing: it goes on without)
                    known[rng.randrange(len(known))] = NOTHING
                short, z = blurred(words, x), x["now"][2].float().to(dev)   # (with new questions its signs are less exact, too)
                rows.append(({"q": asks, "name": blurred(names, x), "short": short, "beside": short, "numbers": z + (args.noise if "whose" not in x else 0) * size * torch.randn_like(z), "whole": x["q"], "known": known, "of": x["long"]}, text or x["passage"], NOTHING if text else x["a"]))
            rows += [beside(n) for _ in range(args.whole)]
            long = max(pieces(t) + sum(len(B.said(way, x, "practice")) for way in B.ways) + len(B.ways) * len(B.enc(f" {a}")) for x, t, a in rows)
            B.model.train(long * len(rows) > args.plain)   # (there is no dropout in it; "train" means only that the steps are not kept but taken again on the way back)
            s, goal, _, k, _ = B.packed(rows, "practice")
            loss = F.nll_loss(s, goal, reduction="none")
            (loss.mean() / args.gather_steps).backward()
            for w, v in zip(B.ways, (torch.zeros(many, device=dev).index_add_(0, k, loss.detach()) * many / len(loss)).tolist()):
                mean[w] = v if w not in mean else 0.99 * mean[w] + 0.01 * v
    for step in range(begin + 1, begin + args.steps + 1):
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
            left_out, B.put, B.along = left_out + 1, None, None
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
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % 25 == 0:
            print(f"step {step} of {begin + args.steps}: " + ", ".join(f"{w} {v:.3f}" for w, v in mean.items()) + f"; {(time.time() - t0) / (step - begin):.2f} s per step" + (f"; {torch.mps.current_allocated_memory() / 2**30:.2f} GB in use, {torch.mps.driver_allocated_memory() / 2**30:.2f} with the rest" if dev.type == "mps" else ""), flush=True)
        if step % args.look == 0 or step == begin + args.steps:
            log.append({"step": step, "loss": dict(mean), "watched": look()})
            print(f"  after {step} steps, word for word: {tell(log[-1]['watched'])}", flush=True)
            keep()
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--gather", action="store_true")
    p.add_argument("--learn", action="store_true")
    p.add_argument("--go-on", action="store_true", help="with --learn: from what lies in --out, --steps more; the optimizer begins anew, and the change grows smaller and smaller towards the end")
    p.add_argument("--step", action="store_true", help="with --learn: it is told as well at which step of the plan it is (then with --start runs/knows)")
    p.add_argument("--says", default="", help="where says.pt lies (--gather), if not in --out")
    p.add_argument("--run", default="runs/converse-3", help="the asker, and the questions (converse.py)")
    p.add_argument("--who", default="S", choices=("S", "Q"), help="who reads: SmolLM2, or Qwen itself")
    p.add_argument("--start", default="runs/one-look", help="the one that answers, as it is so far (onelook.py; with --who Q alone.py)")
    p.add_argument("--numbers", default="runs/one-look", help="where the numbers behind the signs of the whole questions lie, and what the signs are (onelook.py)")
    p.add_argument("--straight", type=int, default=2000, help="so many turns for the straight map of a reader that has never felt the signs")
    p.add_argument("--first", default="runs/converse", help="what Qwen pointed at after its first practice (converse.py --think)")
    p.add_argument("--wrote", default="runs/one-look/sentences.pt", help="and what it wrote then (onelook.py --write)")
    p.add_argument("--more", default="runs/converse-2", help="further chains of questions (chains.py; converse.py --further)")
    p.add_argument("--composed", type=float, default=0.5, help="this share of the questions of chains.py is among the turns, too")
    p.add_argument("--further", type=float, default=0.33, help="and this share of the further chains")
    p.add_argument("--plan", type=float, default=0.7, help="so often a later turn comes as in a plan")
    p.add_argument("--people", default="", help="with --learn: it practises both steps of questions that people wrote, too (people.py)")
    p.add_argument("--share", type=float, default=0.5, help="with --people: so many of the turns are theirs")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--turns", type=int, default=3, help="so many turns at once")
    p.add_argument("--whole", type=int, default=1, help="and so many whole questions")
    p.add_argument("--gather-steps", type=int, default=4, help="so many times per step")
    p.add_argument("--plain", type=int, default=1600, help="up to about so many pieces at once every step of its reading stays in memory; with more it takes the steps twice, which is slower, but fits")
    p.add_argument("--many-whole", type=int, default=5000, help="as many as in --numbers (its whole.pt)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-ear", type=float, default=2e-4)
    p.add_argument("--astray", type=float, default=0.35, help="so often the passage is a wrong one")
    p.add_argument("--nothing", type=float, default=0.1, help="so often one of the answers so far is nothing")
    p.add_argument("--blur", type=float, default=0.35, help="so often a word of the names, and of the pointed words, is missing or too much")
    p.add_argument("--noise", type=float, default=0.35, help="so much is added to the numbers of the signs by chance, in parts of how widely they spread")
    p.add_argument("--look", type=int, default=500)
    p.add_argument("--watched", type=int, default=200, help="so many of the watched turns are looked at")
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("gather", "learn"):
        if getattr(args, step):
            about[step + ", going on" * (step == "learn" and args.go_on)] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
