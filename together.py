"""Both practise. Until now Qwen thought as it always does, and SmolLM2 learned to feel what that means (reply.py). Here the one who asks learns, too, to have the question in mind so that the other one understands.

A small addition to Qwen's attention practises together with SmolLM2's: Qwen reads its own text and the question, its state at the end becomes 16 signs, SmolLM2 feels them behind its text and answers, and what was wrong with the
answer goes back through SmolLM2, through the signs, into Qwen. Nobody says what a sign should mean. They begin with what reply.py has learned. The question in English gets the same further practice behind the same texts.

    python3 -I together.py --out runs/reply-together --learn     # hours
    python3 -I together.py --out runs/reply-alone --learn --alone   # the control: SmolLM2 practises on alone with the same questions in the same order
    python3 -I together.py --out runs/reply-together --think     # what the practised Qwen has in mind, for the watched questions and those of the test (minutes)
    python3 -I reply.py --out runs/reply-together --test --ways "the name and signs;the name and the question" --into 12,16,20
    python3 -I together.py --out runs/reply-together --compare   # with the right text in front of SmolLM2, and with what was found, before and after

In a conversation nobody tells Qwen the next question. It has the whole question and what is known so far, and has to have in mind what is needed next. Before the two practise such turns Qwen can practise alone (half an hour): it learns to have in
mind then what it has in mind when somebody does tell it the next question.

    python3 -I together.py --out runs/reply-three --reply runs/reply-three --thinker runs/together-more/thinker.pt --prepare
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reply import ASK, NAME, NOTHING, SIGNS, Answerer, Signs
from want import DEPTHS, VOCABULARIES


class Thinker:
    """Qwen with a small addition, and what it has in mind at the end of a question behind its own text."""

    def __init__(self, dev, rank, state=None, dtype=None):
        import torch
        import writer
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from vote import PROMPTS
        self.dev, self.tok = dev, AutoTokenizer.from_pretrained(VOCABULARIES["Q"])
        self.model = AutoModelForCausalLM.from_pretrained(VOCABULARIES["Q"], dtype=dtype or (torch.float32 if dev.type == "cpu" else torch.bfloat16)).to(dev).eval()
        self.learned, self.eos = writer.add(self.model, rank, dev, state), self.tok.eos_token_id
        enc = lambda t: self.tok(t, add_special_tokens=False)["input_ids"]
        self.head, self.ask = enc(PROMPTS["one"][0]), lambda q: enc(PROMPTS["three"][1].format(q=q))

    def rows(self, some, texts):
        """What Qwen reads: its own text, if it has one, and the question; in a conversation what is known so far, and the whole question."""
        from real import pieces
        return [self.turn(x["whole"], x["known"]) if "whole" in x else self.head + (pieces(self.tok, texts[x["start"]])[0][:384] if x["start"] is not None else []) + self.ask(x["q"]) for x in some]

    def turn(self, q, known):
        return self.head + self.tok(f" Known: {'; '.join(known) or 'nothing yet'}", add_special_tokens=False)["input_ids"] + self.ask(q)

    def minds(self, rows):
        import torch
        import torch.nn.functional as F
        w = max(map(len, rows))
        w += -w % 64
        got = self.model.model(input_ids=torch.tensor([x + [self.eos] * (w - len(x)) for x in rows], device=self.dev), use_cache=False, output_hidden_states=True).hidden_states
        each, end = torch.arange(len(rows), device=self.dev), torch.tensor([len(x) - 1 for x in rows], device=self.dev)
        return torch.cat([F.layer_norm(got[d][each, end].float(), (got[d].shape[-1],)) for d in DEPTHS], 1)

    def all(self, rows, at_once=8):
        import torch
        order, out = sorted(range(len(rows)), key=lambda i: len(rows[i])), [None] * len(rows)
        with torch.no_grad():
            for c in range(0, len(order), at_once):
                part = order[c:c + at_once]
                for i, m in zip(part, self.minds([rows[i] for i in part]).cpu()):
                    out[i] = m
                if (c % 64 == 0 or c + at_once >= len(order)) and self.dev.type == "mps":
                    torch.mps.empty_cache()
        return torch.stack(out)


def prepare(args, out):
    """Qwen alone, before both practise turns. The goal is what it has in mind when it is told the next question, as numbers in the directions that become signs; what it has in mind for all other questions should stay."""
    import torch
    z, rng, t0 = torch.load(Path(args.reply) / "questions.pt", weights_only=False), random.Random(5), time.time()
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    T, S, texts = Thinker(dev, args.rank, torch.load(args.thinker) if args.thinker else None), Signs(None, dev, torch.load(Path(args.start or args.reply) / "answerer.pt")["signs"]), z["texts"]
    turns, other = ([x for x in z["practice"] if ("whole" in x) == a] for a in (True, False))
    watch, turns, other = [x for x in turns if x["watched"]], [x for x in turns if not x["watched"]], [x for x in other if not x["watched"]]
    if args.few:
        watch, turns, other = watch[:args.few], turns[:args.few], other[:args.few]
    other = rng.sample(other, min(len(other), len(turns) // 3))
    inside = lambda m: S.inside(m.to(dev)).detach()
    plainly = lambda some: [T.head + T.ask(x["q"]) for x in some]
    rows, seen = T.rows(turns, texts) + T.rows(other, texts), T.rows(watch, texts)
    goal, told, turn = torch.cat([inside(T.all(plainly(turns), 32)), inside(T.all(rows[len(turns):], 16))]), inside(T.all(plainly(watch), 32)), S.turn.detach()
    T.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def look():
        """How much of what it has in mind when it is told the next question it has in mind without that; and how many of the signs are the same."""
        T.model.eval()
        x = inside(T.all(seen, 32))
        a, b = x @ turn, told @ turn
        return 1 - float(((a - b) ** 2).sum() / ((b - b.mean(0)) ** 2).sum()), float((S.kinds(a.view(len(a), S.parts, -1)) == S.kinds(b.view(len(b), S.parts, -1))).float().mean())
    opt, steps = torch.optim.AdamW(T.learned.values(), lr=args.lr, weight_decay=0.01), args.steps or args.rounds * len(rows) // 16
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    print(f"{len(turns)} turns and {len(other)} other questions, {steps} steps; {len(watch)} watched turns; before: {look()[0]:.1%} of what the next question makes of its numbers, {look()[1]:.1%} of the signs; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    mean, pile, log = {}, [], []
    for step in range(1, steps + 1):
        if len(pile) < 16:
            pile = sorted(rng.sample(range(len(rows)), len(rows)), key=lambda i: len(rows[i]) // 32)
            pile = [i for c in rng.sample(range(0, len(pile) - 15, 16), len(pile) // 16) for i in pile[c:c + 16]]
        at, pile = pile[:16], pile[16:]
        T.model.train()
        x, y = S.inside(T.minds([rows[i] for i in at])), goal[torch.tensor(at, device=dev)]
        loss = ((x - y) @ turn).pow(2).mean() + 0.1 * (x - y).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(T.learned.values(), 1.0)
        opt.step()
        sched.step()
        mean["loss"] = 0.98 * mean.get("loss", loss.item()) + 0.02 * loss.item()
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % 100 == 0:
            print(f"step {step} of {steps}: {mean['loss']:.3f}; {(time.time() - t0) / step:.2f} s per step", flush=True)
        if step % args.look == 0 or step == steps:
            told_of, same = look()
            log.append({"step": step, "loss": mean["loss"], "of the numbers": told_of, "the same signs": same})
            print(f"  after {step} steps: {told_of:.1%} of what the next question makes of its numbers, {same:.1%} of the signs", flush=True)
            torch.save({n: v.detach().cpu() for n, v in T.learned.items()}, out / "thinker-prepared.pt")
            (out / "log-prepare.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def learn(args, out):
    import torch
    import torch.nn.functional as F
    z, rng = torch.load(Path(args.reply) / "questions.pt", weights_only=False), random.Random(1)
    A, t0 = Answerer(args, z, torch.load(Path(args.reply) / "answerer.pt")), time.time()
    T, texts = Thinker(A.dev, args.rank, torch.load(args.thinker) if args.thinker else None), z["texts"]
    for l in A.into:   # places where nothing has been felt so far begin with nothing
        for k, shape in ((f"{l}", (A.signs.turn.shape[1], A.model.config.hidden_size)), (f"{l} always", (A.model.config.hidden_size,))):
            if k not in A.felt:
                A.felt[k] = torch.zeros(*shape, device=A.dev).requires_grad_()
    for model in (A.model, T.model):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    watch, rest = [x for x in z["practice"] if x["watched"]][:args.watched], [x for x in z["practice"] if not x["watched"]]
    if args.few:
        watch, rest = watch[:args.few], rest[:max(args.few, 300)]
    own, seen, drawn = T.rows(rest, texts), T.rows(watch, texts), list(range(len(rest)))
    m = T.all(seen[:16])
    if args.thinker:   # Qwen has practised before, so it has other things in mind than the file says (8,000 questions are enough to draw the kinds of signs from)
        drawn = sorted(random.Random(4).sample(drawn, min(len(drawn), 8000)))
        for i, v in zip(drawn, T.all([own[i] for i in drawn])):
            rest[i]["mind"] = v.half()
    print(f"what Qwen has in mind here and what reply.py had: {F.cosine_similarity(m, torch.stack([x['mind'] for x in watch[:16]]).float()).min():.4f} alike at least", flush=True)
    inside, spot = torch.cat([A.signs.inside(torch.stack([rest[i]["mind"] for i in drawn[c:c + 1000]]).float().to(A.dev)) for c in range(0, len(drawn), 1000)]), {i: n for n, i in enumerate(drawn)}   # what it had in mind when it was last asked, in the directions that count
    A.signs.drawn(None, 3, inside)
    plainly = {i: T.head + T.ask(x["q"]) for i, x in enumerate(rest) if args.plain and "whole" in x}   # turns, with the next question told
    groups = ([] if args.alone else [{"params": list(T.learned.values()), "lr": args.lr}]) + [{"params": list(A.learned.values()), "lr": args.lr_answer}, {"params": list(A.felt.values()), "lr": args.lr_ear}, {"params": [A.signs.turn], "lr": args.lr_ear, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = args.steps or args.rounds * len(rest) // (args.batch * args.gather_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    none, many = A.enc(f" {NOTHING}")[0], len(A.ways)

    def look():
        """Behind the right text of every watched question: is every piece of the answer the likeliest one? And how often it would say "nothing", there and behind a wrong text."""
        A.model.eval(), T.model.eval()
        now = T.all(seen)
        some = [{**x, "mind": v} for x, v in zip(watch, now)]
        right, silent = np.zeros((len(watch), many)), np.zeros((2, len(watch), many))
        order = sorted(range(len(watch)), key=lambda i: len(texts[watch[i]["end"]]))
        with torch.no_grad():
            for turn in (0, 1):
                for c in range(0, len(order), 4):
                    part = order[c:c + 4]
                    s, goal, i, k, _ = A.packed([(some[j], texts[watch[j]["wrong"][0] if turn else watch[j]["end"]], watch[j]["gold"][0]) for j in part], "practice")
                    first = torch.ones(len(i), dtype=torch.bool, device=A.dev)
                    first[1:] = (i[1:] != i[:-1]) | (k[1:] != k[:-1])
                    silent[turn, part] = s[first, none].exp().view(len(part), many).cpu().numpy() > 0.5
                    if not turn:
                        right[part] = torch.zeros(len(part), many, device=A.dev).index_put_((i, k), (s.argmax(1) != goal).float(), accumulate=True).cpu().numpy() == 0
        kinds = np.array([x.get("kind", "") for x in watch])
        return {w: {"word for word": float(right[:, k].mean()), "nothing, behind the right text": float(silent[0, :, k].mean()), "behind a wrong one": float(silent[1, :, k].mean()),
                    **({"by kind": {str(n): float(right[kinds == n, k].mean()) for n in dict.fromkeys(kinds)}} if len(set(kinds)) > 1 else {})} for k, w in enumerate(A.ways)}
    tell = lambda told: "; ".join(f"{w}: {v['word for word']:.1%} (nothing: {v['nothing, behind the right text']:.0%}, {v['behind a wrong one']:.0%}" + "".join(f"; {n} {r:.1%}" for n, r in v.get("by kind", {}).items()) + ")" for w, v in told.items())
    print(f"{len(rest)} questions to learn from, {steps} steps, {sum(v.numel() for g in groups for v in g['params']):,} numbers; {len(watch)} watched\n  before, word for word: {tell(look())}", flush=True)
    mean, pile, log = {}, [], []
    for step in range(1, steps + 1):
        opt.zero_grad()
        A.model.train(), T.model.train()   # (there is no dropout in them; only so the steps are not kept)
        for _ in range(args.gather_steps):
            if len(pile) < args.batch:   # texts of similar length together, in chance order
                pile = sorted(rng.sample(range(len(rest)), len(rest)), key=lambda i: (len(own[i]) // 64, len(texts[rest[i]["end"]]) // 128))
                pile = [i for c in rng.sample(range(0, len(pile) - args.batch + 1, args.batch), len(pile) // args.batch) for i in pile[c:c + args.batch]]
            at, pile = pile[:args.batch], pile[args.batch:]
            if args.alone:   # the control: the same questions in the same order for SmolLM2, and Qwen thinks as before
                m = torch.stack([rest[i]["mind"] for i in at]).float().to(A.dev)
            else:
                m = T.minds([own[i] for i in at])
                known = [n for n, i in enumerate(at) if i in spot]
                if known:
                    inside[torch.tensor([spot[at[n]] for n in known], device=A.dev)] = A.signs.inside(m.detach()[known])
            part = [{**rest[i], "mind": v} for i, v in zip(at, m)]
            astray = [bool(x["wrong"]) and rng.random() < args.astray for x in part]
            s, goal, i, k, far = A.packed([(x, texts[rng.choice(x["wrong"]) if a else x["end"]], NOTHING if a else x["gold"][0]) for x, a in zip(part, astray)], "practice", args.drop)
            loss, like, plain = F.nll_loss(s, goal, reduction="none"), 0.0, 0.0
            told = [n for n, j in enumerate(at) if j in plainly]
            if told and not args.alone:   # what it would have in mind if somebody told it the next question
                with torch.no_grad():
                    y = A.signs.inside(T.minds([plainly[at[n]] for n in told]))
                plain = ((A.signs.inside(m[told]) - y) @ A.signs.turn.detach()).pow(2).mean()
                mean["unplain"] = 0.99 * mean.get("unplain", plain.item()) + 0.01 * plain.item()
            if args.like:   # what SmolLM2 would say piece by piece if it had been asked in English is what every other message should make it say
                english = s[k == A.ways.index(ASK)].detach()
                each = {way: (english.exp() * (english - s[k == n])).sum(1).mean() for n, way in enumerate(A.ways) if way != ASK}
                like = sum(each.values()) * 2 / many
                mean["unlike"] = 0.99 * mean.get("unlike", each[SIGNS].item()) + 0.01 * each[SIGNS].item()
            ((loss.mean() + args.near * far + args.like * like + args.plain * plain * len(told) / len(at)) / args.gather_steps).backward()
            for w, v in zip(A.ways, (torch.zeros(many, device=A.dev).index_add_(0, k, loss.detach()) * many / len(loss)).tolist()):
                mean[w] = v if w not in mean else 0.99 * mean[w] + 0.01 * v
        for g in groups:
            torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0:
            A.signs.drawn(None, 2, inside)
        if step % 5 == 0 and A.dev.type == "mps":
            torch.mps.empty_cache()
        if step % 25 == 0:
            print(f"step {step} of {steps}: " + ", ".join(f"{w} {v:.3f}" for w, v in mean.items()) + f"; {(time.time() - t0) / step:.2f} s per step", flush=True)
        if step % args.look == 0 or step == steps:
            told = look()
            log.append({"step": step, "loss": dict(mean), "watched": told})
            print(f"  after {step} steps, word for word: {tell(told)}", flush=True)
            torch.save({"lora": {n: v.detach().cpu() for n, v in A.learned.items()}, "signs": A.signs.state(), "felt": {n: v.detach().cpu() for n, v in A.felt.items()}, "ears": {}}, out / "answerer.pt")
            if not args.alone:
                torch.save({n: v.detach().cpu() for n, v in T.learned.items()}, out / "thinker.pt")
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def think(args, out):
    """The questions once more, with what the practised Qwen has in mind now."""
    import torch
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    z, T = torch.load(Path(args.reply) / "questions.pt", weights_only=False), Thinker(dev, args.rank, torch.load(out / "thinker.pt"))
    for key, some, texts in (("practice", [x for x in z["practice"] if x["watched"]], z["texts"]), ("test", z["test"], z["library"])):
        for x, m in zip(some, T.all(T.rows(some, texts))):
            x["mind"] = m.half()
        print(key, len(some), "questions", flush=True)
    if args.also:   # practice questions for those who want to join (newcomer.py and listener.py take the same ones)
        rest = [x for x in z["practice"] if not x["watched"]]
        some = [rest[i] for i in torch.randperm(len(rest), generator=torch.Generator().manual_seed(7))[:args.also].tolist()]
        for x, m in zip(some, T.all(T.rows(some, z["texts"]))):
            x["mind"] = m.half()
        print("practice", len(some), "questions", flush=True)
    torch.save(z, out / "questions.pt")
    if not (out / "found.pt").exists():
        (out / "found.pt").symlink_to(Path("..") / Path(args.reply).name / "found.pt")
    print("done", flush=True)


def compare(args, out):
    import torch
    rng, found = np.random.default_rng(0), torch.load(Path(args.reply) / "found.pt", weights_only=False)
    old, new = ([json.loads(x) for x in open(Path(r) / "test-answers.jsonl")] for r in (args.reply, out))
    place = f"{NAME} and 24 bytes of the reader's own vector and the sender's own places"

    def right(rows, way, finds=None):
        """Right answers, with the right text or with the text that a way of asking has found first."""
        return np.array([float(r["ways"][way][str(r["end"])][1]) for r in rows]) if finds is None else np.mean([[float(r["ways"][way][str(int(t[0]))][1]) for r, t in zip(rows, draw[1])] for draw in found[finds]], 0)
    res, hits = {}, {}
    for what, finds in (("with the right text", None), ("with what the name and 24 signs find", place)):
        for who, rows in (("only SmolLM2 has practised", old), ("both have practised", new)):
            for way in (SIGNS, ASK):
                hits[what, who, way] = right(rows, way, finds)
        res[what] = {f"{way}, {who}": float(v.mean()) for (w, who, way), v in hits.items() if w == what}
        b, a, e, e0 = (hits[what, who, way] for who, way in (("both have practised", SIGNS), ("only SmolLM2 has practised", SIGNS), ("both have practised", ASK), ("only SmolLM2 has practised", ASK)))
        for name, x, y in (("signs, both minus before", b, a), ("signs minus the question in English, both", b, e), ("signs, both, minus the question in English before", b, e0)):
            d = 100 * (x - y)
            m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
            res[what][name] = f"{d.mean():+.1f} ({np.percentile(m, 2.5):.1f} to {np.percentile(m, 97.5):.1f})"
        print(what, "\n  " + "\n  ".join(f"{k}: {v if isinstance(v, str) else format(v, '.1%')}" for k, v in res[what].items()), flush=True)
    (out / "before-after.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    for step in ("prepare", "learn", "think", "compare"):
        p.add_argument(f"--{step}", action="store_true")
    p.add_argument("--reply", default="runs/reply", help="the run that this one goes on from")
    p.add_argument("--thinker", default="", help="with --learn: Qwen goes on from this addition, too")
    p.add_argument("--alone", action="store_true", help="with --learn: only SmolLM2 practises, everything else is the same (the control)")
    p.add_argument("--also", type=int, default=0, help="with --think: so many practice questions as well")
    p.add_argument("--ways", default=f"{SIGNS};{ASK}")
    p.add_argument("--who", default="S")
    p.add_argument("--into", default="12,16,20")
    p.add_argument("--through", default="", help="with --learn: the signs are added to every other piece of the message, too, in front of these layers (they begin with nothing)")
    p.add_argument("--like", type=float, default=0.0, help="with --learn: how much it counts that the signs make SmolLM2 say what the question in English makes it say")
    p.add_argument("--plain", type=float, default=0.0, help="with --learn: how much it counts that Qwen has in mind in a turn what it would have in mind if it were told the next question")
    p.add_argument("--start", default="", help="with --prepare: the run whose signs are spoken, if --reply is only the questions")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--gather-steps", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4, help="for the one who asks")
    p.add_argument("--lr-answer", type=float, default=1e-4, help="for the one who answers, who has practised before")
    p.add_argument("--lr-ear", type=float, default=5e-4)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--near", type=float, default=0.1)
    p.add_argument("--astray", type=float, default=0.2)
    p.add_argument("--look", type=int, default=115)
    p.add_argument("--watched", type=int, default=193)
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cpu:
        import run
        import torch
        run.pick_device = lambda: torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("prepare", "learn", "think", "compare"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
