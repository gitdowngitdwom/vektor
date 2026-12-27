"""Both practise. Until now Qwen thought as it always does, and SmolLM2 learned to feel what that means (reply.py). Here the one who asks learns, too, to have the question in mind so that the other one understands.

A small addition to Qwen's attention practises together with SmolLM2's: Qwen reads its own text and the question, its state at the end becomes 16 signs, SmolLM2 feels them behind its text and answers, and what was wrong with the
answer goes back through SmolLM2, through the signs, into Qwen. Nobody says what a sign should mean. They begin with what reply.py has learned. The question in English gets the same further practice behind the same texts.

    python3 -I together.py --out runs/reply-together --learn     # hours
    python3 -I together.py --out runs/reply-together --think     # what the practised Qwen has in mind, for the watched questions and those of the test (minutes)
    python3 -I reply.py --out runs/reply-together --test --ways "the name and signs;the name and the question" --into 12,16,20
    python3 -I together.py --out runs/reply-together --compare   # with the right text in front of SmolLM2, and with what was found, before and after
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reply import ASK, NAME, NOTHING, SIGNS, Answerer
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
        """What Qwen reads: its own text, and the question."""
        from real import pieces
        return [self.head + pieces(self.tok, texts[x["start"]])[0][:384] + self.ask(x["q"]) for x in some]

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
                if c % 320 == 0 and self.dev.type == "mps":
                    torch.mps.empty_cache()
        return torch.stack(out)


def learn(args, out):
    import torch
    import torch.nn.functional as F
    z, rng = torch.load(Path(args.reply) / "questions.pt", weights_only=False), random.Random(1)
    A, t0 = Answerer(args, z, torch.load(Path(args.reply) / "answerer.pt")), time.time()
    T, texts = Thinker(A.dev, args.rank), z["texts"]
    for model in (A.model, T.model):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    watch, rest = [x for x in z["practice"] if x["watched"]][:args.watched], [x for x in z["practice"] if not x["watched"]]
    if args.few:
        watch, rest = watch[:args.few], rest[:max(args.few, 300)]
    own, seen = T.rows(rest, texts), T.rows(watch, texts)
    m = T.all(seen[:16])
    print(f"what Qwen has in mind here and what reply.py had: {F.cosine_similarity(m, torch.stack([x['mind'] for x in watch[:16]]).float()).min():.4f} alike at least", flush=True)
    minds = torch.stack([x["mind"] for x in rest]).float().to(A.dev)   # what it had in mind when it was last asked
    A.signs.drawn(minds, 3)
    groups = [{"params": list(T.learned.values()), "lr": args.lr}, {"params": list(A.learned.values()), "lr": args.lr_answer}, {"params": list(A.felt.values()), "lr": args.lr_ear}, {"params": [A.signs.turn], "lr": args.lr_ear, "weight_decay": 0.0}]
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
        return {w: {"word for word": float(right[:, k].mean()), "nothing, behind the right text": float(silent[0, :, k].mean()), "behind a wrong one": float(silent[1, :, k].mean())} for k, w in enumerate(A.ways)}
    tell = lambda told: "; ".join(f"{w}: {v['word for word']:.1%} (nothing: {v['nothing, behind the right text']:.0%}, {v['behind a wrong one']:.0%})" for w, v in told.items())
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
            m = T.minds([own[i] for i in at])
            minds[torch.tensor(at, device=A.dev)] = m.detach()
            part = [{**rest[i], "mind": v} for i, v in zip(at, m)]
            astray = [bool(x["wrong"]) and rng.random() < args.astray for x in part]
            s, goal, i, k, far = A.packed([(x, texts[rng.choice(x["wrong"]) if a else x["end"]], NOTHING if a else x["gold"][0]) for x, a in zip(part, astray)], "practice", args.drop)
            loss = F.nll_loss(s, goal, reduction="none")
            ((loss.mean() + args.near * far) / args.gather_steps).backward()
            for w, v in zip(A.ways, (torch.zeros(many, device=A.dev).index_add_(0, k, loss.detach()) * many / len(loss)).tolist()):
                mean[w] = v if w not in mean else 0.99 * mean[w] + 0.01 * v
        for g in groups:
            torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0:
            A.signs.drawn(minds, 2)
        if step % 5 == 0 and A.dev.type == "mps":
            torch.mps.empty_cache()
        if step % 25 == 0:
            print(f"step {step} of {steps}: " + ", ".join(f"{w} {v:.3f}" for w, v in mean.items()) + f"; {(time.time() - t0) / step:.2f} s per step", flush=True)
        if step % args.look == 0 or step == steps:
            told = look()
            log.append({"step": step, "loss": dict(mean), "watched": told})
            print(f"  after {step} steps, word for word: {tell(told)}", flush=True)
            torch.save({"lora": {n: v.detach().cpu() for n, v in A.learned.items()}, "signs": A.signs.state(), "felt": {n: v.detach().cpu() for n, v in A.felt.items()}, "ears": {}}, out / "answerer.pt")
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
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    for step in ("learn", "think", "compare"):
        p.add_argument(f"--{step}", action="store_true")
    p.add_argument("--reply", default="runs/reply", help="the run that this one goes on from")
    p.add_argument("--ways", default=f"{SIGNS};{ASK}")
    p.add_argument("--who", default="S")
    p.add_argument("--into", default="12,16,20")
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
    for step in ("learn", "think", "compare"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
