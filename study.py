"""Practice for the really big one: does it still need SmolLM2 when it has learned to read a whole folder?

Qwen2.5-7B has practised nothing of ours, and it is right more often with what SmolLM2 has found than with the whole folder (scout.py). That may only say that nobody has ever shown it how to read a folder in which most is beside the point. So it practises both ways:
once with what SmolLM2 has found in front of it, and once with the whole folder. The same questions in the same order, as many steps, additions of the same size to its attention, and then the same tests. This is the rival that could still take the result away.

At home: 3,000 practice questions, half of them put together from single ones (MuSiQue), half written by people (HotpotQA, none that our small ones have practised). SmolLM2 follows its four threads for each of them, just as in the tests (jobs/study-mac.sh):
    python3 -I study.py --questions --out runs/converse-study                            # five parts of 600 questions, runs/converse-study-0 to -4
On a rented card (cloud.py, jobs/study.txt), where the big one needs no rounding:
    study.py --learn runs/scout-study-0,...,runs/scout-study-4 --see finds --out runs/study-finds
    study.py --read runs/scout-fresh,runs/scout-fresh-other --see finds --with runs/study-finds --out runs/study-finds-reads      # writes said-7B-practised-finds.jsonl beside what scout.py has written
    study.py --read runs/scout-fresh,runs/scout-fresh-other --see "finds;all" --with-shots runs/scout-shots.json --out runs/study-none      # the same, not rounded, without practice, with the six worked examples
    study.py --learn ... --see mixed --out runs/study-folder                                                              # the whole folder in chance order: in the order of our files the right passages of people's questions always stand first
    study.py --read ... --model Qwen/Qwen2.5-32B-Instruct --name 32B ...                                                                      # and still bigger ones
Then at home: python3 -I scout.py --tell runs/scout-fresh
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def questions(args):
    """Practice questions as the tests have them: every one with its folder, in parts of which each is a run of its own for threads.py."""
    import os
    from types import SimpleNamespace
    import torch
    from converse import WAYS, Knower
    rng, some = random.Random(0), []
    z, more = torch.load("runs/converse-3/chains.pt", weights_only=False), torch.load("runs/people-more/chains.pt", weights_only=False)["practice"]
    did = {c["q"] for v in torch.load("runs/people/chains.pt", weights_only=False).values() for c in v}
    for n, share in ((2, 1 / 2), (3, 1 / 3), (4, 1 / 6)):   # (as in the tests: 300, 200 and 100 of 600)
        some += [(c, True) for c in rng.sample([c for c in z["practice"] if len(c["turns"]) == n], round(args.many * share))]
    some += [(c, False) for c in rng.sample([c for c in more if c["q"] not in did], args.many)]
    rng.shuffle(some)
    K = None
    for part in range(args.parts):
        out, library, at, test = Path(f"{args.out}-{part}"), [], {}, []
        out.mkdir(parents=True, exist_ok=True)

        def place(t):
            if t not in at:
                at[t] = len(library)
                library.append(t)
            return at[t]
        for c, mine in some[part::args.parts]:
            text = (lambda t: z["texts"][t]) if mine else (lambda t: t)
            test.append({**c, "whose": "put together" if mine else "people", "turns": [{**{k: v for k, v in t.items() if k != "passage"}, "text": place(text(t["text"] if mine else t["passage"])), "wrong": [place(text(w)) for w in t["wrong"]]} for t in c["turns"]]})
        torch.save({"texts": [], "library": library, "practice": [], "watched": [], "test": test}, out / "chains.pt")
        for f in ("asker.pt", "knower.pt", "results.json"):
            if not (out / f).exists():
                os.symlink(os.path.relpath((Path("runs/converse-people-other") / f).resolve(), out.resolve()), out / f)
        K = K or Knower(SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)}), torch.load(out / "knower.pt"))
        t0 = time.time()
        torch.save({"watched": torch.zeros(0, 384).half(), "at": [], "test": K.places(library).half()}, out / "places.pt")
        print(f"{out}: {len(test)} questions ({sum(c['whose'] == 'people' for c in test)} by people), {len(library)} passages; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    print("done", flush=True)


def as_in_tests(args):
    """Our small ones have practised with the questions that were put together from single ones, so on these they find nearly everything that is needed, much more than in any test. Whoever practises with that learns to trust them too much. So places are taken away again until as often as with the 600 old
    test questions something is missing, for two, three and four steps each by itself and at the same steps of the way. Where one goes, two sentences from another passage of the folder come instead (in a test SmolLM2 has mostly found something else there), and in six of ten one sentence of it stays
    for those who get one from everything that SmolLM2 has read (--see wide: that is how often it is so in the tests). Only what is found is counted here, not what anybody answers."""
    from quote import around, guess
    rng, title = random.Random(1), lambda s: s.split(": ")[0]
    lacks = lambda x: tuple(r not in x["places"] for r in x["right"])
    seen = {n: [lacks(x) for x in some if x["steps"] == n == len(x["right"])] for _, some in seen_all(args.like) for n in (2, 3, 4)}
    for d in args.as_in_tests.split(","):
        rows, before = seen_all(d)[0][1], {}
        if any("finds before" in x for x in rows):
            print(f"{d}: done before")
            continue
        mine = {n: [x for x in rows if x["whose"] == "put together" and x["steps"] == n == len(x["right"])] for n in (2, 3, 4)}
        for n, some in mine.items():
            due, has = np.mean([not any(v) for v in seen[n]]), np.mean([not any(lacks(x)) for x in some])
            bad = [v for v in seen[n] if any(v)]
            whole = [x for x in some if not any(lacks(x))]
            rng.shuffle(whole)
            for x in whole[round(due * len(some)):]:   # (exactly as many, not by dice for each: there are only some fifty with four steps in a part)
                x["finds before"] = list(x["finds"])
                for r in [r for r, gone in zip(x["right"], rng.choice(bad)) if gone]:
                    others = [t for t in x["folder"] if t not in x["places"] and t not in x["right"]]
                    at = [i for i, (t, _) in enumerate(x["finds"]) if title(t) == title(r)]
                    if others and at:
                        t = rng.choice(others)
                        a = guess(t, rng)
                        x["finds"] = [f for i, f in enumerate(x["finds"]) if i not in at[1:]]
                        x["finds"][at[0]] = [around(t, [a], 2), [a]]
                        x["places"] = [t if p == r else p for p in x["places"]]
                        if rng.random() < 0.6:
                            x["wide"] = [around(r, [guess(r, rng)], 1), *x["wide"]][:max(len(x["wide"]), 1)]
                x["found"] = float(np.mean([r in x["places"] for r in x["right"]]))
            before[n] = has, np.mean([not any(lacks(x)) for x in some]), due
        (Path(d) / "see.jsonl.new").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        (Path(d) / "see.jsonl.new").rename(Path(d) / "see.jsonl")
        print(f"{d}: everything that is needed is among the finds: " + "; ".join(f"{n} steps {100 * a:.0f} -> {100 * b:.0f}% (the tests: {100 * c:.0f}%)" for n, (a, b, c) in before.items()) + f"; people's questions {100 * np.mean([x['found'] == 1 for x in rows if x['whose'] != 'put together']):.0f}%", flush=True)


def ready(args, dev):
    """The big one as it comes from its makers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32 if dev.type == "cpu" else torch.bfloat16, **({"device_map": {"": 0}} if dev.type == "cuda" else {}))   # (a card: straight from the file onto it)
    return AutoTokenizer.from_pretrained(args.model), (model if dev.type == "cuda" else model.to(dev)).eval()


def front(tok, text, before=(), short=False):
    """Exactly what stands in front of it in scout.py, in its own pieces."""
    from scout import SURE
    ids = tok.apply_chat_template([*before, {"role": "user", "content": text + SURE * (not short)}], add_generation_prompt=True, tokenize=True)
    return list(ids if isinstance(ids, list) else ids["input_ids"])


def seen_all(dirs, every=1):
    return [(d, [json.loads(x) for x in (Path(d) / "see.jsonl").read_text().splitlines()][::every]) for d in dirs.split(",")]


def answers(model, tok, dev, rows, kept=(), most=24, room=24000):
    """What it says, word for word the likeliest, until the end of the line. kept: pieces that stand in front of every question; they are read once. room: so many pieces at once."""
    import torch
    from transformers import DynamicCache
    out, first, far, eos = [None] * len(rows), None, len(kept), tok.eos_token_id
    ends = {i for i in range(len(tok)) if "\n" in tok.decode([i])} | {eos, *tok.encode("<|im_end|>", add_special_tokens=False)}
    with torch.no_grad():
        if far:
            first = DynamicCache()
            model.model(input_ids=torch.tensor([list(kept)], device=dev), past_key_values=first, use_cache=True)
        order, n = sorted(range(len(rows)), key=lambda i: -len(rows[i])), 0
        while n < len(order):
            w = len(rows[order[n]])
            part = order[n:n + max(1, min(64, room // (w + far + most)))]
            n += len(part)
            t, cache = time.time(), DynamicCache()
            if far:
                for l, x in enumerate(first.layers):
                    cache.update(x.keys.expand(len(part), -1, -1, -1), x.values.expand(len(part), -1, -1, -1), l)
            ids = torch.tensor([[eos] * (w - len(rows[i])) + rows[i] for i in part], device=dev)
            on = torch.tensor([[1] * far + [0] * (w - len(rows[i])) + [1] * len(rows[i]) for i in part], device=dev)
            at, got, sure, alive = (on.cumsum(1) - 1).clamp(min=0)[:, far:], [[] for _ in part], [0.0] * len(part), [True] * len(part)
            for j in range(most):
                v = model.lm_head(model.model(input_ids=ids, attention_mask=on, position_ids=at, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]).float()
                p, best = v.log_softmax(-1).max(-1)
                for r, (q, b) in enumerate(zip(p.tolist(), best.tolist())):
                    if alive[r]:
                        got[r].append(b)
                        sure[r] += q
                        alive[r] = b not in ends
                if not any(alive):
                    break
                ids, on, at = best[:, None], torch.cat([on, on.new_ones(len(part), 1)], 1), at[:, -1:] + 1
            for r, i in enumerate(part):
                said = tok.decode(got[r], skip_special_tokens=True).split("\n")[0].strip().strip("*\"").rstrip(".")
                out[i] = {"answer": said, "pieces": len(rows[i]), "said": len(got[r]), "sure": sure[r], "seconds": (time.time() - t) / len(part)}
    return out


def for_mlx(args):
    """The same practice for the rounded one on a Mac, in the form that mlx_lm's own practice takes (python -m mlx_lm lora -c .../lora.yaml), and its settings. A step with what was found takes 3.5 seconds there, with a whole folder 24 (Mac mini M4), so --steps says how many
    questions, the same ones for both. Without max_seq_length it cuts off everything behind the first 2,048 pieces, and the answer stands at the end: nine of ten whole folders are longer."""
    from scout import SURE, shown
    rows, out = [x for _, some in seen_all(args.learn) for x in some][:args.watch + args.steps if args.steps else None], Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, some in (("valid", rows[:args.watch]), ("train", rows[args.watch:])):
        (out / f"{name}.jsonl").write_text("".join(json.dumps({"messages": [{"role": "user", "content": shown(x, args.see, short=args.short) + SURE * (not args.short)}, {"role": "assistant", "content": x["gold"][0].strip(" .")}]}, ensure_ascii=False) + "\n" for x in some))
    many = len(rows) - args.watch
    (out / "lora.yaml").write_text(f"""model: ../qwen7b/four-bit
train: true
fine_tune_type: lora
optimizer: adamw
data: {out}
adapter_path: {out}/adapter
mask_prompt: true
grad_checkpoint: true
batch_size: 1
num_layers: {args.layers}
iters: {many}
val_batches: -1
steps_per_report: 50
steps_per_eval: 400
save_every: 200
max_seq_length: 5200
learning_rate: {args.lr}
lr_schedule:
  name: cosine_decay
  warmup: 30
  arguments: [{args.lr}, {many}, {args.lr / 20}]
lora_parameters:
  keys: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
  rank: {args.rank}
  scale: 1.0
  dropout: 0.0
""")
    print(f"{many} to practise with, {args.watch} watched")


def learn(args):
    import torch
    import writer
    from scout import shown
    from real import grade
    out, rng, t0 = Path(args.out), random.Random(args.seed), time.time()
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu" if args.cpu else "cuda" if torch.cuda.is_available() else "mps")
    tok, model = ready(args, dev)
    torch.manual_seed(args.seed)
    learned = writer.add(model, args.rank, dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rows = [x for _, some in seen_all(args.learn) for x in some]
    jobs = []
    for x in rows:
        ids, a = front(tok, shown(x, args.see, short=args.short), short=args.short), tok(x["gold"][0].strip(" ."), add_special_tokens=False)["input_ids"] + [tok.encode("<|im_end|>", add_special_tokens=False)[0]]
        jobs.append((ids + a, len(a)))
    watch, rest = list(range(args.watch)), list(range(args.watch, len(rows)))
    order = rng.sample(rest, len(rest))
    hands = []
    for c in range(0, len(order), 64 * args.batch):   # (questions of similar length together, in chance order)
        some = sorted(order[c:c + 64 * args.batch], key=lambda i: len(jobs[i][0]))
        some = [some[k:k + args.batch] for k in range(0, len(some), args.batch)]
        hands += rng.sample(some, len(some))
    hands = (hands * args.times)[:args.steps or None]
    steps, params = len(hands), list(learned.values())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))

    def loss_of(part):
        w = max(len(jobs[i][0]) for i in part)
        ids = torch.tensor([jobs[i][0] + [tok.eos_token_id] * (w - len(jobs[i][0])) for i in part], device=dev)   # (what stands behind the answer is never looked at: everything looks back only)
        r, c, goal = zip(*((n, len(jobs[i][0]) - jobs[i][1] - 1 + k, jobs[i][0][len(jobs[i][0]) - jobs[i][1] + k]) for n, i in enumerate(part) for k in range(jobs[i][1])))
        model.train(ids.numel() > args.plain)   # (there is no dropout in it; "train" means only that the steps are not kept but taken again on the way back)
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[torch.tensor(r, device=dev), torch.tensor(c, device=dev)]
        return torch.nn.functional.cross_entropy(model.lm_head(h).float(), torch.tensor(goal, device=dev)), ids.numel()

    def look():
        model.eval()
        with torch.no_grad():
            return float(np.mean([float(loss_of(watch[c:c + args.batch])[0]) for c in range(0, len(watch), args.batch)]))

    def right():
        model.eval()
        said = answers(model, tok, dev, [jobs[i][0][:-jobs[i][1]] for i in watch], room=args.room)
        return [grade(y["answer"], rows[i]["gold"])[:2] for y, i in zip(said, watch)]
    begin, log = 0, []
    if (out / "going.pt").exists():   # (the card was taken away: it goes on where it was)
        at = torch.load(out / "going.pt", map_location=dev)
        assert at["steps"] == steps and at["see"] == args.see, "another practice lies here"
        for k, v in learned.items():
            v.data.copy_(at["learned"][k])
        opt.load_state_dict(at["opt"]), sched.load_state_dict(at["sched"])
        begin, log = at["step"], at["log"]
        print(f"goes on after step {begin}", flush=True)
    else:
        log.append({"step": 0, "watched": look(), "right": np.mean(right(), 0).tolist() if args.watch else None})
    print(f"{len(rest)} questions to practise with, {np.mean([len(jobs[i][0]) for i in rest]):.0f} pieces each, {steps} steps of {args.batch}, {sum(v.numel() for v in params):,} numbers; {len(watch)} watched: {log[0]}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    t0, mean = time.time(), None
    for step in range(begin, steps):
        loss, many = loss_of(hands[step])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
        mean = float(loss) if mean is None else 0.97 * mean + 0.03 * float(loss)
        if step % args.tell == args.tell - 1 or step == steps - 1:
            log.append({"step": step + 1, "practice": mean, "watched": look()})
            print(f"  step {step + 1}: practice {mean:.3f}, watched {log[-1]['watched']:.3f}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
            torch.save({"step": step + 1, "steps": steps, "see": args.see, "learned": {k: v.detach().cpu() for k, v in learned.items()}, "opt": opt.state_dict(), "sched": sched.state_dict(), "log": log}, out / "going.pt.new")
            (out / "going.pt.new").replace(out / "going.pt")
    if args.watch:
        log[-1]["right"] = np.mean(right(), 0).tolist()
    torch.save({"model": args.model, "see": args.see, "lora": {k: v.detach().half().cpu() for k, v in learned.items()}}, out / "learned.pt")
    (out / "results.json").write_text(json.dumps({"config": vars(args), "log": log}, indent=1))
    print(f"{log[-1]}\ndone", flush=True)


def read(args):
    import torch
    import writer
    from real import grade
    from scout import SEES, shown
    Path(args.out).mkdir(parents=True, exist_ok=True)
    t0, dev = time.time(), torch.device("cpu" if args.cpu else "cuda" if torch.cuda.is_available() else "mps")
    tok, model = ready(args, dev)
    name, before, kept = args.name, [], []
    if args.with_:
        at = torch.load(Path(args.with_) / "learned.pt", map_location="cpu")
        assert at["model"] == args.model
        writer.add(model, args.rank, dev, {k: v.float() for k, v in at["lora"].items()})
        name += "-practised"
    if args.with_shots:
        before = [m for e in json.loads(Path(args.with_shots).read_text()) for m in ({"role": "user", "content": shown(e, "example")}, {"role": "assistant", "content": e["a"]})]
        a, b = front(tok, "Read", before), front(tok, "Somebody", before)
        kept = a[:next(i for i, (u, v) in enumerate(zip(a, b)) if u != v)]
        name += "-shots"
    print(f"{args.model} is there; {len(before) // 2} examples, {len(kept)} pieces; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    for d, rows in seen_all(args.read, args.every):
        for see in args.see.split(";"):
            begin = time.time()
            said = answers(model, tok, dev, [front(tok, shown(x, see, short=args.short), before, args.short)[len(kept):] for x in rows], kept, args.most, args.room)
            (Path(d) / f"said{f'-every{args.every}' * (args.every > 1)}-{name}-{see}.jsonl").write_text("".join(json.dumps({"q": x["q"], **y}, ensure_ascii=False) + "\n" for x, y in zip(rows, said)))
            g = np.array([grade(y["answer"], x["gold"]) for x, y in zip(rows, said)], float)
            print(f"{d}: {name}, {SEES[see]}: right {g[:, 0].mean():.1%}, half right counts half {g[:, 1].mean():.1%}; {np.mean([y['pieces'] for y in said]):.0f} pieces; {(time.time() - begin) / 60:.1f} minutes", flush=True)
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="")
    p.add_argument("--questions", action="store_true")
    p.add_argument("--many", type=int, default=1500, help="with --questions: so many of each kind")
    p.add_argument("--parts", type=int, default=5)
    p.add_argument("--as-in-tests", default="", help="what scout.py --make has written for the practice questions: take places away until as much is missing as in the tests")
    p.add_argument("--like", default="runs/scout-people", help="with --as-in-tests: these tests")
    p.add_argument("--learn", default="", help="what scout.py --make has written for the practice questions, with commas between")
    p.add_argument("--short", action="store_true", help="the task stands in front of the texts and only the question behind them (scout.py --short)")
    p.add_argument("--mlx", action="store_true", help="with --learn: only write the practice down for mlx_lm")
    p.add_argument("--layers", type=int, default=8, help="with --mlx: only so many of its last layers practise (of 28)")
    p.add_argument("--read", default="", help="and for the tests")
    p.add_argument("--see", default="finds", help="with --read several with semicolons (scout.py)")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--name", default="7B-full", help="how its answers are called")
    p.add_argument("--with", dest="with_", default="", help="with --read: what it has practised (a folder of --learn)")
    p.add_argument("--with-shots", default="", help="with --read: the worked examples of scout.py")
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--most", type=int, default=24)
    p.add_argument("--room", type=int, default=24000, help="so many pieces are read at once")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--times", type=int, default=1, help="how often it goes through the questions")
    p.add_argument("--steps", type=int, default=0, help="stop after so many")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--plain", type=int, default=8000, help="up to about so many pieces at once every step of its reading stays in memory (some 6 MB each for seven billion parameters); with more it takes the steps twice")
    p.add_argument("--watch", type=int, default=120, help="so many of the practice questions are kept back and watched")
    p.add_argument("--tell", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    questions(args) if args.questions else as_in_tests(args) if args.as_in_tests else for_mlx(args) if args.mlx else learn(args) if args.learn else read(args)


if __name__ == "__main__":
    main()
