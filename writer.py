"""The pen practises, too: Qwen learns to write down what to look for next, from the same questions as the pointer.

libraries.py reads off Qwen's state which name leads on, with a pointer that has learned from 5,519 questions. The search that Qwen writes had five worked examples and no practice. So that the comparison is fair, here
Qwen practises to write that name: small additions to the four attention matrices of every layer (LoRA, https://arxiv.org/abs/2106.09685) learn from the same questions. The model does not stay as it is then; for a
rival that is all right.

    python3 -I writer.py --out runs/writer --learn     # a quarter of an hour
    python3 -I writer.py --out runs/writer --write     # what it writes for the watched questions, beside what the others wrote (runs/names/searches.json)
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from second import named
from vote import PROMPTS
from want import FRAME, VOCABULARIES

ASK = "\nQuestion: {q}\nSearch:"


def add(model, rank, device, state=None):
    """Puts a small learned addition beside every attention matrix. Returns what is learned."""
    import torch

    class Beside(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.a = torch.nn.Parameter(torch.randn(base.in_features, rank, device=device) / math.sqrt(base.in_features))
            self.b = torch.nn.Parameter(torch.zeros(rank, base.out_features, device=device))

        def forward(self, x):
            return self.base(x) + (x.to(self.a.dtype) @ self.a @ self.b).to(x.dtype)
    learned, rank = {}, state["0.q_proj.a"].shape[1] if state and "0.q_proj.a" in state else rank   # (what has been learned says how wide it is)
    for x in model.parameters():
        x.requires_grad_(False)
    for l, layer in enumerate(model.model.layers):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            new = Beside(getattr(layer.self_attn, name))
            setattr(layer.self_attn, name, new)
            learned[f"{l}.{name}.a"], learned[f"{l}.{name}.b"] = new.a, new.b
    if state:
        for k, v in state.items():
            learned[k].data.copy_(v.to(device))
    return learned


def ready(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    tok, model = AutoTokenizer.from_pretrained(VOCABULARIES["Q"]), AutoModelForCausalLM.from_pretrained(VOCABULARIES["Q"], dtype=torch.float32).to(dev).eval()
    run = Path(args.libraries)
    items, texts = torch.load(run / "questions-own.pt"), torch.load(Path(args.turns) / "texts.pt", mmap=True)["texts"]
    title = {t: name for e in json.load(open("data/hotpot/steps-train.json")) for name, t in e["texts"].items()}
    head = tok(PROMPTS["one"][0], add_special_tokens=False)["input_ids"]
    some = []
    for x in items:
        q = tok.decode(x["ask"][FRAME:len(x["ask"]) - FRAME]).strip()
        some.append({"q": q, "ids": head + x["ids"] + tok(ASK.format(q=q), add_special_tokens=False)["input_ids"], "name": named(texts[x["start"]], title[texts[x["end"]]]), "start": x["start"], "end": x["end"]})
    return dev, tok, model, some


def names_it(said, right):
    plain = lambda t: re.sub(r"\W+", " ", t.lower()).strip().split()
    some = [[w in plain(s) for w in plain(r)] for s, r in zip(said, right) if plain(r)]
    return f"the whole name in {np.mean([all(x) for x in some]):.1%}, at least half of it in {np.mean([np.mean(x) >= 0.5 for x in some]):.1%}, {np.mean([len(s.encode()) for s in said]):.0f} bytes"


def write(tok, model, some, dev, most=20, best=1, at_once=8):
    """What it writes, greedily; or its so many best names (beam search), each once, as a list."""
    import torch
    out, order = [None] * len(some), sorted(range(len(some)), key=lambda i: len(some[i]["ids"]))
    with torch.no_grad():
        for c in range(0, len(order), at_once):
            part = order[c:c + at_once]
            w = max(len(some[i]["ids"]) for i in part)
            w += -w % 64
            pad = [w - len(some[i]["ids"]) for i in part]
            ids = torch.tensor([[tok.eos_token_id] * p + some[i]["ids"] for p, i in zip(pad, part)], device=dev)
            on = torch.tensor([[0] * p + [1] * (w - p) for p in pad], device=dev)
            how = {"num_beams": 2 * best, "num_return_sequences": best} if best > 1 else {}
            got = model.generate(input_ids=ids, attention_mask=on, max_new_tokens=most, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id, **how)[:, w:]
            said = [tok.decode(x, skip_special_tokens=True).split("\n")[0].strip() for x in got]
            for k, i in enumerate(part):
                out[i] = ", ".join(x for x in dict.fromkeys(said[k * best:(k + 1) * best]) if x)
            if dev.type == "mps":
                torch.mps.empty_cache()
    return out


def learn(args, out):
    import torch
    dev, tok, model, some = ready(args)
    learned, rng = add(model, args.rank, dev), random.Random(0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})   # every layer's steps are done again on the way back instead of being kept
    watch = some[:args.watch]
    near = {x[k] for x in watch for k in ("start", "end")}
    rest = [x for x in some[args.watch:] if x["name"] and x["start"] not in near and x["end"] not in near]
    print(f"{len(rest)} questions to learn from, {sum(x.numel() for x in learned.values()):,} numbers; before: {names_it(write(tok, model, watch[:200], dev), [x['name'] for x in watch[:200]])}", flush=True)
    opt = torch.optim.AdamW(list(learned.values()), lr=args.lr, weight_decay=0.01)
    steps = args.rounds * len(rest) // (args.batch * args.gather)
    sched, mean, t0, pile, log = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))), None, time.time(), [], []
    for step in range(1, steps + 1):
        opt.zero_grad()
        model.train()   # (it has no dropout; only so the steps are not kept)
        for _ in range(args.gather):
            if len(pile) < args.batch:   # texts of similar length together, in chance order
                pile = sorted(rng.sample(rest, len(rest)), key=lambda x: len(x["ids"]) // 32)
                pile = [x for c in rng.sample(range(0, len(pile) - args.batch + 1, args.batch), len(pile) // args.batch) for x in pile[c:c + args.batch]]
            part, pile = pile[:args.batch], pile[args.batch:]
            goal = [tok(f" {x['name']}\n", add_special_tokens=False)["input_ids"] for x in part]
            w = max(len(x["ids"]) + len(g) for x, g in zip(part, goal))
            w += -w % 64
            ids = torch.tensor([x["ids"] + g + [tok.eos_token_id] * (w - len(x["ids"]) - len(g)) for x, g in zip(part, goal)], device=dev)
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state
            at = [(i, len(x["ids"]) - 1 + j, t) for i, (x, g) in enumerate(zip(part, goal)) for j, t in enumerate(g)]
            i, j, t = (torch.tensor(z, device=dev) for z in zip(*at))
            loss = torch.nn.functional.cross_entropy(model.lm_head(h[i, j]), t) / args.gather
            loss.backward()
            mean = loss.item() * args.gather if mean is None else 0.98 * mean + 0.02 * loss.item() * args.gather
        model.eval()
        torch.nn.utils.clip_grad_norm_(list(learned.values()), 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % args.look == 0 or step == steps:
            told = names_it(write(tok, model, watch[:200], dev), [x["name"] for x in watch[:200]])
            log.append({"step": step, "loss": mean, "watched": told})
            print(f"step {step} of {steps}: loss {mean:.3f}; it writes {told}; {(time.time() - t0) / step:.2f} s per step", flush=True)
            torch.save({k: v.detach().cpu() for k, v in learned.items()}, out / "lora.pt")
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def writes(args, out):
    import torch
    dev, tok, model, some = ready(args)
    add(model, args.rank, dev, torch.load(out / "lora.pt"))
    f = Path(args.searches)
    wrote = json.loads(f.read_text())
    some = some[:len(wrote)]
    same = lambda t: re.sub(r"\W+", "", t)   # (the question mark belongs to a piece of the frame around it)
    assert all(same(a["q"]) == same(b["q"]) for a, b in zip(some, wrote)), "other questions"
    said = write(tok, model, some, dev, best=args.best)
    for x, s in zip(wrote, said):
        x["the practised Qwen" + (", one name" if args.best == 1 else "")] = s
    f.write_text(json.dumps(wrote, indent=1, ensure_ascii=False))
    print(names_it(said, [x["name"] for x in some]), "\nfor example:", said[:8], "\ndone", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--learn", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--libraries", default="runs/libraries", help="a run of libraries.py --gather: the questions, the first texts, and what they name")
    p.add_argument("--turns", default="runs/turns-2")
    p.add_argument("--searches", default="runs/names/searches.json")
    p.add_argument("--best", type=int, default=3, help="with --write: its so many best names (often they are the same), as a pointer may say several, too")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--rounds", type=int, default=2, help="so many times through all questions")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--gather", type=int, default=4, help="so many batches per step")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--look", type=int, default=150)
    p.add_argument("--watch", type=int, default=400)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    if args.learn:
        learn(args, out)
    if args.write:
        writes(args, out)


if __name__ == "__main__":
    main()
