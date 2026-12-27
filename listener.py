"""And can a third model listen? In newcomer.py LFM2 and a bigger Qwen learned to speak with the signs that Qwen and SmolLM2 have practised. Here they hear them: Qwen's signs, for a question about a text that the newcomer has in front of it.

The newcomer has never practised anything. It answers as it always does: a short example, the text, a question, "Answer:". It is told whom the question is about ("What about John Conlee?"), and what is wanted comes as sixteen signs. What do they
have to do to its state? The same as the question itself would: for 2,000 practice questions we look at what the question in English changes in the newcomer's state just before it answers, in front of three layers, and a straight map in closed
form leads from the 64 numbers behind Qwen's signs to that change. In the test it is added there.

    python3 -I listener.py --who L --cpu     # half an hour
    python3 -I listener.py --who R --cpu --into 0.68,0.75,0.82     # two hours
    python3 -I listener.py --who R --cpu --into 0.68,0.75,0.82 --speaker L     # and two newcomers among themselves, who have never met
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from newcomer import MODELS
from reply import Signs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/listener")
    p.add_argument("--reply", default="runs/reply")
    p.add_argument("--who", default="L", choices=["L", "R", "Q"])
    p.add_argument("--questions", type=int, default=2000)
    p.add_argument("--into", default="0.625,0.6875,0.75", help="in front of the layers at these parts of the way up (SmolLM2: 20, 22 and 24 of 32)")
    p.add_argument("--speaker", default="", help="afterwards: not Qwen speaks, but this newcomer (newcomer.py)")
    p.add_argument("--newcomers", default="runs/newcomer")
    p.add_argument("--test", type=int, default=300)
    p.add_argument("--scan", type=int, default=0, help="first of all, with so many watched practice questions: in front of which layer does what a question changes do its work?")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from real import grade
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vote import PROMPTS
    out, run, t0 = Path(args.out), Path(args.reply), time.time()
    out.mkdir(parents=True, exist_ok=True)
    z, said = torch.load(run / "questions.pt", weights_only=False), {}
    rest, watch, test = [x for x in z["practice"] if not x["watched"]], [x for x in z["practice"] if x["watched"]], z["test"][:args.test]
    pick = [rest[i] for i in torch.randperm(len(rest), generator=torch.Generator().manual_seed(7))[:args.questions].tolist()]
    signs = Signs(None, "cpu", torch.load(run / "answerer.pt")["signs"])
    with torch.no_grad():
        numbers = lambda some: signs(torch.stack([x["mind"] for x in some]).float())[0]   # Qwen's signs, rounded as they are sent
        sent = {"practice": numbers(pick), "test": numbers(test)}
    tok, model = AutoTokenizer.from_pretrained(MODELS[args.who]), AutoModelForCausalLM.from_pretrained(MODELS[args.who], dtype=torch.float32 if args.cpu else torch.bfloat16).to("cpu" if args.cpu else "mps").eval()
    dev, enc, eos, first = model.device, lambda t: tok(t, add_special_tokens=False)["input_ids"], tok.eos_token_id, [tok.bos_token_id] if args.who == "L" else []
    head, tail = PROMPTS["three"]
    before = first + enc(head)

    def row(x, texts, asks):
        return before + enc(" " + texts[x["end"]])[:320] + enc(tail.format(q=f"What about {x['name']}?" + (f" {x['q']}" if asks else "")))
    layers = [round(model.config.num_hidden_layers * float(f)) for f in args.into.split(",")]
    state = {"put": None, "kept": {}}

    def feels(l):
        def f(module, a, kw):
            h = a[0] if a else kw["hidden_states"]
            if h.shape[1] == 1:
                return None
            state["kept"][l] = h[:, -1].detach().float().cpu()
            if state["put"] is None:
                return None
            h = h.clone()
            h[:, -1] += state["put"][l].to(h)
            return ((h, *a[1:]), kw) if a else (a, {**kw, "hidden_states": h})
        return f
    hooks = [model.model.layers[l].register_forward_pre_hook(feels(l), with_kwargs=True) for l in layers]
    if args.scan:   # where does a question do its work in this model? What it really changes, put in at one layer after the other, for some watched practice questions
        n, res = model.config.num_hidden_layers, {}
        some = watch[:args.scan]

        def says(x, asks):
            ids = torch.tensor([row(x, z["texts"], asks)], device=dev)
            g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=eos, eos_token_id=eos)[0, ids.shape[1]:]
            return float(grade(tok.decode(g, skip_special_tokens=True).split("\n")[0].strip(), x["gold"])[0])
        for h in hooks:
            h.remove()
        every = list(range(round(0.25 * n), n))
        hooks = [model.model.layers[l].register_forward_pre_hook(feels(l), with_kwargs=True) for l in every]
        true = []
        with torch.no_grad():
            for x in some:
                here = []
                for asks in (False, True):
                    model.model(input_ids=torch.tensor([row(x, z["texts"], asks)], device=dev), use_cache=False)
                    here.append({l: v.clone() for l, v in state["kept"].items()})
                true.append({l: here[1][l] - here[0][l] for l in every})
            res["the name"], res["the question"] = (float(np.mean([says(x, asks) for x in some])) for asks in (False, True))
            print(f"{MODELS[args.who]}, {len(some)} watched questions: the name {res['the name']:.1%}, the question {res['the question']:.1%}", flush=True)
            for l in every:
                got, zero = [], {k: torch.zeros(1, model.config.hidden_size) for k in every}
                for x, t in zip(some, true):
                    state["put"] = {**zero, l: t[l]}
                    got.append(says(x, False))
                state["put"] = None
                res[f"layer {l}"] = float(np.mean(got))
                print(f"  what the question changes, put in in front of layer {l} of {n}: {np.mean(got):.1%}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        (out / f"{args.who}-scan.json").write_text(json.dumps(res, indent=1))
        print("done", flush=True)
        return
    f = out / f"{args.who}-changes.pt"
    if not f.exists():
        change = {l: [] for l in layers}
        with torch.no_grad():
            for i, x in enumerate(pick):   # one after the other: nothing is padded
                here = []
                for asks in (False, True):
                    model.model(input_ids=torch.tensor([row(x, z["texts"], asks)], device=dev), use_cache=False)
                    here.append(dict(state["kept"]))
                for l in layers:
                    change[l].append((here[1][l] - here[0][l])[0].half())
                if i % 200 == 0:
                    print(f"  {MODELS[args.who]}, what a question changes in front of the layers {layers} of {model.config.num_hidden_layers}: {i} of {len(pick)}, {(time.time() - t0) / 60:.1f} minutes", flush=True)
        torch.save({l: torch.stack(v) for l, v in change.items()}, f)
    change = torch.load(f)
    X = torch.cat([sent["practice"], torch.ones(len(pick), 1)], 1)
    maps, told = {}, {}
    for l in layers:   # from the numbers to the change, held back a little
        Y, keep = change[l].float(), int(0.9 * len(X))
        fit = lambda n: torch.linalg.solve(X[:n].T @ X[:n] + 3.0 * torch.eye(X.shape[1]), X[:n].T @ Y[:n])
        told[l] = 1 - float(((X[keep:] @ fit(keep) - Y[keep:]) ** 2).sum() / ((Y[keep:] - Y[:keep].mean(0)) ** 2).sum())
        maps[l] = fit(len(X))
    print("of what a question changes the signs tell " + ", ".join(f"{v:.0%}" for v in told.values()) + f" in front of the layers {layers}", flush=True)
    res, rng = {"layers": layers, "told": {str(k): v for k, v in told.items()}}, np.random.default_rng(0)

    def answers(what, asks, put=None):
        got = []
        with torch.no_grad():
            for i, x in enumerate(test):
                state["put"] = put and {l: (torch.cat([put[i], torch.ones(1)]) @ maps[l])[None] for l in layers}
                ids = torch.tensor([row(x, z["library"], asks)], device=dev)
                g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=eos, eos_token_id=eos)[0, ids.shape[1]:]
                got.append(tok.decode(g, skip_special_tokens=True).split("\n")[0].strip())
        state["put"] = None
        right = np.array([float(grade(a, x["gold"])[0]) for a, x in zip(got, test)])
        res[what] = {"right": float(right.mean()), "each": right.tolist(), "said": got}
        print(f"{MODELS[args.who]}, {what}: {right.mean():.1%} right; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        (out / f"{args.who}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        return right
    if args.speaker:   # the signs of another newcomer, as newcomer.py has taught them to it
        from newcomer import straight
        has, known = torch.load(Path(args.newcomers) / f"{args.speaker}.pt"), json.loads((Path(args.newcomers) / "results.json").read_text())
        with torch.no_grad():
            told_ = signs.numbers(torch.stack([x["mind"] for x in pick]).float()).flatten(1)
            v = straight(has["practice"].float(), told_, known[f"{args.speaker}, {args.questions} questions"]["ridge"])(has["test"].float())[:args.test].view(len(test), signs.parts, -1)
            theirs = signs.books[torch.arange(signs.parts)[None], signs.kinds(v)].flatten(1)
        res = json.loads((out / f"{args.who}.json").read_text())
        right = answers(f"told the name, and the sixteen signs of {MODELS[args.speaker]}", False, list(theirs))
        for what, other in (("minus the name alone", "told the name"), ("minus Qwen's signs", "told the name, and Qwen's sixteen signs")):
            d = 100 * (right - np.array(res[other]["each"]))
            m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
            res[f"{MODELS[args.speaker]}'s signs {what}"] = f"{d.mean():+.1f} ({np.percentile(m, 2.5):.1f} to {np.percentile(m, 97.5):.1f})"
            print(f"{MODELS[args.speaker]}'s signs {what}: {res[MODELS[args.speaker] + chr(39) + 's signs ' + what]}", flush=True)
        (out / f"{args.who}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print("done", flush=True)
        return
    name = answers("told the name", False)
    felt = answers("told the name, and Qwen's sixteen signs", False, list(sent["test"]))
    away = answers("told the name, and the signs of another question", False, list(sent["test"].roll(7, 0)))
    asked = answers("told the name and the question", True)
    for what, a, b in (("signs minus the name alone", felt, name), ("signs minus the question", felt, asked)):
        d = 100 * (a - b)
        m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
        res[what] = f"{d.mean():+.1f} ({np.percentile(m, 2.5):.1f} to {np.percentile(m, 97.5):.1f})"
        print(f"{what}: {res[what]}", flush=True)
    (out / f"{args.who}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("done", flush=True)


if __name__ == "__main__":
    main()
