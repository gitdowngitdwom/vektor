"""Qwen learns to think what it needs, as signs that nobody can read.

In libraries.py a message holds names and a few signs, and most of those signs turn out to be English in code (wanted.py). A search model that has practised (rival.py) can do something else: on the reader's side it takes in
the question and the whole first text and makes one vector of 384 numbers of them. Nobody needs to send the text then, only that vector, and it may be rounded: cut into parts, every part one of 256 kinds, a byte each. Beside
a name that is written out, a few of these bytes find more than any text does. But a third model has to read along for that.

Here Qwen learns to make such a vector itself. It has just read the text and the question; small additions to its attention (as in writer.py) and one matrix turn its last state into the place among SmolLM2's texts where the
one that it needs should stand. In practice every question is held against all 27,357 texts at once.

    python3 -I thinker.py --out runs/thinker --search            # the search model's vectors of all texts and questions (minutes)
    python3 -I thinker.py --out runs/thinker --learn             # an hour (runs/thinker-long: with --map 24000 --rounds 1, three hours: where every text stands is learned, too)
    python3 -I thinker.py --out runs/thinker --think             # what Qwen thinks about every question, of the practice and of the test
    python3 -I thinker.py --out runs/thinker --hear              # the other half, another hour: SmolLM2 learns where its own texts stand. After that no third model takes part
    python3 -I thinker.py --out runs/thinker --keep              # and gives all of them their places (ten minutes)
    python3 -I thinker.py --out runs/thinker --compare --cpu     # how short may such a vector be, alone and beside the names that Qwen writes?

What counts are the 300 questions of libraries.py's test; weights and vocabularies come from the practice.
"""
import argparse, json, math, random, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from want import FRAME, VOCABULARIES

SIZES = (16, 24, 32, 48, 64)   # bytes of a rounded vector


def those(args):
    """Practice questions: first the watched ones, then those that share no text with them; and all practice texts."""
    import torch
    items, texts = torch.load(Path(args.libraries) / "questions-own.pt"), torch.load(Path(args.turns) / "texts.pt", mmap=True)["texts"]
    seen = {x[k] for x in items[:args.watch] for k in ("start", "end")}
    return items[:args.watch] + [x for x in items[args.watch:] if x["start"] not in seen and x["end"] not in seen], texts


def tests(args):
    """The questions of the test, as libraries.py answered them, and the texts of its library."""
    import torch
    return [json.loads(x) for x in open(Path(args.libraries) / "test-answers.jsonl")], torch.load(args.library, mmap=True)["texts"]


def search(args, out):
    import torch
    from names import embedder
    from transformers import AutoTokenizer
    dev, tok = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps"), AutoTokenizer.from_pretrained(VOCABULARIES["Q"])
    (items, texts), (rows, lib), embed = those(args), tests(args), embedder("practised", dev)
    ask = lambda x: tok.decode(x["ask"][FRAME:len(x["ask"]) - FRAME]).strip()
    z = {"texts": embed(texts).half(), "practice": embed([f"{ask(x)} {texts[x['start']]}" for x in items], True).half(), "test": embed([f"{x['q']} {lib[x['start']]}" for x in rows], True).half(), "library": embed(lib).half()}
    torch.save(z, out / "search.pt")
    print({k: tuple(v.shape) for k, v in z.items()}, "\ndone", flush=True)


def last(model, some, dev, eos):
    """Qwen's state at the end of every question behind its text [questions, size]."""
    import torch
    w = max(len(x) for x in some)
    w += -w % 64
    ids = torch.tensor([x + [eos] * (w - len(x)) for x in some], device=dev)
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state
    return h[torch.arange(len(some), device=dev), torch.tensor([len(x) - 1 for x in some], device=dev)]


def learn(args, out):
    import torch
    import torch.nn.functional as F
    import writer
    dev, tok, model, every = writer.ready(args)
    learned = writer.add(model, args.rank, dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    z, items = torch.load(out / "search.pt"), those(args)[0]
    T, P = z["texts"].float().to(dev), z["practice"].float().to(dev)
    asked = {tuple(x["ask"]): e for x, e in zip(torch.load(Path(args.libraries) / "questions-own.pt"), every)}
    ids, rng = [asked[tuple(x["ask"])]["ids"] for x in items], random.Random(0)
    size, g = model.config.hidden_size, torch.Generator().manual_seed(0)
    made = {"map": (torch.randn(size, T.shape[1], generator=g) / math.sqrt(size)).to(dev).requires_grad_(), "loud": torch.tensor(math.log(30.0), device=dev, requires_grad=True)}
    opt = torch.optim.AdamW([{"params": list(learned.values()), "lr": args.lr}, {"params": [made["map"]], "lr": 3 * args.lr}, {"params": [made["loud"]], "lr": 3e-3, "weight_decay": 0.0}], weight_decay=0.01)
    rest = list(range(args.watch, len(items)))
    start, end = [x["start"] for x in items], [x["end"] for x in items]
    if args.map:   # where does a name stand? Every text knows: behind it the question what it is about leads to its own place
        from real import pieces
        from vote import PROMPTS
        texts, enc = those(args)[1], lambda t: tok(t, add_special_tokens=False)["input_ids"]
        apart, before, behind = {x[k] for x in items[:args.watch] for k in ("start", "end")}, enc(PROMPTS["one"][0]), enc(writer.ASK.format(q="What is this text about?"))
        for t in rng.sample([t for t in range(len(texts)) if t not in apart], min(args.map, len(texts) - len(apart))):
            rest.append(len(ids))
            ids.append(before + pieces(tok, texts[t])[0][:384] + behind)
            start.append(-1)
            end.append(t)
        P = torch.cat([P, T[end[len(items):]]])
        rest = list(range(args.watch, len(items))) * args.again + rest[len(items) - args.watch:]
        print(f"the questions {args.again} times, and {len(rest) - args.again * (len(items) - args.watch)} texts, each for its own place", flush=True)
    steps = args.steps or args.rounds * len(rest) // (args.batch * args.gather)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    think = lambda some: F.normalize(last(model, [ids[i] for i in some], dev, tok.eos_token_id).float() @ made["map"], dim=1)

    def look():
        """How often the text that is needed is the nearest one, among all texts but the one that Qwen has read; and how much the vector is like the search model's."""
        model.eval()
        order, hit, like = sorted(range(args.watched), key=lambda i: len(ids[i])), [], []
        with torch.no_grad():
            for c in range(0, len(order), 8):
                part = order[c:c + 8]
                q = think(part)
                s = q @ T.T
                s[torch.arange(len(part)), torch.tensor([items[i]["start"] for i in part])] = -9
                hit += (s.argmax(1).cpu() == torch.tensor([items[i]["end"] for i in part])).tolist()
                like += (q * P[part]).sum(1).tolist()
        return f"the right one first of {len(T):,} in {np.mean(hit):.1%}, like the search model's vector {np.mean(like):.2f}"
    s = P[:args.watched] @ T.T
    s[torch.arange(args.watched), torch.tensor([x["start"] for x in items[:args.watched]])] = -9
    print(f"{len(rest)} to learn from, {steps} steps; the search model itself finds {(s.argmax(1).cpu() == torch.tensor([x['end'] for x in items[:args.watched]])).float().mean():.1%} of {args.watched} watched ones; before: {look()}", flush=True)
    mean, pile, t0, log = None, [], time.time(), []
    for step in range(1, steps + 1):
        opt.zero_grad()
        model.train()   # (there is no dropout in it; only so the steps are not kept)
        for _ in range(args.gather):
            if len(pile) < args.batch:   # texts of similar length together, in chance order
                pile = sorted(rng.sample(rest, len(rest)), key=lambda i: len(ids[i]) // 32)
                pile = [i for c in rng.sample(range(0, len(pile) - args.batch + 1, args.batch), len(pile) // args.batch) for i in pile[c:c + args.batch]]
            part, pile = pile[:args.batch], pile[args.batch:]
            q = think(part)
            s = made["loud"].exp() * q @ T.T
            s = s.masked_fill(torch.arange(len(T), device=dev)[None] == torch.tensor([start[i] for i in part], device=dev)[:, None], -1e4)   # (it has read that one already)
            loss = F.cross_entropy(s, torch.tensor([end[i] for i in part], device=dev)) + args.teacher * (1 - (q * P[part]).sum(1)).mean()
            (loss / args.gather).backward()
            mean = loss.item() if mean is None else 0.99 * mean + 0.01 * loss.item()
        torch.nn.utils.clip_grad_norm_([*learned.values(), *made.values()], 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % args.look == 0 or step == steps:
            told = look()
            log.append({"step": step, "loss": mean, "watched": told})
            print(f"step {step} of {steps}: loss {mean:.3f}; {told}; {(time.time() - t0) / step:.2f} s per step", flush=True)
            torch.save({"lora": {k: v.detach().cpu() for k, v in learned.items()}, **{k: v.detach().cpu() for k, v in made.items()}}, out / "lora.pt")
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def think(args, out):
    """The vector of every question: practice (watched ones first) and test."""
    import torch
    import writer
    from real import pieces
    from vote import PROMPTS
    dev, tok, model, every = writer.ready(args)
    z = torch.load(out / "lora.pt")
    writer.add(model, args.rank, dev, z["lora"])
    (items, _), (rows, lib), t0 = those(args), tests(args), time.time()
    asked = {tuple(x["ask"]): e for x, e in zip(torch.load(Path(args.libraries) / "questions-own.pt"), every)}
    head, enc = tok(PROMPTS["one"][0], add_special_tokens=False)["input_ids"], lambda t: tok(t, add_special_tokens=False)["input_ids"]
    plain = lambda q: tok.decode(enc(PROMPTS["three"][1].format(q=q))[FRAME:-FRAME]).strip()   # the question as in practice
    sets = {"practice": [asked[tuple(x["ask"])]["ids"] for x in items], "test": [head + pieces(tok, lib[x["start"]])[0] + enc(writer.ASK.format(q=plain(x["q"]))) for x in rows]}
    got = {}
    with torch.no_grad():
        for name, ids in sets.items():
            order, v = sorted(range(len(ids)), key=lambda i: len(ids[i])), torch.zeros(len(ids), z["map"].shape[1])
            for c in range(0, len(order), 8):
                part = order[c:c + 8]
                v[part] = torch.nn.functional.normalize(last(model, [ids[i] for i in part], dev, tok.eos_token_id).float() @ z["map"].to(dev), dim=1).cpu()
                if c % 400 == 0 and dev.type == "mps":
                    torch.mps.empty_cache()
            got[name] = v
            print(f"{name}: {len(v)} vectors, {(time.time() - t0) / 60:.1f} minutes", flush=True)
    torch.save(got, out / "vectors.pt")
    print("done", flush=True)


def sender(args, state=None):
    """SmolLM2 with small additions to its attention, and a function that gives the place of every text [texts, numbers]."""
    import torch
    import writer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    tok, model = AutoTokenizer.from_pretrained(VOCABULARIES["S"]), AutoModelForCausalLM.from_pretrained(VOCABULARIES["S"], dtype=torch.float32).to(dev).eval()
    learned = writer.add(model, args.rank, dev, state and state["lora"])
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    end = enc("\nThis text is about:")
    ids = lambda t: enc(t)[:320] + end
    return dev, model, learned, ids, lambda some, made: torch.nn.functional.normalize(last(model, some, dev, tok.eos_token_id).float() @ made, dim=1)


def hear(args, out):
    """The other half: SmolLM2 learns where its own texts stand, so that Qwen's thoughts point at them. At first every text stands where the search model has it; in every step a few are read again, held against the thoughts
    of all practice questions, and take their new place."""
    import torch
    import torch.nn.functional as F
    dev, model, learned, ids, place = sender(args)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    (items, texts), z, rng = those(args), torch.load(out / "search.pt"), random.Random(0)
    T, Q = z["texts"].float().to(dev), torch.load(out / "vectors.pt")["practice"].float().to(dev)
    start, end = (torch.tensor([x[k] for x in items], device=dev) for k in ("start", "end"))
    watched, rest = range(args.watched), list(range(args.watch, len(items)))
    apart = {x[k] for x in items[:args.watch] for k in ("start", "end")}   # the texts of the watched questions are not learned from
    others = [t for t in range(len(texts)) if t not in apart]
    bank, g = T.clone(), torch.Generator().manual_seed(0)   # where every text stands now
    size = model.config.hidden_size
    made = {"map": (torch.randn(size, T.shape[1], generator=g) / math.sqrt(size)).to(dev).requires_grad_(), "loud": torch.tensor(math.log(30.0), device=dev, requires_grad=True)}
    opt = torch.optim.AdamW([{"params": list(learned.values()), "lr": args.lr}, {"params": [made["map"]], "lr": 3 * args.lr}, {"params": [made["loud"]], "lr": 3e-3, "weight_decay": 0.0}], weight_decay=0.01)
    steps = args.steps or args.rounds * len(rest) // (args.batch * args.gather)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    seen = sorted({int(end[i]) for i in watched}, key=lambda t: len(texts[t]))

    def look():
        """The texts of the watched questions take the place that SmolLM2 gives them now, all others stay where they are: how often is the right one the nearest to Qwen's thought?"""
        model.eval()
        now, like = bank.clone(), []
        with torch.no_grad():
            for c in range(0, len(seen), 8):
                part = seen[c:c + 8]
                now[part] = place([ids(texts[t]) for t in part], made["map"])
                like += (now[part] * T[part]).sum(1).tolist()
        s = Q[:args.watched] @ now.T
        s[torch.arange(args.watched), start[:args.watched]] = -9
        return f"the right one first of {len(T):,} in {(s.argmax(1) == end[:args.watched]).float().mean():.1%}, like the search model's place {np.mean(like):.2f}"
    s = Q[:args.watched] @ T.T
    s[torch.arange(args.watched), start[:args.watched]] = -9
    print(f"{steps} steps; with the search model's places {(s.argmax(1) == end[:args.watched]).float().mean():.1%}; before: {look()}", flush=True)
    mean, t0, log, pile = None, time.time(), [], []
    for step in range(1, steps + 1):
        opt.zero_grad()
        model.train()
        for _ in range(args.gather):
            if len(pile) < args.batch // 2:
                pile = rng.sample(rest, len(rest))
            asks, pile = pile[:args.batch // 2], pile[args.batch // 2:]
            part = [int(end[i]) for i in asks] + rng.sample(others, args.batch - len(asks))   # texts that somebody needs, and any others
            v = place([ids(texts[t]) for t in part], made["map"])
            loss = args.teacher * (1 - (v * T[part]).sum(1)).mean()
            n, loud = len(asks), made["loud"].exp()
            q = Q[asks]
            far = loud * q @ bank.T   # the question among all texts, the right one where it stands now
            far = far.scatter(1, start[asks][:, None], -1e4).scatter(1, end[asks][:, None], -1e4)
            loss = loss + F.cross_entropy(torch.cat([loud * (q * v[:n]).sum(1, keepdim=True), far], 1), torch.zeros(n, dtype=torch.long, device=dev)) / 2
            back = loud * v[:n] @ Q[args.watch:].T   # and the text among all questions: which one needs it?
            same = end[args.watch:][None] == end[asks][:, None]
            loss = loss - (back.log_softmax(1).masked_fill(~same, -torch.inf).logsumexp(1)).mean() / 2
            (loss / args.gather).backward()
            bank[part] = v.detach()
            mean = loss.item() if mean is None else 0.99 * mean + 0.01 * loss.item()
        torch.nn.utils.clip_grad_norm_([*learned.values(), *made.values()], 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % args.look == 0 or step == steps:
            told = look()
            log.append({"step": step, "loss": mean, "watched": told})
            print(f"step {step} of {steps}: loss {mean:.3f}; {told}; {(time.time() - t0) / step:.2f} s per step", flush=True)
            torch.save({"lora": {k: v.detach().cpu() for k, v in learned.items()}, **{k: v.detach().cpu() for k, v in made.items()}}, out / "sender.pt")
            (out / "log-sender.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def keep(args, out):
    """Where SmolLM2 has every text now: the practice texts and the library of the test."""
    import torch
    z = torch.load(out / "sender.pt")
    dev, model, _, ids, place = sender(args, z)
    got, t0 = {}, time.time()
    with torch.no_grad():
        for name, texts in (("texts", those(args)[1]), ("library", tests(args)[1])):
            order, v = sorted(range(len(texts)), key=lambda i: len(texts[i])), torch.zeros(len(texts), z["map"].shape[1])
            for c in range(0, len(order), 16):
                part = order[c:c + 16]
                v[part] = place([ids(texts[i]) for i in part], z["map"].to(dev)).cpu()
                if c % 800 == 0 and dev.type == "mps":
                    torch.mps.empty_cache()
            got[name] = v.half()
            print(f"{name}: {len(v)} places, {(time.time() - t0) / 60:.1f} minutes", flush=True)
    torch.save(got, out / "places.pt")
    print("done", flush=True)


def rounder(P, parts, seed=0):
    """A vocabulary for vectors like these [many, numbers]: turned at random, so that every part has as much to say, cut into so many parts, every part one of 256 kinds. Returns a function that rounds."""
    import torch
    g, mean = torch.Generator().manual_seed(seed), P.mean(0)
    turn = torch.linalg.qr(torch.randn(P.shape[1], P.shape[1], generator=g))[0]
    d, books = P.shape[1] // parts, []
    for x in ((P - mean) @ turn).split(d, 1):
        c = x[torch.randperm(len(x), generator=g)[:256]].clone()
        for _ in range(25):
            i = torch.cdist(x, c).argmin(1)
            n = torch.zeros(256).index_add_(0, i, torch.ones(len(x)))
            c = torch.where(n[:, None] > 0, torch.zeros_like(c).index_add_(0, i, x) / n.clamp(min=1)[:, None], c)
        books.append(c)
    return lambda q: torch.cat([b[torch.cdist(x, b).argmin(1)] for x, b in zip(((q - mean) @ turn).split(d, 1), books)], 1) @ turn.T + mean


def compare(args, out):
    import torch
    from library import Counted
    from names import embedder, places
    from turns import pile, worth
    torch.set_grad_enabled(False)
    run, z, embed, rng = Path(args.libraries), torch.load(out / "search.pt"), embedder("bge", torch.device("cpu")), np.random.default_rng(0)
    items, texts, _ = pile(SimpleNamespace(watch=args.watch, looks=2000), Path(args.turns))
    items, (rows, lib) = [x for x in items[:args.watch] if x["kind"] == 2], tests(args)
    n, meant, near = len(items), torch.load(run / "meanings-practised.pt"), torch.load(run / "meanings-bge.pt")
    assert meant["texts"] == texts and near["texts"] == texts
    f = out / "library-bge.pt"
    if not f.exists():
        torch.save(embed(lib).half(), f)
    A = SimpleNamespace(start=np.array([x["start"] for x in items]), end=np.array([x["end"] for x in items]), keys=meant["there"].float(), names=[x["the practised Qwen"] for x in json.loads(Path(args.written).read_text())], bge=near["there"].float(), count=Counted(texts))
    B = SimpleNamespace(start=np.array([x["start"] for x in rows]), end=np.array([x["goal"] for x in rows]), keys=z["library"].float(), names=[x["the practised pen"] for x in rows], bge=torch.load(f).float(), count=Counted(lib))
    for s in (A, B):
        s.said = [(embed(s.names, True) @ s.bge.T).numpy(), s.count(s.names)]
    long, res, hits = float(np.mean([len(x.encode()) for x in B.names])), {}, {}

    def tell(name, draws, size):
        """draws: how well every text fits, in practice and in the test, once for every vocabulary that was drawn; what counts is the average."""
        practice, test = [], []
        for a, b in draws:
            a, b = np.array(a), np.array(b)
            s = np.tensordot(worth(a, A.end, A.start), b, 1)
            s[np.arange(len(s)), B.start] = -np.inf
            practice.append(np.mean(places(a, A.end, A.start) < 1))
            test.append(s.argmax(1) == B.end)
        hits[name] = np.mean(test, 0)
        each = [float(x.mean()) for x in test]
        res[name] = {"bytes": size, "practice": float(np.mean(practice)), "test": float(hits[name].mean()), "every vocabulary": each}
        print(f"{name}: {size:.0f} bytes, practice {res[name]['practice']:.1%}, test {res[name]['test']:.1%}" + (f" ({min(each):.1%} to {max(each):.1%})" if len(each) > 1 else ""), flush=True)
    tell("the names", [(A.said, B.said)], long)
    sources = {"the search model's vector": (z["practice"].float(), z["test"].float(), A.keys, B.keys)}
    if (out / "vectors.pt").exists():
        v = torch.load(out / "vectors.pt")
        sources["Qwen's own vector"] = v["practice"], v["test"], A.keys, B.keys
        if (out / "places.pt").exists():
            own, where = torch.load(out / "places.pt"), {t: i for i, t in enumerate(those(args)[1])}
            sources["Qwen's own vector and SmolLM2's own places"] = v["practice"], v["test"], own["texts"][[where[t] for t in texts]].float(), own["library"].float()
    for who, (P, Q, ka, kb) in sources.items():
        for size in (*SIZES, 0):
            fits = [((code(P[:n]) @ ka.T).numpy(), (code(Q) @ kb.T).numpy()) for code in ([rounder(P[args.watch:], size, seed) for seed in range(args.draws)] if size else [lambda q: q])]
            name, much = f"{who}, {f'{size} bytes' if size else 'as it is'}", size or 4 * P.shape[1]
            tell(name, [([a], [b]) for a, b in fits], much)
            tell(f"the names and {name}", [([a, *A.said], [b, *B.said]) for a, b in fits], long + much)
    # the strongest opponent in English: names and six words, and a search model that has practised on such messages (rival.py --messages)
    f, words = Path(args.messages) / "model", run / "english.json"
    if f.exists() and words.exists():
        from library import SEARCH
        SEARCH["messages"] = (str(f), *SEARCH["practised"][1:])
        said, meant = json.loads(words.read_text()), embedder("messages", torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps"))
        tell("names and six English words, after practice with such messages", [([(meant(said["practice"], True) @ meant(texts).T).numpy(), A.count(said["practice"])], [(meant(said["test"], True) @ meant(lib).T).numpy(), B.count(said["test"])])], float(np.mean([len(x.encode()) for x in said["test"]])))
    way = lambda w: hits[w] if w in hits else np.array([x["ways"][w][0] == x["goal"] for x in rows], float)
    both = "the practised pen's names, the pointed words, and "
    others = {"names and signs (libraries.py)": both + "thought: 7 signs of 4096", "names and six English words": "practised and the words: " + both + "the same six pieces as words", "names and six English words, after practice with such messages": "names and six English words, after practice with such messages", "the question and the whole text": "practised and the words: the question and the whole first text"}
    res["ahead"] = {}
    for who in sources:
        for size in (24, 32):
            mine = hits[f"the names and {who}, {size} bytes"]
            for name, w in others.items():
                if name.endswith("such messages") and w not in hits:
                    continue
                d = 100 * (mine - way(w))
                s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
                res["ahead"][f"the names and {who}, {size} bytes, minus {name}"] = f"{d.mean():+.1f} ({np.percentile(s, 2.5):.1f} to {np.percentile(s, 97.5):.1f})"
    print("\n".join(f"{k}: {v}" for k, v in res["ahead"].items()), flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    for step in ("search", "learn", "think", "hear", "keep", "compare"):
        p.add_argument(f"--{step}", action="store_true")
    p.add_argument("--libraries", default="runs/libraries")
    p.add_argument("--turns", default="runs/turns-2")
    p.add_argument("--library", default="runs/turns/library.pt")
    p.add_argument("--written", default="runs/names/searches.json")
    p.add_argument("--messages", default="runs/rival-messages", help="with --compare: the search model that has practised on short messages in English")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--rounds", type=int, default=2, help="so many times through all questions")
    p.add_argument("--steps", type=int, default=0, help="or so many steps")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--gather", type=int, default=4, help="so many batches per step")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--teacher", type=float, default=2.0, help="how much it counts that the vector is like the one of the search model, which has practised on the same questions")
    p.add_argument("--draws", type=int, default=5, help="with --compare: so many vocabularies are drawn for every size")
    p.add_argument("--map", type=int, default=0, help="with --learn: so many texts as well, each with the question what it is about: where does it stand?")
    p.add_argument("--again", type=int, default=3, help="with --map: and every question so many times in between")
    p.add_argument("--look", type=int, default=150)
    p.add_argument("--watch", type=int, default=400)
    p.add_argument("--watched", type=int, default=200)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("search", "learn", "think", "hear", "keep", "compare"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
