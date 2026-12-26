"""Two libraries: each of the two knows what the other one has never seen.

So far the sender had everything, every text and the question's words. It could have searched alone, and a search model that has practised on the same questions does it as well (rival.py). Talking is worth something
where knowledge is divided. Here the reader has read the first text itself, in a library of its own; the sender has never seen that text, nor the question. The second text stands in the sender's library. What has to
be said, and in what?

  a name       the words of its own text that the reader's state and its attention heads point at, as they are written: a pointer, learned from where the first text names what the second one is about
  a thought    what is wanted, and the pieces of the question that say most, as vectors or in symbols (second.py, without pointing back: there is nothing that both have seen)
  English      a search that the reader writes after five worked examples (names.py), or the name with the same few pieces of the question as words
  everything   the question and the whole first text, for a search model, ready made or after practice

    python3 -I libraries.py --out runs/libraries --gather     # a quarter of an hour: the reader reads every first text and then the question
    python3 -I libraries.py --out runs/libraries --point      # a minute: which words of its text name what to look for next?
    python3 -I second.py --out runs/libraries --first runs/want-spell/want.pt --start runs/turns-2/want.pt --learn --no-back --counted --hard 4
    python3 -I libraries.py --out runs/libraries --compare    # who finds the second text, and what does it cost to say?
    python3 -I libraries.py --out runs/libraries --say        # what the reader writes for 300 other questions, before practice; the same command again: after it (writer.py)
    python3 -I libraries.py --out runs/libraries --test       # and all of it up to the answer
"""
import argparse, copy, json, math, random, re, sys, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glance import excerpts, spots
from library import Counted
from real import load, pieces
from second import Kept, Pair, ears, named, past, symbols, thoughts_of
from turns import pile, worth
from vote import PROMPTS
from want import DEPTHS, FRAME, MIND, VOCABULARIES, Want, states

NUMBERS = 128            # of the pointer
HEADS = range(8, 24)     # the layers whose attention heads it also listens to: what each of them looks at from the end of the question


def takes_in(pair, items, ahead=None):
    """The reader reads a text and then a question (items: "ids", "ask"). Adds what it has in mind at the end ("m"), at every piece of the question ("w") and at every piece of the text ("t"), and how much every
    attention head looks at each piece of the text from the end of the question ("h": the roots of its shares)."""
    import torch
    from own import angles, layers, turned
    R, mean, axes, t0 = pair.R, pair.first.mean, pair.first.axes, time.time()
    model, before = R.model.model, R.bos + R.ids(pair.head)
    H = len(before)
    ahead = ahead or [[] for _ in items]
    order = sorted(range(len(items)), key=lambda i: len(ahead[i]) + len(items[i]["ids"]) + len(items[i]["ask"]))
    with torch.no_grad():
        for c in range(0, len(order), 8):
            some, more = [items[i] for i in order[c:c + 8]], [ahead[i] for i in order[c:c + 8]]
            ids = [before + a + e["ids"] + e["ask"] for a, e in zip(more, some)]
            w = max(map(len, ids))
            w += -(w - H) % 8
            rows, end = torch.arange(len(some), device=R.device), torch.tensor([len(x) - 1 for x in ids], device=R.device)
            cos, sin = angles(model.rotary_emb.inv_freq.float(), torch.arange(w, device=R.device)[None])
            kept, looks = {}, []

            def look(l, x):
                if l in DEPTHS:
                    kept[l] = x[:, H:]
                if l in HEADS:
                    a, h = model.layers[l].self_attn, model.layers[l].input_layernorm(x)
                    q, k = (f(h).view(len(some), w, -1, a.head_dim).transpose(1, 2) for f in (a.q_proj, a.k_proj))
                    q, k = turned(q, cos, sin)[rows, :, end][:, :, None], turned(k, cos, sin)[:, :, None].expand(-1, -1, a.num_key_value_groups, -1, -1).flatten(1, 2)
                    s = (q @ k.transpose(2, 3))[:, :, 0] / math.sqrt(a.head_dim)
                    looks.append(s.masked_fill(torch.arange(w, device=s.device)[None, None] > end[:, None, None], -torch.inf).softmax(-1))
            layers(SimpleNamespace(layers=model.layers, norm=lambda x: x), R.emb(torch.tensor([x + [R.eos] * (w - len(x)) for x in ids], device=R.device)), cos, sin, look=look)
            x = states(kept)
            small, last, seen = ((x - mean) @ axes).half().cpu(), x[rows, end - H].half().cpu(), torch.cat(looks, 1).sqrt().half().cpu()
            for j, e in enumerate(some):
                k, n = len(more[j]), len(more[j]) + len(e["ids"])
                e["m"], e["t"], e["w"], e["h"] = last[j].clone(), small[j, k:n].clone(), small[j, n:n + len(e["ask"])].clone(), seen[j, :, H + k:H + n].T.clone()
            if c % 160 == 0 and R.device.type == "mps":
                torch.mps.empty_cache()
            if c % 1600 == 0:
                print(f"{c + len(some)} questions, {(time.time() - t0) / 60:.1f} minutes", flush=True)


def gather(args, out):
    """The reader reads the first text as text, then the question: what it has in mind at the end, at every piece of the question, and at every piece of the text. With --twice it has the question before the text,
    too: it looks for something while it reads."""
    import torch
    pair, run = Pair(args), Path(args.turns)
    kept = torch.load(run / "texts.pt", mmap=True)["texts"]
    items = [{k: x[k] for k in ("ask", "start", "end", "other", "at", "kind")} for x in torch.load(run / "questions-second.pt")]
    title = {t: name for e in json.load(open("data/hotpot/steps-train.json")) for name, t in e["texts"].items()}
    R = pair.R
    ahead = [R.ids(f" {R.tok.decode(x['ask'][FRAME:len(x['ask']) - FRAME]).strip()}\nMessage:") if args.twice else [] for x in items]
    for x in items:
        x["ids"], covers = pieces(R.tok, kept[x["start"]])
        x["name"] = spots(kept[x["start"]], [named(kept[x["start"]], title[kept[x["end"]]])], covers)   # where the first text names what the second one is about
    print(len(items), f"questions; the first text names the second one's subject in {np.mean([bool(x['name']) for x in items]):.1%}", flush=True)
    takes_in(pair, items, ahead)
    torch.save(items, out / "questions-own.pt")
    print("done", flush=True)


def aim(pointer, some, device, drop=0.0):
    """How strongly the state at the end points at every piece of the text [questions, pieces], as logarithms of shares: a straight match of the two states, and what the attention heads look at, each as it has proved
    itself."""
    import torch
    P, K, b, c, d = pointer
    w = max(len(x["t"]) for x in some)
    t, h, on = torch.zeros(len(some), w, MIND), torch.zeros(len(some), w, len(c)), torch.zeros(len(some), w, dtype=torch.bool)
    for i, x in enumerate(some):
        t[i, :len(x["t"])], h[i, :len(x["t"])], on[i, :len(x["t"])] = x["t"].float(), x["h"].float(), True
    m, t, h = torch.stack([x["m"] for x in some]).float().to(device), t.to(device), h.to(device)
    less = torch.nn.functional.dropout
    s = ((less(t, drop / 2) @ K) @ (less(m, drop) @ P)[..., None])[..., 0] / math.sqrt(NUMBERS) + less(t, drop / 2) @ b
    return (s + 10 * (less(h, drop / 3) @ c) + h.clamp(min=1e-3).log() @ d).masked_fill(~on.to(device), -torch.inf).log_softmax(1)


def said(p, text, covers, share):
    """The words that a pointer says: those of all pieces that get at least so much of what the best one gets."""
    return excerpts(text, covers, np.flatnonzero(p >= share * p.max()).tolist())


def point(args, out):
    """The pointer learns, and then says for every question what to name. A practice question gets its names from a pointer that has not learned from it, nor from its texts (--folds): on questions that it knows the
    pointer is right far more often than on new ones, and whoever practises with such names learns that nothing else has to be said."""
    import torch
    from transformers import AutoTokenizer
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    items, texts = torch.load(out / "questions-own.pt"), torch.load(Path(args.turns) / "texts.pt", mmap=True)["texts"]
    watch = items[:args.watch]
    texts_of = lambda some: {x[k] for x in some for k in ("start", "end")}
    apart = lambda some, near: [x for x in some if x["start"] not in near and x["end"] not in near]
    learn = apart([x for x in items[args.watch:] if x["name"]], texts_of(watch))
    tok = AutoTokenizer.from_pretrained(VOCABULARIES["Q"])

    def look(pointer, watch):
        """How often the words that are said hold a whole name of what the second text is about, how many letters they have, and how often the best piece belongs to it."""
        whole, top, long = [], [], []
        with torch.no_grad():
            for c in range(0, len(watch), 50):
                some = watch[c:c + 50]
                for x, q in zip(some, aim(pointer, some, dev).exp().cpu().numpy()):
                    q = q[:len(x["t"])]
                    keep = set(np.flatnonzero(q >= args.share_name * q.max()).tolist())
                    if x["name"]:
                        whole.append(any(set(s) <= keep for s in x["name"]))
                        top.append(any(int(q.argmax()) in s for s in x["name"]))
                    long.append(len(said(q, texts[x["start"]], pieces(tok, texts[x["start"]])[1], args.share_name).encode()))
        return f"the strongest piece belongs to the name in {np.mean(top):.1%}, the whole name is said in {np.mean(whole):.1%}, with {np.mean(long):.0f} bytes"

    def practise(learn, watch, every):
        rng, r, mean = random.Random(0), torch.Generator().manual_seed(0), None
        pointer = [(torch.randn(a, b, generator=r) / math.sqrt(a)).to(dev).requires_grad_() for a, b in ((len(items[0]["m"]), NUMBERS), (MIND, NUMBERS))] + [torch.zeros(n, device=dev, requires_grad=True) for n in (MIND, *[items[0]["h"].shape[1]] * 2)]
        opt = torch.optim.AdamW(pointer, lr=2e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
        print(len(learn), "questions to learn from,", len(watch), "to watch; before:", look(pointer, watch), flush=True)
        for step in range(1, args.steps + 1):
            some = rng.sample(learn, 64)
            p = aim(pointer, some, dev, 0.3)
            many = max(len(x["name"]) for x in some)
            goal = torch.zeros(len(some), many, p.shape[1])
            for i, x in enumerate(some):
                for j, places in enumerate(x["name"]):
                    goal[i, j, places] = 1 / len(places)
            goal = goal.to(dev)
            loss = -(goal * p.clamp(min=-50)[:, None]).sum(-1).masked_fill(goal.sum(-1) == 0, -torch.inf).logsumexp(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            mean = loss.item() if mean is None else 0.98 * mean + 0.02 * loss.item()
            if step % every == 0:
                print(f"step {step}: loss {mean:.3f}; {look(pointer, watch)}", flush=True)
        return [x.detach() for x in pointer]

    def says(pointer, items):
        with torch.no_grad():
            for c in range(0, len(items), 64):
                some = items[c:c + 64]
                for x, q in zip(some, aim(pointer, some, dev).exp().cpu().numpy()):
                    x["say"] = said(q[:len(x["t"])], texts[x["start"]], pieces(tok, texts[x["start"]])[1], args.share_name)
    if args.again and (out / "pointer.pt").exists():
        pointer = [x.to(dev) for x in torch.load(out / "pointer.pt")]
    else:
        pointer = practise(learn, watch, 250)
        torch.save([x.cpu() for x in pointer], out / "pointer.pt")
    says(pointer, items)
    print("for example: " + "; ".join(repr(x["say"]) for x in watch[:12]), flush=True)
    ends = random.Random(1).sample(sorted({x["end"] for x in learn}), len({x["end"] for x in learn}))
    for f in range(args.folds):   # by what the second text is about: that is the name
        mine = set(ends[f::args.folds])
        held = [x for x in learn if x["end"] in mine]
        print(f"part {f + 1} of {args.folds}:", end=" ", flush=True)
        says(practise(apart(learn, texts_of(held)), held, args.steps), held)
    torch.save([{k: x[k] for k in ("ask", "start", "end", "other", "at", "kind", "m", "w", "say")} for x in items], out / "questions-second.new")
    (out / "questions-second.new").replace(out / "questions-second.pt")
    print("done", flush=True)


def compare(args, out):
    """The 193 watched questions of two steps that names.py looks at, too, in the same library of 6,825 texts; the first text is not in it."""
    import torch
    from transformers import AutoTokenizer
    from names import embedder, places
    torch.set_grad_enabled(False)
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    run = Path(args.turns)
    items, texts, keys = pile(SimpleNamespace(watch=args.watch, looks=2000), run)
    items = [x for x in items[:args.watch] if x["kind"] == 2]
    kept = torch.load(out / "questions-second.pt")
    mine, others = kept[:len(items)], kept[args.watch:]
    assert all(tuple(a["ask"]) == tuple(b["ask"]) for a, b in zip(items, mine)), "other questions than in the pile"
    start, end = (np.array([x[k] for x in items]) for k in ("start", "end"))
    f = out / "weights.json"   # (--test may be reading it meanwhile: it never stands there half finished)
    tok, count, res, ranks, weights = AutoTokenizer.from_pretrained(VOCABULARIES["Q"]), Counted(texts), {}, {}, json.loads(f.read_text()) if f.exists() else {}
    ask, names = [tok.decode(x["ask"][FRAME:len(x["ask"]) - FRAME]).strip() for x in mine], [x["say"] for x in mine]
    size = lambda xs: float(np.mean([len(x.encode()) for x in xs]))
    title = {t: name for e in json.load(open("data/hotpot/steps-train.json")) for name, t in e["texts"].items()}
    title |= {e["text"]: e["title"].replace("_", " ") for es in load("train", 1, 1000).values() for e in es}

    def finds(fits):
        """Which text every message finds first, and in which place the right one is."""
        fits = np.array(fits)
        total = np.tensordot(worth(fits, end, start), fits, 1)
        total[np.arange(len(total)), start] = -np.inf
        return [{"finds": title.get(texts[int(t.argmax())]), "place of the right one": int(r) + 1} for t, r in zip(total, places(fits, end, start))]

    def tell(name, fits, cost):
        p = places(np.array(fits), end, start)
        ranks[name], weights[name] = (p + 1).tolist(), worth(np.array(fits), end, start)
        res[name] = {"first": float((p < 1).mean()), "among three": float((p < 3).mean()), "among six": float((p < 6).mean()), "cost": cost}
        print(f"  {name}: first {res[name]['first']:.1%}, among three {res[name]['among three']:.1%}, among six {res[name]['among six']:.1%}; {cost}", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))
        (out / "ranks.json").write_text(json.dumps(ranks))
        (out / "weights.json").write_text(json.dumps(weights, indent=1))   # how much each part of a message counts (libraries.py --test)
    base = Want(dev, args.want or out / "want.pt")
    shelf = Kept(keys, texts, base.spells)
    thoughts = lambda some: thoughts_of(some, int(base.spells), dev)
    m, words = thoughts(mine)
    asked = m.cpu(), tuple(x.cpu() for x in words)

    def few(most, size_=0):
        want = copy.copy(base)
        ears(want, shelf)
        want.most = torch.tensor(most)
        if size_:
            symbols(SimpleNamespace(symbols=size_, levels=1, levels_aim=wanted(size_)), want, thoughts, others)
        return want
    wanted = lambda size_: 2 if size_ < 1000 else 1   # so many signs for what is wanted: of 4,096 the first one says it all, a second one would always be the same
    by_name = count(names)
    print(f"{len(items)} questions, {len(texts)} texts", flush=True)
    tell("a thought straight from the start, as it was", [past(Want(dev, run / "want.pt"), shelf, asked), by_name], f"{size(names):.0f} bytes and 1,673 numbers; has learned nothing about this")
    tell("the name alone, counted", [by_name], f"{size(names):.0f} bytes")
    vectors, signs = few(6), few(6, 256)
    tell("a thought alone, vectors", [past(vectors, shelf, asked)], "704 numbers")
    f = past(signs, shelf, asked)
    tell("a thought alone, 8 symbols", [f], "8 bytes")
    tell("the name and 8 symbols", [f, by_name], f"{size(names) + 8:.0f} bytes")
    tell("the name and a thought in vectors", [past(vectors, shelf, asked), by_name], f"{size(names):.0f} bytes and 704 numbers")
    signs.save(out / "want-signs.pt")
    vectors.save(out / "want-read-vectors-6.pt")
    # what every message looks like and what it finds; and what each symbol gathers
    silence, gathers, kinds, common = tuple(torch.zeros(1, 8, n, device=dev) for n in (signs.q.shape[1], signs.words)), {}, {}, Counter()
    for c in range(0, len(kept), 64):
        signs.score((t := thoughts(some := kept[c:c + 64]))[0], silence, words=t[1])
        a, b, o = (x.cpu() for x in signs.spoken)
        for i, x in enumerate(some):
            for j in range(len(x["ask"])):
                if o[i, j]:
                    gathers.setdefault(int(b[i, j, 0]), Counter())[tok.decode([x["ask"][j]]).strip()] += 1
            q = set(re.findall(r"[a-z]{3,}", tok.decode(x["ask"][FRAME:len(x["ask"]) - FRAME]).lower()))
            common.update(q)
            kinds.setdefault(int(a[i, 0]), []).append(q)

    def typical(some):
        n = Counter(w for q in some for w in q)
        return sorted((w for w in n if n[w] > 1), key=lambda w: -n[w] / len(some) * math.log(n[w] / len(some) / (common[w] / len(kept))))[:8]
    signs.score((t := thoughts(mine))[0], silence, words=t[1])
    aims, which, on = (x.cpu() for x in signs.spoken)
    both, alone = np.array([f, by_name]), np.array([by_name])
    sentences = [{"q": q, "from": title.get(texts[s]), "to": title.get(texts[e]), "name": n, "wanted": aims[i].tolist(), "said": [[tok.decode([x["ask"][j]]).strip(), int(which[i, j, 0])] for j in range(len(x["ask"])) if on[i, j]]}
                 for i, (q, s, e, n, x) in enumerate(zip(ask, start, end, names, mine))]
    for how, z in (("with the symbols", both), ("the name alone", alone)):
        for x, got in zip(sentences, finds(z)):
            x[how] = got
    # where in the first text the reader's state points, word by word
    own, pointer = torch.load(out / "questions-own.pt")[:len(items)], [x.to(dev) for x in torch.load(out / "pointer.pt")]
    strong = aim(pointer, own, dev).exp().cpu().numpy()
    for i, (x, e) in enumerate(zip(sentences, own)):
        text = texts[start[i]]
        covers, p = pieces(tok, text)[1], strong[i, :len(e["t"])] / strong[i, :len(e["t"])].max()
        x["text"] = [[w[0], round(float(max([v for v, (a, b) in zip(p, covers) if a < w.end() + 1 and b > w.start() + 1] or [0])), 3)] for w in re.finditer(r"\S+", text)]
        x["leads on"] = named(text, title[texts[end[i]]])
    # who names the right thing: the pointer, or the reader (and a larger one) when it writes?
    plain, right = lambda t: re.sub(r"\W+", " ", t.lower()).strip(), [x["leads on"] for x in sentences]

    def names_it(xs):
        some = [[w in plain(x).split() for w in plain(r).split()] for x, r in zip(xs, right) if plain(r)]
        return {"the whole name": float(np.mean([all(x) for x in some])), "at least half of it": float(np.mean([np.mean(x) >= 0.5 for x in some]))}

    def where_wrong(a, b):
        """How often b holds the whole name, or at least half of it, where a does not."""
        some = [[[w in plain(x).split() for w in plain(r).split()] for x in (x, y)] for x, y, r in zip(a, b, right) if plain(r)]
        whole, half = [y for x, y in some if not all(x)], [y for x, y in some if np.mean(x) < 0.5]
        return {"the whole name": float(np.mean([all(y) for y in whole])), "of": len(whole), "at least half of it": float(np.mean([np.mean(y) >= 0.5 for y in half])), "of these": len(half)}
    told = {"the pointer": names_it(names)}
    if Path(args.written).exists():
        wrote = json.loads(Path(args.written).read_text())
        told |= {who: names_it([x[who] for x in wrote]) for who in wrote[0] if who not in ("q", "should find")}
        for x, y in zip(sentences, wrote):
            x["writes"], x["writes after practice"] = y["the small Qwen"], y.get("the practised Qwen")
        if "the practised Qwen" in wrote[0]:
            pen = [x["the practised Qwen"] for x in wrote]
            res["where the practised pen is wrong, the pointer has"], res["where the pointer is wrong, the practised pen has"] = where_wrong(pen, names), where_wrong(names, pen)
            told["the practised pen and the pointer together"] = names_it([f"{a} {b}" for a, b in zip(pen, names)])
            print("where the practised pen is wrong, the pointer has: ", res["where the practised pen is wrong, the pointer has"], "; the other way round: ", res["where the pointer is wrong, the practised pen has"], flush=True)
    res["who names the right thing"] = told
    print("who names the right thing: " + "; ".join(f"{a}: " + ", ".join(f"{b} {v:.1%}" for b, v in x.items()) for a, x in told.items()), flush=True)
    save = lambda: (out / "sentences.json").write_text(json.dumps({"symbols": {k: {"times": sum(v.values()), "words": v.most_common(20)} for k, v in sorted(gathers.items(), key=lambda x: -sum(x[1].values()))},
                                                    "kinds": {k: {"times": len(v), "words": typical(v)} for k, v in sorted(kinds.items(), key=lambda x: -len(x[1]))}, "sentences": sentences}, indent=1, ensure_ascii=False))
    save()
    # the same pieces of the question that the symbols stand for, as English words
    same = [f"{n} {' '.join(w.strip() for w in tok.batch_decode([[p] for j, p in enumerate(x['ask']) if on[i, j]]))}" for i, (x, n) in enumerate(zip(mine, names))]
    english = {"the name": names, "the name and the same six pieces as words": same, "the question and the name": [f"{q} {n}" for q, n in zip(ask, names)], "the question and the whole first text": [f"{q} {texts[t]}" for q, t in zip(ask, start)]}
    if (f := Path(args.written)).exists():
        wrote = json.loads(f.read_text())
        assert all(re.sub(r"\W+", "", x["q"]) == re.sub(r"\W+", "", q) for x, q in zip(wrote, ask)) and len(wrote) == len(ask), "other questions"
        english |= {f"a search that {who} writes": [x[who] for x in wrote] for who in wrote[0] if who not in ("q", "should find")}
        for who in ("the small Qwen", "the practised Qwen"):
            if who in wrote[0]:
                english[f"the question and a search that {who} writes"] = [f"{q} {x[who]}" for q, x in zip(ask, wrote)]
        if "the practised Qwen" in wrote[0]:   # the name as the practised pen writes it, beside the same six pieces
            both = [f"{x['the practised Qwen']} {n}" for x, n in zip(wrote, names)]
            english["the practised pen's names, the pointed words, and the same six pieces as words"] = [f"{b} {t[len(n):].strip()}" for b, t, n in zip(both, same, names)]
            english["the question, the practised pen's names and the pointed words"] = [f"{q} {b}" for q, b in zip(ask, both)]
            english["the practised pen's names and the same six pieces as words"] = [f"{x['the practised Qwen']} {t[len(n):].strip()}" for x, t, n in zip(wrote, same, names)]
            english["the practised pen's names and the pointed words"] = [f"{x['the practised Qwen']} {n}" for x, n in zip(wrote, names)]
    for which in [x for x in args.searches.split(",") if x]:
        embed, f = embedder(which, dev), out / f"meanings-{which}.pt"
        have = torch.load(f) if f.exists() else {"texts": None}
        if have["texts"] != texts:
            have = {"texts": texts, "there": embed(texts).half()}
            torch.save(have, f)
        there = have["there"].float().T
        if which == "bge":   # the thought beside the name, which a search model looks for, too: read off (six pieces), and as it was practised
            near, bytes_ = (embed(names, True) @ there).numpy(), lambda w: size(names) + (len(w.signs) * int(w.most) * math.log2(w.signs.shape[1]) + len(w.aims) * math.log2(w.aims.shape[1])) / 8
            tell("name and thought: six pieces as vectors", [past(vectors, shelf, asked), near, by_name], f"{size(names):.0f} bytes and 704 numbers")
            pens = {f"the practised pen's names{more}": english[x] for more, x in (("", "a search that the practised Qwen writes"), (", the pointed words,", "the practised pen's names and the pointed words")) if x in english}
            pens = {k: (xs, (embed(xs, True) @ there).numpy(), count(xs)) for k, xs in pens.items()}
            for k, (xs, a, b) in pens.items():
                tell(f"{k} and thought: six pieces as vectors", [past(vectors, shelf, asked), a, b], f"{size(xs):.0f} bytes and 704 numbers")
            for most, size_ in ((6, 256), (6, 4096), (4, 4096)):
                w = few(most, size_)
                tell(f"name and thought: {most + wanted(size_)} signs of {size_}", [past(w, shelf, asked), near, by_name], f"{bytes_(w):.0f} bytes")
                w.save(out / f"want-read-{size_}-{most}.pt")
                for k, (xs, a, b) in pens.items():
                    tell(f"{k} and thought: {most + wanted(size_)} signs of {size_}", fits := [past(w, shelf, asked), a, b], f"{bytes_(w) - size(names) + size(xs):.0f} bytes")
                    if size_ == 256 and "pointed" in k:   # the whole message, as the page shows it (its signs are those of "said" and "wanted")
                        for x, got in zip(sentences, finds(fits)):
                            x["the whole message"] = got
                        save()
            for f_ in [x for x in args.wants.split(",") if x]:
                w = Want(dev, out / f_)
                tell(f"name and thought, practised: {f_}", [past(w, shelf, asked), near, by_name], f"{bytes_(w):.0f} bytes" if hasattr(w, "signs") else f"{size(names):.0f} bytes and {w.q.shape[1] + w.words * (int(w.most) if hasattr(w, 'most') and int(w.most) else 21)} numbers")
                for k, (xs, a, b) in pens.items():
                    if hasattr(w, "signs"):
                        tell(f"{k} and thought, practised: {f_}", [past(w, shelf, asked), a, b], f"{bytes_(w) - size(names) + size(xs):.0f} bytes")
        for name, xs in english.items():
            tell(f"{which} and the words: {name}", fits := [(embed(xs, True) @ there).numpy(), count(xs)], f"{size(xs):.0f} bytes")
            if which == "bge" and name in ("the name", "a search that the small Qwen writes", "a search that the practised Qwen writes"):
                for x, got in zip(sentences, finds(fits)):
                    x[name] = got
                save()
    print("done", flush=True)


def say(args, out):
    """What the reader writes for the questions of the test, before and (in a second call) after practice. Steps of their own: a second Qwen does not fit beside the two models, and what one writer leaves behind on
    a Mac's GPU does not leave room for the next."""
    import torch
    import writer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from names import WRITERS, write
    from second import chosen
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    q, s = (AutoTokenizer.from_pretrained(VOCABULARIES[k]) for k in ("Q", "S"))
    ids = lambda t: q(t, add_special_tokens=False)["input_ids"]
    pair = SimpleNamespace(m=SimpleNamespace(S=SimpleNamespace(tok=s)), ask=lambda t: ids(PROMPTS["three"][1].format(q=t)))
    two, _ = chosen(pair, args.test_questions)
    first = [e["texts"][e["start"]] for e in two]
    f = out / "test-searches.json"
    rows = json.loads(f.read_text()) if f.exists() else [{"q": e["q"], "should find": e["end"]} for e in two]
    save = lambda who, wrote: f.write_text(json.dumps([x | {who: w} for x, w in zip(rows, wrote)], indent=1, ensure_ascii=False))
    if "the small Qwen" not in rows[0]:
        save("the small Qwen", write(WRITERS["the small Qwen"], [e["q"] for e in two], first, dev))
        return print("half done: the practised one writes in the next call", flush=True)
    model = AutoModelForCausalLM.from_pretrained(VOCABULARIES["Q"], dtype=torch.float32).to(dev).eval()
    writer.add(model, 16, dev, torch.load(args.pen))
    before, plain = ids(PROMPTS["one"][0]), lambda t: q.decode(pair.ask(t)[FRAME:-FRAME]).strip()   # the question as in practice
    pen = writer.write(q, model, [{"ids": before + pieces(q, t)[0] + ids(writer.ASK.format(q=plain(e["q"])))} for t, e in zip(first, two)], dev, best=3)
    save("the practised Qwen", pen)
    print("for example:", pen[:8], "\ndone", flush=True)


def test(args, out):
    """The whole way, on the 300 questions of second.py's test. The reader has read the first text, says something, the sender finds a text in its library and sends back places of it, and the reader answers from them. And
    in English: a search that the reader writes, the question with the pointed words, or everything; what is found comes back as text then. The sender's library: the 3,842 texts of turns.py's test, but not the first one."""
    import torch
    from transformers import AutoTokenizer
    from names import embedder
    from real import grade, norm
    from second import chosen
    from turns import Library, answered
    pair, dev = Pair(args), None
    dev = pair.R.device
    two, _ = chosen(pair, args.test_questions)
    z = torch.load(args.library)
    texts, where = z["texts"], {t: i for i, t in enumerate(z["texts"])}
    first, items = [e["texts"][e["start"]] for e in two], [{"q": e["q"], "gold": [e["a"]]} for e in two]
    start, end, every = np.array([where[t] for t in first]), np.array([where[e["texts"][e["end"]]] for e in two]), range(len(two))
    lib_args = SimpleNamespace(first=args.first, text="", thought_only=True, mute=True, both=False, share=0.2, last=args.last, intro=args.intro, heads="runs/glance/heads.json:5")
    libs = {}
    for name in ["want.pt", *(x for x in [*args.wants.split(","), *args.read.split(",")] if x and (out / x).exists())]:
        libs[name] = Library(lib_args, out, pair, texts, z["keys"])
        libs[name].wants[2] = Want(dev, out / name)
    tok, count, weights = pair.R.tok, Counted(texts), json.loads((out / "weights.json").read_text())
    own = [{"ids": pieces(tok, t)[0], "ask": pair.ask(e["q"])} for t, e in zip(first, two)]
    takes_in(pair, own)
    pointer = [x.to(dev) for x in torch.load(out / "pointer.pt")]
    strong = torch.nn.utils.rnn.pad_sequence([aim(pointer, own[c:c + 1], dev)[0].exp().cpu() for c in every], batch_first=True).numpy()
    names = [said(strong[i, :len(own[i]["t"])], first[i], pieces(tok, first[i])[1], args.share_name) for i in every]
    size = lambda xs: float(np.mean([len(x.encode()) for x in xs]))

    def request(x):
        on = torch.zeros(len(x["w"]))
        on[FRAME:len(x["w"]) - FRAME] = 1
        return x["m"].float(), (torch.cat([x["w"].float(), torch.tensor(x["ask"], dtype=torch.float32)[:, None]], 1), on), None, ""
    asked = [request(x) for x in own]

    def best(fits, w):
        s = np.tensordot(w, np.array(fits), 1)
        s[every, start] = -np.inf
        return s.argmax(1)
    free = libs["want.pt"].free
    free()
    searches = json.loads((out / "test-searches.json").read_text())[:len(two)]   # --say
    assert [x["q"] for x in searches] == [e["q"] for e in two], "other questions"
    wrote = [x["the small Qwen"] for x in searches]
    english = {"a search that the small Qwen writes": wrote, "the question and a search that the small Qwen writes": [f"{e['q']} {w}" for e, w in zip(two, wrote)], "the name": names, "the question and the name": [f"{e['q']} {n}" for e, n in zip(two, names)],
               "the question and the whole first text": [f"{e['q']} {t}" for e, t in zip(two, first)]}
    pen = both = None
    if "the practised Qwen" in searches[0]:   # after it has practised to write the name (writer.py)
        pen = [x["the practised Qwen"] for x in searches]
        both = [f"{a} {b}" for a, b in zip(pen, names)]
        english |= {"a search that the practised Qwen writes": pen, "the question and a search that the practised Qwen writes": [f"{e['q']} {n}" for e, n in zip(two, pen)],
                    "the practised pen's names and the pointed words": both, "the question, the practised pen's names and the pointed words": [f"{e['q']} {n}" for e, n in zip(two, both)]}
    six = next((lib.wants[2] for name, lib in libs.items() if name.startswith("want-read") and int(lib.wants[2].most) == 6), None)
    if six is not None:   # the same six pieces of the question as English words
        silence, few = tuple(torch.zeros(1, 8, n, device=dev) for n in (six.q.shape[1], six.words)), []
        with torch.no_grad():
            for x, (m, (w, on), *_) in zip(own, asked):
                six.score(m[None].to(dev), silence, words=(w[None].to(dev), on[None].to(dev)))
                few.append(" ".join(tok.decode([x["ask"][j]]).strip() for j in torch.nonzero(six.spoken[2][0].cpu()).flatten().tolist()))
        english |= {f"{who} and the same six pieces as words": [f"{n} {t}" for n, t in zip(xs, few)] for who, xs in (("the name", names), ("the practised pen's names", pen), ("the practised pen's names, the pointed words,", both)) if xs}
    found, cost, ways, near = {}, {}, {}, {}
    for which in [x for x in args.searches.split(",") if x]:
        embed = embedder(which, dev)
        there = embed(texts).T
        if which == "bge":
            near = {who: (embed(xs, True) @ there).numpy() for who, xs in (("pointer", names), ("pen", pen), ("both", both)) if xs}
        for name, xs in english.items():
            way = f"{which} and the words: {name}"
            if way in weights and (which == "bge" or name in ("the question and the whole first text", "the practised pen's names, the pointed words, and the same six pieces as words")):   # where practice helped a search with text
                found[way], cost[way] = best([(embed(xs, True) @ there).numpy(), count(xs)], weights[way]), f"{size(xs):.0f} bytes"
        del embed
        free()
    called, uses = {"want-read-vectors-6.pt": "name and thought: six pieces as vectors", "want-vectors-6.pt": "name and thought, practised: want-vectors-6.pt", "want-read-256-6.pt": "name and thought: 8 signs of 256", "want-read-4096-6.pt": "name and thought: 7 signs of 4096", "want-read-4096-4.pt": "name and thought: 5 signs of 4096"}, {}
    for name, lib in libs.items():
        if name == "want.pt":
            continue
        want, fit, way = lib.wants[2], lib.fits(2, asked)[0], called.get(name, f"name and thought, practised: {name}")
        for who, xs in (("pointer", names), ("pen", pen), ("both", both)):
            w = {"pointer": way, "pen": f"the practised pen's names and {way.removeprefix('name and ')}", "both": f"the practised pen's names, the pointed words, and {way.removeprefix('name and ')}"}[who]
            if xs is None or w not in weights or (who != "both" and pen and name != "want-read-4096-6.pt"):   # (one vocabulary with every kind of name is enough)
                continue
            found[w] = best([fit, near[who], count(xs)], weights[w])
            cost[w] = f"{size(xs) + (len(want.signs) * int(want.most) * math.log2(want.signs.shape[1]) + len(want.aims) * math.log2(want.aims.shape[1])) / 8:.0f} bytes" if hasattr(want, "signs") else f"{size(xs):.0f} bytes and {want.q.shape[1] + want.words * int(want.most)} numbers"
            ways[w] = [({"turn": 2, "request": asked[i], "before": [], "text": int(t)}, 1) for i, t in zip(every, found[w])]
            uses.setdefault(name, []).append(w)
        if name != "want-read-4096-6.pt":
            continue
        given = f"the right text given, {way}"
        ways[given] = [({"turn": 2, "request": asked[i], "before": [], "text": int(t)}, 1) for i, t in zip(every, end)]
        uses.setdefault(name, []).append(given)
    mark, done, res, lines = (lambda a, gold: bool(grade(a, gold)[0])), {}, {}, [{"q": e["q"], "gold": e["gold"], "name": n, "writes": w, "the practised pen": p, "ways": {}} for e, n, w, p in zip(items, names, wrote, pen or [None] * len(items))]
    for name, some in uses.items():   # places and their words come back
        done |= answered(libs[name], items, {w: ways[w] for w in some}, mark)
    reads = SimpleNamespace(pair=pair, texts=texts, free=free, views=lambda some: [pair.reader.read([texts[x["text"]] for x in some], [pair.head] * len(some))])   # or the text itself
    text = {w: [({"text": int(t)}, 1) for t in f] for w, f in found.items() if w not in ways} | {"the right text given, read": [({"text": int(t)}, 1) for t in end]}
    done |= answered(reads, items, text, mark)
    inside = lambda a, b: f" {a} " in f" {b} "
    for way, some in (ways | text).items():
        got, at = [done[id(x)] for x, _ in some], np.array([x["text"] for x, _ in some])
        res[way] = {"finds the text": float(np.mean(at == end)), "right": float(np.mean([r for _, r in got])), "F1": float(np.mean([grade(a, e["gold"])[1] for (a, _), e in zip(got, items)])),
                    "either": float(np.mean([bool(norm(a)) and any(inside(norm(g), norm(a)) or inside(norm(a), norm(g)) for g in e["gold"] if norm(g)) for (a, _), e in zip(got, items)])), "cost": cost.get(way, "")}
        for i, (a, r) in enumerate(got):
            lines[i]["ways"][way] = [int(at[i]), a, r]
        print(f"  {way}: finds the text {res[way]['finds the text']:.1%}, right {res[way]['right']:.1%}, F1 {res[way]['F1']:.1%}, either {res[way]['either']:.1%}; {res[way]['cost']}", flush=True)
    (out / "test.json").write_text(json.dumps({"questions": len(items), "texts": len(texts), "ways": res}, indent=1))
    (out / "test-answers.jsonl").write_text("".join(json.dumps(x | {"start": int(a), "goal": int(b)}, ensure_ascii=False) + "\n" for x, a, b in zip(lines, start, end)))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    for step in ("gather", "point", "compare", "say", "test"):
        p.add_argument(f"--{step}", action="store_true")
    p.add_argument("--turns", default="runs/turns-2", help="a run of turns.py and second.py: its practice questions and texts")
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--line", default="fixed:1024")
    p.add_argument("--first", default="runs/want-spell/want.pt")
    p.add_argument("--twice", action="store_true", help="with --gather: the question stands before the text as well as behind it")
    p.add_argument("--want", default="", help="with --compare: another request than want.pt of this run")
    p.add_argument("--wants", default="", help="with --compare and --test: practised requests of this run")
    p.add_argument("--written", default="runs/names/searches.json", help="with --compare: what the reader wrote when it was asked for a search (names.py)")
    p.add_argument("--pen", default="runs/writer/lora.pt", help="with --say: what the reader has learned to write (writer.py)")
    p.add_argument("--read", default="want-read-4096-6.pt,want-read-vectors-6.pt,want-read-256-6.pt", help="with --test: vocabularies read off finished thoughts (--compare writes them)")
    p.add_argument("--library", default="runs/turns/library.pt", help="with --test: the texts of turns.py's test, as the sender remembers them")
    p.add_argument("--test-questions", type=int, default=300)
    p.add_argument("--last", type=float, default=0.3, help="with --test: so much of the text that was found comes back")
    p.add_argument("--intro", type=int, default=12, help="with --test: and so many places from its beginning")
    p.add_argument("--searches", default="bge,practised")
    p.add_argument("--share-name", type=float, default=0.2, help="a piece is named if it gets at least so much of what the strongest one gets")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--folds", type=int, default=5, help="with --point: the practice questions get their names from so many pointers, each of which has not learned from them (0: from the one that has)")
    p.add_argument("--again", action="store_true", help="with --point: the pointer is there already")
    p.add_argument("--watch", type=int, default=400)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cpu:
        import run
        import torch
        run.pick_device = lambda: torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("gather", "point", "compare", "say", "test"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
