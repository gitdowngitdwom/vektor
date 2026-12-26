"""Two libraries: each of the two knows what the other one has never seen.

So far the sender had everything, every text and the question's words. It could have searched alone, and a search model that has practised on the same questions does it as well (rival.py). Talking is worth something
where knowledge is divided. Here the reader has read the first text itself, in a library of its own; the sender has never seen that text, nor the question. The second text stands in the sender's library. What has to
be said, and in what?

  a name       the words of its own text that the reader's state points at, as they are written: a pointer, learned from where the first text names what the second one is about
  a thought    what is wanted, and the pieces of the question that say most, as vectors or in symbols (second.py, without pointing back: there is nothing that both have seen)
  English      a search that the reader writes after five worked examples (names.py), or the name with the same few pieces of the question as words
  everything   the question and the whole first text, for a search model, ready made or after practice

    python3 -I libraries.py --out runs/libraries --gather     # a quarter of an hour: the reader reads every first text and then the question
    python3 -I libraries.py --out runs/libraries --point      # a minute: which words of its text name what to look for next?
    python3 -I second.py --out runs/libraries --first runs/want-spell/want.pt --start runs/turns-2/want.pt --learn --no-back --counted --hard 4
    python3 -I libraries.py --out runs/libraries --compare    # who finds the second text, and what does it cost to say?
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
from want import FRAME, MIND, VOCABULARIES, Want, questions

NUMBERS = 128   # of the pointer


def gather(args, out):
    """The reader reads the first text as text, then the question: what it has in mind at the end, at every piece of the question, and at every piece of the text. With --twice it has the question before the text,
    too: it looks for something while it reads."""
    import torch
    pair, run, t0 = Pair(args), Path(args.turns), time.time()
    kept = torch.load(run / "texts.pt", mmap=True)["texts"]
    items = [{k: x[k] for k in ("ask", "start", "end", "other", "at", "kind")} for x in torch.load(run / "questions-second.pt")]
    title = {t: name for e in json.load(open("data/hotpot/steps-train.json")) for name, t in e["texts"].items()}
    R, mean, axes = pair.R, pair.first.mean, pair.first.axes
    ahead = [R.ids(f" {R.tok.decode(x['ask'][FRAME:len(x['ask']) - FRAME]).strip()}\nMessage:") if args.twice else [] for x in items]
    for x in items:
        x["ids"], covers = pieces(R.tok, kept[x["start"]])
        x["name"] = spots(kept[x["start"]], [named(kept[x["start"]], title[kept[x["end"]]])], covers)   # where the first text names what the second one is about
    print(len(items), f"questions; the first text names the second one's subject in {np.mean([bool(x['name']) for x in items]):.1%}", flush=True)
    order = sorted(range(len(items)), key=lambda i: len(ahead[i]) + len(items[i]["ids"]) + len(items[i]["ask"]))
    with torch.no_grad():
        for c in range(0, len(order), 8):
            some, more = [items[i] for i in order[c:c + 8]], [ahead[i] for i in order[c:c + 8]]
            x, on = questions(R, [a + e["ids"] + e["ask"] for a, e in zip(more, some)], pair.head)
            end, small = on.sum(1) - 1, ((x - mean) @ axes).half().cpu()
            last = x[torch.arange(len(some), device=x.device), end].half().cpu()
            for j, e in enumerate(some):
                k, n = len(more[j]), len(more[j]) + len(e["ids"])
                e["m"], e["t"], e["w"] = last[j].clone(), small[j, k:n].clone(), small[j, n:n + len(e["ask"])].clone()
            if c % 160 == 0 and R.device.type == "mps":
                torch.mps.empty_cache()
            if c % 1600 == 0:
                print(f"{c + len(some)} questions, {(time.time() - t0) / 60:.1f} minutes", flush=True)
    torch.save(items, out / "questions-own.pt")
    print("done", flush=True)


def aim(pointer, some, device, drop=0.0):
    """How strongly the state at the end points at every piece of the text [questions, pieces], as logarithms of shares."""
    import torch
    P, K, b = pointer
    w = max(len(x["t"]) for x in some)
    t, on = torch.zeros(len(some), w, MIND), torch.zeros(len(some), w, dtype=torch.bool)
    for i, x in enumerate(some):
        t[i, :len(x["t"])], on[i, :len(x["t"])] = x["t"].float(), True
    m, t = torch.stack([x["m"] for x in some]).float().to(device), t.to(device)
    m, t = torch.nn.functional.dropout(m, drop), torch.nn.functional.dropout(t, drop / 2)
    return (((t @ K) @ (m @ P)[..., None])[..., 0] / math.sqrt(NUMBERS) + t @ b).masked_fill(~on.to(device), -torch.inf).log_softmax(1)


def said(p, text, covers, share):
    """The words that a pointer says: those of all pieces that get at least so much of what the best one gets."""
    return excerpts(text, covers, np.flatnonzero(p >= share * p.max()).tolist())


def point(args, out):
    """The pointer learns, and then says for every question what to name."""
    import torch
    from transformers import AutoTokenizer
    dev, rng = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps"), random.Random(0)
    items, texts = torch.load(out / "questions-own.pt"), torch.load(Path(args.turns) / "texts.pt", mmap=True)["texts"]
    watch = items[:args.watch]
    near = {x[k] for x in watch for k in ("start", "end")}
    learn = [x for x in items[args.watch:] if x["name"] and x["start"] not in near and x["end"] not in near]
    r = torch.Generator().manual_seed(0)
    pointer = [(torch.randn(a, b, generator=r) / math.sqrt(a)).to(dev).requires_grad_() for a, b in ((len(items[0]["m"]), NUMBERS), (MIND, NUMBERS))] + [torch.zeros(MIND, device=dev, requires_grad=True)]
    opt = torch.optim.AdamW(pointer, lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    tok, mean = AutoTokenizer.from_pretrained(VOCABULARIES["Q"]), None

    def look():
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
    print(len(learn), "questions to learn from,", len(watch), "to watch; before:", look(), flush=True)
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
        if step % 250 == 0:
            print(f"step {step}: loss {mean:.3f}; {look()}", flush=True)
    torch.save([x.detach().cpu() for x in pointer], out / "pointer.pt")
    with torch.no_grad():
        for c in range(0, len(items), 64):
            some = items[c:c + 64]
            for x, q in zip(some, aim(pointer, some, dev).exp().cpu().numpy()):
                x["say"] = said(q[:len(x["t"])], texts[x["start"]], pieces(tok, texts[x["start"]])[1], args.share_name)
    print("for example: " + "; ".join(repr(x["say"]) for x in watch[:12]), flush=True)
    torch.save([{k: x[k] for k in ("ask", "start", "end", "other", "at", "kind", "m", "w", "say")} for x in items], out / "questions-second.pt")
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
    tok, count, res, ranks = AutoTokenizer.from_pretrained(VOCABULARIES["Q"]), Counted(texts), {}, {}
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
        ranks[name] = (p + 1).tolist()
        res[name] = {"first": float((p < 1).mean()), "among three": float((p < 3).mean()), "among six": float((p < 6).mean()), "cost": cost}
        print(f"  {name}: first {res[name]['first']:.1%}, among three {res[name]['among three']:.1%}, among six {res[name]['among six']:.1%}; {cost}", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))
        (out / "ranks.json").write_text(json.dumps(ranks))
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
            symbols(SimpleNamespace(symbols=size_, levels=1, levels_aim=2), want, thoughts, others)
        return want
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
    told = {"the pointer": names_it(names)}
    if Path(args.written).exists():
        wrote = json.loads(Path(args.written).read_text())
        told |= {who: names_it([x[who] for x in wrote]) for who in wrote[0] if who not in ("q", "should find")}
        for x, y in zip(sentences, wrote):
            x["writes"] = y["the small Qwen"]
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
        assert [" ".join(x["q"].split()) for x in wrote] == [" ".join(q.split()) for q in ask] or len(wrote) == len(ask)
        english |= {f"a search that {who} writes": [x[who] for x in wrote] for who in wrote[0] if who not in ("q", "should find")}
        english["the question and a search that the small Qwen writes"] = [f"{q} {x['the small Qwen']}" for q, x in zip(ask, wrote)]
    for which in [x for x in args.searches.split(",") if x]:
        embed = embedder(which, dev)
        there = embed(texts).T
        for name, xs in english.items():
            tell(f"{which} and the words: {name}", fits := [(embed(xs, True) @ there).numpy(), count(xs)], f"{size(xs):.0f} bytes")
            if which == "bge" and name in ("the name", "a search that the small Qwen writes"):
                for x, got in zip(sentences, finds(fits)):
                    x[name] = got
                save()
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    for step in ("gather", "point", "compare"):
        p.add_argument(f"--{step}", action="store_true")
    p.add_argument("--turns", default="runs/turns-2", help="a run of turns.py and second.py: its practice questions and texts")
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--line", default="fixed:1024")
    p.add_argument("--first", default="runs/want-spell/want.pt")
    p.add_argument("--twice", action="store_true", help="with --gather: the question stands before the text as well as behind it")
    p.add_argument("--want", default="", help="with --compare: another request than want.pt of this run")
    p.add_argument("--written", default="runs/names/searches.json", help="with --compare: what the reader wrote when it was asked for a search (names.py)")
    p.add_argument("--searches", default="bge,practised")
    p.add_argument("--share-name", type=float, default=0.2, help="a piece is named if it gets at least so much of what the strongest one gets")
    p.add_argument("--steps", type=int, default=1000)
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
    for step in ("gather", "point", "compare"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
