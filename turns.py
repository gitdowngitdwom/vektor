"""How many thoughts does it take? The reader notices by itself whether what came back is enough.

second.py prescribes two turns, for questions that need two. Here both kinds of questions lie in one pile, about one library, and nobody says which is which: one-step questions about Wikipedia
paragraphs (SQuAD) and two-step ones (HotpotQA). The first thought asks for what leads on: the answer, or the name of whom to ask about next. With what came back in front of it, the reader's
state at the end of the question says whether that is enough: one learned direction in it, nothing more. If it is not, the reader thinks a second time and points back (second.py).

    python3 -I turns.py --out runs/turns --mix        # both piles, from want.py --alone and second.py --gather
    for step in learn-first think learn; do python3 -I second.py --out runs/turns --first runs/want-spell/want.pt --$step; done
    python3 -I turns.py --out runs/turns --enough     # seconds: is it enough?
    python3 -I turns.py --out runs/turns --test       # 300 other questions of each kind

In the test: always one thought, always two, as many as the reader itself thinks it takes, and as many as it really takes (told).
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glance import Closer, excerpts
from real import grade, load, pieces
from second import LONGEST, Kept, Pair, chosen, home, past, together
from want import Want


def mix(args, out):
    """Both kinds of questions in one pile, each with the text to go to first and the places there that lead on (via), and two texts that only look right."""
    import torch
    rng, pool = random.Random(63), torch.load(Path(args.two) / "texts.pt")
    texts, keys = list(pool["texts"]), list(pool["keys"])
    items, where, arts = [{**x, "kind": 2} for x in torch.load(Path(args.two) / "questions.pt")], {t: i for i, t in enumerate(texts)}, {}
    for f in sorted(Path(args.one).glob("kept-*.pt")):
        for e in torch.load(f):
            if e["kind"] == "squad" and not e["held"] and len(e["k"]) <= LONGEST:
                arts.setdefault(e["title"], []).append(e)

    def known(e):
        if e["text"] not in where:
            where[e["text"]] = len(texts)
            texts.append(e["text"])
            keys.append(e["k"].clone())
        return where[e["text"]]
    some = [(t, e) for t, es in arts.items() if len(es) > 2 for e in es]
    for t, e in rng.sample(some, args.questions):
        i = rng.randrange(len(e["asks"]))
        if len(e["asks"][i]) <= 64:
            a, b = rng.sample([x for x in arts[t] if x is not e], 2)
            items.append({"kind": 1, "ask": e["asks"][i], "via": e["at"][i], "at": e["at"][i], "start": known(e), "end": known(a), "other": known(b), "m": e["m"][i].clone(), "w": e["w"][i].clone()})
    rng.shuffle(items)
    torch.save({"texts": texts, "keys": keys}, out / "texts.pt")
    torch.save(items, out / "questions.pt")
    print(f"{sum(x['kind'] == 1 for x in items)} questions of one step, {sum(x['kind'] == 2 for x in items)} of two, {len(texts)} texts\ndone", flush=True)


def enough(args, out):
    """One direction in the reader's state behind what the first thought brought: is the answer there, or only what leads on?"""
    import torch
    items = torch.load(out / "questions-second.pt")
    x, y, came = torch.stack([e["m"] for e in items]).float(), torch.tensor([float(e["kind"] == 1) for e in items]), torch.tensor([e["came"] for e in items])
    learn, watch = came.clone(), came.clone()   # only where the right places came back, there is something to learn
    learn[:args.watch], watch[args.watch:] = False, False
    mean, best = x[learn].mean(0), None
    for ridge in (1e-4, 1e-3, 1e-2):
        w, b = torch.zeros(x.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits((x[learn] - mean) @ w + b, y[learn]) + ridge * w.pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            z = (x - mean) @ w + b
            right = lambda on: ((z[on] > 0) == (y[on] > 0)).float().mean().item()
            print(f"ridge {ridge}: right in {right(learn):.1%} of {int(learn.sum())} questions it learned from, in {right(watch):.1%} of {int(watch.sum())} others", flush=True)
            if best is None or right(watch) > best[0]:
                best = right(watch), w.detach().clone(), (b - mean @ w).detach().clone()
    torch.save({"w": best[1], "b": best[2]}, out / "enough.pt")
    print("done", flush=True)


def tuple_of(thoughts, i, device):
    """Request number i out of batches of eight, back on the device."""
    m, words = thoughts[i // 8]
    return m[i % 8:i % 8 + 1].to(device), tuple(x[i % 8:i % 8 + 1].to(device) for x in words)


def test(args, out):
    import torch
    from vote import write
    pair = Pair(args)
    R, key, tok = pair.R, args.memory.split(":")[1], pair.m.S.tok
    pair.first, second, straight = Want(R.device, out / "first.pt"), Want(R.device, out / "want.pt"), Want(R.device, args.first)
    gate = {k: v.to(R.device) for k, v in torch.load(out / "enough.pt").items()}
    # the questions of two steps are second.py's, those of one step stand in SQuAD's other half; the library holds the texts of both, and all other paragraphs of those articles
    two, texts = chosen(pair, args.test_questions)
    rng, squad = random.Random(64), [e for es in load("dev", 2, 1000).values() for e in es if len(pieces(tok, e["text"])[0]) <= LONGEST]
    one = [(e, *rng.choice(e["qs"])[1:]) for e in rng.sample(squad, args.test_questions)]
    items = [{"kind": 2, "q": e["q"], "gold": [e["a"]], "end": e["texts"][e["end"]], "start": e["texts"][e["start"]]} for e in two] + [{"kind": 1, "q": q, "gold": gold, "end": e["text"], "start": e["text"]} for e, q, gold in one]
    old = {}
    for f in (out / "library.pt", Path(args.two) / "library.pt"):
        if f.exists():
            z = torch.load(f)
            old |= dict(zip(z["texts"], z["keys"]))
    texts = list(dict.fromkeys(texts + [e["text"] for e in squad]))
    fresh = [t for t in texts if t not in old]
    old |= dict(zip(fresh, pair.read(fresh, "library") if fresh else []))
    torch.save({"texts": texts, "keys": [old[t] for t in texts]}, out / "library.pt")
    keys, where = Kept([old[t] for t in texts], texts, pair.first.spells), {t: i for i, t in enumerate(texts)}
    asks, kind = [pair.ask(e["q"]) for e in items], np.array([e["kind"] for e in items])
    start, end, rows = np.array([where[e["start"]] for e in items]), np.array([where[e["end"]] for e in items]), np.arange(len(items))
    free = torch.mps.empty_cache if R.device.type == "mps" else (lambda: None)
    print(len(items), "questions,", len(texts), "texts in the library", flush=True)

    with torch.no_grad():
        alone = together([home(pair.first.think(R, asks[c:c + 8])) for c in range(0, len(asks), 8)])
        by_first, by_straight = past(pair.first, keys, alone), past(straight, keys, alone)
        top, direct, sure, thoughts, backs = by_first.argmax(1), by_straight.argmax(1), [], [], []
        for c in range(0, len(items), 8):
            part = range(c, min(c + 8, len(items)))
            some = [asks[i] for i in part]
            thought = pair.first.think(R, some)
            seen, back = zip(*[pair.places(pair.first, thought, j, keys[top[i]], args.share) for j, i in enumerate(part)])
            again = second.made(*pair.behind([texts[top[i]] for i in part], seen, some), some)
            sure += torch.sigmoid(again[0].float() @ gate["w"] + gate["b"]).cpu().tolist()   # does the reader think that this is enough?
            thoughts.append(home(again))
            backs += back
            free()
        by_second = past(second, keys, together(thoughts), tuple(torch.stack(x) for x in zip(*backs)))
        by_second[rows, top] = -np.inf
    last, sure = by_second.argmax(1), np.array(sure)
    hit = lambda s, gold, k=1: (s > s[rows, gold][:, None]).sum(1) < k
    each = lambda x: {f"{k} step{'s' * (k - 1)}": float(np.asarray(x)[kind == k].mean()) for k in (1, 2)}
    say = lambda x: ", ".join(f"{a} {b:.1%}" for a, b in x.items())
    res = {"questions": len(items), "texts": len(texts), "finds": {}, "right": {}}
    for name, s, gold in (("one thought, straight for the answer: the text with the answer first", by_straight, end), ("the first thought: the text to start from first", by_first, start),
                          ("the second thought: the text with the answer first", by_second, end)):
        res["finds"][name] = each(hit(s, gold))
        print(f"  {name}: {say(res['finds'][name])}", flush=True)
    good, told = top == start, (sure > 0.5) == (kind == 1)   # where the first thought found the right text, the reader can know
    res["is it enough"] = {"right": float(told.mean()), "right where the first thought found the right text": float(told[good].mean()), **{f"says enough, {a}": b for a, b in each(sure > 0.5).items()}}
    print("  is it enough? " + say(res["is it enough"]), flush=True)

    # an answer from what each thought brings back: signal and words of the places it asks for, in two views
    talk, said = Closer(pair.m, pair.line, args.heads, pair.head, 0, pair.line.B.shape[0], want=args.first), {}
    for name, at in (("straight", direct), ("first", top), ("second", last)):
        answers = []
        with torch.no_grad():
            for c in range(0, len(items), 16):
                part, arrived, tops = range(c, min(c + 16, len(items))), [], []
                for i in part:
                    if name == "second":
                        places, _ = pair.places(second, tuple_of(thoughts, i, R.device), 0, keys[at[i]], args.last, tuple(x[None].to(R.device) for x in backs[i]))
                    else:
                        places, _ = pair.places(straight if name == "straight" else pair.first, pair.first.think(R, [asks[i]]), 0, keys[at[i]], args.last)
                    arrived.append(talk.arrive(pair.code.flat(pair.m.translate(pair.m.states(texts[at[i]]))), [places])[1])
                    tops.append(places)
                words = pair.reader.read([excerpts(texts[at[i]], pieces(tok, texts[at[i]])[1], p) for i, p in zip(part, tops)], [pair.head] * len(part))
                views = [talk.only(talk.stand(arrived), tops), words]
                answers += write([{"q": items[i]["q"], "gold": items[i]["gold"], "rule": "product", "team": [(pair.reader, (key, v, i)) for v in range(2)]} for i in part],
                                 {(key, v, i): x for v, some in enumerate(views) for i, x in zip(part, some)}, {}, 80, 400)
                free()
        said[name] = [(j["said"], bool(grade(j["said"], j["gold"])[0]), int(a)) for j, a in zip(answers, at)]
        print(f"  answers from the {name} thought: {say(each([r for _, r, _ in said[name]]))}", flush=True)
    ways = {"always one thought, straight for the answer": ["straight"] * len(items), "always the first thought only": ["first"] * len(items), "always two thoughts": ["second"] * len(items),
            "as many as the reader thinks it takes": ["first" if s > 0.5 else "second" for s in sure], "as many as it really takes (told)": ["first" if k == 1 else "second" for k in kind]}
    lines = []
    for way, which in ways.items():
        got = np.array([said[w][i][1] for i, w in enumerate(which)])
        res["right"][way] = {"all": float(got.mean()), **each(got)}
        print(f"  {way}: right {say(res['right'][way])}", flush=True)
        lines += [{"way": way, "i": i, "kind": int(kind[i]), "q": e["q"], "gold": e["gold"][0], "said": said[w][i][0], "right": said[w][i][1], "thoughts": 2 if w == "second" else 1, "enough": round(float(sure[i]), 3),
                   "found": said[w][i][2] == int(end[i])} for i, (e, w) in enumerate(zip(items, which))]
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "answers.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--mix", action="store_true")
    p.add_argument("--enough", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--one", default="runs/want-alone", help="with --mix: questions of one step, as want.py --gather --alone keeps them")
    p.add_argument("--two", default="runs/second-spell", help="questions of two steps, as second.py --gather keeps them")
    p.add_argument("--questions", type=int, default=6000, help="with --mix: so many of one step")
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--line", default="fixed:1024")
    p.add_argument("--first", default="runs/want-spell/want.pt")
    p.add_argument("--heads", default="runs/glance/heads.json:5")
    p.add_argument("--share", type=float, default=0.2)
    p.add_argument("--last", type=float, default=0.3)
    p.add_argument("--watch", type=int, default=400)
    p.add_argument("--test-questions", type=int, default=300, help="of each kind")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cpu:
        import run
        import torch
        run.pick_device = lambda: torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("mix", "enough", "test"):
        if getattr(args, step):
            about[step if step != "test" else "test turns"] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
