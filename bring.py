"""What must come back from a text so that the reader notices whether it is the right one?

The looks of turns.py --look once more: the same questions and the same texts, but different things in front of the reader, and for each of them three straight directions in its state. A question stands
behind its right text and behind wrong ones, so chance is 50%.

    python3 -I bring.py --out runs/turns-what --turn 1     # the first text (turns.py must have looked before)
    python3 -I bring.py --out runs/turns-what --turn 2     # the second one, behind the first text that leads on
    python3 -I bring.py --out runs/turns-what --answers    # with the right texts given: what should be there for the answer?
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import turns
from real import grade


def note(out, name, value):
    """Adds one entry to results.json."""
    f = out / "results.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    res.setdefault(name[0], {})[name[1]] = value
    f.write_text(json.dumps(res, indent=1))


def look_again(args, out):
    import torch
    items, texts, keys = turns.pile(args, Path(args.run))
    rows, second = torch.load(Path(args.run) / "looks.pt"), args.turn == 2
    fits = lambda j: rows["says"][j] is not None and rows["turn"][j] == args.turn and rows["question"][j] < args.watch + args.many
    on = [j for j in range(len(rows["says"])) if fits(j) and (not second or items[rows["question"][j]]["kind"] == 2 and rows["over"][j] == items[rows["question"][j]]["start"])]
    lib = turns.Library(args, Path(args.run), turns.Pair(args), texts, keys)
    pair, read = lib.pair, lib.reading
    who = sorted({rows["question"][j] for j in on})
    request = dict(zip(who, lib.alone([items[i]["ask"] for i in who])))
    first = {i: {"turn": 1, "request": request[i], "before": [], "text": items[i]["start"]} for i in who} if second else {}
    if second:
        lib.look([first[i] for i in who], [items[i]["ask"] for i in who])
    print(f"{len(who)} questions, {len(on)} looks", flush=True)

    def signal(parts, mine):
        s, there = pair.behind(parts, mine)
        return s[torch.arange(len(s), device=s.device), there.sum(1) - 1].cpu()
    got, t0, order = {}, time.time(), sorted(range(len(on)), key=lambda k: len(keys[rows["text"][on[k]]]))
    with torch.no_grad():
        for c in range(0, len(order), 8):
            part = order[c:c + 8]
            q, t = [rows["question"][on[k]] for k in part], [rows["text"][on[k]] for k in part]
            mine, n = [items[i]["ask"] for i in q], [len(keys[j]) for j in t]
            asked = lambda share: [lib.places({"turn": args.turn, "request": first[i]["next"] if second else request[i], "text": j}, share)[0] for i, j in zip(q, t)]
            begin = lambda some: [np.union1d(np.arange(min(args.intro, m)), p) for p, m in zip(some, n)]
            p20, p40, everything = asked(0.2), asked(0.4), [np.arange(m) for m in n]
            tracks = pair.start([texts[j] for j in t])[0].half().cpu()
            piece = lambda x, places, long: [(np.asarray(p), x[k, np.asarray(p)], m) for k, (p, m) in enumerate(zip(places, long))]
            here, words = (lambda places: piece(tracks, places, n)), lambda places: [lib.words(j, p) for j, p in zip(t, places)]
            if second:
                a, long = [first[i] for i in q], [len(keys[first[i]["text"]]) for i in q]
                before = pair.start([texts[x["text"]] for x in a])[0].half().cpu()
                came, whole = piece(before, [x["places"] for x in a], long), piece(before, [np.arange(m) for m in long], long)
                led = [lib.words(x["text"], x["places"]) for x in a]
                both = lambda one, two: signal([[x, y] for x, y in zip(one, two)], mine)
                ways = {f"both texts, 20% and first {args.intro} each": both(came, here(begin(p20))), f"the second alone, 20% and first {args.intro}": signal([[x] for x in here(begin(p20))], mine),
                        f"both, 40% and first {args.intro} of the second": both(came, here(begin(p40))), "both, all of the second": both(came, here(everything)), "both, all of both": both(whole, here(everything)),
                        f"their words, 20% and first {args.intro} each": read([f"{x}\n{y}" for x, y in zip(led, words(begin(p20)))], mine), "the second text alone, read": read([texts[j] for j in t], mine),
                        "both texts, read": read([f"{texts[x['text']]}\n{texts[j]}" for x, j in zip(a, t)], mine)}
            else:
                ways = {"20%": signal([[x] for x in here(p20)], mine), f"20% and first {args.intro}": signal([[x] for x in here(begin(p20))], mine), "40%": signal([[x] for x in here(p40)], mine),
                        "all of it": signal([[x] for x in here(everything)], mine), "the words of 20%": read(words(p20), mine), f"the words of 20% and first {args.intro}": read(words(begin(p20)), mine),
                        "the text, read": read([texts[j] for j in t], mine)}
            for way, m in ways.items():
                for k, v in zip(part, m):
                    got.setdefault(way, {})[k] = v.half()
            if c % 80 == 0:
                lib.free()
            if c % 800 == 0:
                print(f"{c + len(part)} of {len(on)} looks, {(time.time() - t0) / 60:.1f} minutes", flush=True)
    y, who = torch.tensor([rows["says"][j] for j in on]), np.array([rows["question"][j] for j in on])
    kind, learn, watch = np.array([items[i]["kind"] for i in who]), torch.tensor(who >= args.watch), who < args.watch
    for way, some in got.items():
        z = torch.stack([some[k] for k in range(len(on))]).float()
        w, b = turns.fit(z[learn], y[learn], 1e-2)
        p, res = (z @ w + b).softmax(1).numpy(), {}
        res["loss"] = float(-np.log(np.clip(p[np.arange(len(p)), y.numpy()], 1e-9, 1))[watch].mean())
        for name, k, goal in (("two steps", 2, 0),) if second else (("one step", 1, 0), ("two steps", 2, 1)):
            g, bad = (np.where(watch & (kind == k) & (y.numpy() == v))[0] for v in (goal, 2))
            res[f"{name}: the right text above a wrong one"] = float(np.mean([p[i, goal] > p[j, goal] for i in g for j in bad if who[i] == who[j]]))
        note(out, (f"turn {args.turn}", way), res)
        print(f"  {way}: " + ", ".join(f"{a} {b:.3f}" if a == "loss" else f"{a} {b:.1%}" for a, b in res.items()), flush=True)
    print("done", flush=True)


def answers(args, out):
    """The watched practice questions with their right texts given: the places asked for in the last text, with or without its first ones; and the reader reading the text."""
    import torch
    items, texts, keys = turns.pile(SimpleNamespace(**{**vars(args), "looks": 0}), Path(args.run))
    lib = turns.Library(args, Path(args.run), turns.Pair(args), texts, keys)
    kind, asks, (a, b) = np.array([x["kind"] for x in items]), [x["ask"] for x in items], lib.pair.reader.ask.split("{q}")
    goal = [x["end"] if x["kind"] == 2 else x["start"] for x in items]
    work = [{"q": lib.R.tok.decode(q)[len(a):-len(b)], "gold": list(dict.fromkeys(lib.words(g, s) for s in x["at"]))} for x, q, g in zip(items, asks, goal)]
    with torch.no_grad():
        led = [{"turn": 1, "request": r, "before": [], "text": x["start"]} for r, x in zip(lib.alone(asks), items)]
        lib.look(led, asks)
    given = [x if k == 1 else {"turn": 2, "request": x["next"], "before": [(x["text"], x["came"])], "text": g} for x, k, g in zip(led, kind, goal)]
    plain, intro = lib.views, args.intro
    for name, first, last in (("30%", 0, 0.3), (f"30% and first {intro}", intro, 0.3), (f"20% and first {intro}", intro, 0.2), ("the text, read", 0, None)):
        args.intro, args.last = first, last
        lib.views = plain if last else lambda some: [lib.pair.reader.read([texts[x["text"]] for x in some], [lib.pair.head] * len(some))]
        done = turns.answered(lib, work, {name: [(x, 1) for x in given]}, lambda said, gold: bool(grade(said, gold)[0]))
        right = np.array([done[id(x)][1] for x in given])
        res = {"right": float(right.mean()), "one step": float(right[kind == 1].mean()), "two steps": float(right[kind == 2].mean())}
        note(out, ("answers", name), res)
        print(f"  {name}: " + ", ".join(f"{x} {y:.1%}" for x, y in res.items()), flush=True)
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/turns", help="where turns.py keeps its questions, texts and looks")
    p.add_argument("--turn", type=int, default=0, choices=(0, 1, 2))
    p.add_argument("--answers", action="store_true")
    p.add_argument("--many", type=int, default=1200, help="learn from so many questions, besides the watched ones")
    p.add_argument("--intro", type=int, default=12, help="places from the beginning of a text")
    p.add_argument("--looks", type=int, default=2000, help="as in turns.py --look: it decides which texts are in the library")
    p.add_argument("--watch", type=int, default=400)
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--line", default="fixed:1024")
    p.add_argument("--first", default="runs/want-spell/want.pt")
    p.add_argument("--heads", default="runs/glance/heads.json:5")
    args = p.parse_args()
    args.share, args.last, args.text, args.mute = 0.2, 0.3, "", True   # what turns.py takes for granted
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    if args.turn:
        look_again(args, out)
    if args.answers:
        answers(args, out)


if __name__ == "__main__":
    main()
