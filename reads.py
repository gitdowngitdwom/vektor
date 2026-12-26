"""The sender learns to read their signs.

In libraries.py SmolLM2 holds a message against its texts like a key against locks: the place that fits best wins. It does not know what a sign means. Here it reads them. The name and the signs stand behind its own
text as if they were words, every sign as one vector that is learned, and its state at the end says whether this is the text that is looked for. So it can look through the best six of its search before it sends
anything back, without ever having seen the question. The rivals say the same in English, which it has learned from billions of words, and get the same practice: a small learned addition to the words of a message.

    python3 -I reads.py --out runs/reads --pick      # which texts come into question for every practice question, as the search with name and signs finds them (a quarter of an hour, --cpu)
    python3 -I reads.py --out runs/reads --learn     # all ways of saying it at once, behind the same texts (an hour)

Both models stay as they are. Practice and watched questions are those of libraries.py; the names in practice come from pointers that have not learned from the question (libraries.py --point --folds).
"""
import argparse, copy, json, math, random, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from library import Counted
from names import places
from second import Kept, past, thoughts_of
from turns import HEARD
from want import FRAME, VOCABULARIES, Want

WAYS = ("the name", "the name and their signs", "the name and their signs, looked up", "the name and the same pieces in English", "the name and the question")
BEFORE, BEHIND = "\nLooking for:", "\nAnswer:"
NOT_SEEN = -30.0   # the opinion about a text that was not looked at
NEAR = 200         # so many texts per question are kept for measuring
ROOM = {"text": (128, 192), "message": (32, 48, 80, 128)}   # a Mac's GPU keeps something for every new size until the program ends: there are only a few of them


def those(args):
    """The questions of libraries.py: first the watched ones, then those that share no text with them."""
    import torch
    run = Path(args.libraries)
    items, kept = torch.load(run / "questions-second.pt"), torch.load(run / "texts.pt", mmap=True)
    seen = {x[k] for x in items[:args.watch] for k in ("start", "end")}
    return items[:args.watch] + [x for x in items[args.watch:] if x["start"] not in seen and x["end"] not in seen], kept


def pick(args, out):
    """For every practice question the wrong texts that the sender's search likes best, for the watched ones the best of all; and what every question says: its signs, and the same pieces as words."""
    import torch
    from transformers import AutoTokenizer
    dev, run, t0 = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps"), Path(args.libraries), time.time()
    items, kept = those(args)
    want, texts, names = Want(dev, run / args.want), kept["texts"], [x["say"] for x in items]
    keys, have = Kept(kept["keys"], texts, want.spells), torch.load(run / "known-bge.pt")
    assert have["said"] == names, "known-bge.pt belongs to other names"
    w = json.loads((run / "weights.json").read_text())[args.weights]   # the thought, bge, counted words
    words = (w[1] * (have["ask"].float() @ have["there"].float().T).numpy() + w[2] * Counted(texts)(names)).astype(np.float32)
    words[np.arange(len(items)), [x["start"] for x in items]] = -1e4

    def thought(some, which):
        m, (a, on) = thoughts_of(some, int(want.spells), dev)
        return past(want, [keys[int(i)] for i in which], (m.cpu(), (a.cpu(), on.cpu())))
    watch, rest, wrong = items[:args.watch], items[args.watch:], []
    fits = np.concatenate([thought(watch, range(c, min(c + 3000, len(texts)))) for c in range(0, len(texts), 3000)], 1)
    total, r, end = w[0] * fits + words[:len(watch)], np.arange(len(watch)), np.array([x["end"] for x in watch])
    place = (total > total[r, end][:, None]).sum(1)
    print(f"{len(watch)} watched questions among {len(texts):,} texts: the right one first {np.mean(place < 1):.1%}, among three {np.mean(place < 3):.1%}, among {args.best} {np.mean(place < args.best):.1%}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    near = np.argsort(-total, 1)[:, :NEAR]
    gone = ~(near == end[:, None]).any(1)
    near[gone, -1] = end[gone]   # the right one is always among those that are kept
    for c in range(0, len(rest), 16):
        some, mine = rest[c:c + 16], words[len(watch) + c:len(watch) + c + 16]
        close = np.argpartition(-mine, args.near, 1)[:, :args.near]
        which = np.unique(close)
        s = w[0] * thought(some, which) + mine[:, which]
        for i, x in enumerate(some):
            ok = set(close[i].tolist()) - {x["start"], x["end"]}
            wrong.append([int(which[j]) for j in np.argsort(-s[i]) if int(which[j]) in ok][:args.wrong])
        if c % 1600 == 0:
            print(f"{c + len(some)} practice questions, {(time.time() - t0) / 60:.1f} minutes", flush=True)
    tok, said, silence = AutoTokenizer.from_pretrained(VOCABULARIES["Q"]), [], tuple(torch.zeros(1, 8, n, device=dev) for n in (want.q.shape[1], want.words))
    with torch.no_grad():
        for c in range(0, len(items), 64):
            m, a = thoughts_of(items[c:c + 64], int(want.spells), dev)
            want.score(m, silence, words=a)
            aims, which, on = (x.cpu() for x in want.spoken)
            for i, x in enumerate(items[c:c + 64]):
                at = [j for j in range(len(x["ask"])) if on[i, j]]
                said.append({"aims": aims[i].tolist(), "signs": which[i, at, 0].tolist(), "words": [tok.decode([x["ask"][j]]) for j in at], "q": tok.decode(x["ask"][FRAME:len(x["ask"]) - FRAME]).strip()})
    torch.save({"near": torch.tensor(near), "search": torch.tensor(np.take_along_axis(total, near, 1)), "place": place.tolist(), "wrong": wrong, "said": said, "books": (want.aims.cpu(), want.signs.cpu())}, out / "picked.pt")
    print("done", flush=True)


class Ear:
    """What is learned so that the sender understands one way of saying it: an addition to the words of a message, for signs what each of them is like, and what its state at the end means."""

    def __init__(self, way, size, dev, book=None):
        import torch
        g = torch.Generator().manual_seed(0)
        self.x = {"a": torch.randn(size, 32, generator=g) / math.sqrt(size), "b": torch.zeros(32, size), "out": torch.zeros(len(HEARD) * size)}
        if book:
            self.base = {k: v.to(dev) for k, v in book["base"].items()}       # as the words that a sign stood for in practice, on average
            self.like = {k: v.to(dev) for k, v in book["like"].items()}       # where it lies among the others
            self.x |= {k: torch.zeros(v.shape[-1], size) for k, v in self.like.items()}
        self.x = {k: v.to(dev).requires_grad_() for k, v in self.x.items()}

    def hears(self, e):
        return e + e @ self.x["a"] @ self.x["b"]

    def reads(self, shelf, i):
        return self.base[shelf][i] + self.like[shelf][i] @ self.x[shelf]


def dictionary(picked, some, ids, emb):
    """Every sign at first: the words of the practice questions that it stood for, as the sender knows them, on average. What is wanted: the words that were said with it."""
    import torch
    aims, signs = picked["books"]
    books = {**{f"aims {l}": aims[l].float() for l in range(len(aims))}, "signs": signs[0].float()}
    total, n = {k: torch.zeros(len(b), emb.shape[1]) for k, b in books.items()}, {k: torch.zeros(len(b)) for k, b in books.items()}
    often = {}
    for x in some:
        for k, w in zip(x["signs"], x["words"]):
            often.setdefault(k, Counter())[w.strip()] += 1
        v = [emb[ids(w) or ids(" ")].mean(0) for w in x["words"]]
        for s, e in zip(x["signs"], v):
            total["signs"][s] += e
            n["signs"][s] += 1
        for l, a in enumerate(x["aims"]):
            total[f"aims {l}"][a] += torch.stack(v).mean(0)
            n[f"aims {l}"][a] += 1
    usual = emb.norm(dim=1).mean()
    return {"base": {k: torch.nn.functional.normalize(v, dim=1) * usual for k, v in total.items()},   # (one that never came up: nothing)
            "like": {k: (v - v.mean(0)) / v.std(0).clamp(min=1e-6) * 5 * usual / math.sqrt(v.shape[1] * emb.shape[1]) for k, v in books.items()},   # so that what is learned begins as a small part of a word's strength
            "words": {k: c.most_common(1)[0][0] for k, c in often.items()}, "used": {k: f"{int((v > 0).sum())} of {len(v)}" for k, v in n.items()}}


def learn(args, out):
    import torch
    from hub import Party
    items, kept = those(args)
    picked, texts, rng, watch = torch.load(out / "picked.pt"), kept["texts"], random.Random(0), args.watch
    S = Party("S", 0.5, torch.bfloat16)
    dev, tok, model, said = S.device, S.tok, S.model.model, picked["said"]
    for x in S.model.parameters():
        x.requires_grad_(False)
    emb, size, eos = model.embed_tokens.weight, model.config.hidden_size, tok.eos_token_id
    ids = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    short = lambda t, most: t if len(ids(t)) <= most else tok.decode(ids(t)[:most])   # (a few messages are far longer than all others)
    ways = [w for w in WAYS if args.ways == "all" or w in args.ways.split(";")]
    book = dictionary(picked, said[watch:], ids, emb.float().cpu())
    print(f"signs that came up in practice: {book['used']}", flush=True)
    ears = {w: Ear(w, size, dev, book if "signs" in w else None) for w in ways}

    def read(at):
        """The sender takes in some texts once; every way of saying it stands behind the same."""
        some = [ids(f"{args.head} {texts[i]}")[:args.longest] for i in at]
        w = next(x for x in ROOM["text"] if x >= max(map(len, some)))
        on = torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in some], device=dev)
        with torch.no_grad():
            held = model(input_ids=torch.tensor([[eos] * (w - len(x)) + x for x in some], device=dev), attention_mask=on, position_ids=(on.cumsum(1) - 1).clamp(min=0), use_cache=True).past_key_values
        return held, on

    def message(way, i):
        """What is said about question i, as vectors [pieces, size]."""
        ear, x, say = ears[way], said[i], short(items[i]["say"], 48)
        e = lambda t: ear.hears(emb[torch.tensor(ids(t), device=dev)].float())
        if way == "the name":
            return e(f"{BEFORE} {say}{BEHIND}")
        if way == "the name and the question":
            return e(f"{BEFORE} {say}; {short(x['q'], 68)}{BEHIND}")
        if way == "the name and the same pieces in English":
            return e(f"{BEFORE} {say};{''.join(' ' + w.strip() for w in x['words'])}{BEHIND}")
        signs = [ear.reads(f"aims {l}", torch.tensor([a], device=dev)) for l, a in enumerate(x["aims"])]
        if "looked up" in way:   # every sign as the word that it stood for most often in practice; what is wanted has no word
            signs.append(e("".join(" " + book["words"].get(k, "") for k in x["signs"])))
        elif x["signs"]:
            signs.append(ear.reads("signs", torch.tensor(x["signs"], device=dev)))
        return torch.cat([e(f"{BEFORE} {say};"), *signs, e(BEHIND)])

    def opinion(way, held, asked):
        """What the sender makes of every text with a message behind it: one number per row. asked: for every row its question."""
        (kept_, on), one = held, {i: message(way, i) for i in dict.fromkeys(asked)}
        long = next(x for x in ROOM["message"] if x >= max(map(len, one.values())))
        x = torch.stack([torch.cat([one[i], one[i].new_zeros(long - len(one[i]), size)]) for i in asked])
        there, last = torch.tensor([[1] * len(one[i]) + [0] * (long - len(one[i])) for i in asked], device=dev), torch.tensor([len(one[i]) - 1 for i in asked], device=dev)
        mine = copy.copy(kept_)   # the text stays as it was taken in: what a message adds goes into a copy of the list, not of the memory
        mine.layers = [copy.copy(l) for l in kept_.layers]
        got = model(inputs_embeds=x.to(emb.dtype), attention_mask=torch.cat([on, there], 1), position_ids=on.sum(1, keepdim=True) + torch.arange(long, device=dev)[None], past_key_values=mine, use_cache=True, output_hidden_states=True)
        rows = torch.arange(len(asked), device=dev)
        h = torch.cat([torch.nn.functional.layer_norm(got.hidden_states[d][rows, last].float(), (size,)) for d in HEARD], -1)
        return h @ ears[way].x["out"] / math.sqrt(size)

    free = torch.mps.empty_cache if dev.type == "mps" else (lambda: None)
    near, search, r = picked["near"].numpy()[:args.watched], picked["search"].double().numpy()[:args.watched], np.arange(args.watched)
    gold = (near == np.array([x["end"] for x in items[:args.watched]])[:, None]).argmax(1)   # where the right one stands among those that are kept
    has = r[gold < args.best]

    def look(step):
        """On the watched questions: how often the right text is first once the sender has looked through its best ones, and how often it is above a wrong one."""
        got = {w: np.full(search.shape, NOT_SEEN) for w in ways}
        rows = sorted(((i, k) for i in r for k in range(args.best)), key=lambda x: len(texts[near[x]]))
        with torch.no_grad():
            for c in range(0, len(rows), 24):
                part = rows[c:c + 24]
                held = read([near[x] for x in part])
                for way in ways:
                    for x, v in zip(part, opinion(way, held, [i for i, _ in part]).cpu().tolist()):
                        got[way][x] = v
                del held
                free()
        res = {"the search alone": {"first": float(np.mean(gold == 0)), "among three": float(np.mean(gold < 3)), f"among {args.best}": float(np.mean(gold < args.best))}}
        for way in ways:
            p, o = places([search, got[way]], gold), got[way][:, :args.best]
            res[way] = {"first": float(np.mean(p < 1)), "among three": float(np.mean(p < 3)), "by its opinion alone": float(np.mean(o[has].argmax(1) == gold[has])),
                        "right above wrong": float(np.mean([np.mean(np.delete(o[i], gold[i]) < o[i, gold[i]]) for i in has])), "places": p.tolist(), "opinions": np.round(o, 3).tolist()}
        print(f"after {step} steps: the search alone {res['the search alone']['first']:.1%} (among {args.best}: {np.mean(gold < args.best):.1%}); "
              + "; ".join(f"{w}: first {res[w]['first']:.1%}, by its opinion alone {res[w]['by its opinion alone']:.1%}, right above wrong {res[w]['right above wrong']:.1%}" for w in ways), flush=True)
        return res
    opt = torch.optim.AdamW([{"params": [e.x[k] for e in ears.values() for k in e.x if k != "out"], "lr": args.lr}, {"params": [e.x["out"] for e in ears.values()], "lr": args.lr_out}], weight_decay=0.01)
    steps = args.steps or (len(items) - watch) // (args.batch * args.gather)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    order, mean, t0, log = [], {}, time.time(), []
    for step in range(1, steps + 1):
        opt.zero_grad()
        for _ in range(args.gather):   # a few questions at a time: all four ways of saying it, forward and back, take room
            if len(order) < args.batch:
                order = rng.sample(range(watch, len(items)), len(items) - watch)
            some, order = order[:args.batch], order[args.batch:]
            wrong = [rng.sample(picked["wrong"][i - watch], min(args.few, len(picked["wrong"][i - watch]))) for i in some]
            rows = [(i, t) for i, w in zip(some, wrong) for t in (items[i]["end"], *w)]
            cut = np.cumsum([0] + [1 + len(w) for w in wrong])
            held = read([t for _, t in rows])
            for way in ways:
                s = opinion(way, held, [i for i, _ in rows])
                loss = torch.stack([-s[a:b].log_softmax(0)[0] for a, b in zip(cut, cut[1:])]).mean() / args.gather
                loss.backward()
                now = loss.item() * args.gather
                mean[way] = now if way not in mean else 0.99 * mean[way] + 0.01 * now
                del s, loss
            del held
            free()
        for way in ways:
            torch.nn.utils.clip_grad_norm_(list(ears[way].x.values()), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0:
            print(f"step {step} of {steps}: " + ", ".join(f"{w} {v:.3f}" for w, v in mean.items()) + f"; {(time.time() - t0) / step:.2f} s per step", flush=True)
        if step % args.look == 0 or step == steps:
            res = look(step)
            log.append({"step": step, "loss": dict(mean), "watched": {k: {a: b for a, b in v.items() if a not in ("places", "opinions")} for k, v in res.items()}})
            torch.save({w: {k: v.detach().cpu() for k, v in e.x.items()} for w, e in ears.items()}, out / "ears.pt")
            (out / "results.json").write_text(json.dumps(res))
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def main():
    from vote import PROMPTS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--pick", action="store_true")
    p.add_argument("--learn", action="store_true")
    p.add_argument("--libraries", default="runs/libraries")
    p.add_argument("--want", default="want-read-4096-6.pt", help="the request with its vocabulary, in the folder of --libraries")
    p.add_argument("--weights", default="name and thought: 7 signs of 4096", help="what each part of the search counts, as libraries.py --compare has found it")
    p.add_argument("--ways", default="all", help="or some of them, with a semicolon between them")
    p.add_argument("--watch", type=int, default=400, help="so many questions are kept apart from the practice")
    p.add_argument("--watched", type=int, default=400, help="with --learn: and so many of them are looked at (fewer for a trial)")
    p.add_argument("--best", type=int, default=6, help="so many texts the sender looks through")
    p.add_argument("--near", type=int, default=24, help="in practice: so many that the words find; of these the thought picks the wrong ones")
    p.add_argument("--wrong", type=int, default=5, help="so many wrong texts per practice question")
    p.add_argument("--batch", type=int, default=3, help="questions at a time")
    p.add_argument("--gather", type=int, default=2, help="and so many times that per step")
    p.add_argument("--steps", type=int, default=500, help="0: once through all of them")
    p.add_argument("--look", type=int, default=250)
    p.add_argument("--longest", type=int, default=192, help="so many pieces of every text, from its beginning (most are shorter)")
    p.add_argument("--few", type=int, default=3, help="with --learn: so many of the wrong texts at a time")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-out", type=float, default=3e-3)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    args.head = PROMPTS["one"][0]
    if args.cpu:
        import torch
        import run
        run.pick_device = lambda: torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("pick", "learn"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
