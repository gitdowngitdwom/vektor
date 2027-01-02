"""What should Qwen point at? At whatever leads to success.

Until now somebody told Qwen what to point at: the words of an English question for this step, from MuSiQue's single questions, or written by a bigger Qwen for people's questions (people.py). That is a guess. SmolLM2 has the whole question in front of it, and nobody
knows which of its words help it most to see which part is due now. The two can find out by themselves. Qwen says every step of the practice in some fifteen ways: as it does now, as it was taught (where somebody has taught it), and with single words more or less, above
all those about which it is unsure. Three things say how good a way is: how likely it brings the right passage among those of the folder (counted words), how likely SmolLM2, with the signs from the same look, gives the right answer behind it, and how likely it stays
silent behind the wrong passage that these words like best.

A message is then something that nobody has seen, only what comes of it: a hidden variable. Each way counts as much as Qwen would have said it (--own) and as it has led to the right answer, and every word as much as the ways in which it stands. That is what Qwen
practises next (onelook.py --success), and SmolLM2 practises with what Qwen then says, and with the ways that have led there. So no English question teaches them any more what a message is. And nobody has to write one: any question will do for which it is known what
comes out of its steps (--fresh: people.py --make has 26,000 of them).

    python3 -I success.py --out runs/success-look --knows runs/knows --people runs/people      # how much there is to gain, on the watched steps (a few minutes)
    python3 -I onelook.py --out runs/success --run runs/converse-people ... --success 0.3 --fresh runs/people-more:6000:8000      # and the practice
"""
import argparse, json, math, random, sys, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import filled, plain, planned
from reply import NOTHING


class Search:
    """How likely the words of a message bring the right passage among those of its folder, as far as counted words go (library.py, Counted)."""

    def __init__(self, texts, weight, k=1.5, b=0.75):
        from gaps import digits
        from real import norm
        self.words, self.kept = lambda t: norm(digits(t)).split(), {}
        docs = [self.words(t) for t in texts]
        self.many, self.often, self.long, self.weight, self.k, self.b = len(docs), Counter(w for d in docs for w in set(d)), float(np.mean([len(d) for d in docs])), weight, k, b

    def worth(self, text):
        """What every word of a text is worth."""
        if text not in self.kept:
            d = self.words(text)
            self.kept[text] = {w: math.log(1 + (self.many - self.often[w] + 0.5) / (self.often[w] + 0.5)) * f * (self.k + 1) / (f + self.k * (1 - self.b + self.b * len(d) / self.long)) for w, f in Counter(d).items()}
        return self.kept[text]

    def shares(self, said, texts):
        """[ways, texts]: the logarithm of how likely each of these texts is the one that is meant."""
        some = [self.worth(t) for t in texts]
        s = self.weight * np.array([[sum(x.get(w, 0.0) for w in set(self.words(q))) for x in some] for q in said])
        return s - np.logaddexp.reduce(s, 1)[:, None]


def looks(A, some):
    """some: [(question, what is known)]. One look each: the text in front of it, its words, how clearly it points at each of them (the logarithm of the odds, for the names and for the words), and the numbers of its signs."""
    import torch
    out, front = [None] * len(some), [A.context(*x) for x in some]
    order = sorted(range(len(some)), key=lambda i: len(front[i][1]))
    with torch.no_grad():
        for c in range(0, len(order), 32):
            part = order[c:c + 32]
            (h, deep), end = A.states([front[i][1] for i in part], True), torch.tensor([len(front[i][1]) - 1 for i in part], device=A.dev)
            m, s, _, _ = A.reads(h, end)
            wanted, s = A.says(deep, m, end)[0].cpu(), s.cpu().numpy()
            for r, i in enumerate(part):
                t, _, of, words = front[i]
                each = np.full((2, len(words)), -12.0)
                for p, w in enumerate(of):
                    if w >= 0:
                        each[:, w] = np.maximum(each[:, w], s[:, r, p])
                out[i] = {"text": t, "words": words, "each": np.clip(each, -12, 12), "wanted": wanted[r].clone()}
            if c % 256 == 0 and A.dev.type == "mps":
                torch.mps.empty_cache()
    return out


def ways(e, taught, rng, many):
    """In which ways it could say it: which of its words [ways, words]. First what it says now, then what it was taught, if anything."""
    own, some = e > 0, []
    own = own if own.any() else e == e.max()
    add = lambda m: some.append(m) if m.any() and not any((m == n).all() for n in some) else None
    change = lambda m, w: np.where(np.arange(len(m)) == w, ~m, m)
    for m in (own, taught, own | taught, own & taught):
        add(m)
    for w in np.argsort(np.abs(e))[:3]:
        add(change(own, w))
    for base in (taught, own):
        for w in sorted(np.flatnonzero(base), key=lambda w: e[w])[:4]:   # one less
            add(change(base, w))
    for w in np.argsort(-np.where(taught | own, -99.0, e))[:3]:   # one more
        add(change(taught if taught.any() else own, w))
    p = 1 / (1 + np.exp(-e / 2))
    p = 0.5 * p + 0.5 * np.clip(taught.astype(float), 0.05, 0.95) if taught.any() else np.clip(p, 0.05, 0.95)
    for _ in range(3 * many):
        if len(some) >= many:
            break
        add(rng.random(len(e)) < p)
    return np.array(some[:many])


def hears(B, way, steps):
    """steps: [(question and so on, a passage, an answer, the ways of saying it)]. For each way: the logarithm of how likely SmolLM2 gives exactly this answer, and of how likely it finds that there is nothing to say. What is the same for all ways of a step (the
    passage, the whole question) it reads once."""
    import torch
    from room import share_heads
    from transformers import DynamicCache
    share_heads()
    none, rows, on_dev = B.enc(f" {NOTHING}")[0], [], lambda v: torch.tensor(v, device=B.dev)
    for x, passage, answer, some in steps:
        said = [B.said(way, {**x, "short": s, "name": s}, "test") for s in some]
        same = min(next((j for j, v in enumerate(zip(*said)) if len(set(v)) > 1), 10**9), min(map(len, said)) - 1)
        rows.append((B.cut(passage) + said[0][:same], [s[same:] for s in said], (B.enc(f" {answer}") + [B.eos])[:24]))
    out, order = [None] * len(steps), sorted(range(len(steps)), key=lambda i: len(rows[i][0]))
    with torch.no_grad():
        while order:
            part, n = [], 0
            while order and (not part or n + len(rows[order[-1]][1]) <= 64) and len(part) < 8:
                part.append(order.pop())
                n += len(rows[part[-1]][1])
            w = max(len(rows[i][0]) for i in part)
            w += -w % 64
            fill = part + [part[-1]] * (2 ** math.ceil(math.log2(len(part))) - len(part))   # (few sizes: the card keeps memory for every one of them)
            on, seen = on_dev([[0] * (w - len(rows[i][0])) + [1] * len(rows[i][0]) for i in fill]), DynamicCache()
            B.put = B.along = None
            B.model.model(input_ids=on_dev([[B.eos] * (w - len(rows[i][0])) + rows[i][0] for i in fill]), attention_mask=on, position_ids=(on.cumsum(1) - 1).clamp(min=0), past_key_values=seen, use_cache=True)
            those = [(r, s, rows[i][2]) for r, i in enumerate(part) for s in rows[i][1]]
            full = those + [those[-1]] * (-len(those) % 16)
            m = max(len(s) + len(a) - 1 for _, s, a in full)
            m += -m % 16
            which = on_dev([r for r, *_ in full])
            seen.batch_select_indices(which)
            ids = on_dev([s + a[:-1] + [B.eos] * (m - len(s) - len(a) + 1) for _, s, a in full])
            more = on_dev([[1] * (len(s) + len(a) - 1) + [0] * (m - len(s) - len(a) + 1) for _, s, a in full])
            at = on[which].sum(1, keepdim=True) + torch.arange(m, device=B.dev)[None]
            z = B.signs(None, z=torch.stack([steps[part[r]][0]["numbers"] for r, *_ in full]).float().to(B.dev))[0]
            B.put = torch.arange(len(full), device=B.dev), on_dev([len(s) - 1 for _, s, _ in full]), z, torch.ones(len(full), dtype=torch.bool, device=B.dev)
            h = B.model.model(inputs_embeds=B.emb[ids], attention_mask=torch.cat([on[which], more], 1), position_ids=at, past_key_values=seen, use_cache=True).last_hidden_state
            B.put = None
            spots = [(r, len(s) - 1 + j, k) for r, (_, s, a) in enumerate(those) for j, k in enumerate(a)]
            r, j, k = (on_dev(v) for v in zip(*spots))
            share, heard, n = B.model.lm_head(h[r, j]).float().log_softmax(-1), [], 0
            v, silent = share.gather(1, k[:, None])[:, 0].tolist(), share[:, none].tolist()
            for _, _, a in those:
                heard.append((sum(v[n:n + len(a)]), silent[n]))
                n += len(a)
            heard = iter(heard)
            for i in part:
                out[i] = [next(heard) for _ in rows[i][1]]
            del seen, share, h
            if B.dev.type == "mps":
                torch.mps.empty_cache()
    return out


def fresh(run, skip, many, rng):
    """Both steps of questions that people wrote, for which nobody has written down the questions in between (people.py --make): as steps in people.py."""
    import torch
    from people import WHOSE
    from real import norm
    out, chains = [], torch.load(Path(run) / "chains.pt", weights_only=False)["practice"][skip:]
    for c in chains[:many]:
        for k, t in enumerate(c["turns"]):
            other = c["turns"][1 - k]["passage"]
            out.append({"q": c["q"], **t, "long": 2, "hard": [other] if norm(t["a"]) not in norm(other) else [], "whose": WHOSE[k]})
    return out


def told(A, B, some, way, search, own=0.3, silence=0.5, found=1.0, many=16, seed=0, tell=True):
    """some: steps of the practice (onelook.py). For each: how much every word in front of Qwen should count, for the names and for the words, as the step stands in a plan; and what came of the ways of saying it."""
    rng, t0, plans = np.random.default_rng(seed), time.time(), [planned(x) if x["known"] else x for x in some]
    seen, jobs, wrong, kept = looks(A, [(x["q"], x["known"]) for x in plans]), [], [], []
    for x, p, g in zip(some, plans, seen):
        low = [g["text"][u:v].lower() for u, v in g["words"]]
        taught, e = np.array([w in p["words"] or w in p["names"] for w in low], bool), g["each"].max(0)
        m = ways(e, taught, rng, many)
        said = [filled(A.pointed(g["text"], g["words"], v), x["known"]) for v in m]
        others = [t for t in dict.fromkeys([*x["hard"], *x["wrong"]]) if t != x["passage"]] or [some[int(rng.integers(len(some)))]["passage"]]
        shares = search.shares(said, [x["passage"], *others])
        y = {"q": "", "whole": x["q"], "known": x["known"], "numbers": g["wanted"], "of": x.get("long", 2)}
        jobs.append((y, x["passage"], x["a"], said)), wrong.append((y, others[int(shares[0, 1:].argmax())], NOTHING, said)), kept.append((low, taught, e, m, said, shares[:, 0]))
    right, still, out = hears(B, way, jobs), hears(B, way, wrong), []
    for x, p, (low, taught, e, m, said, there), r, s in zip(some, plans, kept, right, still):
        r, s, here = np.array([v for v, _ in r]), np.array([v for _, v in s]), set(plain(x["passage"]))
        before = np.where(m, -np.logaddexp(0, -e), -np.logaddexp(0, e)).sum(1)   # (how likely Qwen itself would say it like this)
        floor = lambda u: np.logaddexp(u, math.log(0.02))   # (where no way of saying it leads to the right answer there is nothing to learn from that: then the search and Qwen itself decide)
        v = own * before + floor(r) + silence * floor(s) + found * there
        share = np.exp(v - v.max())
        share /= share.sum()
        each = {w: float(c) for w, c in zip(low, share @ m) if c > 0.01}
        t = next((n for n, q in enumerate(m) if (q == taught).all()), -1)
        name = lambda w: w in p["names"] if taught.any() else w.isdigit() and bool(x["known"]) or w in here and search.often[w] < 0.01 * search.many
        out.append({"words": each, "names": {w: c for w, c in each.items() if name(w)}, "said": said, "right": r.tolist(), "still": s.tolist(), "there": there.tolist(), "before": before.tolist(), "share": share.tolist(), "taught": t, "best": int(v.argmax())})
    if tell:
        report(out, some, time.time() - t0)
    return out


def report(out, some, t):
    """How much is there to gain? The right passage first, the right answer behind it, and nothing behind a wrong one: as Qwen says it now, as it was taught, and as it would be best."""
    for whose in dict.fromkeys(x.get("whose", "") for x in some):
        these = [o for o, x in zip(out, some) if x.get("whose", "") == whose]
        at = {"as it says it now": lambda o: 0, "as it was taught": lambda o: o["taught"], "the best way": lambda o: o["best"]}
        for k, f in at.items():
            those = [o for o in these if f(o) >= 0]
            if those:
                print(f"  {whose or 'questions that were put together'}, {len(those)} steps, {k}: the right answer has {np.mean([math.exp(o['right'][f(o)]) for o in those]):.1%}, more than half in {np.mean([o['right'][f(o)] > math.log(0.5) for o in those]):.1%}; behind a wrong passage nothing has "
                      f"{np.mean([math.exp(o['still'][f(o)]) for o in those]):.1%}; the right passage has {np.mean([math.exp(o['there'][f(o)]) for o in those]):.1%}; {np.mean([len(o['said'][f(o)].split()) for o in those]):.1f} words", flush=True)
    for i in random.Random(1).sample(range(len(out)), min(8, len(out))):
        o, x = out[i], some[i]
        print(f"  {x['q']}   [known: {'; '.join(x['known']) or 'nothing'}] -> {x['a']}\n" + "\n".join(f"     {k}: «{o['said'][n]}» {math.exp(o['right'][n]):.0%}, nothing {math.exp(o['still'][n]):.0%}, found {math.exp(o['there'][n]):.0%}" for k, n in (("now", 0), ("taught", o["taught"]), ("best", o["best"])) if n >= 0), flush=True)
    print(f"  {len(out)} steps in {t / 60:.1f} minutes", flush=True)


def searching(run):
    """The search over the practice passages, with the weight that counted words have beside the signs."""
    import torch
    return Search(torch.load(Path(run) / "chains.pt", weights_only=False)["texts"], json.loads(Path("runs/converse-3/results.json").read_text())["watched"]["one turn"]["names and signs"]["weights"][1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/converse-3")
    p.add_argument("--knows", default="runs/knows")
    p.add_argument("--people", default="runs/people")
    p.add_argument("--own", type=float, default=0.3, help="how much it counts that Qwen itself would say it like this")
    p.add_argument("--many", type=int, default=16, help="so many ways of saying a step")
    p.add_argument("--untaught", action="store_true", help="as if nobody had taught it anything")
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from converse import Asker
    from knows import WHOLE_SIGNS, reader
    from people import steps
    from real import norm
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    z = torch.load(Path(args.run) / "chains.pt")
    texts, some = z["texts"], []
    for c in z["watched"]:
        for t in c["turns"]:
            mine, a = texts[t["text"]], norm(t["a"])
            some.append({"q": c["q"], **t, "passage": mine, "long": len(c["turns"]), "hard": [p for p in (texts[u["text"]] for u in c["turns"]) if p != mine and a not in norm(p)], "wrong": [texts[i] for i in t["wrong"]]})
    some = random.Random(7).sample(some, min(len(some), 200)) + steps(args.people, "watched")
    some = random.Random(3).sample(some, args.few) if args.few else some
    some = [{**x, "words": [], "names": [], "ask": ""} for x in some] if args.untaught else some
    search = searching(args.run)
    del z
    A, B = Asker(SimpleNamespace(rank=16, cpu=args.cpu), torch.load(Path(args.run) / "asker.pt")), reader(args, torch.load(Path(args.knows) / "answerer.pt"))
    got = told(A, B, some, WHOLE_SIGNS, search, args.own, many=args.many)
    (out / "results.json").write_text(json.dumps([{"q": x["q"], "known": x["known"], "a": x["a"], "whose": x.get("whose", ""), **o} for x, o in zip(some, got)], indent=1, ensure_ascii=False))
    print("done", flush=True)


if __name__ == "__main__":
    main()
