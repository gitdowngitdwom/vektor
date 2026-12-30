"""Does SmolLM2 know whether its answer is right? In threads.py it offers two answers from each of its three best passages, and how sure it is comes from six numbers: how well the passage fits, how likely its words are to it, and so on. The right answer is among
the offers more often than it is the surest one. Its own state behind the answer may know more. A straight direction in it, learned from single steps that nobody has practised, says how likely the answer is right.

The steps to learn from: MuSiQue's dev questions that are not in the test, and of these only the steps that need a passage which no question of the test needs; every passage once. What comes out is judged by the watched questions, and at last by the test (threads.py --feels).

    python3 -I sure.py --out runs/sure --gather --ways "names and signs"      # a quarter of an hour for every way
    python3 -I sure.py --out runs/sure --learn                                # on the processor, some minutes
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import NAMES, SENTENCE, WAYS, WORDS, Asker, Knower, beside, filled
from reply import ASK, NOTHING, SHORT, SIGNS, Answerer
from want import DEPTHS

AT = (12, 16, 20, 24, 28, 32)   # behind so many layers of SmolLM2's 32


def several(B, jobs, many, most=20):
    """As in threads.py: what SmolLM2 says to every job (way, question, text), with each of its likeliest first pieces. And its state, behind some of its layers, where the message ends and where each answer ends."""
    import torch
    from transformers import DynamicCache
    said, cut, about, out, none = [B.said(way, x, "test") for way, x, _ in jobs], {}, {}, [None] * len(jobs), B.enc(f" {NOTHING}")[0]
    for i, (_, _, t) in enumerate(jobs):
        cut[t] = cut.get(t) or B.cut(t)
        about.setdefault(t, []).append(i)
    order, on_dev = sorted(cut, key=lambda t: len(cut[t])), lambda v: torch.tensor(v, device=B.dev)
    fill = lambda rows, w: (on_dev([[B.eos] * (w - len(x)) + x for x in rows]), on_dev([[0] * (w - len(x)) + [1] * len(x) for x in rows]))
    states = lambda got: torch.stack([got.hidden_states[l][:, -1] for l in AT], 1)   # [rows, depths, size]
    with torch.no_grad():
        n = 0
        while order:
            texts = [order.pop()]   # (the longest first: if the card has too little memory, it shows at once)
            while order and len(texts) < 16 and sum(len(about[t]) for t in (*texts, order[-1])) <= 48:
                texts.append(order.pop())
            those = [(r, i) for r, t in enumerate(texts) for i in about[t]]
            those, texts = those + [those[-1]] * (-len(those) % 16), texts + [texts[-1]] * (2 ** math.ceil(math.log2(len(texts))) - len(texts))
            w = max(len(cut[t]) for t in texts)
            ids, on = fill([cut[t] for t in texts], w + -w % 32)
            seen, B.put, B.along = DynamicCache(), None, None
            B.model.model(input_ids=ids, attention_mask=on, position_ids=(on.cumsum(1) - 1).clamp(min=0), past_key_values=seen, use_cache=True)
            which, m = on_dev([r for r, _ in those]), max(len(said[i]) for _, i in those)
            seen.batch_select_indices(which)
            m += -m % 8
            ids, more = fill([said[i] for _, i in those], m)
            on = torch.cat([on[which], more], 1)
            at = (on.cumsum(1) - 1).clamp(min=0)[:, -m:]
            e, _ = B.embedded(ids, {})
            B.put = B.felt_by([(r, *jobs[i][:2]) for r, (_, i) in enumerate(those)], m - 1)
            if B.through and B.put is not None:
                row = {r: k for k, r in enumerate(B.put[0].tolist())}
                B.along = tuple(on_dev(v) for v in zip(*[(r, j, row[r]) for r, (_, i) in enumerate(those) if r in row for j in range(m - len(said[i]), m - 1)]))
            got = B.model.model(inputs_embeds=e.to(B.emb.dtype), attention_mask=on, position_ids=at, past_key_values=seen, use_cache=True, output_hidden_states=True)
            share, first = B.model.lm_head(got.last_hidden_state[:, -1]).float().log_softmax(-1), states(got)
            B.put = B.along = None
            silent, (v, k) = share[:, none].exp().tolist(), share.topk(many, 1)
            seen.batch_repeat_interleave(many)
            on, at, said_, each, alive, end = on.repeat_interleave(many, 0), at[:, -1:].repeat_interleave(many, 0), [k.flatten()], [v.flatten()], k.flatten() != B.eos, first.repeat_interleave(many, 0).clone()
            for j in range(most - 1):
                if not alive.any():
                    break
                on = torch.cat([on, on[:, -1:]], 1)
                got = B.model.model(input_ids=said_[-1][:, None], attention_mask=on, position_ids=at + j + 1, past_key_values=seen, use_cache=True, output_hidden_states=True)
                v, k = B.model.lm_head(got.last_hidden_state[:, -1]).float().log_softmax(-1).max(-1)
                end = torch.where(alive[:, None, None], states(got), end)   # (the last state of a row that still goes on: behind the last piece of its answer)
                said_.append(torch.where(alive, k, B.eos)), each.append(torch.where(alive, v, 0.0))
                alive = alive & (k != B.eos)
            x_, v_ = torch.stack(said_, 1).view(len(those), many, -1).tolist(), torch.stack(each, 1).view(len(those), many, -1).tolist()
            first, end = first.half().cpu(), end.view(len(those), many, len(AT), -1).half().cpu()
            for r, (_, i) in enumerate(those):
                out[i] = []
                for a, (x, v) in enumerate(zip(x_[r], v_[r])):
                    j = x.index(B.eos) + 1 if B.eos in x else len(x)
                    out[i].append((B.tok.decode(x[:j], skip_special_tokens=True).split("\n")[0].strip(" ."), silent[r], v[0], sum(v[:j]) / j, first[r], end[r, a]))
            del seen, got
            n += 1
            if (n % 4 == 0 or not order) and B.dev.type == "mps":
                torch.mps.empty_cache()
    return out


def aside(z):
    """Single steps that nobody has practised and that share no needed passage with the test: (the question, which step, its chain). Every passage once."""
    key, at, need, asked, out = lambda p: f"{p['title']}: {p['paragraph_text']}", {t: i for i, t in enumerate(z["library"])}, {t["text"] for c in z["test"] for t in c["turns"]}, {c["q"] for c in z["test"]}, {}
    rows = [json.loads(x) for x in open("data/musique/musique_ans_v1.0_dev.jsonl")]
    for r in random.Random(0).sample(rows, len(rows)):
        if r["question"] in asked:
            continue
        known, some = [], []
        for d in r["question_decomposition"]:
            p = r["paragraphs"][d["paragraph_support_idx"]]
            some.append({"known": known[:], "text": at[key(p)], "a": d["answer"].strip()})
            known.append(d["answer"].strip(" ."))
        folder = sorted({at[key(p)] for p in r["paragraphs"]})
        for t in some:
            if t["text"] not in need and t["text"] not in out:
                out[t["text"]] = (r["question"], t, folder)
    return list(out.values())


def gather(args, out):
    import torch
    from library import Counted
    from real import grade, norm
    run, t0 = Path(args.run), time.time()
    z, kept = torch.load(run / "chains.pt"), torch.load(run / "places.pt")
    about = SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    A, K = Asker(about, torch.load(run / "asker.pt")), Knower(about, torch.load(run / "knower.pt"))
    B = Answerer(SimpleNamespace(who="S", ways=f"{SIGNS};{ASK};{SHORT}", into="20,22,24", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * A.size)}]}, torch.load(Path(args.speaks) / "answerer.pt"))
    weights = {way: np.array(r["weights"]) for way, r in json.loads((run / "results.json").read_text())["watched"]["one turn"].items()}
    where = {t: i for i, t in enumerate(kept["at"])}
    sides = {"aside": (z["library"], kept["test"].float(), aside(z)),
             "watched": ([z["texts"][t] for t in kept["at"]], kept["watched"].float(), [(c["q"], {**t, "text": where[t["text"]]}, sorted({where[x] for y in c["turns"] for x in (y["text"], *y["wrong"]) if x in where})) for c in z["watched"] for t in c["turns"] if t["text"] in where])}
    for way in args.ways.split(";"):
        kept_ = {}
        for side, (texts, there, turns) in sides.items():
            turns, count = turns[:args.few or None], Counted(texts)
            front = [(q, [f"#{j}" for j in range(1, len(t["known"]) + 1)]) for q, t, _ in turns]
            looks, wrote = beside(way, A.looks(front), args.with_words), A.writes(front) if way == SENTENCE else [("", 1)] * len(front)
            some = [{**g, **{k: filled(g[k], t["known"]) for k in ("names", "words")}, "ask": re.sub(r"#(\d)", lambda m: t["known"][int(m[1]) - 1] if 0 < int(m[1]) <= len(t["known"]) else m[0], w)} for g, (w, _), (_, t, _) in zip(looks, wrote, turns)]
            fit = np.tensordot(weights[way], np.array([(K.looks_for(way, some) @ there.T).numpy(), count([{SENTENCE: x["ask"], WORDS: x["words"], NAMES: x["names"]}[way] for x in some])]), 1)
            jobs, of = [], []
            for i, (x, (_, _, folder)) in enumerate(zip(some, turns)):
                v = fit[i, folder]
                v = v - v.max() - np.log(np.exp(v - v.max()).sum())
                for n in np.argsort(-v)[:3]:
                    jobs.append(({SENTENCE: ASK, WORDS: SHORT}.get(way, SIGNS), {"name": x["names"], "q": x["ask"], "short": x["words"], "numbers": x["wanted"]}, texts[folder[n]]))
                    of.append((i, float(v[n])))
            rows, first, end = [], [], []
            for (i, v), said in zip(of, several(B, jobs, 2)):
                q, t, _ = turns[i]
                for n, (a, silent, one, each, s0, s1) in enumerate(said):
                    if norm(a) in ("", NOTHING) or norm(a) in [norm(b) for b, *_ in said[:n]]:
                        continue
                    again = f" {norm(a)} " in f" {norm(q)} " or norm(a) in map(norm, t["known"])
                    rows.append({"turn": i, "answer": a, "right": float(grade(a, [t["a"]])[0]), "six": [v, float(np.clip(np.log(max(1 - silent, 1e-9) / max(silent, 1e-9)), -8, 8)), max(one, -8.0), max(each, -5.0), float(again)]})
                    first.append(s0), end.append(s1)
            kept_[side] = {"rows": rows, "first": torch.stack(first), "end": torch.stack(end), "turns": len(turns)}
            print(f"{way}, {side}: {len(turns)} steps, {len(rows)} offers, {np.mean([r['right'] for r in rows]):.1%} of them right; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        torch.save(kept_, out / f"{way.replace(' ', '-')}.pt")
    print("done", flush=True)


def straight(X, y, much):
    """Logistic regression with ridge: a direction, and what is always added. X is standard already."""
    import torch
    w = torch.zeros(X.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w[:-1] + w[-1], y) + much * w[:-1].square().sum() / 2
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach()


def quick(X, y, much):
    """The same in closed form: ridge regression on right and wrong. Good enough to choose the depth."""
    import torch
    m = y.mean()
    w = torch.linalg.solve(X.T @ X / len(X) + much * torch.eye(X.shape[1], dtype=X.dtype), X.T @ (y - m) / len(X))
    return torch.cat([w, m[None]])


def learn(args, out):
    import torch
    res, keep = {}, {}
    for f in sorted(out.glob("*.pt")):
        if f.name == "directions.pt":
            continue
        way, z = f.stem.replace("-", " "), torch.load(f)
        a, b = z["aside"], z["watched"]
        y, six, turn = {}, {}, {}
        for k, s in (("aside", a), ("watched", b)):
            y[k], six[k], turn[k] = torch.tensor([r["right"] for r in s["rows"]], dtype=torch.float64), torch.tensor([r["six"] for r in s["rows"]], dtype=torch.float64), np.array([r["turn"] for r in s["rows"]])
        fold = {k: torch.tensor(np.random.default_rng(0).permutation(turn[k].max() + 1)[turn[k]] % 5) for k in turn}

        def picks(k, s):
            """How often the surest offer of a step is the right one."""
            s, best = s.numpy(), {}
            for i, (t, v) in enumerate(zip(turn[k], s)):
                if t not in best or v > s[best[t]]:
                    best[t] = i
            return float(y[k][list(best.values())].sum() / (z[k]["turns"]))

        def area(k, s):
            """How often a right offer is surer than a wrong one."""
            order = torch.argsort(torch.argsort(s)).double() + 1
            p = y[k].sum()
            return float((order[y[k] == 1].sum() - p * (p + 1) / 2) / (p * (len(s) - p)))

        def judged(make):
            """make(which offers to learn from) -> how sure it is of all offers of both sides. On the aside ones each fifth is judged by what the other four have taught, on the watched ones by all."""
            s = torch.zeros(len(y["aside"]), dtype=torch.float64)
            for v in range(5):
                s[fold["aside"] == v] = make(fold["aside"] != v)["aside"][fold["aside"] == v]
            return s, make(torch.ones(len(s), dtype=torch.bool))["watched"]

        def by(columns, much, how=straight):
            def make(on):
                mean, std = columns["aside"][on].mean(0), columns["aside"][on].std(0) + 1e-6
                w = how((columns["aside"][on] - mean) / std, y["aside"][on], much)
                return {k: (columns[k] - mean) / std @ w[:-1] + w[-1] for k in columns}
            return make
        table, tell = {}, lambda name, s: (table.__setitem__(name, {"right above wrong, aside": area("aside", s[0]), "right above wrong, watched": area("watched", s[1]), "the surest is right, aside": picks("aside", s[0]), "the surest is right, watched": picks("watched", s[1])}),
                                           print(f"{way}, {name}: right above wrong {area('aside', s[0]):.1%} aside, {area('watched', s[1]):.1%} watched; the surest is right {picks('aside', s[0]):.1%}, {picks('watched', s[1]):.1%}", flush=True))
        base = judged(by(six, 1e-3))
        tell("the six numbers", base)
        chosen = None
        for l, depth in enumerate(AT):
            for what in ("end", "end - first", "both"):
                X = {k: {"end": s["end"][:, l], "end - first": s["end"][:, l] - s["first"][:, l], "both": torch.cat([s["end"][:, l], s["first"][:, l]], 1)}[what].double() for k, s in (("aside", a), ("watched", b))}
                for much in (0.3, 1.0, 3.0):
                    s = judged(by(X, much, quick))
                    # its opinion stands beside the six numbers; how much each counts is learned from the aside offers as they were judged by the other four fifths
                    together = judged(by({"aside": torch.cat([six["aside"], s[0][:, None]], 1), "watched": torch.cat([six["watched"], s[1][:, None]], 1)}, 1e-3))
                    if chosen is None or area("aside", together[0]) > chosen[0]:
                        chosen = area("aside", together[0]), (l, what, much), s, together
                    if args.all:
                        tell(f"behind layer {depth}, {what}, ridge {much}", s), tell("    with the six", together)
        (l, what, much), s, together = chosen[1:]
        tell(f"its state alone (layer {AT[l]}, {what}, ridge {much})", s)
        tell("both", together)
        X = {"end": a["end"][:, l], "end - first": a["end"][:, l] - a["first"][:, l], "both": torch.cat([a["end"][:, l], a["first"][:, l]], 1)}[what].double()
        mean, std = X.mean(0), X.std(0) + 1e-6
        w = quick((X - mean) / std, y["aside"], much)
        c = torch.cat([six["aside"], s[0][:, None]], 1)
        m, d = c.mean(0), c.std(0) + 1e-6
        v = straight((c - m) / d, y["aside"], 1e-3)
        keep[way] = {"layer": AT[l], "what": what, "direction": (w[:-1] / std).float(), "always": float(w[-1] - (w[:-1] / std * mean).sum()), "counts": (v[:-1] / d).tolist(), "and": float(v[-1] - (v[:-1] / d * m).sum())}
        m, d = six["aside"].mean(0), six["aside"].std(0) + 1e-6
        v = straight((six["aside"] - m) / d, y["aside"], 1e-3)
        keep[way]["six alone"] = [*(v[:-1] / d).tolist(), float(v[-1] - (v[:-1] / d * m).sum())]
        res[way] = table
    torch.save(keep, out / "directions.pt")
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--gather", action="store_true")
    p.add_argument("--learn", action="store_true")
    p.add_argument("--run", default="runs/converse-3")
    p.add_argument("--speaks", default="runs/one-look")
    p.add_argument("--ways", default=NAMES)
    p.add_argument("--with-words", action="store_true", help="beside the signs stand all the words that the asker points at, not only the names")
    p.add_argument("--all", action="store_true", help="with --learn: tell every depth")
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("gather", "learn"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
