"""A scout for a big model: what does it have to read itself?

SmolLM2 follows four threads through a folder, by one message from the small Qwen, and comes back with the places that it has found (threads.py --at-end). So far a small Qwen looked at every one of its answers and nodded. A big model can do more at once: it gets all the places in one
view, two sentences of each, in the order in which one leads to the next, and answers the question itself. It has practised nothing of this. Its fair rival is the same big model that gets the whole folder, with the same words around it; others get what a plain search finds, or only the
right passages (then nothing better can be found), or no text at all (then it says what it knows by heart).

    python3 -I scout.py --make runs/threads-tree --side watched --out runs/scout-watched                          # what there is to see for every question (no model)
    ../mlx-env/bin/python -I scout.py --read runs/scout-watched --model ../qwen7b/four-bit --see finds            # the big one reads (Qwen2.5-7B, four bits per number, mlx_lm)
    python3 -I scout.py --ranks runs/scout-watched                                                                # a rival for SmolLM2: a practised ranker of its size chooses five passages
    python3 -I scout.py --tell runs/scout-watched                                                                 # how often it is right, and how much it has read
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
SEES = {"finds": "what SmolLM2 has found, two sentences each", "wide": "the same, and one sentence from every other passage that it has read for it", "said": "the same, and what it took from each", "places": "the whole passages where it has found something", "all": "the whole folder (in a library: the twenty best passages)", "mixed": "the whole folder, in chance order", "sorted": "the whole folder, and at its end, next to the question, the five passages that a practised ranker likes best", "both": "the whole folder, in chance order, and behind it what SmolLM2 has found", "gold": "only the right passages",
        "ranked-3": "the three passages that a practised ranker likes best for the question", "ranked-5": "the five passages that a practised ranker likes best for the question", "ranked-20": "the twenty passages that it likes best, among the hundred best of a library",
        "sentences-8": "the eight sentences that a practised ranker likes best for the question",
        "seen": "everything that it has seen when it searched itself, step by step (steps.py)",
        "counted-3": "the three passages that share the most words with the question", "counted-5": "the five passages that share the most words with the question", "nothing": "no text at all"}
ASKS = "Question: {q}\n\nAnswer with a name, a number or a short phrase only, as it stands in the texts."
SURE = " Always give an answer, even if you are not sure."
SHORT = "Read these texts. Then answer the question with a name, a number or a short phrase only, as it stands in the texts. Always give an answer, even if you are not sure."   # the task in front of the texts, and behind them nothing but the question (--short)
THINK = " First name, one after the other, the text that helps and what you learn from it. Then write \"Answer:\" and the answer: a name, a number or a short phrase only, as it stands in the texts. Always give an answer, even if you are not sure."


def make(args):
    """For every question: its folder, where SmolLM2 has found something, in the order of its ways (the likeliest end first, by its own certainty alone), the right passages, and how well a plain search likes each."""
    import math
    import torch
    from library import Counted
    from quote import around
    from real import norm
    from reply import NOTHING
    about = json.loads((Path(args.make) / "config.json").read_text())
    f, run = next(Path(args.make).glob(f"{args.side}-*-a-plan-*.jsonl")), Path(about["run"])
    z = torch.load(run / "chains.pt", weights_only=False)
    at = torch.load(run / "places.pt", weights_only=False)["at"] if args.side == "watched" else range(len(z["library"]))
    texts, where = [z["texts"][t] for t in at] if args.side == "watched" else z["library"], {int(t): i for i, t in enumerate(at)}
    rows, chains, count, out = [json.loads(x) for x in f.read_text().splitlines()], z[args.side][::about.get("every", 1) if args.side == "test" else 1], Counted(texts), []
    assert [x["q"] for x in rows] == [c["q"] for c in chains[:len(rows)]]
    best = None
    if about["library"]:   # (nobody can read everything there is: the big one gets the best passages that the search of the two finds with the whole question, the best one first)
        from solo import found
        best = found(argparse.Namespace(library=100, search=str(run), cpu=True), z, chains[:len(rows)])   # (the big one gets the first 20 of them; a practised ranker chooses among all 100: --ranks)
    for i, (x, c) in enumerate(zip(rows, chains)):
        folder = best[i][:20] if best else sorted({where[int(t)] for s in c["turns"] for t in (s["text"], *s["wrong"]) if int(t) in where})
        ends, n = [], 0
        for e in x.get("ends", ()):
            ends.append((e["by itself"] * e["the plan ends there"], x["tree"][n:n + e["steps"]]))
            n += e["steps"]
        if "ways" in x:   # (one small Qwen has gone through the folder all by itself: threads.py --alone --keep-ways 6)
            ends = [(v["weight"], [{"known": [s["answer"]], "passage": s["passage"], "f": 0, "with the nod": s["sure"]} for s in v["log"]]) for v in x["ways"]]
        finds = {}
        for _, log in sorted(ends, key=lambda v: -v[0]):
            for s in log:
                a = s["known"][-1]
                if s["f"] is not None and norm(a) not in ("", NOTHING):
                    some = finds.setdefault(around(texts[s["passage"]], [a], args.around), (s["passage"], []))[1]
                    some += [a] if norm(a) not in map(norm, some) else []
        wide, those = {}, {p for p, _ in finds.values()}   # (--see wide: from every other passage that it has read on the way the one sentence in which it would have found something, the surest ones first)
        for _, log in ends:
            for s in log:
                for t, a, q in s.get("offers", []):
                    if t not in those and q > wide.get(t, (0.0, ""))[0]:
                        wide[t] = q, a
        wide = [around(texts[t], [a], 1) for t, (q, a) in sorted(wide.items(), key=lambda v: -v[1][0])[:args.wide]]
        tell = {}   # (every answer at which a way ends, how much SmolLM2 trusts it by itself, and how much with the small Qwen's nods: the same answer from several ways counts together)
        for (own, log), e in zip(ends, x.get("ends") or [{"the plan ends there": 1.0}] * len(ends)):
            a = log[-1]["known"][-1]
            if norm(a) not in ("", NOTHING):
                old = tell.get(norm(a), (a, 0.0, 0.0))
                tell[norm(a)] = old[0], old[1] + own, old[2] + e["the plan ends there"] * math.prod(s["with the nod"] for s in log)
        by, gold = count([c["q"]])[0], list(dict.fromkeys(where[int(s["text"])] for s in c["turns"]))
        out.append({"q": c["q"], "gold": c["gold"], "steps": len(c["turns"]), **({"whose": c["whose"]} if "whose" in c else {}), "folder": [texts[i] for i in folder], **({"pool": [texts[i] for i in best[i]], "in the pool": float(np.mean([g in best[i] for g in gold]))} if best else {}), "finds": [(t, a) for t, (_, a) in finds.items()], "wide": wide, "places": [texts[i] for i in dict.fromkeys(p for p, _ in finds.values())],
                    "right": [texts[i] for i in gold], "counted": [texts[i] for i in sorted(folder, key=lambda i: -by[i])[:5]], "found": float(np.mean([g in [p for p, _ in finds.values()] for g in gold])), "in the folder": float(np.mean([g in folder for g in gold])), "two small ones": x["answer"], "ends": sorted(tell.values(), key=lambda v: -v[2])})
    if args.ranked:   # (the ranker has been asked about the same folders before)
        for x, y in zip(out, map(json.loads, (Path(args.ranked) / "see.jsonl").read_text().splitlines())):
            assert x["q"] == y["q"] and x["folder"] == y["folder"]
            x.update({k: y[k] for k in ("ranked", "sentences")})
    d = Path(args.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"make": args.make, "side": args.side, "around": args.around}, indent=1))
    (d / "see.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
    print(f"{len(out)} questions; {np.mean([len(x['folder']) for x in out]):.1f} passages in a folder; SmolLM2 has found {np.mean([len(x['finds']) for x in out]):.1f} places in {np.mean([len(x['places']) for x in out]):.1f} passages, {np.mean([x['found'] for x in out]):.1%} of the right ones are among them, "
          f"all of them in {np.mean([x['found'] == 1 for x in out]):.1%} (in the folder: {np.mean([x['in the folder'] == 1 for x in out]):.1%})", flush=True)


def chance(x):
    """The folder in chance order, always the same one for a question."""
    return random.Random(x["q"]).sample(x["folder"], len(x["folder"]))


def shown(x, see, think=False, short=False):
    """What stands in front of the big one."""
    if see == "example without texts":
        return f"Question: {x['q']}\n\nAnswer with a name, a number or a short phrase only." + SURE
    if see == "example":
        return "\n\n".join(["Read these texts and answer the question at the end.", *(f"[{i}] {t}" for i, t in enumerate(x["texts"], 1)), f"Question: {x['q']}\n\n{THINK.strip()}" if think else ASKS.format(q=x["q"]) + SURE])
    if see == "nothing":
        return f"Question: {x['q']}\n\nAnswer with a name, a number or a short phrase only."
    some = {"finds": lambda: [t for t, _ in x["finds"]], "wide": lambda: [*(t for t, _ in x["finds"]), *x["wide"]], "said": lambda: [f"{t} -> {' / '.join(a)}" for t, a in x["finds"]], "places": lambda: x["places"], "all": lambda: x["folder"], "mixed": lambda: chance(x), "sorted": lambda: [t for t in chance(x) if t not in x["ranked"][:5]] + x["ranked"][:5][::-1], "both": lambda: [*chance(x), *(t for t, _ in x["finds"])], "gold": lambda: x["right"], "counted-3": lambda: x["counted"][:3], "counted-5": lambda: x["counted"][:5],
            "ranked-3": lambda: x["ranked"][:3], "ranked-5": lambda: x["ranked"][:5], "ranked-20": lambda: x["ranked"][:20], "sentences-8": lambda: x["sentences"][:8], "seen": lambda: x["seen"]}[see]()
    first = "Somebody has gone through a folder for you, step by step. These are the places where they found something, and behind the arrow stands what they took from it. Not all of it is right." if see == "said" else "Read these texts and answer the question at the end."
    if short:
        return "\n\n".join([SHORT, *(f"[{i}] {t}" for i, t in enumerate(some, 1)), f"Question: {x['q']}"])
    return "\n\n".join([first, *(f"[{i}] {t}" for i, t in enumerate(some, 1)), f"Question: {x['q']}\n\n{THINK.strip()}" if think else ASKS.format(q=x["q"])])


def shots(args):
    """Six worked examples from the practice questions, chosen by chance: three that were put together from single ones, of two, three and four steps, and three that people wrote. In front of each stand two sentences around every answer on the way, and as many from wrong passages, mixed. They stand in
    front of every question, whatever is seen of it; the big one reads them once and keeps them in mind. --folders: the same six questions, each with its whole folder in chance order. (That is for the one that reads whole folders, added on 2 January: until then it
    had seen only examples that look like what its rival gets. And in the folders of the questions that people wrote the right passages always stood first, because place() in people.py and fresh.py puts them there: --see mixed.)"""
    import torch
    from quote import around, guess, titled
    rng, out = random.Random(0), []
    z, theirs = torch.load("runs/converse-3/chains.pt", weights_only=False), torch.load("runs/people/chains.pt", weights_only=False)["practice"]
    short = lambda a: len(a.split()) <= 5
    some = [(rng.choice([c for c in z["practice"] if len(c["turns"]) == n and short(c["gold"][0])]), True) for n in (2, 3, 4)] + [(c, False) for c in rng.sample([c for c in theirs if short(c["turns"][-1]["a"])], 3)]
    for c, mine in [some[i] for i in (0, 3, 1, 4, 2, 5)]:
        there = [(z["texts"][t["text"]] if mine else t["passage"], t["a"]) for t in c["turns"]]
        wrong = [z["texts"][t] if mine else t for t in rng.sample([w for t in c["turns"] for w in t["wrong"]], len(there))]
        texts = [around(t, [a], 2) for t, a in there] + [around(t, [guess(t, rng)], 2) for t in wrong]
        if args.folders:
            texts = list(dict.fromkeys([t for t, _ in there] + [z["texts"][t] if mine else t for s in c["turns"] for t in s["wrong"]]))
        steps = [f"{i}. {titled(t)[0] or ' '.join(t.split()[:5])}: {a.strip(' .')}." for i, (t, a) in enumerate(there, 1)]   # (what it would write if it may think aloud: --think)
        out.append({"q": c["q"], "texts": rng.sample(texts, len(texts)), "a": c["turns"][-1]["a"].strip(" ."), "steps": " ".join(steps)})
    Path(args.shots).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("\n".join(f"{x['q']} -> {x['a']} ({len(x['texts'])} places)" for x in out))


def ranks(args):
    """The same folders once more, for a rival as big as SmolLM2 that has practised nothing but this: how well does a passage fit a question (BAAI/bge-reranker-base, 278 million numbers)? It looks at every passage together with the whole question, and the best five are kept."""
    from sentence_transformers import CrossEncoder
    d, t0 = Path(args.ranks), time.time()
    rows = [json.loads(x) for x in (d / "see.jsonl").read_text().splitlines()]
    M = CrossEncoder("BAAI/bge-reranker-base", max_length=512, **({"device": "cpu"} if args.cpu else {}))
    def fits(pairs):
        """(this Mac's card keeps memory for every size that it has ever had: pairs of similar length together, in parts, and the memory goes back after each)"""
        order, out_ = sorted(range(len(pairs)), key=lambda k: len(pairs[k][0]) + len(pairs[k][1])), np.zeros(len(pairs))
        for c in range(0, len(order), 1024):
            out_[order[c:c + 1024]] = M.predict([pairs[k] for k in order[c:c + 1024]], batch_size=32, show_progress_bar=False)
            if M.device.type == "mps":
                import torch
                torch.mps.empty_cache()
        return out_
    wide = lambda x: x.get("pool") or x["folder"]   # (in a library: the hundred best)
    fit, n = fits([(x["q"], t) for x in rows for t in wide(x)]), 0
    for x in rows:
        v = fit[n:n + len(wide(x))]
        n += len(v)
        x["ranked"] = [wide(x)[i] for i in np.argsort(-np.asarray(v), kind="stable")[:20 if x.get("pool") else 5]]
    from quote import titled   # (and single sentences, each with the title of its passage: as short as what SmolLM2 brings)
    cut = lambda t: [f"{titled(t)[0]}: {u}" if titled(t)[0] else u for u in re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", titled(t)[1]) if u.strip()]
    some = [[u for t in wide(x) for u in cut(t)] for x in rows]
    fit, n = fits([(x["q"], u) for x, those in zip(rows, some) for u in those]), 0
    for x, those in zip(rows, some):
        v = np.asarray(fit[n:n + len(those)])
        n += len(those)
        best = sorted(np.argsort(-v, kind="stable")[:10].tolist(), key=lambda i: -v[i])
        x["sentences"] = [those[i] for i in best]
    (d / "see.jsonl.new").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    (d / "see.jsonl.new").rename(d / "see.jsonl")
    for name in ("ranked", "counted"):
        print(f"{name}: every right passage is among the first three in {np.mean([set(x['right']) <= set(x[name][:3]) for x in rows]):.1%}, among the first five in {np.mean([set(x['right']) <= set(x[name][:5]) for x in rows]):.1%}" + (f", among the first twenty in {np.mean([set(x['right']) <= set(x[name]) for x in rows]):.1%}" if len(rows[0][name]) > 5 else ""), flush=True)
    print(f"found by SmolLM2 in {np.mean([x['found'] == 1 for x in rows]):.1%}; {(time.time() - t0) / 60:.1f} minutes\ndone", flush=True)


def read(args):
    from mlx_lm import load, stream_generate
    d, t0 = Path(args.read), time.time()
    rows = [json.loads(x) for x in (d / "see.jsonl").read_text().splitlines()][::args.every]
    if "seen" in args.see.split(";"):   # (steps.py has to have run on the same questions)
        for x, y in zip(rows, json.loads((d / f"steps-every{args.every}-7B-steps.json").read_text())):
            x["seen"] = y["seen"]
    model, tok = load(args.model, **({"adapter_path": args.practised} if args.practised else {}))
    before, cache = [], None
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
    if args.with_shots:   # (the examples are read once and kept in mind)
        before = [m for e in json.loads(Path(args.with_shots).read_text()) for m in ({"role": "user", "content": shown(e, "example without texts" if args.see == "nothing" else "example", args.think)}, {"role": "assistant", "content": f"{e['steps']} Answer: {e['a']}" if args.think else e["a"]})]
        args.name += "-shots"
    args.name += "-practised" * bool(args.practised) + "-thinks" * args.think
    args.name += "-nods" * args.nods

    def pieces(text):
        ids = tok.apply_chat_template([*before, {"role": "user", "content": text + SURE * (bool(before or args.practised) and not args.think and not args.short)}], add_generation_prompt=True, tokenize=True)
        return ids if isinstance(ids, list) else ids["input_ids"]
    kept = 0
    if before:
        a, b = pieces("Read"), pieces("Somebody")
        kept = next(i for i, (u, v) in enumerate(zip(a, b)) if u != v)
        cache = make_prompt_cache(model)
        for c in range(0, kept, 512):
            model(mx.array([a[c:min(c + 512, kept)]]), cache=cache)
            mx.eval([c_.state for c_ in cache])
        print(f"{len(before) // 2} examples, {kept} pieces, are in mind; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    for see in args.see.split(";"):
        out, begin = [], time.time()
        for i, x in enumerate(rows):
            ids, said, sure, t = pieces(shown(x, see, args.think, args.short))[kept:], "", 0.0, time.time()
            for r in stream_generate(model, tok, prompt=ids, max_tokens=120 if args.think else args.most, prefill_step_size=1024, **({"prompt_cache": cache} if cache else {})):
                said += r.text
                sure += float(r.logprobs[r.token])
                if "\n" in (said.rpartition("Answer:")[2] if "Answer:" in said else "" if args.think else said):
                    break
            aloud, said = said, said.rpartition("Answer:")[2].strip() if args.think else said
            if cache:
                trim_prompt_cache(cache, cache[0].offset - kept)
            nods = []
            if args.nods and x.get("ends"):   # how likely it would have said what SmolLM2 has said: all these answers side by side behind the same texts
                own = cache or make_prompt_cache(model)
                for c in range(0, len(ids) - 1, 512):
                    model(mx.array([ids[c:min(c + 512, len(ids) - 1)]]), cache=own)
                    mx.eval([c_.state for c_ in own])
                rows_ = [tok.encode(a, add_special_tokens=False)[:24] + [tok.eos_token_id] for a, *_ in x["ends"]]
                many, far, was = len(rows_), max(map(len, rows_)), own[0].offset
                side = make_prompt_cache(model)
                for a, b in zip(side, own):
                    a.keys, a.values, a.offset = mx.repeat(b.keys[..., :was, :], many, 0), mx.repeat(b.values[..., :was, :], many, 0), was
                share = model(mx.array([[ids[-1]] + r_[:-1] + [0] * (far - len(r_)) for r_ in rows_]), cache=side).astype(mx.float32)
                share = np.array(mx.take_along_axis(share - mx.logsumexp(share, -1, keepdims=True), mx.array([r_ + [0] * (far - len(r_)) for r_ in rows_])[..., None], -1)[..., 0])
                nods = [(float(v[:len(r_)].sum()), float(v[0]), len(r_)) for v, r_ in zip(share, rows_)]
                if cache:
                    trim_prompt_cache(cache, cache[0].offset - kept)
            out.append({"q": x["q"], "answer": said.split("\n")[0].strip().strip("*\"").rstrip("."), "pieces": len(ids), "said": r.generation_tokens, "sure": sure, "seconds": time.time() - t, **({"nods": nods} if args.nods else {}), **({"aloud": aloud} if args.think else {})})
            if i % 50 == 49:
                print(f"  {see}: {i + 1} of {len(rows)}; {np.mean([y['pieces'] for y in out]):.0f} pieces, {np.mean([y['seconds'] for y in out]):.1f} s per question; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        (d / f"said{f'-every{args.every}' * (args.every > 1)}-{args.name}-{see}.jsonl").write_text("".join(json.dumps(y, ensure_ascii=False) + "\n" for y in out))
        from real import grade
        g = np.array([grade(y["answer"], x["gold"]) for x, y in zip(rows, out)], float)
        print(f"{args.name}, {SEES[see]}: right {g[:, 0].mean():.1%}, word for word {g[:, 2].mean():.1%}, half right counts half {g[:, 1].mean():.1%}; {np.mean([y['pieces'] for y in out]):.0f} pieces to read, {np.mean([y['said'] for y in out]):.1f} to say; {(time.time() - begin) / len(rows):.2f} s per question", flush=True)
    print("done", flush=True)


def asked(made):
    """The questions that belong to what --make has written."""
    import torch
    about = json.loads((Path(made["make"]) / "config.json").read_text())
    return torch.load(Path(about["run"]) / "chains.pt", weights_only=False)[made["side"]][::about.get("every", 1) if made["side"] == "test" else 1]


def tell(args):
    """All that has been read in these folders, side by side, and the differences that matter (ranges.py: questions that share a step are drawn together)."""
    import torch
    from ranges import groups, spread
    from real import grade
    for d in map(Path, args.tell.split(",")):
        rows, made = [json.loads(x) for x in (d / "see.jsonl").read_text().splitlines()], json.loads((d / "config.json").read_text())
        chains = asked(made)
        g, two, kept = np.asarray(groups(chains[:len(rows)])), "the two small ones", {}
        for part in sorted({f.stem.split("-")[1] if f.stem.startswith("said-every") else "" for f in d.glob("said-*.jsonl")}):
            at = range(0, len(rows), int(part[5:] or 1)) if part else range(len(rows))
            some, files = [rows[i] for i in at], [f for f in sorted(d.glob(f"said-{part}{'-' * bool(part)}*.jsonl")) if part or not f.stem.startswith("said-every")]
            got = {two: ([x["two small ones"] for x in some], None)}
            for f in files:
                y = [json.loads(x) for x in f.read_text().splitlines()]
                assert [v["q"] for v in y] == [x["q"] for x in some], f
                got[f.stem[5 + len(part) + bool(part):]] = [v["answer"] for v in y], np.mean([v["pieces"] for v in y])
            score = {k: np.array([grade(a, x["gold"]) for a, x in zip(said, some)], float) for k, (said, _) in got.items()}
            print(f"{d}: {len(some)} questions in {len(set(g[list(at)].tolist()))} groups")
            for k, s in sorted(score.items(), key=lambda v: -v[1][:, 0].mean()):
                print(f"  {k:28s} right {100 * s[:, 0].mean():.1f}, word for word {100 * s[:, 2].mean():.1f}, half right counts half {100 * s[:, 1].mean():.1f}; " + (f"{got[k][1]:.0f} pieces" if got[k][1] else ""))
            now = kept[part or "every1"] = {"questions": len(some), "groups": len(set(g[list(at)].tolist())), "right, word for word, half right counts half, pieces": {k: [*np.round(s.mean(0)[[0, 2, 1]], 4).tolist(), got[k][1] and round(float(got[k][1]), 1)] for k, s in score.items()}, "points against the whole folder (right), and their range": {}}
            for base in [k for k in score if k.endswith("-all")]:
                for k, s in score.items():
                    if k != base:
                        print(f"  {k} - {base}: " + "; half: ".join("%+.1f (%.1f to %.1f)" % tuple(spread(s[:, j] - score[base][:, j], g[list(at)])) for j in (0, 1)))
                        now["points against the whole folder (right), and their range"][f"{k} - {base}"] = [round(v, 2) for v in spread(s[:, 0] - score[base][:, 0], g[list(at)])]
        (d / "results.json").write_text(json.dumps(kept, indent=1))


def decide(args):
    """SmolLM2's answers at the ends of its ways, and the big one's own: which of them should count? What speaks for an answer (how much SmolLM2 trusts it, how likely the big one finds it, whether it would have said it itself) is weighed on nine tenths of these questions and tried on the last one;
    questions that share a step are always on the same side."""
    import torch
    from ranges import groups, spread
    from real import grade, norm
    sets = []
    for k, d in enumerate(map(Path, args.decide.split(","))):
        rows, made = [json.loads(x) for x in (d / "see.jsonl").read_text().splitlines()], json.loads((d / "config.json").read_text())
        chains = asked(made)[:len(rows)][::args.every]
        rows, said = rows[::args.every], [json.loads(x) for x in (d / f"said{f'-every{args.every}' * (args.every > 1)}-{args.name}-{args.see}.jsonl").read_text().splitlines()]
        assert [x["q"] for x in rows] == [x["q"] for x in said]
        sets.append((str(d), rows, said, np.asarray(groups(chains)) + 10 ** 6 * k))   # (k: which set)
    WHAT = ["SmolLM2 by itself", "with the small Qwen's nods", "the big one: all of it", "per piece", "the first piece", "it says the same itself", "only the big one says it"]
    X, Y, G, S, A = [], [], [], [], []
    for n, (_, rows, said, g) in enumerate(sets):
        for x, y, i in zip(rows, said, g):
            own, small, big = sum(e[1] for e in x["ends"]) or 1, sum(e[2] for e in x["ends"]) or 1, norm(y["answer"])
            f = [[math.log(e[1] / own + 1e-3), math.log(e[2] / small + 1e-3), max(v[0], -15.0), max(v[0] / v[2], -6.0), max(v[1], -8.0), float(norm(e[0]) == big), 0.0] for e, v in zip(x["ends"], y["nods"])]
            a = [e[0] for e in x["ends"]]
            if big and big not in map(norm, a):
                f.append([math.log(1e-3), math.log(1e-3), max(y["sure"], -15.0), max(y["sure"] / max(y["said"], 1), -6.0), max(y["sure"], -8.0), 1.0, 1.0])
                a.append(y["answer"])
            if not f:
                f, a = [[0.0] * len(WHAT)], [""]
            X.append(np.array(f)), A.append(a), Y.append(np.array([float(grade(v, x["gold"])[0]) for v in a])), G.append(i), S.append(n)
    G, S = np.array(G), np.array(S)
    mean, std = (getattr(np.concatenate(X), k)(0) for k in ("mean", "std"))
    wide = max(len(x) for x in X)
    T = torch.tensor(np.array([np.pad((x - mean) / (std + 1e-9), ((0, wide - len(x)), (0, 0))) for x in X]))
    on, right = torch.tensor([[1.0] * len(x) + [0.0] * (wide - len(x)) for x in X]).bool(), torch.tensor(np.array([np.pad(y, (0, wide - len(y))) for y in Y]))
    fold = {g: i % 10 for i, g in enumerate(np.random.default_rng(0).permutation(np.unique(G)))}
    fold = np.array([fold[g] for g in G])

    def tried(cols):
        """Which answer is taken, for every question, with weights from the other nine tenths."""
        took = np.zeros(len(X), int)
        for k in range(10):
            w = torch.zeros(len(cols), dtype=torch.float64, requires_grad=True)
            use = torch.tensor((fold != k) & (right.numpy().sum(1) > 0))
            opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                v = (T[use][:, :, cols] @ w).masked_fill(~on[use], -1e9)
                loss = -(torch.logsumexp(v.masked_fill(right[use] == 0, -1e9), 1) - torch.logsumexp(v, 1)).mean() + 1e-3 * w.square().sum()
                loss.backward()
                return loss
            opt.step(closure)
            with torch.no_grad():
                v = (T[:, :, cols] @ w).masked_fill(~on, -1e9).argmax(1).numpy()
            took[fold == k] = v[fold == k]
        return took, w.detach().numpy() / (std[cols] + 1e-9)
    res, base = {}, None
    for name, cols in {"SmolLM2 by itself": [0], "with the small Qwen's nods (the tree)": [1], "the big one's nod alone": [2, 3, 4, 5, 6], "SmolLM2 and the big one": [0, 2, 3, 4, 5, 6], "all three": list(range(7)), "SmolLM2 and the big one's nod, nothing of its own": [0, 2, 3, 4, 5]}.items():
        took, w = tried(cols)
        if name.endswith("nothing of its own"):
            took = np.array([int(np.argmax(((x - mean) / (std + 1e-9))[:, cols] @ (w * (std[cols] + 1e-9)) - 1e9 * (x[:, 6] > 0))) for x in X])
        got = np.array([y[t] for y, t in zip(Y, took)])
        f1 = np.array([grade(a[t], r["gold"])[1] for a, t, r in zip(A, took, [x for _, rows, _, _ in sets for x in rows])])
        res[name] = {"right": [float(got[S == n].mean()) for n in range(len(sets))], "half right counts half": [float(f1[S == n].mean()) for n in range(len(sets))], "each": got.tolist(), "weights": dict(zip([WHAT[c] for c in cols], w.tolist()))}
        base = got if name.endswith("(the tree)") else base
        print(f"  {name:52s} right " + " | ".join(f"{100 * got[S == n].mean():.1f}" for n in range(len(sets))) + f" | all {100 * got.mean():.1f}; half right counts half " + " | ".join(f"{100 * f1[S == n].mean():.1f}" for n in range(len(sets))) + ("" if base is None or got is base else "; against the tree %+.1f (%.1f to %.1f)" % tuple(spread(got - base, G))), flush=True)
    own = np.array([float(grade(y["answer"], x["gold"])[0]) for _, rows, said, _ in sets for x, y in zip(rows, said)])
    print(f"  {'what the big one says itself':52s} right " + " | ".join(f"{100 * own[S == n].mean():.1f}" for n in range(len(sets))) + "; against the tree %+.1f (%.1f to %.1f)" % tuple(spread(own - base, G)) + "; one of all these answers is right: " + " | ".join(f"{100 * np.mean([y.max() for y, k in zip(Y, S) if k == n]):.1f}" for n in range(len(sets))))
    (Path(args.decide.split(",")[0]) / f"decided-{args.name}-{args.see}.json").write_text(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--make", default="", help="a run of threads.py --at-end")
    p.add_argument("--side", default="test", choices=("test", "watched"))
    p.add_argument("--around", type=int, default=2, help="so many sentences of every place")
    p.add_argument("--ranked", default="", help="with --make: what a ranker likes stands there already (--ranks, for the same questions)")
    p.add_argument("--wide", type=int, default=6, help="so many further places at most (--see wide)")
    p.add_argument("--out", default="")
    p.add_argument("--read", default="", help="what --make has written")
    p.add_argument("--shots", default="", help="where the worked examples go (runs/scout-shots.json)")
    p.add_argument("--folders", action="store_true", help="with --shots: the worked examples with their whole folders")
    p.add_argument("--with-shots", default="", help="with --read: these worked examples stand in front of every question")
    p.add_argument("--short", action="store_true", help="the task stands in front of the texts and only the question behind them (as in study.py --short, big_memory.py --shots short)")
    p.add_argument("--think", action="store_true", help="with --read --with-shots: it writes down the steps first")
    p.add_argument("--nods", action="store_true", help="with --read: it also says how likely it finds each of SmolLM2's answers, in the same look")
    p.add_argument("--ranks", default="", help="what --make has written: a practised ranker chooses, too")
    p.add_argument("--cpu", action="store_true", help="with --ranks")
    p.add_argument("--model", default="../qwen7b/four-bit")
    p.add_argument("--practised", default="", help="with --read: what it has practised on this Mac (study.py --mlx)")
    p.add_argument("--name", default="7B")
    p.add_argument("--see", default="finds", help=", ".join(SEES) + " (several with semicolons; nothing: by itself, then its examples have no texts either)")
    p.add_argument("--most", type=int, default=24)
    p.add_argument("--every", type=int, default=1, help="only every so manyth question (the files then bear this number)")
    p.add_argument("--decide", default="", help="folders in which --read --nods has been through all questions, with commas: who should be believed?")
    p.add_argument("--tell", default="", help="folders of --make, with commas")
    args = p.parse_args()
    shots(args) if args.shots else make(args) if args.make else ranks(args) if args.ranks else read(args) if args.read else decide(args) if args.decide else tell(args)


if __name__ == "__main__":
    main()
