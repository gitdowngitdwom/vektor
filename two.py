"""Questions that need two sources: what can readers do together when each holds only one of them?

--data hotpot: HotpotQA's dev questions (data/hotpot/dev-two.json, https://hotpotqa.github.io/, CC BY-SA 4.0), each with the two Wikipedia
paragraphs it needs. Comparisons ask about both ("Who was born first, A or B?"); in bridges, one paragraph names what the
other is about ("Where was the author of A born?"). Nobody trains on anything; --split watch is for choosing prompts and
rules, --split test (other questions) for scoring. Beware: a chain question often needs only the paragraph with the answer
(Qwen alone with it: 51.5%, with both: 41.5%), so doing well here does not show that two sources met.
--data people: one source says what each of three people does, the other where each lives; "In which city does the pilot
live?" or "What is the job of the person who lives in Oslo?". Either source alone leaves a guess among three. With --steps 1 the
questions need one source and one step ("In which city does Boris live?"): do the readers still know who has what?

Routes, each answer written byte by byte (vote.py):
  none          the model has no source: what it knew, and which answers are easy to guess
  both          one model reads both paragraphs: what the team should reach
  both, facts   the same, writing one line of facts first, then the answer
  one           one model reads one of the two (either: right with at least one of them, picked by an oracle)
  surest        a router: each reader answers alone from its own paragraph, the most probable answer wins
  notes         each reader writes down what its own paragraph says about the question; one model answers from both notes
  vote          the readers vote on every byte of the answer (--rules, as in vote.py)
  vote, facts   they first vote on every byte of one line of facts, then on the answer: the line is where the two sources meet
  memories      (--memory) one model answers behind another's memories of the two paragraphs, each read on its own (and: facts
                first); "the team's": behind one memory from each reader of --team; "alone": behind only one of the two memories
                (either: right with at least one of them); "picks": behind the one that makes the question most likely; "counted on":
                side by side, but each sender started to count where the other's text ended (memory.py)

  step by step  (--plan) the first model of --team splits the question into two smaller ones with no source at hand, each is
                answered in turn, and the second may use the first one's answer (self-ask, https://arxiv.org/abs/2210.03350).
                "apart": each small question is answered behind the one text or memory that makes it most likely (vote.py's
                rule trust:1:0); without "apart" behind both at once

    python3 -I two.py --out runs/two-prompts --try-prompts plain,chat --team QLS
    python3 -I two.py --out runs/two-ql --split test --team QL
"""
import argparse, json, random, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import NOTHING, grade, norm
from vote import DROP, TURN, Log, Reader, memories, patch, side_by_side, spans, team_memories, write

SHOTS = [
    ("The Eiffel Tower is an iron tower in Paris. It was completed in 1889.\nThe Tokyo Tower is a communications tower in Japan. "
     "It was completed in 1958.", "Which tower was completed first, the Eiffel Tower or the Tokyo Tower?",
     "The Eiffel Tower was completed in 1889. The Tokyo Tower was completed in 1958.", "the Eiffel Tower"),
    ("Pippi Longstocking is a series of children's books by the author Astrid Lindgren.\nAstrid Lindgren was a Swedish writer. She was "
     "born in Vimmerby in 1907.", "Where was the author of Pippi Longstocking born?",
     "Pippi Longstocking is by Astrid Lindgren. Astrid Lindgren was born in Vimmerby.", "Vimmerby"),
    ("Claude Monet was a French painter and a founder of Impressionism.\nAuguste Rodin was a French sculptor, known for The Thinker.",
     "Were Claude Monet and Auguste Rodin both painters?", "Claude Monet was a painter. Auguste Rodin was a sculptor.", "no"),
    ("The Danube is a river that flows through ten countries.\nThe Rhine is a European river. It starts in the Swiss Alps.",
     "Are the Danube and the Rhine both rivers?", "The Danube is a river. The Rhine is a river.", "yes")]
SYSTEM = "You answer questions with a few words, from what the message says."
PLAN = "".join(f"Question: {q}\nStep 1: {a}\nAnswer 1: {b}\nStep 2: {c}\nAnswer 2: {d}\n\n" for q, a, b, c, d in [
    ("Where was the author of Pippi Longstocking born?", "Who is the author of Pippi Longstocking?", "Astrid Lindgren", "Where was Astrid Lindgren born?", "Vimmerby"),
    ("Which instrument does the winner of the chess tournament play?", "Who won the chess tournament?", "Igor", "Which instrument does Igor play?", "the cello"),
    ("What is the hobby of the woman who bought the red house?", "Who bought the red house?", "Mrs. Adler", "What is the hobby of Mrs. Adler?", "sailing"),
    ("When was the company that makes the Falcon bicycle founded?", "Which company makes the Falcon bicycle?", "Norwin", "When was Norwin founded?", "1921")]) + "Question:"


NAMES = "Anna Boris Clara David Elena Frank Greta Hugo Irene Jonas Karin Leon Marta Nils Olga Peter Rosa Simon Tanja Victor Wanda Yusuf Zoe Bruno".split()
JOBS = "nurse pilot baker teacher lawyer farmer painter plumber dentist butcher singer writer driver tailor barber chef judge florist".split()
CITIES = ("Lisbon Oslo Cairo Dublin Vienna Madrid Athens Warsaw Lima Boston Prague Geneva Milan Tokyo Havana Berlin Seoul Munich Denver Zurich "
          "Naples Chicago Hamburg Brussels").split()


def people(n, seed, steps=2):
    """n questions about three people each, asked from the job or from the city (steps=1: from the name, for the city or the job);
    "other": the other two people's values."""
    rng, items = random.Random(seed), []
    for i in range(n):
        who, jobs, cities = rng.sample(NAMES, 3), rng.sample(JOBS, 3), rng.sample(CITIES, 3)
        k, first, second = rng.randrange(3), rng.sample(range(3), 3), rng.sample(range(3), 3)   # each source in an order of its own
        texts = [" ".join(f"{who[j]} is the {jobs[j]}." for j in first), " ".join(f"{who[j]} lives in {cities[j]}." for j in second)]
        q, a, rest = ((f"In which city does the {jobs[k]} live?", cities[k], cities) if i % 2 == 0 else
                      (f"What is the job of the person who lives in {cities[k]}?", jobs[k], jobs))
        if steps == 1:
            q = f"In which city does {who[k]} live?" if i % 2 == 0 else f"What is the job of {who[k]}?"
        items.append({"id": f"people-{seed}-{i}", "type": "bridge", "titles": ["Staff list", "Address book"], "texts": texts, "q": q, "a": a,
                      "other": [v for v in rest if v != a]})
    return items


def layout(style, facts):
    """(what comes before the text, the question up to the first word to write, the same with the facts already written)."""
    line = lambda f: f"Facts: {f}\n" if facts else ""
    first = "Facts:" if facts else "Answer:"
    if style == "plain":
        head = "".join(f"Message: {t}\nQuestion: {q}\n{line(f)}Answer: {a}\n\n" for t, q, f, a in SHOTS) + "Message:"
        ask = "\nQuestion: {q}\n"
    else:
        head = TURN.format("system", SYSTEM) + "".join(TURN.format("user", f"Message: {t}\n\nQuestion: {q}") + TURN.format("assistant", f"{line(f)}Answer: {a}")
                                                       for t, q, f, a in SHOTS) + "<|im_start|>user\nMessage:"
        ask = "\n\nQuestion: {q}<|im_end|>\n<|im_start|>assistant\n"
    return head, ask + first, ask + "Facts: {f}\nAnswer:"


def judge(said, gold):
    """SQuAD's grading; a yes or no must be the first word."""
    right, f1, em = grade(said, [gold])
    if gold.lower() in ("yes", "no"):
        right = norm(said).split()[:1] == [gold.lower()]
    return bool(right), f1, bool(em)


def questions(args):
    """The questions of a run, always the same for the same --data, --split, --seed, --n and --kinds."""
    rng, items, pool = random.Random(args.seed + 11), [], []
    if args.data == "people":
        items = people(args.n or (60 if args.split == "watch" else 200), args.seed + (21 if args.split == "watch" else 22), args.steps)
        args.kinds = "bridge"
    else:
        pool = json.load(open(Path(__file__).resolve().parent / "data" / "hotpot" / "dev-two.json"))
    for kind in ("comparison", "bridge") if pool else ():   # (always both, so that a kind's questions stay the same)
        these = [e for e in pool if e["type"] == kind and len(e["a"].split()) <= 5 and sum(map(len, e["texts"])) <= 1500]
        rng.shuffle(these)
        n = args.n or (50 if args.split == "watch" else 300)
        if kind not in args.kinds.split(","):
            continue
        items += these[:n] if args.split == "watch" else these[200:200 + n]   # the first 200 of each kind are for watching
    for e in items:   # the order of the two says nothing about their roles
        order = rng.sample([0, 1], 2)
        e["texts"] = [f"{e['titles'][i]}: {e['texts'][i]}" for i in order]
        e["kind"] = "yes or no" if e["a"].lower() in ("yes", "no") else e["type"]
    rng.shuffle(items)
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--team", default="QL", help="the two readers (vote.py's letters)")
    p.add_argument("--all", default="", help="more models for the routes with one model, e.g. S")
    p.add_argument("--memory", default="", help="sender:reader:maps file (real.py's), comma-separated: see memories")
    p.add_argument("--rules", default="mean,evidence,effect,trust:0:0.02", help="rules for the answer")
    p.add_argument("--fact-rules", default="effect,trust:0:0.02", help="rules for the line of facts (the answer after it: the same rule)")
    p.add_argument("--style", default="Q=plain,S=plain,L=plain")
    p.add_argument("--split", default="watch", choices=["watch", "test"])
    p.add_argument("--data", default="hotpot", choices=["hotpot", "people"])
    p.add_argument("--steps", type=int, default=2, choices=[1, 2], help="with --data people")
    p.add_argument("--kinds", default="comparison,bridge", help="kinds of questions (on comparisons the small models are at chance even with both texts)")
    p.add_argument("--n", type=int, default=0, help="questions of each kind (0: 50 to watch, 300 to test)")
    p.add_argument("--plan", action="store_true", help="also answer step by step")
    p.add_argument("--try-prompts", default="", help="only one model with both paragraphs, in each of these styles")
    p.add_argument("--batch", type=int, default=6, help="questions at a time")
    p.add_argument("--max-bytes", type=int, default=80)
    p.add_argument("--fact-bytes", type=int, default=160, help="longest line of facts (0: leave out every route that writes one)")
    p.add_argument("--drop", type=float, default=0.01, help="spellings of an answer below this share are dropped (vote.py: 0.001; the lines of facts are long)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    import torch
    if args.cpu:
        torch.backends.mps.is_available = lambda: False
        torch.cuda.is_available = lambda: False
    patch()
    DROP["below"] = args.drop
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out, args)

    items = questions(args)
    keys = list(dict.fromkeys(args.team + args.all + "".join(v.split(":")[1] for v in args.memory.split(",") if v)))
    readers = {k: Reader(k, torch.float32, "one") for k in keys}
    recall = memories(args.memory, readers)
    crew = team_memories(recall, args.team)
    styles = dict(v.split("=") for v in args.style.split(","))
    dev = readers[keys[0]].R.device
    empty = torch.mps.empty_cache if dev.type == "mps" else (lambda: None)
    rows, t0, spent = log.rows, time.time(), Counter()
    print(f"{len(items)} questions ({dict(Counter(e['kind'] for e in items))}), readers {args.team}, also {args.all or 'nobody'}, on {dev}", flush=True)

    def note(route, i, said, **more):
        right, f1, em = judge(said, items[i]["a"])
        if "other" in items[i]:   # right only without the other people's values
            right = right and not any(f" {norm(o)} " in f" {norm(said)} " for o in items[i]["other"])
        row = {"route": route, "group": i, "id": items[i]["id"], "kind": items[i]["kind"], "said": said, "right": right, "f1": round(f1, 3), "em": em, **more}
        log.add(row)

    modes = (False, True) if args.fact_bytes else (False,)   # without and with a line of facts first
    for b in range(log.done + 1, len(items), args.batch):
        part = range(b, min(b + args.batch, len(items)))
        ctx, memo, jobs = {}, {}, []
        trial = args.try_prompts.split(",") if args.try_prompts else None

        def job(route, i, team, style, facts=False, rule="solo", ask=None, **more):
            """team: [(reader key, source)]: 0, 1, "both" or "none"."""
            s = lambda k, src: (k, (style, facts, "none" if src == "none" else (i, src)))
            jobs.append({"route": route, "i": i, "rule": rule, "team": [(readers[k], s(k, src), *([] if rule == "solo" else [s(k, "none")])) for k, src in team],
                         "ask": ask or layout(style, facts)[1].format(q=items[i]["q"]), "style": style,
                         "facts": facts and ask is None, "max": args.fact_bytes if facts and ask is None else args.max_bytes, **more})
        for k in keys:   # all a model needs on one shelf: both layouts, every source, and none
            kinds = [(style, facts, src) for style in trial or [styles[k]] for facts in modes
                     for src in [(i, kind) for i in part for kind in (["both"] if trial or k not in args.team else ["both", 0, 1])] + ["none"]]
            texts = [NOTHING if src == "none" else "\n".join(items[src[0]]["texts"]) if src[1] == "both" else items[src[0]]["texts"][src[1]] for _, _, src in kinds]
            ctx |= {(k, kind): c for kind, c in zip(kinds, readers[k].read(texts, [layout(style, facts)[0] for style, facts, _ in kinds]))}
        for name, m in recall.items():
            x = m.reader.key
            for facts in modes:
                m.reader.head = layout(styles[x], facts)[0]
                ctx |= {(x, (styles[x], facts, (i, f"{name} counted on"))): c for i, c in zip(part, m.read([items[i]["texts"] for i in part], count=True))}
            m.reader.head = layout(styles[x], False)[0]
            for src in (0, 1):   # each memory on its own
                ctx |= {(x, (styles[x], False, (i, f"{name} {src}"))): c for i, c in zip(part, m.read([[items[i]["texts"][src]] for i in part]))}
            for facts in modes:
                m.reader.head = layout(styles[x], facts)[0]
                ctx |= {(x, (styles[x], facts, (i, name))): c for i, c in zip(part, m.read([items[i]["texts"] for i in part]))}
        for name, ms in crew.items():   # reader m has source m, or with turn 1 the other one: the memories stay in the sources' order
            x = ms[0].reader.key
            for facts in modes:
                for turn in (0, 1):
                    behind = ms[0].read([items[i]["texts"] for i in part], layout(styles[x], facts)[0], [[ms[turn], ms[1 - turn]]] * len(part))
                    ctx |= {(x, (styles[x], facts, (i, f"{name} {turn}"))): c for i, c in zip(part, behind)}
        for m in recall.values():
            m.known.clear()
        for x in keys:
            names = [n for n in ctx if n[0] == x]
            ctx |= dict(zip(names, side_by_side([ctx[n] for n in names])))
        for i in part:
            for k in keys:
                for style in trial or [styles[k]]:
                    tag = f" ({style})" if trial else ""
                    job(f"{k} both{tag}", i, [(k, "both")], style)
                    if args.fact_bytes:
                        job(f"{k} both, facts{tag}", i, [(k, "both")], style, True)
                    if not trial:
                        job(f"{k} none", i, [(k, "none")], style)
                        if k in args.team:
                            for src in (0, 1):
                                job(f"{k} one", i, [(k, src)], style, src=src)
                                if args.fact_bytes:
                                    job("note", i, [(k, src)], style, True, src=src, who=k)
            for name, m in recall.items():
                job(name, i, [(m.reader.key, name)], styles[m.reader.key])
                for src in (0, 1):
                    job(f"{name}, alone", i, [(m.reader.key, f"{name} {src}")], styles[m.reader.key], src=src)
                job(f"{name}, counted on", i, [(m.reader.key, f"{name} counted on")], styles[m.reader.key])
                if args.fact_bytes:
                    job(f"{name}, counted on, facts", i, [(m.reader.key, f"{name} counted on")], styles[m.reader.key], True, pair=[(m.reader.key, f"{name} counted on")])
                job(name.replace(" from ", " picks from "), i, [(m.reader.key, f"{name} {src}") for src in (0, 1)], styles[m.reader.key], rule="trust:1:0")
                if args.fact_bytes:
                    job(f"{name}, facts", i, [(m.reader.key, name)], styles[m.reader.key], True, pair=[(m.reader.key, name)])
            for name, ms in crew.items():
                x = ms[0].reader.key
                for turn in (0, 1):
                    job(name, i, [(x, f"{name} {turn}")], styles[x], turn=turn)
                    if args.fact_bytes:
                        job(f"{name}, facts", i, [(x, f"{name} {turn}")], styles[x], True, pair=[(x, f"{name} {turn}")], turn=turn)
            if not trial:
                assert len({styles[k] for k in args.team}) == 1, "readers who vote need the same prompt style"
                for turn in (0, 1) if args.team[0] != args.team[1] else (0,):
                    team = [(args.team[0], turn), (args.team[1], 1 - turn)]
                    for rule in args.rules.split(","):
                        job(f"vote {rule}", i, team, styles[args.team[0]], rule=rule, turn=turn)
                    for rule in args.fact_rules.split(",") if args.fact_bytes else []:
                        job(f"vote {rule}, facts", i, team, styles[args.team[0]], True, rule, turn=turn, pair=team)
        t = time.time()
        first = write(jobs, ctx, memo, args.max_bytes, keep=300)
        spent["first"] += time.time() - t
        # second round: the answers that follow a line of facts, and the answers from two notes
        t, jobs, notes = time.time(), [], {}
        for j in first:
            i, style = j["i"], j["style"]
            if not j["facts"]:
                note(j["route"], i, j["said"], **{a: j[a] for a in ("src", "turn") if a in j}, ll=[round(v, 2) for v in j["ll"]])
            elif j["route"] == "note":
                notes[(i, j["who"], j["src"])] = j["said"]
            else:
                ask = layout(style, True)[2].format(q=items[i]["q"], f=j["said"])
                team = j.get("pair") or [(j["team"][0][0].key, "both")]
                job(j["route"], i, team, style, True, j["rule"], ask, line=j["said"], **({"turn": j["turn"]} if "turn" in j else {}))
        if not trial and args.fact_bytes:
            pairs = {(i, turn): (notes[(i, args.team[turn], 0)], notes[(i, args.team[1 - turn], 1)])
                     for i in part for turn in ((0, 1) if args.team[0] != args.team[1] else (0,))}
            for k in dict.fromkeys(args.team):
                behind = readers[k].read(["\n".join(p) for p in pairs.values()], [layout(styles[k], False)[0]] * len(pairs))
                for ((i, turn), (a, z)), c in zip(pairs.items(), behind):
                    ctx[(k, (styles[k], False, (i, f"notes {turn}")))] = c
                    job(f"notes, {k} answers", i, [(k, f"notes {turn}")], styles[k], turn=turn, line=f"{a} | {z}")
        for j in write(jobs, ctx, memo, args.max_bytes, keep=300):
            note(j["route"], j["i"], j["said"], **{a: j[a] for a in ("turn", "line") if a in j})
        spent["second"], t = spent["second"] + time.time() - t, time.time()
        if args.plan and not trial:
            x, style = args.team[0], styles[args.team[0]]
            c = lambda i, src: (x, (style, False, src if src == "none" else (i, src)))
            ways = {f"{x} both": ["both"], f"{x}, texts apart": [0, 1]}   # behind what a small question is answered
            for name, m in recall.items():
                if m.reader.key == x:
                    ways |= {name: [name], f"{name}, apart": [f"{name} 0", f"{name} 1"]}
            ctx |= {(x, ("plan", i)): p for i, p in zip(part, readers[x].read([items[i]["q"] for i in part], [PLAN] * len(part)))}
            ask = lambda q: layout(style, False)[1].format(q=q)
            sure = {}   # how probable the last answers were, for each way
            def said(todo, **more):
                done = write([{"rule": rule, "team": team, "ask": a, **more} for rule, team, a in todo], ctx, memo, args.max_bytes, keep=300)
                sure["ll"] = [round(max(j["ll"]), 3) for j in done]
                return [j["said"] for j in done]
            # does the question need both? How much better than no source each source alone and both together explain it (nats)
            sets = {w: [*v, *ways[u]] for (w, v), u in zip(list(ways.items())[::2], list(ways)[1::2])}
            want = [(i, s) for i in part for s in dict.fromkeys(["none", *sum(sets.values(), [])])]
            tell = dict(zip(want, (g[2] for g in readers[x].ahead([(ctx[c(*w)], readers[x].R.ids(ask(items[w[0]]["q"])), False, True) for w in want]))))
            tells = {(i, w): [round(tell[(i, s)] - tell[(i, "none")], 2) for s in v] for i in part for w, v in sets.items()}
            answer = lambda qs: said([("trust:1:0" if len(ways[w]) > 1 else "solo", [(readers[x], c(i, s), *([c(i, "none")] if len(ways[w]) > 1 else [])) for s in ways[w]], ask(q))
                                      for (i, w), q in qs.items()])
            one = dict(zip(part, said([("solo", [(readers[x], (x, ("plan", i)))], "\nStep 1:") for i in part])))
            cases = [(i, w) for i in part for w in ways]
            first = dict(zip(cases, answer({(i, w): one[i] for i, w in cases})))
            two_ = dict(zip(cases, said([("solo", [(readers[x], (x, ("plan", i)))], f"\nStep 1: {one[i]}\nAnswer 1: {first[(i, w)]}\nStep 2:") for i, w in cases])))
            last = answer({k: two_[k] for k in cases})
            for (i, w), a, ll in zip(cases, last, sure["ll"]):
                both = w if w in sets else list(ways)[list(ways).index(w) - 1]
                note(f"{w}, step by step", i, a, line=f"{one[i]} {first[(i, w)]} | {two_[(i, w)]}", ll=ll, asked=tells[(i, both)])
        spent["steps"] += time.time() - t
        del ctx, memo, jobs, first
        empty()
        log.save()
        if (b // args.batch) % 5 == 4 or part[-1] + 1 == len(items):
            print(f"{part[-1] + 1} questions, {time.time() - t0:.0f} s: " + ", ".join(f"{r} {np.mean([v['right'] for v in vs]):.3f}" for r, vs in rows.items()), flush=True)

    if not args.try_prompts and "surest" not in rows:   # routers and oracles from the answers with one paragraph
        alone = {(r["group"], k, r["src"]): r for k in dict.fromkeys(args.team) for r in rows[f"{k} one"]}
        for name in recall:
            for i in range(len(items)):
                note(f"{name}, either", i, max((r for r in rows[f"{name}, alone"] if r["group"] == i), key=lambda r: r["right"])["said"])
        for i in range(len(items)):
            for turn in (0, 1) if args.team[0] != args.team[1] else (0,):
                pair = [alone[(i, args.team[turn], 0)], alone[(i, args.team[1 - turn], 1)]]
                note("surest", i, max(pair, key=lambda r: r["ll"][0])["said"], turn=turn)
                note("either (oracle)", i, max(pair, key=lambda r: r["right"])["said"], turn=turn)
    res = {}
    for route, vs in rows.items():
        r, lo, hi = spans(rows, route)
        res[route] = {"right": r, "right 95%": [round(lo, 3), round(hi, 3)], "f1": np.mean([v["f1"] for v in vs]), "em": np.mean([v["em"] for v in vs]), "answers": len(vs)}
        for kind in ("comparison", "yes or no", "bridge") if "," in args.kinds else ():
            res[route][kind] = np.mean([v["right"] for v in vs if v["kind"] == kind])
        for other in (f"{args.team[0]} both", "surest", f"notes, {args.team[0]} answers"):
            if (route.startswith("vote") or "memories" in route) and other in rows:
                res[route][f"minus {other}"] = [round(100 * v, 1) for v in spans(rows, route, other)]
        print(f"  {route}: " + ", ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in res[route].items()), flush=True)
    res["seconds"], res["done"] = dict(spent), True
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("done", flush=True)


if __name__ == "__main__":
    main()
