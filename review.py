"""The silent research team: small models read real sources, another one answers from their memories and names the source.

A folder holds sources.json [{"n", "title", "authors", "year", "journal", "doi", "text"}] and questions.json [{"q", "a": accepted
answers, "sources": the sources that say it}] (data/practice/make.py writes both). Every source is cut into passages of at most
--chars characters, each behind the source's title. The models of --team take turns: source 1 goes to the first, 2 to the second,
and so on; each passage is read once, before any question is known. Qwen then answers every question from
  memories   the readers' memories of the passages (memory.py), kept apart
  texts      the passages themselves, read by Qwen, kept apart: the ceiling
  notes      a note about each passage, written by its reader (real.py's prompt), kept apart
  ... at once   all of them one after another in one context (texts: the whole sources)
  nothing    no source
  keywords   (with texts) the passage that shares the rarest words with the question, read as text: a router without a model
With --late the readers of the team read every source in one go, and only their memory of it is cut into the passages (late.py), each with the title's
share in front. The passages of the texts are cut before Qwen reads them, as ever.
Questions may carry "among": the numbers of the sources they are asked of, for several reviews in one folder (data/covid/make.py).
A folder may also hold table.json {"columns": [{"name", "q"}], "gold": per source and column accepted answers, or null}: the review's
table, where every source is asked the same questions behind its own text or memory only.
Kept apart: Qwen stands behind one passage at a time and answers from each; the answer it gives is the one from the passage
that makes question and answer together most likely (vote.choose; long answers are not held against it: --letters), and that passage's source is the
source it names.

    python3 -I data/practice/make.py
    python3 -I review.py --out runs/review-practice --folder data/practice --memory S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gaps import digits, passages
from late import cut_memory
from real import NOTE_PROMPT, NOTHING, grade, norm
from vote import PROMPTS, Reader, choose, levels, memories, patch, write


def strips(values, recall, reader, rows=6, most=150):
    """A picture of each memory for the page: its values in the middle layer along their `rows` strongest directions, as digits 0 to 9,
    one column per position (or the mean of a few)."""
    import torch
    head = reader.heads[(PROMPTS["one"][0],)].kv.shape[4]
    each = [v[:, head:n].transpose(0, 1).flatten(1).float().cpu() for v, n in values]
    x = torch.cat(each)
    mean, axes = x.mean(0), torch.linalg.svd(x - x.mean(0), full_matrices=False).Vh[:rows]
    out = []
    for v in each:
        y = (v - mean) @ axes.T
        k = -(-len(y) // most)
        out.append(torch.stack([y[i:i + k].mean(0) for i in range(0, len(y), k)]).T)
    every = torch.cat(out, 1)
    low, high = every.quantile(0.03, 1), every.quantile(0.97, 1)
    return [["".join(str(int(9 * min(1, max(0, (z - a) / (b - a))))) for z in row.tolist()) for row, a, b in zip(y, low.tolist(), high.tolist())] for y in out]


def score(said, gold):
    """real.py's grading, with number words and digits as the same."""
    right, f1, em = grade(digits(said), [digits(a) for a in gold])
    return bool(right), round(f1, 3), bool(em)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reader", default="Q", help="who answers (hub.py's letters)")
    p.add_argument("--out", required=True)
    p.add_argument("--folder", required=True)
    p.add_argument("--team", default="SL", help="who reads: source 1 the first, source 2 the second, and so on in turn")
    p.add_argument("--score-only", action="store_true", help="grade and choose again from the answers of a finished run in --out")
    p.add_argument("--memory", default="", help="sender:Q:maps file, comma-separated, for every reader of the team")
    p.add_argument("--level", default="", help="S=-9.4,L=-28.5: see vote.choose")
    p.add_argument("--letters", type=int, default=10, help="see vote.choose (0: as in every run before 23 December 2026, 06:20, the frozen one too)")
    p.add_argument("--both", action="store_true", help="one more route: every reader of --memory reads every passage, and Qwen answers behind all their memories of "
                   "one passage at once, their votes added up at every letter")
    p.add_argument("--prompt", default="three")
    p.add_argument("--chars", type=int, default=800, help="longest passage")
    p.add_argument("--late", action="store_true", help="the team reads whole sources; their memories are cut into passages afterwards")
    p.add_argument("--note-tokens", type=int, default=120)
    p.add_argument("--routes", default="texts,memories,notes,texts at once,memories at once,notes at once,nothing")
    p.add_argument("--batch", type=int, default=2, help="questions at a time")
    p.add_argument("--max-bytes", type=int, default=80)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.score_only:
        out, old = Path(args.out), json.loads((Path(args.out) / "config.json").read_text())
        questions = json.load(open(Path(old["folder"]) / "questions.json"))
        rows = [json.loads(line) for line in open(out / "answers.jsonl")]
        for r in rows:
            r["right"], r["f1"], r["em"] = score(r["said"], questions[r["i"]]["a"])
        times = json.loads((out / "results.json").read_text())["milliseconds per passage, median"]
        texts = {(s["n"], j): f"{s['title']}: {t}" for s in json.load(open(Path(old["folder"]) / "sources.json")) for j, t in enumerate(passages(s["text"], old["chars"]))}
        return report(rows, questions, times, out, levels(args.level or old["level"]), texts, args.letters)
    import torch
    if args.cpu:
        torch.backends.mps.is_available = lambda: False
        torch.cuda.is_available = lambda: False
    patch()
    out, folder = Path(args.out), Path(args.folder)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    sources, questions = (json.load(open(folder / f"{x}.json")) for x in ("sources", "questions"))
    reader = Reader(args.reader, torch.float32, args.prompt)
    recall = {name.split(" from ")[1][0]: m for name, m in memories(args.memory, {args.reader: reader}).items()}   # sender: its memories
    assert set(args.team) <= set(recall), "maps are missing for a reader of the team"
    sync = torch.mps.synchronize if reader.R.device.type == "mps" else (lambda: None)
    empty = torch.mps.empty_cache if reader.R.device.type == "mps" else (lambda: None)

    parts = [{"n": s["n"], "part": j, "who": args.team[i % len(args.team)], "text": f"{s['title']}: {t}"}
             for i, s in enumerate(sources) for j, t in enumerate(passages(s["text"], args.chars))]
    print(f"{len(sources)} sources in {len(parts)} passages ({', '.join(str(len(x['text'])) for x in parts)} characters), {len(questions)} questions", flush=True)

    @torch.no_grad()
    def note(S, text):
        enc = S.tok.apply_chat_template([{"role": "user", "content": NOTE_PROMPT.format(text=text)}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to(S.device)
        got = S.model.generate(input_ids=ids, attention_mask=enc["attention_mask"].to(S.device), max_new_tokens=args.note_tokens, do_sample=False, pad_token_id=S.tok.eos_token_id)
        return " ".join(S.tok.decode(got[0, ids.shape[1]:], skip_special_tokens=True).split())

    def timed(f):
        sync()
        t = time.perf_counter()
        r = f()
        sync()
        return r, 1000 * (time.perf_counter() - t)

    by_n = {s["n"]: s for s in sources}

    def cut_source(m, n):
        """m reads source n as a whole; its passages' shares of the memory are what m knows of them."""
        cut_memory(m, passages(by_n[n]["text"], args.chars), [x["text"] for x in parts if x["n"] == n], by_n[n]["title"] + ":")

    # reading: each passage once, before any question
    ms = {"memories": [], "texts": [], "notes": []}
    kept = out / "notes.json"
    notes = json.loads(kept.read_text()) if kept.exists() else {}
    routes = args.routes.split(",")
    for x in parts:   # one after another, to time each; then again together on one shelf
        m = recall[x["who"]]
        if args.late:   # per source, then: reading it, and cutting and handing over all of its passages
            if x["part"] == 0:
                whole = f"{by_n[x['n']]['title']}: {by_n[x['n']]['text']}"
                states, a = timed(lambda: m.states(whole))

                def hand_over():
                    m.known[(whole, 0)] = m.translate(states)
                    cut_source(m, x["n"])
                    return m.read([[y["text"]] for y in parts if y["n"] == x["n"]], PROMPTS["one"][0])
                ms["memories"].append((a, timed(hand_over)[1]))
                m.known.clear()
            if "texts" in routes:
                ms["texts"].append(timed(lambda: reader.read([x["text"]]))[1])
            continue
        states, a = timed(lambda: m.states(x["text"]))

        def hand_over():
            m.known[(x["text"], 0)] = m.translate(states)
            return m.read([[x["text"]]], PROMPTS["one"][0])
        ms["memories"].append((a, timed(hand_over)[1]))
        m.known.clear()
        ms["texts"].append(timed(lambda: reader.read([x["text"]]))[1])
        if "notes" in routes or "notes at once" in routes:
            key = f"{x['who']} {x['n']}.{x['part']}"
            if key not in notes:
                notes[key] = timed(lambda: note(m.S, x["text"]))
            x["note"] = notes[key][0]
            ms["notes"].append(notes[key][1])
    kept.write_text(json.dumps(notes, indent=1, ensure_ascii=False))
    def tens(f, xs):
        """f over ten at a time: sixty texts in one go are too much for the GPU."""
        got = []
        for k in range(0, len(xs), 10):
            got += f(xs[k:k + 10])
            for m in recall.values():
                m.known.clear()
            empty()
        return got

    def recall_some(m, some):
        for n in dict.fromkeys(parts[i]["n"] for i in some) if args.late else ():
            cut_source(m, n)
        return m.read([[parts[i]["text"]] for i in some], PROMPTS["one"][0])
    recalled = lambda m, at: tens(lambda some: recall_some(m, some), at)
    pages = {"memories": [None] * len(parts)}
    for s, m in recall.items():
        at = [i for i, x in enumerate(parts) if x["who"] == s]
        for i, place in zip(at, recalled(m, at)):
            pages["memories"][i] = place
    pages |= {route: tens(reader.read, [x[kind] for x in parts]) for route, kind in (("texts", "text"), ("notes", "note")) if route in routes}
    pages = {k: pages[k] for k in ("texts", "memories", "notes") if k in pages and k in routes}
    level = levels(args.level)
    every = {s: recalled(m, range(len(parts))) for s, m in recall.items()} if args.both else {}
    if "memories" in pages:
        (out / "strips.json").write_text(json.dumps(strips([(p_.shelf.kv[12, 1, p_.row], p_.shelf.lens[p_.row]) for p_ in pages["memories"]], recall, reader)))
    among = lambda q: tuple(q.get("among") or [s["n"] for s in sources])

    def at_once(ns):
        """The contexts with everything from these sources in them."""
        some = [x for x in parts if x["n"] in ns]
        got = {k: f() for k, f in {
            "texts at once": lambda: reader.read(["\n".join(f"{s['title']}: {s['text']}" for s in sources if s["n"] in ns)])[0],
            "memories at once": lambda: recall[some[0]["who"]].read([[x["text"] for x in some]], PROMPTS["one"][0], [[recall[x["who"]] for x in some]])[0],
            "notes at once": lambda: reader.read(["\n".join(x["note"] for x in some)])[0]}.items() if k in routes}
        for m in recall.values():
            m.known.clear()
        return got
    whole, of = {}, None
    none = {"nothing": reader.read([NOTHING])[0], "no memory": reader.read([NOTHING], [PROMPTS["one"][0]])[0]}
    ctx = {(args.reader, (route, i)): c for route, v in pages.items() for i, c in enumerate(v)} | {(args.reader, k): c for k, c in none.items()}
    ctx |= {(args.reader, (f"all {s}", j)): c for s, v in every.items() for j, c in enumerate(v)}

    # answering
    t0, rows = time.time(), []
    batches = [[]]
    for i, q in enumerate(questions):   # a batch asks of the same sources
        if len(batches[-1]) == args.batch or batches[-1] and among(questions[batches[-1][0]]) != among(q):
            batches.append([])
        batches[-1].append(i)
    for batch in batches:
        jobs, ns = [], among(questions[batch[0]])
        if ns != of:
            whole, of = at_once(ns), ns
            ctx.update({(args.reader, k): c for k, c in whole.items()})
        for i in batch:
            q = questions[i]["q"]
            for route in pages:
                without = (args.reader, "no memory" if route == "memories" else "nothing")
                jobs += [{"i": i, "route": route, "part": j, "q": q, "rule": "solo", "team": [(reader, (args.reader, (route, j)), without)]} for j, x in enumerate(parts) if x["n"] in ns]
            jobs += [{"i": i, "route": "memories together", "part": j, "q": q, "rule": "mean", "team": [(reader, (args.reader, (f"all {s}", j)), (args.reader, "no memory")) for s in every]}
                     for j, x in enumerate(parts) if every and x["n"] in ns]
            jobs += [{"i": i, "route": k, "part": None, "q": q, "rule": "solo", "team": [(reader, (args.reader, k))]} for k in [*whole, *(["nothing"] if "nothing" in routes else [])]]
        write(jobs, ctx, {}, args.max_bytes, 400)
        for j in jobs:
            x = parts[j["part"]] if j["part"] is not None else {}
            right, f1, em = score(j["said"], questions[j["i"]]["a"])
            both = j["route"] == "memories together"
            asked = np.mean([a - level.get(s, 0.0) for a, s in zip(j["asked"], every)]) if both else j["asked"][0]
            rows.append({"i": j["i"], "route": j["route"], "n": x.get("n"), "part": x.get("part"), "who": "+".join(every) if both else x.get("who"), "said": j["said"],
                         "right": right, "f1": f1, "em": em, "asked": round(float(asked), 3), "ll": round(float(np.mean(j["ll"])), 3), "wrote": round(float(np.mean(j["wrote"])), 3)})
        empty()
        print(f"{batch[-1] + 1} questions, {time.time() - t0:.0f} s", flush=True)
    if (folder / "table.json").exists():
        table, cells = json.loads((folder / "table.json").read_text()), []
        for s in sources:   # all of a source's cells at once
            jobs = [{"cell": (route, s["n"], c), "part": j, "q": col["q"], "rule": "solo", "team": [(reader, (args.reader, (route, j)), (args.reader, "no memory" if route == "memories" else "nothing"))]}
                    for route in pages if route != "notes" for c, col in enumerate(table["columns"]) for j, x in enumerate(parts) if x["n"] == s["n"]]
            write(jobs, ctx, {}, args.max_bytes, 400)
            for cell in dict.fromkeys(j["cell"] for j in jobs):
                j = choose([{**j, "who": "", "asked": j["asked"][0], "ll": j["ll"][0]} for j in jobs if j["cell"] == cell], letters=args.letters)
                route, n, c = cell
                gold = table["gold"][n - 1][c]
                cells.append({"route": route, "n": n, "column": table["columns"][c]["name"], "said": j["said"], "ll": round(j["ll"], 3),
                              "right": None if gold is None else score(j["said"], gold)[0]})
            empty()
        (out / "table.json").write_text(json.dumps(cells, indent=1, ensure_ascii=False))
        for route in dict.fromkeys(c["route"] for c in cells):
            print(f"  table from {route}: " + ", ".join(f"{col['name']} {sum(bool(c['right']) for c in cells if c['route'] == route and c['column'] == col['name'])} of "
                                                        f"{sum(c['right'] is not None for c in cells if c['route'] == route and c['column'] == col['name'])}" for col in table["columns"]), flush=True)
    with open(out / "answers.jsonl", "w") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    med = lambda v: float(np.median(v)) if len(v) else None
    times = {"the reader reads it": med([a for a, _ in ms["memories"]]), "handing over the memory": med([b for _, b in ms["memories"]]),
             "Qwen reads the text": med(ms["texts"]), "writing a note": med(ms["notes"])}
    report(rows, questions, times, out, level, {(x["n"], x["part"]): x["text"] for x in parts}, args.letters)


def by_keywords(rows, questions, texts):
    """The rival without any model's judgement: the passage that shares the rarest words with the question, answered from its text."""
    words = {k: set(norm(t).split()) for k, t in texts.items()}
    every = list(words.values())
    rare = lambda w: np.log((len(every) + 1) / (1 + sum(w in x for x in every)))
    out = []
    for i, q in enumerate(questions):
        mine = [r for r in rows if r["route"] == "texts" and r["i"] == i]
        if mine:
            asked = set(norm(q["q"]).split())
            out.append({**max(mine, key=lambda r: sum(rare(w) for w in asked & words[(r["n"], r["part"])])), "route": "keywords", "asked": 0.0, "ll": 0.0})
    return out


def report(rows, questions, times, out, level, texts=None, letters=0):
    res, final = {}, []
    rows = rows + (by_keywords(rows, questions, texts) if texts else [])
    for route in dict.fromkeys(r["route"] for r in rows):
        got = []
        for i, q in enumerate(questions):
            mine = [r for r in rows if r["route"] == route and r["i"] == i]
            r = choose(mine, level if route == "memories" else None, letters) if mine[0]["n"] else mine[0]
            got.append({**r, "q": q["q"], "named": r["n"] in q["sources"] if r["n"] else None})
        final += got
        res[route] = {"right": np.mean([g["right"] for g in got]), "f1": np.mean([g["f1"] for g in got]), "em": np.mean([g["em"] for g in got]), "questions": len(got)}
        if got[0]["n"]:
            res[route]["names the source"] = np.mean([g["named"] for g in got])
            res[route]["some passage gives it"] = np.mean([any(r["right"] and r["n"] in questions[i]["sources"] for r in rows if r["route"] == route and r["i"] == i) for i in range(len(questions))])
        print(f"  {route}: " + ", ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in res[route].items()), flush=True)
    res["milliseconds per passage, median"] = times
    print("  " + json.dumps(times))
    (out / "final.json").write_text(json.dumps(final, indent=1, ensure_ascii=False))
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("done", flush=True)


if __name__ == "__main__":
    main()
