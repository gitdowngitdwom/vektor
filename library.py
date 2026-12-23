"""A library of memories: how many papers can the silent team hold?

One model read every paper, passage by passage, before any question was known. Its memories stand side by side on a shelf. A question goes past all of
them: the reader sees how much better each one explains the question than no memory does, answers behind the three best, and the answer that makes question
and answer together most likely counts (vote.choose); its paper is the one the reader names. The shelf grows from the ten papers of a question's own
review to all of them (data/covid: six reviews of ten papers, questions by experts). Rivals, who all give the reader the passages as text:
  texts      the same with texts in place of the memories
  keywords   the passage that shares the rarest words with the question
  a search model   (--search) the three passages closest to the question, then as above: MiniLM (2021), bge-small (2023), Qwen3-Embedding-0.6B (2025, larger than
             the model that reads here)
And "found" (memories find, texts answer): the passage the memories lead to is then read as text.

    python3 -I library.py --out runs/library-small --memory S:Q:runs/soup-book/maps-trained.pt
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gaps import passages
from real import NOTHING, norm
from review import score
from vote import PROMPTS, Reader, choose, memories, patch, spans, write

SEARCH = {   # search models: where to get them, how they pool a text's pieces, what they want in front of a question
    "MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "mean", ""),
    "bge": ("BAAI/bge-small-en-v1.5", "first", "Represent this sentence for searching relevant passages: "),
    "Qwen3": ("Qwen/Qwen3-Embedding-0.6B", "last", "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:")}


def close(which, questions, texts, device):
    """How close each text is to each question for a search model [questions, texts], and the milliseconds it reads per text."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    name, pool, before = SEARCH[which]
    tok, model = AutoTokenizer.from_pretrained(name, padding_side="left" if pool == "last" else "right"), AutoModel.from_pretrained(name, dtype=torch.float32).to(device).eval()
    out, took = [], 0.0
    with torch.no_grad():
        for xs in ([before + q for q in questions], texts):
            got, t = [], time.perf_counter()
            for i in range(0, len(xs), 16):
                enc = tok(xs[i:i + 16], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                h, m = model(**enc).last_hidden_state, enc["attention_mask"][..., None].float()
                h = (h * m).sum(1) / m.sum(1) if pool == "mean" else h[:, 0] if pool == "first" else h[:, -1]
                got.append(torch.nn.functional.normalize(h, dim=1).cpu())
            out.append(torch.cat(got))
            took = 1000 * (time.perf_counter() - t) / len(xs)
    return (out[0] @ out[1].T).numpy(), took


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--memory", required=True, help="sender:reader:maps file")
    p.add_argument("--folder", default="data/covid/test", help="sources and questions, each question with the numbers of the sources of its own review (\"among\")")
    p.add_argument("--chars", type=int, default=800, help="longest passage")
    p.add_argument("--sizes", default="10,20,40,60", help="papers on the shelf")
    p.add_argument("--best", type=int, default=3, help="passages the reader answers behind")
    p.add_argument("--letters", type=int, default=10, help="see vote.choose")
    p.add_argument("--max-bytes", type=int, default=80)
    p.add_argument("--search", default="MiniLM,bge,Qwen3", help="search models to compare with")
    p.add_argument("--first", type=int, default=0, help="only so many questions (a trial)")
    args = p.parse_args()
    import torch
    patch()
    out, folder, key = Path(args.out), Path(args.folder), args.memory.split(":")[1]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    sources, questions = (json.load(open(folder / f"{x}.json")) for x in ("sources", "questions"))
    reviews = list(dict.fromkeys(tuple(q["among"]) for q in questions))
    questions = questions[::max(1, len(questions) // args.first)][:args.first] if args.first else questions
    parts = [{"n": s["n"], "part": j, "text": f"{s['title']}: {t}"} for s in sources for j, t in enumerate(passages(s["text"], args.chars))]
    sizes = [int(x) for x in args.sizes.split(",")]
    print(f"{len(sources)} papers in {len(parts)} passages, {len(reviews)} reviews, {len(questions)} questions", flush=True)

    reader = Reader(key, torch.float32, "three")
    m, = memories(args.memory, {key: reader}).values()
    dev, head = reader.R.device, PROMPTS["one"][0]
    sync = torch.mps.synchronize if dev.type == "mps" else torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    empty = torch.mps.empty_cache if dev.type == "mps" else (lambda: None)

    def shelve(f):
        got = []
        for k in range(0, len(parts), 20):   # twenty passages to a shelf
            got += f([x["text"] for x in parts[k:k + 20]])
            m.known.clear()
            empty()
        return got
    pages = {"memories": shelve(lambda ts: m.read([[t] for t in ts], head)), "texts": shelve(reader.read)}
    none = {"memories": reader.read([NOTHING], [head])[0], "texts": reader.read([NOTHING])[0]}
    ctx = {(key, (route, j)): c for route, v in pages.items() for j, c in enumerate(v)} | {(key, ("nothing", route)): c for route, c in none.items()}

    # how well does every passage explain every question?
    asked, took = {}, {}
    for route in pages:
        sync()
        t = time.perf_counter()
        a = np.zeros((len(questions), len(parts)))
        for i, q in enumerate(questions):
            ids = reader.R.ids(reader.ask.format(q=q["q"]))
            got = [r[2] for r in reader.ahead([(c, ids, False, True) for c in [none[route], *pages[route]]])]
            a[i] = np.array(got[1:]) - got[0]
        sync()
        asked[route], took[route] = a, 1000 * (time.perf_counter() - t) / len(questions)
        empty()
        print(f"{route}: {took[route]:.0f} ms to hold one question against all {len(parts)} passages", flush=True)
    near = {w: close(w, [q["q"] for q in questions], [x["text"] for x in parts], dev) for w in args.search.split(",") if w}
    empty()
    print("; ".join(f"{w} reads a passage in {t:.0f} ms" for w, (_, t) in near.items()), flush=True)
    words = [set(norm(x["text"]).split()) for x in parts]

    # who is on the shelf, and which passages are worth an answer
    n_of, plans = np.array([x["n"] for x in parts]), []
    for i, q in enumerate(questions):
        at = reviews.index(tuple(q["among"]))
        for size in sizes:
            on = [n for r in reviews[at:] + reviews[:at] for n in r][:size]   # its own review first
            idx = np.flatnonzero(np.isin(n_of, on))
            rare = lambda w: np.log((len(idx) + 1) / (1 + sum(w in words[j] for j in idx)))
            mine = set(norm(q["q"]).split())
            hits = [sum(rare(w) for w in mine & words[j]) for j in idx]
            top = lambda v: [int(idx[k]) for k in np.argsort(-v[idx], kind="stable")[:args.best]]
            plans.append({"i": i, "size": size, "memories": ("memories", top(asked["memories"][i])), "texts": ("texts", top(asked["texts"][i])),
                          "keywords": ("texts", [int(idx[int(np.argmax(hits))])]),
                          "found": ("texts", top(asked["memories"][i])), **{w: ("texts", top(v[i])) for w, (v, _) in near.items()}})
    ways = ("memories", "texts", "keywords", "found", *near)
    np.savez_compressed(out / "scores.npz", **asked, **{w: v for w, (v, _) in near.items()}, n=n_of)
    need = {}
    for x in plans:
        for w in ways:
            for j in x[w][1]:
                need[(x["i"], x[w][0], j)] = None
    print(f"{len(need)} answers to write", flush=True)
    t0, todo = time.time(), list(need)
    for k in range(0, len(todo), 48):
        jobs = [{"at": at, "q": questions[at[0]]["q"], "rule": "solo", "team": [(reader, (key, (at[1], at[2])))]} for at in todo[k:k + 48]]
        write(jobs, ctx, {}, args.max_bytes, 400)
        for j in jobs:
            i, route, part = j["at"]
            right, f1, em = score(j["said"], questions[i]["a"])
            need[j["at"]] = {"n": int(n_of[part]), "part": part, "said": j["said"], "right": right, "f1": f1, "em": em, "ll": round(float(j["ll"][0]), 3), "asked": round(float(asked[route][i, part]), 3), "who": ""}
        empty()
        if k // 48 % 10 == 9:
            print(f"{k + 48} answers, {time.time() - t0:.0f} s", flush=True)

    rows, res = [], {"ms to hold a question against every passage": took, "passages": len(parts)}
    for x in plans:
        q = questions[x["i"]]
        for w in ways:
            kind = "memories" if w == "found" else x[w][0]
            r = choose([need[(x["i"], kind, j)] for j in x[w][1]], letters=args.letters)
            r = need[(x["i"], "texts", r["part"])] if w == "found" else r
            rows.append({"i": x["i"], "size": x["size"], "way": w, **r, "group": q["sources"][0], "named": r["n"] in q["sources"], "among the best": any(int(n_of[j]) in q["sources"] for j in x[w][1])})
    for size in sizes:
        by = {w: [r for r in rows if r["way"] == w and r["size"] == size] for w in ways}
        res[size] = {w: {"right": np.mean([r["right"] for r in v]), "names the paper": np.mean([r["named"] for r in v]), "paper among the best": np.mean([r["among the best"] for r in v]),
                         **({"against memories": [round(100 * z, 1) for z in spans(by, w, "memories")]} if w != "memories" else {})} for w, v in by.items()}
        print(f"{size} papers: " + "; ".join(f"{w} {100 * v['right']:.1f}% right, {100 * v['names the paper']:.1f}% named" + (f" {v['against memories']}" if "against memories" in v else "") for w, v in res[size].items()), flush=True)
    (out / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("done", flush=True)


if __name__ == "__main__":
    main()
