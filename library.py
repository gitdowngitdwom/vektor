"""A library of memories: how many papers can the silent team hold?

One model read every paper, passage by passage, before any question was known. Its memories stand side by side on a shelf. A question goes past all of
them: the reader sees how much better each one explains the question than no memory does, answers behind the three best, and the answer that makes question
and answer together most likely counts (vote.choose); its paper is the one the reader names. Two kinds of shelves:
  data/covid    six reviews of ten papers (abstracts), questions by experts. The shelf grows from the ten papers of a question's own review to all of them.
  data/papers   ten papers in full, cut at their own paragraphs, questions about details; the passage that holds the answer is known.
Ways to an answer (--ways):
  memories   the memories find the passage, the reader answers from the memory
  found      the memories find it, the reader answers from its text
  texts      the reader goes through the texts in the same way, and answers from the text
  quick      as memories, but only among the 30 passages that a small search model (bge) puts first
  bge/30: texts, Qwen3/100: memories, ...   the same with another search method, another number, or the reader going through the texts of those passages
  keywords   the passage that shares the rarest words with the question, read as text
  BM25, MiniLM, bge, Qwen3   the three best passages of a search method, read as text: BM25 (1994) goes by words, the others by vectors: MiniLM (2021),
             bge-small (2023), Qwen3-Embedding-0.6B (2025, larger than the model that reads here)
  ColBERT, ColBERT small   the same with a vector for every piece of the question and of the text (ColBERTv2, 2021, and a small one from 2024)
  thought    with --want, a request learned without a glance (want.py --alone): it goes past the memories of all passages at once, and the three with the best places are read from
  BM25: memories, thought: texts, ...   the three best passages of one method, but read from the memories, or as text
  given: memory, given: text   the right passage given: what is left when nothing has to be found (data/papers)

    python3 -I library.py --out runs/library-small --memory S:Q:runs/soup-book/maps-trained.pt
"""
import argparse, json, re, sys, time, unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gaps import digits, passages
from glance import excerpts
from real import NOTHING, norm, pieces
from review import score
from vote import PROMPTS, Reader, choose, memories, patch, spans, write

SEARCH = {   # search models: where to get them, how they pool a text's pieces, what they want in front of a question
    "MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "mean", ""),
    "bge": ("BAAI/bge-small-en-v1.5", "first", "Represent this sentence for searching relevant passages: "),
    "Qwen3": ("Qwen/Qwen3-Embedding-0.6B", "last", "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"),
    "ColBERT": ("colbert-ir/colbertv2.0", "each", ""), "ColBERT small": ("answerdotai/answerai-colbert-small-v1", "each", ""),
    "practised": ("runs/rival-bge/model", "first", "Represent this sentence for searching relevant passages: ")}   # bge after rival.py: it has learned from the same questions as the thoughts
GROUP = 20   # passages on the GPU at a time


def clear(s):
    """Typographic dashes and quotes as plain ones and no possessive, on both sides of the grading: "‘Nervous’" is "Nervous", "Llama‑4‑Scout's" is "Llama-4-Scout"."""
    s = re.sub(r"[‐‑‒–−]", "-", re.sub(r"[‘’‚“”„′″`]", "'", unicodedata.normalize("NFKC", s)))
    return re.sub(r"(?<=\w)'s\b", "", re.sub(r"[—―…]", " ", s))


def piece_by_piece(name, questions, texts, device, longest=29):
    """ColBERT (https://arxiv.org/abs/2004.12832): a vector for every piece; a text counts as much as the best matches of all the question's pieces together. The question is filled up to 32
    pieces with blanks that look for matches, too; signs do not count in a text. Returns [questions, texts], and the milliseconds it reads per text."""
    import string
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name, dtype=torch.float32).to(device).eval()
    down = load_file(hf_hub_download(name, "model.safetensors"))["linear.weight"].to(device).float()
    ask, tell = tok.convert_tokens_to_ids(["[unused0]", "[unused1]"])
    signs = torch.tensor(sorted({tok(c, add_special_tokens=False)["input_ids"][0] for c in string.punctuation}), device=device)

    def vectors(rows, on, blank):
        w = max(map(len, rows))
        ids, there = torch.tensor([r + [blank] * (w - len(r)) for r in rows], device=device), torch.tensor([[j < n for j in range(w)] for n in on], device=device)
        return torch.nn.functional.normalize(model(input_ids=ids, attention_mask=there.long()).last_hidden_state @ down.T, dim=-1), there & ~torch.isin(ids, signs)
    pieces = lambda x, most: tok(x, add_special_tokens=False, truncation=True, max_length=most)["input_ids"]
    with torch.no_grad():
        rows = [[tok.cls_token_id, ask] + pieces(q, longest) + [tok.sep_token_id] for q in questions]
        wide = max(32, *map(len, rows))
        qs = torch.cat([vectors([r + [tok.mask_token_id] * (32 - len(r)) + [0] * (wide - max(32, len(r))) for r in rows[i:i + 16]], [len(r) for r in rows[i:i + 16]], 0)[0] for i in range(0, len(rows), 16)])
        qs = qs * torch.tensor([[float(j < max(32, len(r))) for j in range(wide)] for r in rows], device=device)[..., None]   # behind the end of a long question there is nothing
        t, out = time.perf_counter(), []
        for i in range(0, len(texts), 16):
            some = [[tok.cls_token_id, tell] + pieces(x, 508) + [tok.sep_token_id] for x in texts[i:i + 16]]
            d, there = vectors(some, [len(r) for r in some], tok.pad_token_id)
            out.append(torch.einsum("qid,tjd->qtij", qs, d).masked_fill(~there[None, :, None], -1.0).amax(3).sum(2).cpu())
    return torch.cat(out, 1).numpy(), 1000 * (time.perf_counter() - t) / len(texts)


def close(which, questions, texts, device, longest=29):
    """How close each text is to each question for a search model [questions, texts], and the milliseconds it reads per text."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    name, pool, before = SEARCH[which]
    if pool == "each":
        return piece_by_piece(name, questions, texts, device, longest)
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


class Counted:
    """The words of many texts as they are written, counted (Okapi BM25): rare ones that a question and a text have in common speak for the text."""

    def __init__(self, texts, k=1.5, b=0.75):
        docs, where = [norm(digits(t)).split() for t in texts], {}
        length = np.array([len(d) for d in docs])
        for i, d in enumerate(docs):
            for w, n in Counter(d).items():
                where.setdefault(w, []).append((i, n))
        self.many, self.where = len(docs), {}
        for w, some in where.items():   # in which texts it stands, and what that is worth
            i, f = np.array(some).T
            self.where[w] = i, np.log(1 + (len(docs) - len(i) + 0.5) / (len(i) + 0.5)) * f * (k + 1) / (f + k * (1 - b + b * length[i] / length.mean()))

    def __call__(self, questions):
        """[questions, texts]"""
        out = np.zeros((len(questions), self.many))
        for i, q in enumerate(questions):
            for w in set(norm(digits(q)).split()) & self.where.keys():
                at, worth = self.where[w]
                out[i, at] += worth
        return out


def bm25(questions, texts, k=1.5, b=0.75):
    """Okapi BM25 over the given texts [questions, texts]."""
    return Counted(texts, k, b)(questions)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--memory", required=True, help="sender:reader:maps file")
    p.add_argument("--folder", default="data/covid/test", help="sources and questions; with \"among\", the numbers of the sources of a question's own review")
    p.add_argument("--chars", type=int, default=800, help="longest passage, where a source is not cut into \"parts\" yet")
    p.add_argument("--sizes", default="10,20,40,60", help="papers on the shelf")
    p.add_argument("--best", type=int, default=3, help="passages the reader answers behind")
    p.add_argument("--letters", type=int, default=10, help="see vote.choose")
    p.add_argument("--ways", default="memories,texts,keywords,found,MiniLM,bge,Qwen3")
    p.add_argument("--quick", type=int, default=30, help="how many passages the search model leaves for \"quick\"")
    p.add_argument("--max-bytes", type=int, default=80)
    p.add_argument("--scans", default="", help="a finished run whose scans of the whole shelf to use again (same reader, maps, texts and questions)")
    p.add_argument("--line", default="", help="a trained line of protocol.py and how many of its tracks (runs/protocol/line.pt:128, or fixed:128 for the untrained one): every memory goes over it first")
    p.add_argument("--words", type=int, default=0, help="with --line: so many more tracks for the word pieces themselves (see protocol.py)")
    p.add_argument("--db", type=float, default=None, help="with --line: noise on it, this many decibels below the signal")
    p.add_argument("--closer", type=int, default=0, help="with --line: what crosses it is only a glance; behind the best passages the reader asks back and gets this many tracks for the places it asks for (glance.py)")
    p.add_argument("--thought", action="store_true", help="with --closer: the reader sends its question as a thought, the sender finds the places")
    p.add_argument("--share", type=float, default=10, help="with --closer: percent of a passage's places that a question may ask for")
    p.add_argument("--want", default="", help="with --closer: a learned request (want.py); runs/own-plain/line.pt:0 as --line: no glance, nothing but the places asked for")
    p.add_argument("--with-words", action="store_true", help="with --closer: the words at the places asked for come along, and the reader writes one answer from both views, letter by letter")
    p.add_argument("--exact", action="store_true", help="with --closer: all 6,144 numbers for the places asked for")
    p.add_argument("--sure", type=float, default=0, help="with --want: every question asks for as many places as it takes to be this sure (percent), not for a fixed share")
    p.add_argument("--heads", default="runs/glance/heads.json:5", help="with --closer: the reader's pointing heads (glance.py --rules), and how many of them")
    p.add_argument("--half", action="store_true", help="the reader in bfloat16 (the bigger one on a Mac)")
    p.add_argument("--first", type=int, default=0, help="only so many questions (a trial)")
    args = p.parse_args()
    import torch
    patch()
    out, folder, key = Path(args.out), Path(args.folder), args.memory.split(":")[1]
    out.mkdir(parents=True, exist_ok=True)
    same = (out / "config.json").exists() and json.loads((out / "config.json").read_text()) == vars(args)   # a run that broke off keeps its scan
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    sources, questions = (json.load(open(folder / f"{x}.json")) for x in ("sources", "questions"))
    everyone = tuple(s["n"] for s in sources)
    reviews = list(dict.fromkeys(tuple(q.get("among") or everyone) for q in questions))
    questions = questions[::max(1, len(questions) // args.first)][:args.first] if args.first else questions
    parts = [{"n": s["n"], "part": j, "text": f"{s['title']}{' (' + t['section'] + ')' if 'section' in t else ''}: {t['text']}"}
             for s in sources for j, t in enumerate(s.get("parts") or [{"text": t} for t in passages(s["text"], args.chars)])]
    n_of, place_of = np.array([x["n"] for x in parts]), {(x["n"], x["part"]): j for j, x in enumerate(parts)}
    sizes, ways = [int(x) for x in args.sizes.split(",") if int(x) <= len(sources)], args.ways.split(",")
    print(f"{len(sources)} papers in {len(parts)} passages, {sum(len(x['text']) for x in parts)} characters, {len(reviews)} reviews, {len(questions)} questions", flush=True)

    reader = Reader(key, torch.bfloat16 if args.half else torch.float32, "three")
    m, = memories(args.memory, {key: reader}).values()
    dev, head = reader.R.device, PROMPTS["one"][0]
    sync = torch.mps.synchronize if dev.type == "mps" else torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    empty = torch.mps.empty_cache if dev.type == "mps" else (lambda: None)

    line = words_ = None
    if args.line:
        from protocol import Line, Words
        from sound import Code
        trained, width = args.line.split(":")
        words_ = Words(m, args.words) if args.words else None
        line = Line(Code(words_.rest if words_ else m, [], Path(f"runs/sound-code-{key}{'-rest' if words_ else ''}.pt")), args.closer or int(width), None if trained == "fixed" else trained)
        width = int(width)
        if args.closer:
            from glance import Closer
            talk = Closer(m, line, args.heads, head, width, args.closer, db=args.db, thought=args.thought, want=args.want)
            talk.exact = args.exact

    def shelve(route, some):
        """Places behind these passages: behind another model's memories of them, or behind the texts."""
        if line and route == "memories":
            with torch.no_grad():
                for j in some:
                    text = parts[j]["text"]
                    got = line.through(line.code.flat((words_.rest if words_ else m).translate(m.states(text))), width, args.db)
                    m.known[(text, 0)] = line.split(got + words_.through(text, args.db) if words_ else got)
        got = m.read([[parts[j]["text"]] for j in some], head) if route == "memories" else reader.read([parts[j]["text"] for j in some])
        m.known.clear()
        return got
    narrow = {w: (m_[1], int(m_[2]), m_[3]) for w in ways if (m_ := re.fullmatch(r"(BM25|MiniLM|bge|Qwen3)/(\d+): (memories|texts)", w))} | ({"quick": ("bge", args.quick, "memories")} if "quick" in ways else {})
    kinds = [r for r in ("memories", "texts") if r in ways or r in {k for _, _, k in narrow.values()} or r == "memories" and "found" in ways]
    none = {"memories": reader.read([NOTHING], [head])[0], "texts": reader.read([NOTHING])[0]}

    # how well does every passage explain every question?
    ids, asked, res = [reader.R.ids(reader.ask.format(q=q["q"])) for q in questions], {}, {"passages": len(parts)}
    for route in kinds:
        kept = Path(args.scans or args.out) / f"asked-{route}.npy"
        if (same or args.scans) and kept.exists() and np.load(kept).shape == (len(questions), len(parts)):
            asked[route] = np.load(kept)
            print(f"{route}: scanned before", flush=True)
            continue
        a, t0, read = np.zeros((len(questions), len(parts))), time.time(), 0.0
        alone = reader.explain([none[route]], ids)[0]
        for k in range(0, len(parts), GROUP):
            some = range(k, min(k + GROUP, len(parts)))
            sync()
            t = time.perf_counter()
            places = shelve(route, some)
            sync()
            read += time.perf_counter() - t
            a[:, k:k + len(places)] = reader.explain(places, ids).T - alone[:, None]
            del places
            empty()
        asked[route] = a
        np.save(out / f"asked-{route}.npy", a)
        res[f"{route}: ms to take in a passage"], res[f"{route}: minutes for all questions"] = 1000 * read / len(parts), (time.time() - t0) / 60
        print(f"{route}: {len(questions)} questions held against {len(parts)} passages in {(time.time() - t0) / 60:.1f} minutes; {1000 * read / len(parts):.0f} ms to take in a passage", flush=True)
    texts, asks = [x["text"] for x in parts], [q["q"] for q in questions]
    near = {}
    for w in SEARCH:
        if w in ways or f"{w}: memories" in ways or w in {x for x, _, _ in narrow.values()}:   # (as text is what they do anyway)
            near[w], took = close(w, asks, texts, dev if dev.type == "cuda" else "cpu")   # no room for them beside the others on the Mac's GPU
            res[f"{w}: ms to read a passage"] = took
            empty()
    if "thought" in ways or "thought: texts" in ways:
        from want import components
        with torch.no_grad():
            flats = [components(line.code, line.code.flat(m.translate(m.states(t)))).half().cpu() for t in texts]
        sync()
        t0 = time.perf_counter()
        near["thought"] = talk.want.search(reader.R, ids, flats)
        res["thought: ms per question for the whole library"] = 1000 * (time.perf_counter() - t0) / len(questions)
        empty()
    np.savez_compressed(out / "scores.npz", **asked, **near, n=n_of)
    words = [set(norm(x).split()) for x in texts]

    # who is on the shelf, and which passages are worth an answer
    plans, need, found_by_words = [], {}, {}

    def words_of(on, idx):
        """BM25 over the passages of these papers."""
        if tuple(on) not in found_by_words:
            found_by_words[tuple(on)] = bm25(asks, [texts[j] for j in idx])
        return found_by_words[tuple(on)]
    for i, q in enumerate(questions):
        at = reviews.index(tuple(q.get("among") or everyone))
        gold = [place_of[(q["sources"][0], j)] for j in q.get("passages", [])]
        for size in sizes:
            on = [n for r in reviews[at:] + reviews[:at] for n in r][:size]   # its own review first
            idx = np.flatnonzero(np.isin(n_of, on))
            top = lambda v, idx=idx, k=args.best: [int(idx[j]) for j in np.argsort(-v[idx], kind="stable")[:k]]
            x = {"i": i, "size": size, "gold": gold}
            for w in ways:
                if w in ("memories", "found", "texts"):
                    x[w] = ("texts" if w == "texts" else "memories", top(asked["texts" if w == "texts" else "memories"][i]))
                elif w in narrow:
                    by, k, route = narrow[w]
                    first = [int(idx[j]) for j in np.argsort(-words_of(on, idx)[i], kind="stable")[:k]] if by == "BM25" else top(near[by][i], idx, k)
                    x[w] = (route, top(asked[route][i], np.array(first)))
                elif w == "keywords":
                    rare = lambda u: np.log((len(idx) + 1) / (1 + sum(u in words[j] for j in idx)))
                    mine = set(norm(q["q"]).split())
                    weight = {u: rare(u) for u in mine}
                    x[w] = ("texts", [int(idx[int(np.argmax([sum(weight[u] for u in mine & words[j]) for j in idx]))])])
                elif w == "BM25":
                    x[w] = ("texts", [int(idx[j]) for j in np.argsort(-words_of(on, idx)[i], kind="stable")[:args.best]])
                elif w in ("thought", "thought: texts") or w.endswith(": memories"):
                    by = w.split(":")[0]
                    x[w] = ("texts" if w.endswith("texts") else "memories", [int(idx[j]) for j in np.argsort(-words_of(on, idx)[i], kind="stable")[:args.best]] if by == "BM25" else top(near[by][i]))
                elif w.startswith("given"):
                    x[w] = ("memories" if "memory" in w else "texts", gold)
                else:
                    x[w] = ("texts", top(near[w][i]))
                need.update({(i, x[w][0], j): None for j in x[w][1]})
            plans.append(x)

    alone = {}

    def explains(route, places, mine):
        """How well single passages explain single questions, for ways that need no scan of the whole shelf: {(question, passage): nats}."""
        if route not in alone:
            alone[route] = reader.explain([none[route]], ids)[0]
        out = {}
        for j, c in places.items():
            some = [i for k, i in mine if k == j]
            for i, v in zip(some, reader.explain([c], [ids[i] for i in some], 8)[0]):
                out[(i, j)] = v - alone[route][i]
        return out

    def answer(todo):
        """Fills need[(question, route, passage)] with what the reader says there."""
        t0 = time.time()
        for route in ("memories", "texts"):
            mine = sorted((j, i) for i, r, j in todo if r == route)
            held = sorted({j for j, _ in mine})
            for k in range(0, len(held), GROUP):
                some = held[k:k + GROUP]
                if line and args.closer and route == "memories":   # every question gets its own memory of a passage; how well that explains it counts from now on
                    ctx, known = {}, {}
                    for j in some:
                        of = [i for k_, i in mine if k_ == j]
                        with torch.no_grad():
                            places = talk(line.code.flat(m.translate(m.states(parts[j]["text"]))), [ids[i] for i in of], args.share / 100, j, args.sure / 100)
                        for i, c in zip(of, places):
                            ctx[(key, (route, (j, i)))] = c
                            known |= explains(route, {j: c}, [(j, i)])
                        if args.with_words:   # the words that stand at these places, as a second view
                            covers = pieces(m.S.tok, parts[j]["text"])[1]
                            for i, c in zip(of, reader.read([excerpts(parts[j]["text"], covers, t) for t in talk.tops], [head] * len(of))):
                                ctx[(key, ("words", (j, i)))] = c
                    m.known.clear()
                    names = lambda j, i: (j, i)
                else:
                    ctx = {(key, (route, j)): c for j, c in zip(some, shelve(route, some))}
                    known = {} if route in asked else explains(route, dict(zip(some, [ctx[(key, (route, j))] for j in some])), mine)
                    names = lambda j, i: j
                views = [route] + (["words"] if args.with_words and line and args.closer and route == "memories" else [])
                jobs = [{"at": (i, route, j), "q": asks[i], "rule": "product" if len(views) > 1 else "solo", "team": [(reader, (key, (v, names(j, i)))) for v in views]} for j, i in mine if some[0] <= j <= some[-1]]
                for s in range(0, len(jobs), 48):
                    write(jobs[s:s + 48], ctx, {}, args.max_bytes, 400)
                for j in jobs:
                    i, _, part = j["at"]
                    right, f1, em = score(clear(j["said"]), [clear(a) for a in questions[i]["a"]])
                    need[j["at"]] = {"n": int(n_of[part]), "part": part, "said": j["said"], "right": right, "f1": f1, "em": em, "ll": round(float(j["ll"][0]), 3), "asked": round(float(known[(i, part)] if (i, part) in known else asked[route][i, part]), 3), "who": ""}
                del ctx
                empty()
            print(f"{len(mine)} answers behind {len(held)} {route}, {time.time() - t0:.0f} s", flush=True)
    answer(list(need))
    pick = lambda x, w: choose([need[(x["i"], x[w][0], j)] for j in x[w][1]], letters=args.letters)
    if "found" in ways:   # the text of the passage that the memories lead to
        more = {(x["i"], "texts", pick(x, "found")["part"]) for x in plans} - set(need)
        need.update(dict.fromkeys(more))
        answer(more)

    rows = []
    for x in plans:
        q = questions[x["i"]]
        for w in ways:
            if not x[w][1]:
                continue
            r = pick(x, w)
            r = need[(x["i"], "texts", r["part"])] if w == "found" else r
            rows.append({"i": x["i"], "size": x["size"], "way": w, **r, "group": q["sources"][0], "named": r["n"] in q["sources"], "among the best": any(int(n_of[j]) in q["sources"] for j in x[w][1]),
                         **({"passage": r["part"] in x["gold"], "passage among the best": bool(set(x[w][1]) & set(x["gold"]))} if x["gold"] else {})})
    for size in sizes:
        by = {w: [r for r in rows if r["way"] == w and r["size"] == size] for w in ways}
        res[size] = {w: {"right": np.mean([r["right"] for r in v]), "names the paper": np.mean([r["named"] for r in v]), "paper among the best": np.mean([r["among the best"] for r in v]),
                         **({a: np.mean([r[b] for r in v]) for a, b in (("finds the passage", "passage"), ("passage among the best", "passage among the best"))} if v and "passage" in v[0] else {}),
                         **({"against memories": [round(100 * z, 1) for z in spans(by, w, "memories")]} if w != "memories" and "memories" in by else {})} for w, v in by.items() if v}
        print(f"{size} papers", flush=True)
        for w, v in res[size].items():
            print(f"  {w}: " + ", ".join(f"{a} {100 * b:.1f}%" if isinstance(b, float) else f"{a} {b}" for a, b in v.items()), flush=True)
    (out / "candidates.jsonl").write_text("".join(json.dumps({"i": i, "route": route, **r}, ensure_ascii=False) + "\n" for (i, route, _), r in need.items()))   # every answer, not only the chosen ones
    (out / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("done", flush=True)


if __name__ == "__main__":
    main()
