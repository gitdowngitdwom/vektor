"""Read long, cut late: does a long text have to be one long memory?

A memory fades with the length of its text (real.py --join). Here the sender reads the long text in one go, as before, but afterwards its memory is
cut into one piece per paragraph ("late"). Every piece was read with everything before it in mind, and the reader looks at one short memory at a
time: it answers behind each piece, and the answer that makes question and answer together most likely counts (vote.choose). Compared with
  whole    the long memory in one piece
  early    every paragraph read on its own, as a search engine would cut them
  given    late or early, the right piece given: what is left when nothing has to be found
and the same for the reader's own reading of the text ("text") in the place of the memory.

    python3 -I late.py --out runs/late-4 --memory S:Q:runs/soup-book/maps-trained.pt --join 4
"""
import argparse, json, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import NOTHING, grade, load, neighbours, pieces, spread
from vote import PROMPTS, Place, Reader, Shelf, choose, memories, patch, spans, write


def rows_of(covers, parts, sep=1):
    """Where each part of a text (parts joined by `sep` characters) stands among its pieces: [(first, end)], a piece belonging where its last letter does.
    covers: the characters of " " + text that each piece covers."""
    out, at = [], 0
    for p in parts:
        mine = [i for i, (_, e) in enumerate(covers) if at <= e - 2 < at + len(p)]
        out.append((mine[0], mine[-1] + 1))
        at += len(p) + sep
    return out


def cut_memory(m, parts, names, front=""):
    """The sender reads the parts as one text, in one go; then each part's share of the memory goes by its name among what m knows (for m.read).
    front: words before the first part (a title) that stay in front of every piece."""
    import torch
    text = " ".join([front] * bool(front) + parts)
    covers = pieces(m.S.tok, text)[1] if m.cuts is None else pieces(m.cuts, text)[1]
    whole = m.remember(text)
    assert len(covers) == whole[0][0].shape[0], "places and pieces do not match"
    at = rows_of(covers, [front] * bool(front) + parts)
    t = at.pop(0)[1] if front else 0
    for name, (a, b) in zip(names, at):
        m.known[(name, 0)] = [(torch.cat([k[:t], k[a:b]]), torch.cat([v[:t], v[a:b]])) for k, v in whole]


def cut_text(reader, place, text, parts):
    """The same for the reader's own reading of the text: each part's keys and values, turned back as if the part stood right behind the reader's head."""
    import torch
    R, H = reader.R, reader.heads[(reader.head,)].kv.shape[4]
    ids, covers = pieces(R.tok, text)
    kv, at = place.shelf.kv[:, :, place.row], rows_of(covers, parts)   # [layers, 2, heads, pieces, size]
    assert place.shelf.lens[place.row] == H + len(ids), "read and cut in different pieces"
    w, d = max(b - a for a, b in at), kv.shape[-1]
    w += -w % 64
    out = kv.new_zeros(*kv.shape[:2], len(at), kv.shape[2], H + w, d)
    out[..., :H, :] = kv[:, :, None, :, :H]
    with torch.no_grad():
        for i, (a, b) in enumerate(at):
            k, v = kv[:, 0, :, H + a:H + b], kv[:, 1, :, H + a:H + b]
            cos, sin = R.model.model.rotary_emb(k, torch.tensor([[a]], device=k.device))
            out[:, 0, i, :, H:H + b - a] = k * cos - torch.cat((-k[..., d // 2:], k[..., :d // 2]), -1) * sin
            out[:, 1, i, :, H:H + b - a] = v
    shelf = Shelf(out, None, [H + b - a for a, b in at])
    return [Place(shelf, i) for i in range(len(at))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--memory", required=True, help="sender:reader:maps file")
    p.add_argument("--join", type=int, default=4, help="paragraphs per text")
    p.add_argument("--test", type=int, default=96, help="texts (real.py's, with the same questions)")
    p.add_argument("--per", type=int, default=5, help="questions per text, at most")
    p.add_argument("--routes", default="memory,memory late,memory early,text,text late,text early")
    p.add_argument("--max-bytes", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    import torch
    patch()
    out, routes = Path(args.out), args.routes.split(",")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    test = spread(load("dev", 3, 1000), args.test, args.per, random.Random(args.seed + 6))
    neighbours(test, args.join, args.seed)
    key = args.memory.split(":")[1]
    reader = Reader(key, torch.float32, "three")
    m, = memories(args.memory, {key: reader}).values()
    empty = torch.mps.empty_cache if reader.R.device.type == "mps" else (lambda: None)
    print(f"{len(test)} texts of {args.join} paragraphs, {sorted(len(e['text']) for e in test)[len(test) // 2]} characters (median), {sum(len(e['qs']) for e in test)} questions", flush=True)
    head = PROMPTS["one"][0]
    none = {"text": reader.read([NOTHING])[0], "memory": reader.read([NOTHING], [head])[0]}
    t0, rows = time.time(), []
    for n, e in enumerate(test):
        ctx, text, parts = {(key, ("nothing", k)): c for k, c in none.items()}, e["text"], e["parts"]
        put = lambda route, places: ctx.update({(key, (route, j)): c for j, c in enumerate(places)}) if route in routes else None
        if any(r.startswith("memory") for r in routes):
            names = [f"\0{j} of {text}" for j in range(len(parts))]
            cut_memory(m, parts, names)
            put("memory", m.read([[text]], head))
            put("memory late", m.read([[x] for x in names], head))
            put("memory early", m.read([[x] for x in parts], head))
            m.known.clear()
        if any(r.startswith("text") for r in routes):
            whole = reader.read([text])
            put("text", whole)
            put("text late", cut_text(reader, whole[0], text, parts))
            put("text early", reader.read(parts))
        jobs = [{"route": route, "part": j, "id": qid, "gold": gold, "q": q, "rule": "solo", "team": [(reader, (key, (route, j)), (key, ("nothing", route.split()[0])))]}
                for qid, q, gold in e["qs"] for _, (route, j) in ctx if route != "nothing"]
        write(jobs, ctx, {}, args.max_bytes, 400)
        for j in jobs:
            right, f1, em = grade(j["said"], j["gold"])
            rows.append({"route": j["route"], "part": j["part"], "at": e["at"], "id": j["id"], "group": e["title"], "said": j["said"], "right": right, "f1": round(f1, 3), "em": em,
                         "asked": round(float(j["asked"][0]), 3), "ll": round(float(j["ll"][0]), 3), "who": ""})
        empty()
        if (n + 1) % 16 == 0 or n + 1 == len(test):
            print(f"{n + 1} texts, {time.time() - t0:.0f} s", flush=True)
            (out / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    report(rows, routes, out)


def report(rows, routes, out):
    """right: the final answer of each way; against the whole text and the whole memory question by question, resampling articles."""
    by, final, res = {}, {}, {}
    for r in rows:
        by.setdefault(r["route"], {}).setdefault(r["id"], []).append(r)
    for route in routes:
        if route in ("memory", "text"):
            final[f"{route}, whole"] = [v[0] for v in by[route].values()]
        else:
            final[f"{route}, picked"] = [choose(v, letters=10) for v in by[route].values()]
            final[f"{route}, given"] = [next(r for r in v if r["part"] == r["at"]) for v in by[route].values()]
    for name, got in final.items():
        res[name] = {"right": np.mean([r["right"] for r in got]), "f1": np.mean([r["f1"] for r in got]), "em": np.mean([r["em"] for r in got]), "questions": len(got)}
        if name.endswith("picked"):
            res[name]["finds the paragraph"] = np.mean([r["part"] == r["at"] for r in got])
        for other in ("memory, whole", "text, whole"):
            if other in final and other != name:
                res[name][f"against {other}"] = [round(100 * x, 1) for x in spans(final, name, other)]
        print(f"  {name}: " + ", ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in res[name].items()), flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("done", flush=True)


if __name__ == "__main__":
    main()
