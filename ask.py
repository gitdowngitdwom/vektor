"""Ask the ten papers anything: a search model leaves 30 of the 715 passages, SmolLM2 reads those, and Qwen answers from its memories.

Prints Qwen's answer, the paper and section it comes from, what the same Qwen says with the text of that passage in hand, and the passage itself to check.

    python3 gpu_lock.py --front -- python3 -I ask.py "Which graphics card was used for the experiments on Japanese law?" "..."
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from library import SEARCH
from vote import PROMPTS, Reader, choose, memories, patch, write

MAPS = {"Q": "S:Q:runs/soup-book/maps-trained.pt", "R": "S:R:runs/soup-big/maps-trained.pt"}


def vectors(texts, before=""):
    """Qwen3-Embedding's vector of each text, on the processor."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    name = SEARCH["Qwen3"][0]
    if not hasattr(vectors, "model"):
        vectors.tok, vectors.model = AutoTokenizer.from_pretrained(name, padding_side="left"), AutoModel.from_pretrained(name, dtype=torch.float32).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            enc = vectors.tok([before + t for t in texts[i:i + 16]], padding=True, truncation=True, max_length=512, return_tensors="pt")
            out.append(torch.nn.functional.normalize(vectors.model(**enc).last_hidden_state[:, -1], dim=1).numpy())
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("questions", nargs="+")
    p.add_argument("--reader", default="R", choices=["Q", "R"], help="the small or the bigger Qwen")
    p.add_argument("--folder", default="data/papers")
    p.add_argument("--first", type=int, default=30, help="passages the search model leaves")
    args = p.parse_args()
    import torch
    patch()
    folder = here / args.folder
    sources = json.loads((folder / "sources.json").read_text())
    parts = [{"n": s["n"], "title": s["title"], "section": t["section"], "raw": t["text"], "text": f"{s['title']} ({t['section']}): {t['text']}"} for s in sources for t in s["parts"]]
    kept = folder / "vectors.npy"   # of the passages, once
    if not kept.exists() or len(np.load(kept)) != len(parts):
        np.save(kept, vectors([x["text"] for x in parts]))
    near = vectors(args.questions, SEARCH["Qwen3"][2]) @ np.load(kept).T
    reader = Reader(args.reader, torch.bfloat16 if args.reader == "R" else torch.float32, "three")
    m, = memories(MAPS[args.reader], {args.reader: reader}).values()
    head, k = PROMPTS["one"][0], args.reader
    alone = reader.read(["No text is available."], [head])[0]
    for i, q in enumerate(args.questions):
        t0 = time.time()
        some = [int(j) for j in np.argsort(-near[i])[:args.first]]
        places = m.read([[parts[j]["text"]] for j in some], head)
        m.known.clear()
        ids = reader.R.ids(reader.ask.format(q=q))
        asked = (reader.explain(places, [ids], 1) - reader.explain([alone], [ids], 1))[:, 0]
        best = np.argsort(-asked)[:3]
        ctx = {(k, j): places[j] for j in best}
        jobs = write([{"at": int(j), "q": q, "rule": "solo", "team": [(reader, (k, j))]} for j in best], ctx, {}, 80, 400)
        got = choose([{"at": j["at"], "said": j["said"], "ll": float(j["ll"][0]), "asked": float(asked[j["at"]]), "who": ""} for j in jobs], letters=10)
        x, took = parts[some[got["at"]]], time.time() - t0
        text = write([{"q": q, "rule": "solo", "team": [(reader, (k, "text"))]}], {(k, "text"): reader.read([x["text"]])[0]}, {}, 80, 400)[0]["said"]
        print(json.dumps({"question": q, "from memory": got["said"], "paper": x["title"], "section": x["section"], "explains the question": round(got["asked"], 1), "with the text of that passage": text,
                          "passage": x["raw"], "seconds": round(took, 1)}, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
