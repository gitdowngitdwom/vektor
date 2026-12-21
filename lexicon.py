"""Lexicon: one hub for the vocabularies of Qwen, SmolLM2 and LFM2, from their embedding tables alone.

A piece is the text its id decodes to (pieces that decode to a broken character are left out); the three
tokenizers share about 30,000 of them. Each model's embedding of a piece, normalized (layer norm without
weights), goes through one linear map per model into a hub of D numbers. Nothing runs but linear algebra:
no text, no model forward pass, no gradient. The hub starts at the leading D directions (SVD) of the three
models' normalized embeddings of the shared pieces side by side; then, R times, each model's map is fitted
to the hub (ridge regression) and the hub becomes the mean of the three maps' outputs, each row of unit
length. A fifth of the pieces all three share, drawn at random, stays out of every fit.

Translating a piece from model A to model B: A's piece into the hub, then the nearest of all of B's pieces
in the hub (cosine). Compared with the direct dictionaries: one ridge map for each ordered pair, from A's
normalized embedding to B's embedding (centered), then the nearest of B's pieces in B's own table
(bridge.anchor_map is the Q>S one). Both are scored on the held-out pieces: the fraction translated to
exactly their own piece.

lexicon-a (D 512, R 6; 29,809 pieces shared by all three, 5,961 held out; 20 seconds), held-out pieces translated to
exactly their own piece:
  direct  Q>S 91.7  Q>L 94.8  S>Q 94.7  S>L 93.8  L>Q 93.5  L>S 88.5
  hub     Q>S 98.4  Q>L 97.7  S>Q 98.6  S>L 97.8  L>Q 98.2  L>S 97.5
One map per model into the hub beats every direct map between two of them, and a fourth model would need
one map, not one per partner.

Writes <out>/hub.pt ({"maps": {model: [width, D]}, "d": D, "pieces": {model: vocabulary pieces kept}}) and
<out>/results.json.

    python3 -I lexicon.py --out runs/lexicon-a      (CPU, a few minutes; reads the three models' weights)
"""
import argparse, json, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer

MODELS = {"Q": "Qwen/Qwen2.5-0.5B-Instruct", "S": "HuggingFaceTB/SmolLM2-360M-Instruct", "L": "LiquidAI/LFM2-350M"}


def table(repo):
    """The model's input embedding table (all three tie it to the output), in float32, without loading the model."""
    with safe_open(hf_hub_download(repo, "model.safetensors"), "pt") as f:
        return f.get_tensor("model.embed_tokens.weight").float()


def pieces(tok, n):
    """Piece text -> id, for every id below n whose text is whole (no broken character); the first id wins."""
    out = {}
    for i in range(n):
        s = tok.decode([i])
        if s and "�" not in s and s not in out:
            out[s] = i
    return out


def ridge(A, B, rel):
    G = A.T @ A
    return torch.linalg.solve(G + rel * G.trace() / G.shape[0] * torch.eye(G.shape[0]), A.T @ B)


def nearest_hits(src, table_unit, gold, chunk=2048):
    """How many rows of src (already unit length) have their nearest row of table_unit at gold."""
    hits = 0
    for i in range(0, len(gold), chunk):
        hits += ((src[i:i + chunk] @ table_unit.T).argmax(1) == gold[i:i + chunk]).sum().item()
    return hits


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--dim", type=int, default=512, help="the hub's width D")
    p.add_argument("--rounds", type=int, default=6, help="R: rounds of fitting the maps and averaging the hub")
    p.add_argument("--rel", type=float, default=1e-3, help="ridge strength, relative to the mean eigenvalue")
    p.add_argument("--held", type=float, default=0.2, help="fraction of the pieces all three share held out")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    E = {k: table(r) for k, r in MODELS.items()}
    V = {k: pieces(AutoTokenizer.from_pretrained(r), E[k].shape[0]) for k, r in MODELS.items()}
    X = {k: F.layer_norm(e, (e.shape[1],)) for k, e in E.items()}
    shared = sorted(set(V["Q"]) & set(V["S"]) & set(V["L"]))
    random.Random(args.seed).shuffle(shared)
    cut = int(args.held * len(shared))
    test, train = shared[:cut], shared[cut:]
    held = set(test)
    res = {"pieces": {k: len(v) for k, v in V.items()}, "shared by all three": len(shared), "held out": len(test),
           "hub width": args.dim, "rounds": args.rounds}
    print(f"pieces {res['pieces']}, shared by all three {len(shared)}, held out {len(test)}", flush=True)
    rows = lambda k, ws: [V[k][w] for w in ws]

    # the direct dictionaries, one per ordered pair, on the pieces that pair shares (none of the held-out ones)
    for a in MODELS:
        for b in MODELS:
            if a == b:
                continue
            pair = [w for w in set(V[a]) & set(V[b]) if w not in held]
            mean = E[b][rows(b, pair)].mean(0)
            W = ridge(X[a][rows(a, pair)], E[b][rows(b, pair)] - mean, args.rel)
            unit = F.normalize(E[b] - mean, dim=1)
            hits = nearest_hits(F.normalize(X[a][rows(a, test)] @ W, dim=1), unit, torch.tensor(rows(b, test)))
            res[f"direct {a}>{b}"] = round(100 * hits / len(test), 1)

    # the hub
    Z = torch.cat([X[k][rows(k, train)] for k in MODELS], 1)
    U = torch.linalg.svd(Z - Z.mean(0), full_matrices=False)[0]
    hub = F.normalize(U[:, :args.dim], dim=1)
    for _ in range(args.rounds):
        maps = {k: ridge(X[k][rows(k, train)], hub, args.rel) for k in MODELS}
        hub = F.normalize(sum(X[k][rows(k, train)] @ maps[k] for k in MODELS) / len(MODELS), dim=1)
    inhub = {k: F.normalize(X[k] @ maps[k], dim=1) for k in MODELS}
    for a in MODELS:
        for b in MODELS:
            if a != b:
                hits = nearest_hits(inhub[a][rows(a, test)], inhub[b], torch.tensor(rows(b, test)))
                res[f"hub {a}>{b}"] = round(100 * hits / len(test), 1)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    for kind in ("direct", "hub"):
        print(f"  {kind:6s} " + "  ".join(f"{k.split()[1]} {v:.1f}%" for k, v in res.items() if k.startswith(kind + " ") and ">" in k))
    torch.save({"maps": maps, "d": args.dim, "pieces": {k: len(v) for k, v in V.items()}}, out / "hub.pt")
    (out / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
