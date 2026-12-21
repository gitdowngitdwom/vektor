"""Prototype: SmolLM2 reads Qwen's working memory of a card through closed-form ridge maps (CPU, fp32).
argv: vektor dir, out dir, n fit cards, n test cards, rel list (comma), n validation cards"""
import sys, os, json, random, time
import torch
torch.backends.mps.is_available = lambda: False
torch.cuda.is_available = lambda: False
vdir, out, NFIT, NTEST, RELS, NVAL = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), [float(x) for x in sys.argv[5].split(",")], int(sys.argv[6])
sys.path.insert(0, vdir); os.chdir(vdir)
import torch.nn.functional as F
import pack
from hub import Party
from open_hub import eval_set, make_ex, vocab
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
vals = vocab()
RQ, RS = Party("Q", 0.5, torch.float32), Party("S", 0.5, torch.float32)
nQ, nS = len(RQ.model.model.layers), len(RS.model.model.layers)
dq_of = [round(l * nQ / nS) for l in range(nS)]
CAND = {l: sorted({max(0, min(nQ, dq_of[l] + o)) for o in (-2, -1, 0, 1, 2)}) for l in range(nS)}
DEPTHS = sorted(set(sum(CAND.values(), [])))
KD = RS.model.model.layers[0].self_attn.k_proj.out_features
ST = {"cap": None, "rows": None, "at": None}
def make(l, w):
    def hook(mod, inp, o):
        if ST["cap"] is not None:
            ST["cap"][(l, w)] = o.detach()
        if ST["rows"] is not None:
            o = o.clone()
            for b, kv in enumerate(ST["rows"]):
                if kv is not None:
                    n = kv[l][w].shape[0]
                    o[b, ST["at"]:ST["at"] + n] = kv[l][w].to(o.dtype)
        return o
    return hook
for l, layer in enumerate(RS.model.model.layers):
    layer.self_attn.k_proj.register_forward_hook(make(l, 0))
    layer.self_attn.v_proj.register_forward_hook(make(l, 1))
def offs(R, t):
    return R.tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
def align(card):
    t = " " + card
    oq, osm = offs(RQ, t), offs(RS, t)
    assert len(oq) == len(RQ.ids(t)) and len(osm) == len(RS.ids(t))
    owner = {}
    for j, (s, e) in enumerate(oq):
        for c in range(s, e):
            owner[c] = j
    return [owner[e - 1] for (s, e) in osm]
@torch.no_grad()
def qwen_states(card):
    hs = RQ.model.model(inputs_embeds=RQ.embed(RQ.demo_pre_ids + RQ.ids(" " + card))[None], use_cache=False,
                        output_hidden_states=True).hidden_states
    P = len(RQ.demo_pre_ids)
    return {dq: F.layer_norm(hs[dq][0, P:].float(), (RQ.dim,)) for dq in DEPTHS}
@torch.no_grad()
def s_kv(card):
    ST["cap"] = {}
    RS.model.model(inputs_embeds=RS.embed(RS.demo_pre_ids + RS.ids(" " + card))[None], use_cache=False)
    cap, ST["cap"] = ST["cap"], None
    P = len(RS.demo_pre_ids)
    return [torch.cat([cap[(l, 0)][0, P:], cap[(l, 1)][0, P:]], 1).float() for l in range(nS)]
D = RQ.dim
XtX = {dq: torch.zeros(D, D, dtype=torch.float64) for dq in DEPTHS}
Sx = {dq: torch.zeros(D, dtype=torch.float64) for dq in DEPTHS}
XtY = {(l, dq): torch.zeros(D, 2 * KD, dtype=torch.float64) for l in range(nS) for dq in CAND[l]}
Sy = [torch.zeros(2 * KD, dtype=torch.float64) for _ in range(nS)]
N, t0 = 0, time.time()
rng = random.Random(1)
for i in range(NFIT):
    card = make_ex(rng, vals["train"], 2, 0.0).card
    a = align(card)
    X = {dq: x[a].double() for dq, x in qwen_states(card).items()}
    Y = [y.double() for y in s_kv(card)]
    for dq, x in X.items():
        XtX[dq] += x.T @ x
        Sx[dq] += x.sum(0)
    for l in range(nS):
        Sy[l] += Y[l].sum(0)
        for dq in CAND[l]:
            XtY[(l, dq)] += X[dq].T @ Y[l]
    N += len(a)
    if i in (0, 9) or (i + 1) % 50 == 0:
        print(f"fit card {i + 1}: {N} positions, {time.time() - t0:.0f} s", flush=True)
def fit(rel):
    maps = {}
    for l in range(nS):
        my = Sy[l] / N
        for dq in CAND[l]:
            mx = Sx[dq] / N
            C = XtX[dq] - N * torch.outer(mx, mx)
            Cxy = XtY[(l, dq)] - N * torch.outer(mx, my)
            W = torch.linalg.solve(C + rel * C.trace() / D * torch.eye(D, dtype=torch.float64), Cxy)
            maps[(l, dq)] = (W.float(), (my - mx @ W).float())
    return maps
# validation: R^2 per (layer, depth) on training-word cards outside the fit
vrng = random.Random(2)
val = []
for i in range(NVAL):
    card = make_ex(vrng, vals["train"], 2, 0.0).card
    a = align(card)
    val.append(({dq: x[a] for dq, x in qwen_states(card).items()}, s_kv(card)))
best, report = None, {}
for rel in RELS:
    maps = fit(rel)
    choice, r2s = {}, []
    for l in range(nS):
        scores = {}
        for dq in CAND[l]:
            W, b = maps[(l, dq)]
            sse = sum(((x[dq] @ W + b - y[l]) ** 2).sum().item() for x, y in val)
            sst = sum(((y[l] - Sy[l].float() / N) ** 2).sum().item() for x, y in val)
            scores[dq] = 1 - sse / sst
        choice[l] = max(scores, key=scores.get)
        r2s.append(scores[choice[l]])
    report[rel] = {"mean R2": sum(r2s) / nS, "R2 by layer": [round(r, 3) for r in r2s], "depth": [choice[l] for l in range(nS)]}
    print(f"rel {rel}: held-out R2 of keys+values, mean {sum(r2s) / nS:.3f}; by layer " + " ".join(f"{r:.2f}" for r in r2s), flush=True)
    print(f"   chosen Qwen depth per SmolLM2 layer: {[choice[l] for l in range(nS)]}", flush=True)
    if best is None or report[rel]["mean R2"] > report[best[0]]["mean R2"]:
        best = (rel, maps, choice)
rel, maps, choice = best
print(f"using rel {rel}", flush=True)
cache = {}
def mapped(card):
    if card not in cache:
        a = align(card)
        x = qwen_states(card)
        kv = []
        for l in range(nS):
            W, b = maps[(l, choice[l])]
            y = x[choice[l]][a] @ W + b
            kv.append((y[:, :KD], y[:, KD:]))
        cache[card] = kv
    return cache[card]
owncache = {}
def own(card):
    if card not in owncache:
        y = s_kv(card)
        owncache[card] = [(t[:, :KD], t[:, KD:]) for t in y]
    return owncache[card]
def build_with(src):
    def build(rows):
        ST["rows"] = None
        kvs = [src(key[0].card) for key, _ in rows] if src else None
        ST["rows"], ST["at"] = kvs, len(RS.demo_pre_ids)
        return pack.batch(RS, [(key[0].card, blocks) for key, blocks in rows], None, "card")
    return build
test = eval_set(vals["test"], 300, 2, 10_000)[:NTEST]
sink = open(os.path.join(out, "answers.jsonl"), "w")
res = {"fit cards": NFIT, "fit positions": N, "rel": rel, "report": {str(k): v for k, v in report.items()}}
def other(card):
    i = [e.card for e in test].index(card)
    kv, n = mapped(test[(i + 1) % len(test)].card), len(RS.ids(" " + card))
    fit_len = lambda t: t[:n] if t.shape[0] >= n else torch.cat([t, t[-1:].expand(n - t.shape[0], -1)])
    return [(fit_len(k), fit_len(v)) for k, v in kv]
CONDS = {"text S": None, "own S": own, "stitched": mapped, "other card": other}
want = sys.argv[7].split(",") if len(sys.argv) > 7 else list(CONDS)
for name, src in ((w, CONDS[w]) for w in want):
    with torch.no_grad():
        acc = pack.score(RS, test, build_with(src), name, 0, sink)
    ST["rows"] = None
    res[name] = acc
    print(f"  {name}: original {acc[0]:.3f}, reworded {acc[1]:.3f}  ({time.time() - t0:.0f} s)", flush=True)
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
