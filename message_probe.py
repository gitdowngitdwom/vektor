"""Do the message vectors still say whose each value is?

owner_probe.py found that Qwen's state at a value says whose value it is, as "the person mentioned
first" or "second": a bilinear probe picks the owner 99% of the time at layer 16. This runs the same
probe on what a run's translator makes of those states, the vectors the receiver actually gets.
Each value's vector is matched against the vectors of the two names where the card first mentions
them ("in card"), or against those of the next card's names in the same order ("other card"). Same
cards and facts as owner_probe.py. Only for translators without attention (--depth 0), which turn
each state into its vector on its own.

    python3 message_probe.py runs/v11a-nomix-align runs/v13a-names-values
"""
import json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from cards import FACT, PREFIX, make_card
from run import load_frozen, pick_device
from translator import TokenTranslator

KINDS = ["in card", "other card"]
device = pick_device()
tok, model = load_frozen("Qwen/Qwen2.5-0.5B-Instruct", torch.bfloat16, device)
n_layers = model.config.num_hidden_layers

translators = {}
for run in [Path(a) for a in sys.argv[1:]]:
    cfg = json.loads((run / "config.json").read_text())
    ckpt = torch.load(run / "translator.pt", map_location="cpu")
    if ckpt["config"].get("depth") != 0:
        sys.exit(f"{run}: this translator has attention (--depth {ckpt['config'].get('depth')}); the probe needs --depth 0")
    t = TokenTranslator(**{k: v for k, v in ckpt["config"].items() if k != "kind"}).eval()
    t.load_state_dict(ckpt["state"])
    translators[run.name] = (min(round(cfg["src_depth"] * n_layers), n_layers - 1), t)  # as run.Sender picks it
LAYERS = sorted({layer for layer, _ in translators.values()})


def facts_of(card):
    """Each later fact's owner and its value's last piece; where each name is first mentioned."""
    off = tok(PREFIX + card, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    last_tok = lambda end: max(i for i, (s, e) in enumerate(off) if s < end)
    a, first, facts = len(PREFIX), {}, []
    for m in FACT.finditer(card):
        name = m.group("name")
        if name not in first:
            first[name] = last_tok(a + m.end("name"))
            continue
        facts.append((name, last_tok(a + m.end("value"))))
    return facts, first


@torch.no_grad()
def collect(n, seed):
    """Qwen's states in float32 on the CPU: per fact at its value, per card at both names' first mention."""
    rng = random.Random(seed)
    cards = [make_card(rng, 2)[0] for _ in range(n)]
    value, firsts = {L: [] for L in LAYERS}, {L: [] for L in LAYERS}
    owner, card_of = [], []
    for i in range(0, n, 32):
        batch = cards[i:i + 32]
        enc = tok([PREFIX + c for c in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        rows, vpos, fpos = [], [], []
        for b, card in enumerate(batch):
            facts, first = facts_of(card)
            names = list(first)                      # in order of first mention
            fpos.append([first[nm] for nm in names])
            for nm, v in facts:
                rows.append(b); vpos.append(v)
                owner.append(names.index(nm)); card_of.append(i + b)
        r, v = torch.tensor(rows, device=device), torch.tensor(vpos, device=device)
        fb = torch.arange(len(batch), device=device)[:, None].expand(-1, 2)
        fp = torch.tensor(fpos, device=device)
        for L in LAYERS:
            value[L].append(hs[L][r, v].float().cpu())
            firsts[L].append(hs[L][fb, fp].float().cpu())
    cat = lambda d: {L: torch.cat(x) for L, x in d.items()}
    return dict(value=cat(value), firsts=cat(firsts), owner=torch.tensor(owner), card=torch.tensor(card_of))


@torch.no_grad()
def translate(t, x):
    """The message vector the translator makes of each state on its own."""
    flat = x.reshape(-1, 1, x.shape[-1])
    out, _ = t(flat, torch.ones(flat.shape[:2], dtype=torch.long))
    return out.reshape(*x.shape[:-1], -1)


def people(d, firsts, kind):
    """(owner, other) for every fact."""
    o, c = d["owner"], d["card"]
    if kind == "other card":
        c = (c + 1) % len(firsts)
    return firsts[c, o], firsts[c, 1 - o]


def fit(h, a, b, ht, at, bt, steps=400):
    """Held-out accuracy of the bilinear probe at its best validation step (as in owner_probe.py)."""
    if h.std(0).max() < 1e-6:
        return float("nan")
    torch.manual_seed(0)
    norm = lambda x, ref: (x - ref.mean(0)) / (ref.std(0) + 1e-5)
    h, ht = norm(h, h), norm(ht, h)
    ref = torch.cat([a, b])
    d, dt = norm(a, ref) - norm(b, ref), norm(at, ref) - norm(bt, ref)
    cut = int(len(h) * 0.85)
    W = torch.zeros(h.shape[1], d.shape[1], requires_grad=True)
    opt = torch.optim.Adam([W], lr=3e-4)
    acc = lambda h, d: (((h @ W) * d).sum(-1) > 0).float().mean().item()
    best, test = -1.0, float("nan")
    for step in range(steps):
        loss = F.softplus(-((h[:cut] @ W) * d[:cut]).sum(-1)).mean() + 1e-3 * W.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 19:
            with torch.no_grad():
                val = acc(h[cut:], d[cut:])
                if val > best:
                    best, test = val, acc(ht, dt)
    return test


train, test = collect(2500, 1), collect(1000, 2)
del model
print(f"{len(train['owner'])} training facts, {len(test['owner'])} test facts; 50% = nothing about the owner\n")
print(f"{'':34s}" + "  ".join(f"{k:>10}" for k in KINDS))
rows = [(f"Qwen's states, layer {L}", L, None) for L in LAYERS] + [(n, L, t) for n, (L, t) in translators.items()]
for label, L, t in rows:
    h, ht, f, ft = train["value"][L], test["value"][L], train["firsts"][L], test["firsts"][L]
    if t is not None:
        h, ht, f, ft = (translate(t, x) for x in (h, ht, f, ft))
        label = f"{label} (layer {L})"
    accs = [fit(h, *people(train, f, k), ht, *people(test, ft, k)) for k in KINDS]
    print(f"{label:34s}" + "  ".join("         –" if x != x else f"{x:>10.3f}" for x in accs), flush=True)
