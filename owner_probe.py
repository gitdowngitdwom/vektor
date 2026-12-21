"""Does Qwen's state at a fact's value say whose value it is? And in what form?

For every fact in a card ("Rimi's lucky number is 58."), take Qwen's state at the value's last
piece ("8") and at the period after it, at several layers. A bilinear probe,
P(owner = j) = softmax_j(h W n_j), has to pick the owner out of the card's people (with two people:
sigmoid(h W (a - b))), with each person given in one of four ways:

  spelled:     the mean of Qwen's input embeddings of the name's pieces, before any reading. This is
               all a receiver has of a name that is not in the message.
  name alone:  Qwen's state at the same layer at the name's last piece, reading only the name.
  in card:     Qwen's state at the same layer at the name's last piece where the card first
               mentions it.
  other card:  the same, but from the next card: the person mentioned first there stands in for the
               one mentioned first here, and so on. Only the order of first mention is left.

Trained on 2,500 cards, tested on 1,000 others. Only the facts after a person's first mention are
used (with two people, 4 per card), so a fact is never in the sentence its "in card" name comes from.
Chance = one in the number of people: the state says nothing about the owner in that form.

    python3 owner_probe.py                          # two people per card, layers 0-23
    python3 owner_probe.py --entities 3 --layers 16  # three people, layer 16 only
"""
import argparse, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from cards import FACT, PREFIX, make_card
from run import load_frozen, pick_device

p = argparse.ArgumentParser()
p.add_argument("--entities", type=int, default=2, help="people per card")
p.add_argument("--layers", type=int, nargs="+", default=[0, 4, 8, 12, 16, 20, 23])
args = p.parse_args()
LAYERS, N = args.layers, args.entities
KINDS = ["spelled", "name alone", "in card", "other card"]
device = pick_device()
tok, model = load_frozen("Qwen/Qwen2.5-0.5B-Instruct", torch.bfloat16, device)
emb = model.get_input_embeddings().weight


def facts_of(card):
    """Each later fact's owner, its value's last piece and its period; where each name is first mentioned."""
    off = tok(PREFIX + card, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    last_tok = lambda end: max(i for i, (s, e) in enumerate(off) if s < end)   # last piece starting before end
    tok_at = lambda pos: next(i for i, (s, e) in enumerate(off) if s <= pos < e)
    a, first, facts = len(PREFIX), {}, []
    for m in FACT.finditer(card):
        name = m.group("name")
        if name not in first:
            first[name] = last_tok(a + m.end("name"))
            continue
        facts.append((name, last_tok(a + m.end("value")), tok_at(a + m.end() - 1)))
    return facts, first


@torch.no_grad()
def collect(n, seed):
    """Qwen's states, in float32 on the CPU: per fact at its value and period; per card for every
    name (in order of first mention) in the card, read alone, and spelled."""
    rng = random.Random(seed)
    cards = [make_card(rng, N)[0] for _ in range(n)]
    at = {pos: {L: [] for L in LAYERS} for pos in ("value", "period")}
    firsts, alone = {L: [] for L in LAYERS}, {L: [] for L in LAYERS}
    spelled, owner, card_of = [], [], []
    for i in range(0, n, 32):
        batch = cards[i:i + 32]
        enc = tok([PREFIX + c for c in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        rows, vpos, ppos, fpos, names_of = [], [], [], [], []
        for b, card in enumerate(batch):
            facts, first = facts_of(card)
            names = list(first)                      # in order of first mention
            names_of.append(names)
            fpos.append([first[nm] for nm in names])
            for nm, v, p in facts:
                rows.append(b); vpos.append(v); ppos.append(p)
                owner.append(names.index(nm)); card_of.append(i + b)
        r = torch.tensor(rows, device=device)
        v, p = torch.tensor(vpos, device=device), torch.tensor(ppos, device=device)
        fb = torch.arange(len(batch), device=device)[:, None].expand(-1, N)
        fp = torch.tensor(fpos, device=device)
        flat = [nm for names in names_of for nm in names]
        enc2 = tok([" " + nm for nm in flat], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        hs2 = model(**enc2, output_hidden_states=True).hidden_states
        last = enc2.attention_mask.sum(1) - 1       # padding is on the right
        ar = torch.arange(len(flat), device=device)
        for L in LAYERS:
            at["value"][L].append(hs[L][r, v].float().cpu())
            at["period"][L].append(hs[L][r, p].float().cpu())
            firsts[L].append(hs[L][fb, fp].float().cpu())
            alone[L].append(hs2[L][ar, last].float().cpu().view(len(batch), N, -1))
        for names in names_of:
            spelled.append(torch.stack([emb[tok(" " + nm, add_special_tokens=False)["input_ids"]].float().mean(0)
                                        for nm in names]).cpu())
    cat = lambda d: {L: torch.cat(x) for L, x in d.items()}
    return dict(value=cat(at["value"]), period=cat(at["period"]), firsts=cat(firsts), alone=cat(alone),
                spelled=torch.stack(spelled), owner=torch.tensor(owner), card=torch.tensor(card_of))


def people(d, kind, L):
    """Every fact's candidates [facts, N, dim], in order of first mention, each person given as `kind`."""
    c = d["card"]
    per_card = {"spelled": d["spelled"], "name alone": d["alone"][L],
                "in card": d["firsts"][L], "other card": d["firsts"][L]}[kind]
    if kind == "other card":
        c = (c + 1) % len(per_card)
    return per_card[c]


def fit(h, cand, owner, ht, cand_t, owner_t, steps=400):
    """Held-out accuracy of the bilinear probe at its best validation step; nan if h never varies."""
    if h.std(0).max() < 1e-6:
        return float("nan")
    torch.manual_seed(0)
    norm = lambda x, ref: (x - ref.mean(0)) / (ref.std(0) + 1e-5)
    h, ht = norm(h, h), norm(ht, h)
    ref = cand.reshape(-1, cand.shape[-1])
    cand, cand_t = norm(cand, ref), norm(cand_t, ref)
    cut = int(len(h) * 0.85)
    W = torch.zeros(h.shape[1], cand.shape[-1], requires_grad=True)
    opt = torch.optim.Adam([W], lr=3e-4)
    scores = lambda h, c: torch.einsum("fe,fne->fn", h @ W, c)
    acc = lambda h, c, o: (scores(h, c).argmax(-1) == o).float().mean().item()
    best, test = -1.0, float("nan")
    for step in range(steps):
        loss = F.cross_entropy(scores(h[:cut], cand[:cut]), owner[:cut]) + 1e-3 * W.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 19:
            with torch.no_grad():
                val = acc(h[cut:], cand[cut:], owner[cut:])
                if val > best:
                    best, test = val, acc(ht, cand_t, owner_t)
    return test


train, test = collect(2500, 1), collect(1000, 2)
del model
print(f"{N} people per card: {len(train['owner'])} training facts, {len(test['owner'])} test facts; "
      f"{1 / N:.1%} = nothing about the owner\n")
for pos, title in [("value", "at the value's last piece"), ("period", "at the period after the value")]:
    print(title)
    print(f"{'layer':>5}  " + "  ".join(f"{k:>10}" for k in KINDS))
    for L in LAYERS:
        row = [fit(train[pos][L], people(train, k, L), train["owner"], test[pos][L], people(test, k, L), test["owner"])
               for k in KINDS]
        print(f"{L:>5}  " + "  ".join("         –" if x != x else f"{x:>10.3f}" for x in row), flush=True)
    print()
