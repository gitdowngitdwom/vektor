"""Flip the owner: does the receiver read the "first or second person" tag in the message?

message_probe.py shows that each value's message vector says whose value it is, as "the person the
card mentions first" or "second". Here that tag is turned around. From 1,000 training cards: the
direction from the second person's value vectors to the first person's (the difference of their
means), and the point halfway between the two means. Then the 300 held-out questions again, with each
value vector mirrored across that halfway point along that direction (first <-> second), its length
kept. If the receiver reads the tag, it now gives the other person's value.

Controls: the name vectors turned around the same way, along the names' own direction (should also
swap the answers); both (should not: names and values match again); each value vector moved as far
as in the flip, but along a random direction (should change little).

    python3 flip_owner.py runs/v13c-names-values-more
"""
import json, random, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from cards import FACT, PREFIX, make_card, make_example
from run import Receiver, Sender, arrange, is_correct, keep_positions, pick_device
from sort_answers import classify, position_split
from translator import TokenTranslator

run = Path(sys.argv[1])
cfg = json.loads((run / "config.json").read_text())
if cfg["keep"] != "names-values":
    sys.exit("this needs a --keep names-values run")
device = pick_device()
sender = Sender(cfg["sender"], cfg["src_depth"], getattr(torch, cfg["sender_dtype"]), device)
receiver = Receiver(cfg["receiver"], getattr(torch, cfg["receiver_dtype"]), device)
ckpt = torch.load(run / "translator.pt", map_location=device)
translator = TokenTranslator(**{k: v for k, v in ckpt["config"].items() if k != "kind"}).to(device).eval()
translator.load_state_dict(ckpt["state"])
tok = sender.tok


def owners(card):
    """For the message's name vectors, then its value vectors: 0 = the person mentioned first, 1 = second."""
    off = tok(PREFIX + card, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    a, order, first, values = len(PREFIX), [], {}, []
    for m in FACT.finditer(card):
        name = m.group("name")
        if name not in order:
            order.append(name)
            first[name] = (a + m.start("name"), a + m.end("name"))
        values += [order.index(name) for s, e in off if s < a + m.end("value") and e > a + m.start("value")]
    names = [order.index(name) for name in sorted(first) for s, e in off if s < first[name][1] and e > first[name][0]]
    return names, values


@torch.no_grad()
def messages(cards):
    """Each card's message as the receiver gets it: name vectors, then value vectors (see cards.message_tokens)."""
    out = []
    for i in range(0, len(cards), 16):
        batch = cards[i:i + 16]
        h, m, _ = sender.encode(batch)
        msg, mask = translator(h, keep_positions(m, batch, "names-values", tok))
        out.extend(arrange(msg, mask, m, batch, "names-values", tok))
    return [x.float() for x in out]


def direction(x, own):
    """Unit direction from the second person's vectors to the first's, the midpoint, and how well it alone separates them."""
    mu1, mu2 = x[own == 0].mean(0), x[own == 1].mean(0)
    u, mid = F.normalize(mu1 - mu2, dim=0), (mu1 + mu2) / 2
    sep = (((x - mid) @ u > 0) == (own == 0)).float().mean().item()
    return u, mid, sep


def mirror(x, u, mid, along=None):
    """Mirror x across mid along u (or move it as far along `along`), keeping each vector's length."""
    y = x - 2 * ((x - mid) @ u)[:, None] * (u if along is None else along)
    return F.normalize(y, dim=-1) * x.norm(dim=-1, keepdim=True)


rng = random.Random(1)
cards = [make_card(rng, 2)[0] for _ in range(1000)]
names, values, name_own, value_own = [], [], [], []
for card, msg in zip(cards, messages(cards)):
    n_own, v_own = owners(card)
    assert len(n_own) + len(v_own) == len(msg), card
    names.append(msg[:len(n_own)]); values.append(msg[len(n_own):])
    name_own += n_own; value_own += v_own
names, values = torch.cat(names), torch.cat(values)
u_val, mid_val, sep_val = direction(values, torch.tensor(value_own, device=device))
u_name, mid_name, sep_name = direction(names, torch.tensor(name_own, device=device))
shift = (2 * ((values - mid_val) @ u_val).abs()).mean().item()
print(f"from {len(values)} value vectors and {len(names)} name vectors of 1,000 training cards:")
print(f"  the direction alone tells first from second for {sep_val:.1%} of value vectors, {sep_name:.1%} of name vectors")
print(f"  mirroring moves a value vector by {shift:.2f} on average (its length is {values.norm(dim=-1).mean().item():.2f}); "
      f"cosine between the value and name directions {float(u_val @ u_name):+.2f}\n")

g = torch.Generator().manual_seed(0)
rand = F.normalize(torch.randn(u_val.shape, generator=g), dim=0).to(device)
CONDS = {
    "as sent": lambda n, v: (n, v),
    "values flipped": lambda n, v: (n, mirror(v, u_val, mid_val)),
    "names flipped": lambda n, v: (mirror(n, u_name, mid_name), v),
    "both flipped": lambda n, v: (mirror(n, u_name, mid_name), mirror(v, u_val, mid_val)),
    "values moved at random": lambda n, v: (n, mirror(v, u_val, mid_val, along=rand)),
}
SPLITS = ["the first sentence's kind", "other kinds, position decides", "other kinds, position cannot"]

rng = random.Random(10_000)  # run.py's held-out questions
exs = [make_example(rng, cfg["entities"]) for _ in range(300)]
msgs = messages([e.card for e in exs])
print(f"{'300 held-out questions':24s} {'Vektor':>7s} {'other person':>13s}   " + "   ".join(s.replace("other kinds, ", "") for s in SPLITS))
saved = {}
for cond, change in CONDS.items():
    rows = []
    for ex, msg in zip(exs, msgs):
        k = len(owners(ex.card)[0])
        n, v = change(msg[:k], msg[k:])
        rows.append(dict(card=ex.card, question=ex.question, answer=ex.answer, kind=ex.kind,
                         vektor=receiver.answer_from_message(torch.cat([n, v]), ex.question)))
    sort = [classify(r) for r in rows]
    acc = sum(is_correct(r["vektor"], r["answer"], r["question"]) for r in rows) / len(rows)
    share = lambda pick: f"{pick.count('other person')}/{pick.count('other person') + pick.count('right person')}"
    parts = [share([s for r, s in zip(rows, sort) if position_split(r) == split]) for split in SPLITS]
    print(f"{cond:24s} {acc:7.1%} {share(sort):>13s}   " + "   ".join(f"{p:>{len(s) - 13 if s.startswith('other') else len(s)}s}" for p, s in zip(parts, SPLITS)), flush=True)
    saved[cond] = rows
(run / "flip_owner.json").write_text(json.dumps(saved, indent=1))
print("\nother person = answers that are the other person's value, of those that are either person's value, where the two differ")
