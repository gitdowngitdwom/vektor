"""Can Qwen answer a card's question when it reads the question as words, and where is the answer?

In the two-way exchange the sender reads the card, then the receiver's question, and replies with
its state where it is about to answer. That needs Qwen to answer these questions at all, and its
state there to hold the answer already.

1. Qwen's greedy answers to run.py's 300 held-out questions in three prompt styles:
   plain: "Facts: <card>\\nQuestion: <q>\\nAnswer:"  (Qwen tends to start "To answer this question...")
   demo:  the same after a worked example (DEMO_Q): a two-person card and one question of each kind
   chat:  Qwen's chat template, the card and question as the user's turn
   demo-space: demo, ending "Answer: " so that the last piece is the space Qwen writes before a number
2. For the style with the most right answers (or --probe-style), linear probes per kind of fact on
   Qwen's state at the prompt's last piece (--back 1) or one before it (--back 2), per layer: the
   city (16 classes), the color (12), and the number's tens and ones digits (9 and 10 classes; right
   if both are).

    python3 answer_probe.py
    python3 answer_probe.py --styles demo-space --back 1 2 --layers 16 20 23
"""
import argparse, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from cards import ATTRIBUTES, FACT, PREFIX, REL, make_example
from exchange import DEMO_Q   # the worked example the exchange also uses
from run import is_correct, load_frozen, pick_device

ap = argparse.ArgumentParser()
ap.add_argument("--styles", nargs="+", default=["plain", "demo", "chat"])
ap.add_argument("--probe-style", default=None, help="default: the style with the most right answers")
ap.add_argument("--back", type=int, nargs="+", default=[1], help="probe the state this many pieces from the end")
ap.add_argument("--layers", type=int, nargs="+", default=[8, 12, 16, 20, 23])
args = ap.parse_args()
LAYERS = args.layers
device = pick_device()
tok, model = load_frozen("Qwen/Qwen2.5-0.5B-Instruct", torch.bfloat16, device)


def prompt(e, style):
    if style == "chat":
        return tok.apply_chat_template([{"role": "user", "content": PREFIX + e.card + "\nQuestion: " + e.question +
                                         "\nReply with only the answer."}], tokenize=False, add_generation_prompt=True)
    return ((DEMO_Q if style.startswith("demo") else "") + PREFIX + e.card + "\nQuestion: " + e.question +
            "\nAnswer:" + (" " if style == "demo-space" else ""))


@torch.no_grad()
def greedy(text, max_new=8):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0]


@torch.no_grad()
def last_states(texts, back=1):
    """Qwen's state at the last piece of each text (back=1) or earlier, per layer, in float32 on the CPU."""
    out = {L: [] for L in LAYERS}
    for i in range(0, len(texts), 32):
        enc = tok(texts[i:i + 32], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        last = enc.attention_mask.sum(1) - back   # padding is on the right
        ar = torch.arange(len(last), device=device)
        for L in LAYERS:
            out[L].append(hs[L][ar, last].float().cpu())
    return {L: torch.cat(x) for L, x in out.items()}


def fit(h, y, ht, classes, steps=400):
    """Test predictions of a linear probe, at its best validation step."""
    torch.manual_seed(0)
    mu, sd = h.mean(0), h.std(0) + 1e-5
    h, ht = (h - mu) / sd, (ht - mu) / sd
    W = torch.zeros(h.shape[1], classes, requires_grad=True)
    b = torch.zeros(classes, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=1e-3)
    cut, best, pred = int(len(h) * 0.85), -1.0, None
    for step in range(steps):
        loss = F.cross_entropy(h[:cut] @ W + b, y[:cut]) + 1e-3 * W.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 19:
            with torch.no_grad():
                val = ((h[cut:] @ W + b).argmax(-1) == y[cut:]).float().mean().item()
                if val > best:
                    best, pred = val, (ht @ W + b).argmax(-1)
    return pred


def other_value(e):
    asked = next(m.group("name") for m in FACT.finditer(e.card) if m.group("name") in e.question.replace("'s", " ").split())
    return next((m.group("value") for m in FACT.finditer(e.card)
                 if REL[m.group("rel")] == e.kind and m.group("name") != asked), None)


# 1. Qwen's own answers
rng = random.Random(10_000)  # run.py's held-out questions
held = [make_example(rng, 2) for _ in range(300)]
best_style, best_right = None, -1
for style in args.styles:
    said = [greedy(prompt(e, style)) for e in held]
    ok = [is_correct(s, e.answer, e.question) for e, s in zip(held, said)]
    other = sum(not k and is_correct(s, other_value(e), e.question) for e, s, k in zip(held, said, ok))
    per = {kind: f"{sum(k for e, k in zip(held, ok) if e.kind == kind)}/{sum(e.kind == kind for e in held)}" for kind in ATTRIBUTES}
    print(f"Qwen reading the question as words, {style:5s}: {sum(ok)}/300 right ({other} give the other person's value)  " +
          "  ".join(f"{k} {v}" for k, v in per.items()), flush=True)
    print("   e.g.", [(e.question, s) for e, s in list(zip(held, said))[:3]], flush=True)
    if sum(ok) > best_right:
        best_style, best_right = style, sum(ok)

# 2. Probes on the best style
best_style = args.probe_style or best_style
rng1, rng2 = random.Random(1), random.Random(2)
train = [make_example(rng1, 2) for _ in range(6000)]
test = [make_example(rng2, 2) for _ in range(1000)]
for back in args.back:
    h = last_states([prompt(e, best_style) for e in train], back)
    ht = last_states([prompt(e, best_style) for e in test], back)
    piece = tok.convert_ids_to_tokens(tok(prompt(test[0], best_style), add_special_tokens=False).input_ids)[-back]
    print(f"\nlinear probes on Qwen's state at the {'last piece' if back == 1 else f'piece {back} from the end'} "
          f"({piece!r}) of the {best_style} prompt (1,000 test questions)", flush=True)
    for L in LAYERS:
        cells = []
        for kind in ATTRIBUTES:
            tr = [i for i, e in enumerate(train) if e.kind == kind]
            te = [i for i, e in enumerate(test) if e.kind == kind]
            if kind == "number":
                tens = fit(h[L][tr], torch.tensor([int(train[i].answer[0]) - 1 for i in tr]), ht[L][te], 9)
                ones = fit(h[L][tr], torch.tensor([int(train[i].answer[1]) for i in tr]), ht[L][te], 10)
                pred = [f"{a + 1}{b}" for a, b in zip(tens.tolist(), ones.tolist())]
            else:
                vals = [str(v) for v in ATTRIBUTES[kind][2]]
                p = fit(h[L][tr], torch.tensor([vals.index(train[i].answer) for i in tr]), ht[L][te], len(vals))
                pred = [vals[j] for j in p.tolist()]
            right = sum(p == test[i].answer for p, i in zip(pred, te))
            other = sum(p != test[i].answer and p == other_value(test[i]) for p, i in zip(pred, te))
            cells.append(f"{kind} {right / len(te):.0%} (other person {other})")
        print(f"  layer {L:2d}: " + "  ".join(cells), flush=True)
