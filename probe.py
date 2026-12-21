"""Look inside a trained per-token channel: how much of each message vector is still a word?

Each message vector v is split into the part along the receiver's nearest word piece and the
rest:  v = word part + rest,  word part = (v . e) e,  e = unit embedding of the nearest piece.
The receiver then answers the same held-out questions as run.py's evaluation (no one-shot
example), with the message changed in different ways. The average rest is measured on other
cards than the ones asked about.

    python3 probe.py runs/v9-align-then-task
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from cards import PREFIX, make_example, token_labels, values
from run import Receiver, Sender, answer_words, is_correct, pick_device, piece_map
from translator import TokenTranslator


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="run directory with config.json and translator.pt")
    p.add_argument("--n", type=int, default=300, help="held-out questions (same cards as run.py's evaluation)")
    p.add_argument("--show", type=int, default=3, help="cards to print rounded to the nearest pieces")
    args = p.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    if cfg["slots"] != 0 or cfg.get("keep", "all") != "all":
        p.error("probe.py needs a per-token run that keeps every token (--slots 0, --keep all)")
    device = pick_device()
    sender = Sender(cfg["sender"], cfg["src_depth"], getattr(torch, cfg["sender_dtype"]), device)
    receiver = Receiver(cfg["receiver"], getattr(torch, cfg["receiver_dtype"]), device)
    ckpt = torch.load(run / "translator.pt", map_location=device)
    translator = TokenTranslator(**{k: v for k, v in ckpt["config"].items() if k != "kind"}).to(device).eval()
    translator.load_state_dict(ckpt["state"])
    pieces = piece_map(sender.tok, receiver.tok, sender.model.get_input_embeddings().weight.shape[0]).to(device)
    emb, unit = receiver.emb.weight.detach().float(), receiver.unit_emb
    piece = lambda i: receiver.tok.decode([int(i)])

    @torch.no_grad()
    def read(cards):
        out = []
        for i in range(0, len(cards), 16):
            h, m, ids = sender.encode(cards[i:i + 16])
            msg, mask = translator(h, m)
            for card, v, k, t in zip(cards[i:i + 16], msg, mask, ids):
                v, t = v[k.bool()].float(), pieces[t[k.bool()]]
                nearest = (F.normalize(v, dim=-1) @ unit.T).argmax(-1)
                e = unit[nearest]
                word = (v * e).sum(-1, keepdim=True) * e
                labels = token_labels(sender.tok, card)
                assert len(labels) == len(v), (len(labels), len(v))
                out.append(dict(v=v, word=word, rest=v - word, nearest=nearest,
                                target=torch.where(t >= 0, t, nearest), labels=labels))
        return out

    rng = random.Random(1234)
    calib = read([make_example(rng, cfg["entities"]).card for _ in range(128)])
    rests = torch.cat([d["rest"] for d in calib])
    mean_rest = rests.mean(0)

    rng = random.Random(10_000)  # the held-out cards run.py evaluates on
    exs = [make_example(rng, cfg["entities"]) for _ in range(args.n)]
    data = read([e.card for e in exs])

    # Where do the vectors still point at their own word piece, and how closely?
    by_label = defaultdict(lambda: [0, 0, 0.0])
    swaps = Counter()
    for d in data:
        cos = (F.normalize(d["v"], dim=-1) * unit[d["target"]]).sum(-1)
        for lab, c, n, t in zip(d["labels"], cos.tolist(), d["nearest"].tolist(), d["target"].tolist()):
            by_label[lab][0] += 1
            by_label[lab][1] += n == t
            by_label[lab][2] += c
            if n != t:
                swaps[(piece(t), piece(n))] += 1
    stats = {lab: dict(vectors=c, nearest_is_own_piece=hit / c, cos_to_own_piece=s / c)
             for lab, (c, hit, s) in sorted(by_label.items())}
    sizes = dict(message=torch.cat([d["v"] for d in data]).norm(dim=-1).mean().item(),
                 word_part=torch.cat([d["word"] for d in data]).norm(dim=-1).mean().item(),
                 rest=rests.norm(dim=-1).mean().item(), average_rest=mean_rest.norm().item(),
                 rest_cos_to_average=F.cosine_similarity(rests, mean_rest[None]).mean().item())

    def variants(d, other):
        idx = torch.arange(len(d["v"]), device=device) % len(other["rest"])
        return {
            "message as sent": d["v"],
            "rounded to nearest pieces": emb[d["nearest"]],
            "the card's own pieces": emb[d["target"]],
            "word part only": d["word"],
            "rest only": d["rest"],
            "word part + average rest": d["word"] + mean_rest,
            "word part + another card's rest": d["word"] + other["rest"][idx],
            "rounded + average rest": emb[d["nearest"]] + mean_rest,
            "the card's own pieces + average rest": emb[d["target"]] + mean_rest,
        }

    # Where an answer comes from. "Other card" is the card whose rest is mixed in by "another
    # card's rest"; for the other variants it measures how often that happens by coincidence.
    # "Third card" is a card that is in no message: how often an answer names one of its facts
    # (and none of this card's) is the chance rate to hold "other card" against.
    SOURCES = ["right", "no answer", "this card, wrong fact", "other card", "something else"]
    correct, kinds, answers = defaultdict(int), defaultdict(lambda: defaultdict(list)), defaultdict(list)
    sources, third = defaultdict(Counter), Counter()
    for i, (ex, d) in enumerate(zip(exs, data)):
        other = (i + 1) % len(data)
        this_card, other_card = values(ex.card) - {ex.answer.lower()}, values(exs[other].card)
        third_card = values(exs[(i + 2) % len(data)].card)
        for name, msg in variants(d, data[other]).items():
            out = receiver.answer_from_message(msg, ex.question)
            ok = is_correct(out, ex.answer, ex.question)
            words = set(answer_words(out, ex.question))
            sources[name][SOURCES[0] if ok else SOURCES[1] if not words else SOURCES[2] if words & this_card
                          else SOURCES[3] if words & other_card else SOURCES[4]] += 1
            third[name] += not ok and not words & this_card and bool(words & third_card)
            correct[name] += ok
            kinds[name][ex.kind].append(ok)
            if len(answers[name]) < 8:
                answers[name].append(dict(question=ex.question, answer=ex.answer, said=out))
    accuracy = {name: c / args.n for name, c in correct.items()}

    print(f"\n{args.n} held-out questions, no one-shot example (chance 5%)")
    for name, acc in accuracy.items():
        per_kind = "  ".join(f"{k} {sum(v) / len(v):.2f}" for k, v in sorted(kinds[name].items()))
        print(f"  {name:38s} {acc:5.3f}   ({per_kind})")
    print("\nwhere the answers come from: " + " / ".join(SOURCES) + "  |  a third card (chance for 'other card')")
    for name in accuracy:
        print(f"  {name:38s} " + "  ".join(f"{sources[name][s] / args.n:5.3f}" for s in SOURCES)
              + f"  |  {third[name] / args.n:5.3f}")
    print("\nsizes: " + "  ".join(f"{k} {v:.2f}" for k, v in sizes.items()))
    print("\nper kind of token: share whose nearest piece is its own piece, mean cosine to its own piece")
    for lab, s in stats.items():
        print(f"  {lab:9s} {s['vectors']:6d} vectors  nearest own {s['nearest_is_own_piece']:.3f}  "
              f"cos {s['cos_to_own_piece']:.2f}")
    print("\nmost common replacements (own piece -> nearest piece):")
    for (t, n), c in swaps.most_common(12):
        print(f"  {t!r:14} -> {n!r:14} {c}")
    shown = []
    for ex, d in list(zip(exs, data))[:args.show]:
        text = "".join(piece(n) if n == t else f"[{piece(t).strip()}->{piece(n).strip()}]"
                       for n, t in zip(d["nearest"].tolist(), d["target"].tolist()))
        shown.append(dict(card=ex.card, rounded=text))
        print(f"\ncard:    {PREFIX}{ex.card}\nrounded: {text}")

    (run / "probe.json").write_text(json.dumps(dict(
        n=args.n, accuracy=accuracy,
        sources={n: {s: c[s] / args.n for s in SOURCES} for n, c in sources.items()},
        third_card={n: c / args.n for n, c in third.items()},
        accuracy_by_kind={n: {k: sum(v) / len(v) for k, v in ks.items()} for n, ks in kinds.items()},
        sizes=sizes, tokens=stats, replacements=[[t, n, c] for (t, n), c in swaps.most_common(40)],
        rounded_examples=shown, answers=answers), indent=2))


if __name__ == "__main__":
    main()
