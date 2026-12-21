"""Re-run a run's held-out evaluation and sort every answer by whose value it is.

Writes each run's answers to answers.json; with --saved, reads them from there instead. Made for the
runs whose message holds no names (v12) or holds the two names apart from the values (v13).

Each person has one city, one color and one number, and the card's first sentence is always about
the person the card mentions first. So a receiver that knows only which name came first, and the
order of the values, can tell whose value is whose for the first sentence's kind of fact. For the
other two kinds, position can still decide when the earlier of the two sentences comes before the
other person's first sentence (then it is the first person's) or is that sentence: a receiver that
knows where each value and that first mention sit in the card can use it. When both sentences come
after it, only knowing whose value each one is can decide. The last three lines split the answers
that way, counting only questions whose two values differ.

With more people per card, the split is in two: whether a reader who knows only where each value
and each person's first mention sit in the card can be sure which value is the asked person's
(`by_position` counts the ways of giving the sentences to the people that fit), and how often such
a reader would pick the right one.

    python3 sort_answers.py runs/v12a-values runs/v12b-values-layer0
    python3 sort_answers.py --saved runs/v12a-values
"""
import json, sys
from argparse import Namespace
from collections import Counter
from itertools import permutations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from cards import FACT, REL
from run import Receiver, Sender, answer_words, evaluate, is_correct, pick_device
from translator import TokenTranslator

KINDS = ["right person", "right (shared value)", "other person", "same card, wrong kind", "something else"]


def owners(card):
    """kind -> {lowercased value: set of names}"""
    out = {}
    for m in FACT.finditer(card):
        out.setdefault(REL[m.group("rel")], {}).setdefault(m.group("value").lower(), set()).add(m.group("name"))
    return out


def asked_name(row):
    q = row["question"].split()
    return next(m.group("name") for m in FACT.finditer(row["card"]) if m.group("name") in q or m.group("name") + "'s" in q)


def people(card):
    """The card's names, in order of first mention."""
    return list(dict.fromkeys(m.group("name") for m in FACT.finditer(card)))


def classify(row):
    q = row["question"]
    asked = asked_name(row)
    vals = owners(row["card"])[row["kind"]]
    words = [w.lower() for w in answer_words(row["vektor"], q)]
    if is_correct(row["vektor"], row["answer"], q):
        shared = len(vals[row["answer"].lower()]) > 1  # someone else has the same value
        return "right (shared value)" if shared else "right person"
    other = {v for v, ns in vals.items() if asked not in ns}
    if other & set(words):
        return "other person"
    all_vals = {v for kind in owners(row["card"]).values() for v in kind}
    if all_vals & set(words):
        return "same card, wrong kind"
    return "something else"


def by_position(row):
    """For each sentence of the asked kind, the chance that it is the asked person's, to a reader who
    knows only where each value and each person's first mention sit in the card: the share of the
    ways of giving the sentences to the people (one fact of each kind each) that fit those first
    mentions."""
    facts = [(m.group("name"), REL[m.group("rel")]) for m in FACT.finditer(row["card"])]
    names = people(row["card"])
    first = {n: next(i for i, (name, _) in enumerate(facts) if name == n) for n in names}
    slots = {k: [i for i, (_, kind) in enumerate(facts) if kind == k] for k in dict.fromkeys(k for _, k in facts)}
    asked, count, total = asked_name(row), Counter(), 0
    for perms in product(*(permutations(names) for _ in slots)):
        owner = {i: n for k, perm in zip(slots, perms) for i, n in zip(slots[k], perm)}
        if all(min(i for i, n in owner.items() if n == m) == first[m] for m in names):
            total += 1
            count[next(i for i in slots[row["kind"]] if owner[i] == asked)] += 1
    return {i: c / total for i, c in count.items()}


def position_split(row):
    """What could tell whose value is whose for the asked kind: see the docstring."""
    if len(people(row["card"])) > 2:
        return "position decides" if max(by_position(row).values()) == 1 else "position cannot"
    facts = [(m.group("name"), REL[m.group("rel")]) for m in FACT.finditer(row["card"])]
    first = facts[0][0]
    other_starts = next(i for i, (name, _) in enumerate(facts) if name != first)
    p = min(i for i, (_, kind) in enumerate(facts) if kind == row["kind"])
    if p == 0:
        return "the first sentence's kind"
    return "other kinds, position decides" if p <= other_starts else "other kinds, position cannot"


def evaluated(run, device):
    cfg = json.loads((run / "config.json").read_text())
    args = Namespace(**cfg)
    sender = Sender(cfg["sender"], cfg["src_depth"], getattr(torch, cfg["sender_dtype"]), device)
    receiver = Receiver(cfg["receiver"], getattr(torch, cfg["receiver_dtype"]), device)
    ckpt = torch.load(run / "translator.pt", map_location=device)
    translator = TokenTranslator(**{k: v for k, v in ckpt["config"].items() if k != "kind"}).to(device).eval()
    translator.load_state_dict(ckpt["state"])
    with torch.no_grad():
        _, rows, _ = evaluate(sender, receiver, translator, args, 300)
    (run / "answers.json").write_text(json.dumps(rows, indent=1))
    del sender, receiver, translator
    if device.type == "mps":
        torch.mps.empty_cache()
    return rows


if __name__ == "__main__":
    saved = "--saved" in sys.argv
    device = None if saved else pick_device()
    for run in [Path(a) for a in sys.argv[1:] if a != "--saved"]:
        rows = json.loads((run / "answers.json").read_text()) if saved else evaluated(run, device)
        sort = [classify(r) for r in rows]
        c = Counter(sort)
        acc = sum(is_correct(r["vektor"], r["answer"], r["question"]) for r in rows) / len(rows)
        # guessing ceiling: pick one of the people's values of the asked kind at random
        ceiling = sum(len(owners(r["card"])[r["kind"]][r["answer"].lower()]) / len(people(r["card"]))
                      for r in rows) / len(rows)
        print(f"== {run.name}: vektor {acc:.3f}  guessing ceiling {ceiling:.3f}")
        for k in KINDS:
            print(f"   {k:24s} {c[k]:4d}  {c[k] / len(rows):.3f}")
        many = len(people(rows[0]["card"])) > 2
        # only questions whose answer is the asked person's alone (with two people: the two values differ)
        alone = [len(owners(r["card"])[r["kind"]][r["answer"].lower()]) == 1 for r in rows]
        c = Counter(s for s, a in zip(sort, alone) if a)
        two = c["right person"] + c["other person"]
        print(f"   picks the right person when it names one of the {'people' + chr(39) + 's' if many else 'two'} different values: "
              f"{c['right person']}/{two} = {c['right person'] / max(two, 1):.3f}")
        splits = (["position decides", "position cannot"] if many else
                  ["the first sentence's kind", "other kinds, position decides", "other kinds, position cannot"])
        for label in splits:
            pick = [s for r, s, a in zip(rows, sort, alone) if a and position_split(r) == label]
            right, n = pick.count("right person"), pick.count("right person") + pick.count("other person")
            print(f"     {label:32s} {right:3d}/{n:3d} = {right / max(n, 1):.3f}")
        if many:
            differ = [r for r in rows if len(owners(r["card"])[r["kind"]][r["answer"].lower()]) == 1]
            reader = sum(max(by_position(r).values()) for r in differ) / len(differ)
            print(f"     a reader with only positions would pick the right person {reader:.3f} of the time")
