"""Is the round table's shared code a language, or a code book for one kind of card?

Every map stays frozen as runs/t1-round-table left it. Each writer and reader was trained (or fitted)
on cards about 2 people with 3 facts each (city, color, lucky number: 8 vectors per message). Here they
get messages they never saw:

  long3     cards about 3 people (12 vectors)
  long4     cards about 4 people (16 vectors)
  newwords  cities and colors that never appeared in training (Madrid, teal, ...); numbers as before
  newfacts  two kinds of fact that never appeared: a person's pet and job (city stays as a control)
  relay     a message passed on through a second model with no words in between: Q writes, S hears
            Q's vectors (through S's reader), and S's writer re-writes from S's own states at the slots
            where it heard them; then L reads that. If S's states for a heard message are like its states
            for read text, the writer (fitted on text only) re-says the message.
  reverse   the usual cards, a question the readers never trained on, answered by a name given in it:
            'Who lives in Lima, Rutoka or Draash?' (or a color, or a lucky number); chance 50%
  compare   'Whose lucky number is larger, Rutoka's or Draash's?' (or smaller): the receiver has to
            compare two numbers it only got as vectors; chance 50%
  base      sanity check: the round table's own held-out cards (hub.evaluate's), one pair

Each test: writer>reader pairs with the wrong-card control (another card's message), the receiver's
text baseline on the same cards, and the kind of miss (the other person's value, or nothing on the card).

    python3 gpu_lock.py -- python3 -u hub_probe.py --out runs/probe-t1
"""
import argparse, json, random, re, time
from pathlib import Path

import torch
import torch.nn.functional as F

from cards import CITIES, COLORS, NUMBERS, PREFIX, make_name
from hub import HUB, Party, Reader, Writer, device
from run import answer_words, is_correct

TRAIN = {
    "city": ("{n} lives in {v}.", "Where does {n} live?", CITIES),
    "color": ("{n} likes the color {v}.", "Which color does {n} like?", COLORS),
    "number": ("{n}'s lucky number is {v}.", "What is {n}'s lucky number?", NUMBERS),
}
NEW_CITIES = ["Madrid", "Boston", "Accra", "Dhaka", "Havana", "Vienna", "Manila", "Denver",
              "Athens", "Zurich", "Sydney", "Prague", "Mumbai", "Berlin", "Toronto", "Santiago"]
NEW_COLORS = ["teal", "maroon", "beige", "violet", "navy", "olive", "gold", "cyan", "ivory", "coral",
              "indigo", "amber"]
PETS = ["cat", "dog", "rabbit", "parrot", "turtle", "hamster", "goat", "horse", "snake", "fox", "frog", "pony"]
JOBS = ["plumber", "dentist", "barber", "miner", "potter", "dancer", "judge", "banker", "butcher",
        "poet", "jeweler", "carpenter"]   # none of cards.JOBS
assert not set(NEW_CITIES) & set(CITIES) and not set(NEW_COLORS) & set(COLORS)

TESTS = {
    "long3": (3, TRAIN),
    "long4": (4, TRAIN),
    "newwords": (2, {"city": (TRAIN["city"][0], TRAIN["city"][1], NEW_CITIES),
                     "color": (TRAIN["color"][0], TRAIN["color"][1], NEW_COLORS),
                     "number": TRAIN["number"]}),
    "newfacts": (2, {"city": TRAIN["city"],
                     "pet": ("{n} has a pet {v}.", "What pet does {n} have?", PETS),
                     "job": ("{n} works as a {v}.", "What is {n}'s job?", JOBS)}),
    "base": (2, TRAIN),
}
CHOICE_TESTS = ("reverse", "compare")   # the usual cards, questions the readers never trained on


def make_choice_examples(n, test, seed=20_000):
    """Two-person cards with a question whose answer is one of the two names, both named in it:
    reverse  'Who lives in Lima, Rutoka or Draash?' (likewise a color or a lucky number)
    compare  'Whose lucky number is larger, Rutoka's or Draash's?' (or smaller)
    The names come in random order; a card where both have the asked value is drawn again."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        names = []
        while len(names) < 2:
            name = make_name(rng)
            if name not in names:
                names.append(name)
        facts = {nm: {a: rng.choice(spec[2]) for a, spec in TRAIN.items()} for nm in names}
        sentences = [TRAIN[a][0].format(n=nm, v=v) for nm in names for a, v in facts[nm].items()]
        rng.shuffle(sentences)
        a, b = names if rng.random() < 0.5 else names[::-1]
        if test == "reverse":
            attr, x = rng.choice(list(TRAIN)), rng.choice(names)
            v = facts[x][attr]
            if facts[a][attr] == facts[b][attr]:
                continue
            question = {"city": f"Who lives in {v}, {a} or {b}?", "color": f"Who likes the color {v}, {a} or {b}?",
                        "number": f"Whose lucky number is {v}, {a}'s or {b}'s?"}[attr]
            answer, kind = x, attr
        else:
            na, nb = int(facts[a]["number"]), int(facts[b]["number"])
            if na == nb:
                continue
            kind = rng.choice(["larger", "smaller"])
            question = f"Whose lucky number is {kind}, {a}'s or {b}'s?"
            answer = a if (na > nb) == (kind == "larger") else b
        out.append(dict(card=" ".join(sentences), question=question, answer=answer, kind=kind, name=answer,
                        facts=facts, options=[a, b]))
    return out


def chosen(gen, ex):
    """The option the answer names first (whole words), or None."""
    hits = [(m.start(), o) for o in ex["options"]
            for m in [re.search(r"\b" + re.escape(o.lower()) + r"\b", gen.lower())] if m]
    return min(hits)[1] if hits else None


def choice_correct(gen, ex):
    return chosen(gen, ex) == ex["answer"]


def choice_miss(gen, ex):
    pick = chosen(gen, ex)
    return "right" if pick == ex["answer"] else "neither" if pick is None else "other person's value"


def fact_regex(attrs):
    rels = [re.escape(t.split("{n}")[1].split("{v}")[0]) for t, _, _ in attrs.values()]
    return re.compile(r"(?P<name>\w+)(?P<rel>" + "|".join(rels) + r")(?P<value>\w+)\.")


def make_examples(n, entities, attrs, seed=10_000):
    """Like cards.make_example (the same draws, so 'base' is hub.evaluate's held-out set), for any
    number of people and any facts."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        names = []
        while len(names) < entities:
            name = make_name(rng)
            if name not in names:
                names.append(name)
        facts = {nm: {a: rng.choice(spec[2]) for a, spec in attrs.items()} for nm in names}
        sentences = [attrs[a][0].format(n=nm, v=v) for nm in names for a, v in facts[nm].items()]
        rng.shuffle(sentences)
        rng.random()   # cards.make_example's recon draw
        name, attr = rng.choice(list(facts)), rng.choice(list(attrs))
        out.append(dict(card=" ".join(sentences), question=attrs[attr][1].format(n=name),
                        answer=facts[name][attr], kind=attr, name=name, facts=facts))
    return out


def last_pieces(tok, card, regex):
    """cards.message_tokens(..., 'last-pieces') for any facts: the last piece of each name (first
    mention, names in alphabetical order), then the last piece of each value in card order."""
    offsets = tok(PREFIX + card, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    a = len(PREFIX)
    pieces = lambda s, e: [i for i, (x, y) in enumerate(offsets) if x < e and y > s]
    matches = list(regex.finditer(card))
    first = {}
    for m in matches:
        first.setdefault(m.group("name"), (a + m.start("name"), a + m.end("name")))
    return ([pieces(*first[nm])[-1] for nm in sorted(first)] +
            [pieces(a + m.start("value"), a + m.end("value"))[-1] for m in matches])


@torch.no_grad()
def text_states(party, cards, regex, n_vec):
    seqs = [party.bos + party.tok(PREFIX + c, add_special_tokens=False).input_ids for c in cards]
    width = max(map(len, seqs))
    ids = torch.tensor([q + [party.tok.pad_token_id] * (width - len(q)) for q in seqs], device=device)
    mask = torch.tensor([[1] * len(q) + [0] * (width - len(q)) for q in seqs], device=device)
    h = party.model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[party.layer].float()
    pos = [[i + len(party.bos) for i in last_pieces(party.tok, c, regex)] for c in cards]
    assert all(len(p) == n_vec for p in pos), "a card's message has the wrong number of vectors"
    idx = torch.tensor(pos, device=device)
    return h[torch.arange(len(cards), device=device)[:, None], idx]


@torch.no_grad()
def heard_states(party, reader, codes):
    """party's states at the slots where it hears `codes` through its reader, in the reader prompt
    ("Message:" + vectors; what follows the slots cannot change them)."""
    msgs = reader(codes).to(party.dtype)
    pre = party.embed(party.pre_ids)
    x = torch.cat([pre[None].expand(len(msgs), -1, -1), msgs], 1)
    h = party.model.model(inputs_embeds=x, output_hidden_states=True).hidden_states[party.layer].float()
    return h[:, len(party.pre_ids):]


def miss_kind(gen, ex):
    if is_correct(gen, ex["answer"], ex["question"]):
        return "right"
    words = answer_words(gen, ex["question"])
    others = {f[ex["kind"]].lower() for nm, f in ex["facts"].items() if nm != ex["name"]}
    return "other person's value" if others & set(words) else "off-card"


def plain_correct(gen, ex):
    return is_correct(gen, ex["answer"], ex["question"])


@torch.no_grad()
def score(parties, readers, codes, exs, reader_key, tag, rows, metrics, correct=plain_correct, miss=miss_kind):
    msgs = readers[reader_key](codes)
    n = len(exs)
    for i, (row, ex) in enumerate(zip(rows, exs)):
        row[tag] = parties[reader_key].answer_from_message(msgs[i], ex["question"])
        row[tag + " wrong"] = parties[reader_key].answer_from_message(msgs[(i + 1) % n], ex["question"])
    metrics[tag] = sum(correct(r[tag], e) for r, e in zip(rows, exs)) / n
    metrics[tag + " wrong"] = sum(correct(r[tag + " wrong"], e) for r, e in zip(rows, exs)) / n
    for kind in sorted({e["kind"] for e in exs}):
        sub = [(r, e) for r, e in zip(rows, exs) if e["kind"] == kind]
        metrics[f"{tag}: {kind}"] = sum(correct(r[tag], e) for r, e in sub) / len(sub)
    kinds = [miss(r[tag], e) for r, e in zip(rows, exs)]
    metrics[f"{tag} misses"] = {k: kinds.count(k) for k in ("right", "other person's value", "off-card", "neither")
                                if k in kinds or k != "neither"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hub", default="runs/t1-round-table")
    p.add_argument("--tests", nargs="*", default=["base", "relay", "long3", "newfacts", "newwords", "long4",
                                                  "reverse", "compare"])
    p.add_argument("--pairs", nargs="*", default=["Q>S", "S>Q", "L>S", "Q>L"])
    p.add_argument("--base-pairs", nargs="*", default=["Q>S"], help="pairs for the sanity check")
    p.add_argument("--chains", nargs="*", default=["Q>S>L", "Q>L>S", "S>Q>L", "S>L>Q", "L>Q>S", "L>S>Q",
                                                   "Q>S>Q", "Q>S>L>Q", "Q>L>S>Q"])
    p.add_argument("--text", nargs="*", default=["S", "Q", "L"], help="receivers whose text baseline is run")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--out", default="runs/probe-t1")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    saved = torch.load(Path(args.hub) / "hub.pt", map_location=device)
    keys = sorted(saved["writers"])
    depth = saved["args"].get("depth", 0.67)
    parties = {k: Party(k, depth, torch.bfloat16) for k in keys}
    writers = {k: Writer(parties[k].dim).to(device).eval() for k in keys}
    readers = {k: Reader(parties[k].dim, parties[k].embed_norm).to(device).eval() for k in keys}
    for k in keys:
        writers[k].load_state_dict(saved["writers"][k]); readers[k].load_state_dict(saved["readers"][k])
    print(f"loaded {keys} from {args.hub}; writer layers " + ", ".join(f"{k} {parties[k].layer}" for k in keys), flush=True)

    results = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() else {}
    for test in args.tests:
        t0 = time.time()
        if test in results:
            print(f"== {test}: already done", flush=True)
            continue
        print(f"== {test}", flush=True)
        entities, attrs = TESTS["base" if test == "relay" or test in CHOICE_TESTS else test]
        regex = fact_regex(attrs)
        n_vec = entities * (1 + len(attrs))
        if test in CHOICE_TESTS:
            exs, correct, miss = make_choice_examples(args.n, test), choice_correct, choice_miss
        else:
            exs, correct, miss = make_examples(args.n, entities, attrs), plain_correct, miss_kind
        codes = {}
        for k in keys:
            zs = [writers[k](text_states(parties[k], [e["card"] for e in exs[i:i + 16]], regex, n_vec))
                  for i in range(0, len(exs), 16)]
            codes[k] = torch.cat(zs)                                   # [n, n_vec, 512]
        rows = [dict(card=e["card"], question=e["question"], answer=e["answer"], kind=e["kind"]) for e in exs]
        metrics = {"vectors per message": n_vec}
        if test == "relay":
            for chain in args.chains:
                hops = chain.split(">")
                z = codes[hops[0]]
                for mid in hops[1:-1]:
                    z = torch.cat([writers[mid](heard_states(parties[mid], readers[mid], z[i:i + 32]))
                                   for i in range(0, len(z), 32)])
                    a, b = z.reshape(-1, HUB), codes[hops[0]].reshape(-1, HUB)
                    metrics[f"{chain}: cosine after {mid} to {hops[0]}'s code, same card"] = F.cosine_similarity(a, b, dim=-1).mean().item()
                    metrics[f"{chain}: cosine after {mid} to {hops[0]}'s code, another card"] = F.cosine_similarity(a, b.roll(n_vec, 0), dim=-1).mean().item()
                score(parties, readers, z, exs, hops[-1], chain, rows, metrics)
                print(f"  {chain}: {metrics[chain]:.3f} (wrong {metrics[chain + ' wrong']:.3f})  " + "  ".join(
                    f"cos after {k.split('after ')[1].split(' to')[0]}={v:.3f}" for k, v in metrics.items()
                    if k.startswith(chain + ": cosine") and k.endswith("same card")), flush=True)
        else:
            for pair in (args.base_pairs if test == "base" else args.pairs):
                w, r = pair.split(">")
                score(parties, readers, codes[w], exs, r, pair, rows, metrics, correct, miss)
                print(f"  {pair}: {metrics[pair]:.3f} (wrong {metrics[pair + ' wrong']:.3f})  "
                      + "  ".join(f"{k.split(': ')[1]}={v:.2f}" for k, v in metrics.items() if k.startswith(pair + ": "))
                      + f"  {metrics[pair + ' misses']}", flush=True)
            if test != "base":
                for r in args.text:
                    for row, ex in zip(rows, exs):
                        row[f"text {r}"] = parties[r].answer_from_text(ex["card"], ex["question"])
                    metrics[f"text {r}"] = sum(correct(x[f"text {r}"], e) for x, e in zip(rows, exs)) / len(exs)
                    print(f"  text {r}: {metrics[f'text {r}']:.3f}", flush=True)
            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    x, y = codes[a].reshape(-1, HUB), codes[b].reshape(-1, HUB)
                    metrics[f"code cosine {a} vs {b}, same card"] = F.cosine_similarity(x, y, dim=-1).mean().item()
                    metrics[f"code cosine {a} vs {b}, another card"] = F.cosine_similarity(x, y.roll(n_vec, 0), dim=-1).mean().item()
        metrics["minutes"] = (time.time() - t0) / 60
        results[test] = metrics
        (out / "metrics.json").write_text(json.dumps(results, indent=2))
        (out / f"answers-{test}.json").write_text(json.dumps(rows, indent=1))
        print(f"== {test} done in {metrics['minutes']:.1f} min", flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
