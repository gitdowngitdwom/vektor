"""Synthetic fact cards about invented people.

The names and facts are random, so the receiver cannot know an answer from its
own training: it can only answer by reading the message the sender sent.
"""

import random
import re
from dataclasses import dataclass

CITIES = ["Oslo", "Lima", "Cairo", "Tokyo", "Dublin", "Quito", "Hanoi", "Perth",
          "Lagos", "Turin", "Bogota", "Kyoto", "Riga", "Nairobi", "Lisbon", "Seoul"]
COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "black", "white",
          "pink", "brown", "gray", "silver"]
NUMBERS = [str(n) for n in range(10, 100)]
SYLLABLES = ["ka", "ru", "mi", "to", "sel", "var", "no", "lin", "dra", "ve",
             "zo", "tam", "qui", "bel", "or", "fen", "ash", "pol", "ri", "gu"]

# attribute -> (fact sentence, question, possible values)
ATTRIBUTES = {
    "city": ("{n} lives in {v}.", "Where does {n} live?", CITIES),
    "color": ("{n} likes the color {v}.", "Which color does {n} like?", COLORS),
    "number": ("{n}'s lucky number is {v}.", "What is {n}'s lucky number?", NUMBERS),
}
CHANCE = {attr: 1 / len(spec[2]) for attr, spec in ATTRIBUTES.items()}
RECON_QUESTION = "Repeat the message."
PREFIX = "Facts: "  # what the sender reads before each card

FACT = re.compile(r"(?P<name>\w+)(?P<rel> lives in |'s lucky number is | likes the color )(?P<value>\w+)\.")
REL = {" lives in ": "city", "'s lucky number is ": "number", " likes the color ": "color"}
VALUE_KINDS = set(REL.values())


@dataclass
class Example:
    card: str       # what the sender reads
    question: str   # what the receiver is asked
    answer: str     # what the receiver should say
    kind: str       # "city", "color", "number" or "recon"


def make_name(rng: random.Random) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize()


def make_card(rng: random.Random, entities: int):
    names = []
    while len(names) < entities:
        name = make_name(rng)
        if name not in names:
            names.append(name)
    facts = {n: {attr: rng.choice(spec[2]) for attr, spec in ATTRIBUTES.items()} for n in names}
    sentences = [ATTRIBUTES[attr][0].format(n=n, v=v) for n in names for attr, v in facts[n].items()]
    rng.shuffle(sentences)
    return " ".join(sentences), facts


def values(card: str) -> set:
    """The card's facts: its cities, colors and numbers, lowercased."""
    return {m.group("value").lower() for m in FACT.finditer(card)}


def token_labels(tok, card: str) -> list:
    """For each sender token of PREFIX + card: prefix, name, city, color, number or template."""
    spans = []
    for m in FACT.finditer(card):
        spans.append((m.start("name"), m.end("name"), "name"))
        spans.append((m.start("value"), m.end("value"), REL[m.group("rel")]))
    offsets = tok(PREFIX + card, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    labels = []
    for s, e in offsets:
        s, e = s - len(PREFIX), e - len(PREFIX)
        labels.append("prefix" if e <= 0 else next((k for a, b, k in spans if s < b and e > a), "template"))
    return labels


def message_tokens(tok, card: str, keep: str) -> list:
    """Which sender tokens of PREFIX + card the message is made from, in message order.

    all:          every token, in order.
    values:       the pieces of the facts' values, in card order. No names.
    names-values: each person's name where the card first mentions it, the two names in
                  alphabetical order, then the values in card order. Where a name stands in the
                  message says nothing about which values are that person's.
    last-pieces:  the same, but only the last piece of each name and each value: one vector per
                  word ("oka" for Rutoka, "9" for 49), so the sender's state there must carry the
                  whole word.
    """
    labels = token_labels(tok, card)
    if keep == "all":
        return list(range(len(labels)))
    values = [i for i, label in enumerate(labels) if label in VALUE_KINDS]
    if keep == "values":
        return values
    if keep not in ("names-values", "last-pieces"):
        raise ValueError(f"unknown keep mode {keep!r}")
    offsets = tok(PREFIX + card, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    first = {}
    for m in FACT.finditer(card):
        first.setdefault(m.group("name"), (len(PREFIX) + m.start("name"), len(PREFIX) + m.end("name")))
    pieces = lambda a, b: [i for i, (s, e) in enumerate(offsets) if s < b and e > a]
    if keep == "last-pieces":
        a = len(PREFIX)
        return ([pieces(*first[name])[-1] for name in sorted(first)] +
                [pieces(a + m.start("value"), a + m.end("value"))[-1] for m in FACT.finditer(card)])
    names = [i for name in sorted(first) for i in pieces(*first[name])]
    return names + values


def make_example(rng: random.Random, entities: int = 2, recon_frac: float = 0.0) -> Example:
    card, facts = make_card(rng, entities)
    if rng.random() < recon_frac:
        return Example(card, RECON_QUESTION, card, "recon")
    name = rng.choice(list(facts))
    attr = rng.choice(list(ATTRIBUTES))
    return Example(card, ATTRIBUTES[attr][1].format(n=name), facts[name][attr], attr)


# Split knowledge: the sender holds the card, the receiver holds notes with each person's job, and
# the question names a job, not a person. Answering needs both: the notes say who, the card says what.
JOBS = ["doctor", "pilot", "farmer", "teacher", "baker", "painter", "sailor", "singer", "lawyer", "chef",
        "nurse", "tailor"]
JOB_QUESTIONS = {"city": "Where does the {j} live?", "color": "Which color does the {j} like?",
                 "number": "What is the {j}'s lucky number?"}


@dataclass
class SplitExample:
    card: str          # what the sender reads
    notes: str         # what the receiver knows: "Rutoka is a chef. Draash is a tailor."
    question: str      # what the receiver is asked: "What is the chef's lucky number?"
    answer: str
    kind: str
    other_notes: str   # the same notes with the jobs passed on (for two people: swapped)
    other_answer: str  # the answer under other_notes: the other person's value


def make_split_example(rng: random.Random, entities: int = 2) -> SplitExample:
    card, facts = make_card(rng, entities)
    names = list(facts)
    jobs = rng.sample(JOBS, len(names))
    order = list(range(len(names)))
    rng.shuffle(order)
    passed = jobs[1:] + jobs[:1]   # under other_notes, person i has person i+1's job
    notes = " ".join(f"{names[i]} is a {jobs[i]}." for i in order)
    other_notes = " ".join(f"{names[i]} is a {passed[i]}." for i in order)
    who, kind = rng.randrange(len(names)), rng.choice(list(ATTRIBUTES))
    return SplitExample(card, notes, JOB_QUESTIONS[kind].format(j=jobs[who]), facts[names[who]][kind], kind,
                        other_notes, facts[names[(who - 1) % len(names)]][kind])


# Chains (v18): the receiver's notes give each person's job through one of that person's facts, not their
# name ("The chef lives in Lima."). To answer "What is the chef's lucky number?" one must first find who
# lives in Lima (on the card), then that person's lucky number.
CLUES = {"city": "The {j} lives in {v}.", "color": "The {j} likes the color {v}.",
         "number": "The {j}'s lucky number is {v}."}


@dataclass
class ChainExample:
    card: str
    notes: str          # "The chef lives in Lima. The tailor likes the color blue."
    question: str       # "What is the chef's lucky number?"
    answer: str
    kind: str
    other_notes: str    # the same notes with the two jobs swapped
    other_answer: str   # the answer under other_notes: the other person's value
    name: str           # whom the question is about
    who: str            # round 1's question: "Who is the chef?"
    other_who: str      # "Who is the tailor?"
    named: str          # the question with the name in place of the job: "What is Rutoka's lucky number?"
    other_question: str = ""   # fact chains only: the question about the other person (they have no notes)


def chain_parts(rng: random.Random, entities: int = 2):
    """What a chain is made of: the card, each person's facts, the kind asked about, two jobs, the kind of
    fact that points at each person, the order of the notes, and whom the question is about.

    Each person's clue is one of their facts other than the kind asked about, among the facts in which
    the two people differ, so that it points at one person and never holds the answer."""
    if entities != 2:
        raise ValueError("chains are made for two people")
    while True:
        card, facts = make_card(rng, 2)
        names = list(facts)
        kind = rng.choice(list(ATTRIBUTES))
        clues = [k for k in ATTRIBUTES if k != kind and facts[names[0]][k] != facts[names[1]][k]]
        if clues:
            break
    jobs = rng.sample(JOBS, 2)
    clue = [rng.choice(clues) for _ in names]
    order = [0, 1]
    rng.shuffle(order)
    who = rng.randrange(2)
    return card, facts, names, kind, jobs, clue, order, who


def make_chain_example(rng: random.Random, entities: int = 2) -> ChainExample:
    card, facts, names, kind, jobs, clue, order, who = chain_parts(rng, entities)
    note = lambda i, job: CLUES[clue[i]].format(j=job, v=facts[names[i]][clue[i]])
    return ChainExample(card, " ".join(note(i, jobs[i]) for i in order), JOB_QUESTIONS[kind].format(j=jobs[who]),
                        facts[names[who]][kind], kind, " ".join(note(i, jobs[1 - i]) for i in order),
                        facts[names[1 - who]][kind], names[who], f"Who is the {jobs[who]}?",
                        f"Who is the {jobs[1 - who]}?", ATTRIBUTES[kind][1].format(n=names[who]))


# Fact chains (v18e): the same draws as make_chain_example, but the receiver holds no notes and its
# question names the person by their clue instead of a job: "What is the lucky number of the person who
# lives in Lima?". Round 1 asks "Who lives in Lima?", which Qwen answers far more often than "Who is the
# chef?" after the notes (chain_check.py --who).
WHO_HAS = {"city": ("who lives in {v}", "Who lives in {v}?"),
           "color": ("who likes the color {v}", "Who likes the color {v}?"),
           "number": ("whose lucky number is {v}", "Whose lucky number is {v}?")}
FACT_QUESTIONS = {"city": "Where does the person {d} live?", "color": "Which color does the person {d} like?",
                  "number": "What is the lucky number of the person {d}?"}


def make_fact_chain_example(rng: random.Random, entities: int = 2) -> ChainExample:
    card, facts, names, kind, jobs, clue, order, who = chain_parts(rng, entities)
    has = lambda i, part: WHO_HAS[clue[i]][part].format(v=facts[names[i]][clue[i]])
    return ChainExample(card, "", FACT_QUESTIONS[kind].format(d=has(who, 0)), facts[names[who]][kind], kind, "",
                        facts[names[1 - who]][kind], names[who], has(who, 1), has(1 - who, 1),
                        ATTRIBUTES[kind][1].format(n=names[who]), FACT_QUESTIONS[kind].format(d=has(1 - who, 0)))


# Boss chains (v19): three people per card, and the receiver's notes say, by name, whose boss is whom
# ("Draash's boss is Rutoka."): everyone has one boss, never themselves. The question names a person by
# one of their facts and asks about that person's boss: "What is the lucky number of the boss of the
# person who lives in Lima?". The card says who lives in Lima, the notes who that person's boss is, and
# the card again the boss's lucky number. In two rounds, round 1 asks "Who lives in Lima?" without the
# notes, and round 2 sends the notes with "What is <r1>'s boss's lucky number?", r1 in the name's place.
BOSS_QUESTIONS = {"city": "Where does the boss of the person {d} live?",
                  "color": "Which color does the boss of the person {d} like?",
                  "number": "What is the lucky number of the boss of the person {d}?"}
BOSS_NAMED = {k: q.replace("{n}", "{n}'s boss") for k, q in
              ((k, spec[1]) for k, spec in ATTRIBUTES.items())}   # "What is {n}'s boss's lucky number?"


@dataclass
class BossExample(ChainExample):
    boss: str = ""           # name's boss: whom the answer is about
    self_answer: str = ""    # name's own value of the kind asked: the answer if the boss were skipped
    other_person: str = ""   # whom other_who and other_question are about


def boss_parts(rng: random.Random):
    """A card of three people, the kind asked about, a boss for each (a cycle, in the notes' order and
    reversed), whom round 1 is about (x) and another person (y), and a clue for each of them: one of
    their facts, of another kind than asked, that no one else on the card shares."""
    while True:
        card, facts = make_card(rng, 3)
        names = list(facts)
        kind = rng.choice(list(ATTRIBUTES))
        clues = {n: [k for k in ATTRIBUTES if k != kind and all(facts[m][k] != facts[n][k] for m in names if m != n)]
                 for n in names}
        if all(clues.values()):
            break
    cycle = names[:]
    rng.shuffle(cycle)
    boss = {cycle[i]: cycle[(i + 1) % 3] for i in range(3)}
    reverse = {b: n for n, b in boss.items()}   # the other way round the cycle: everyone's boss is someone else
    order = names[:]
    rng.shuffle(order)
    x = rng.choice(names)
    y = rng.choice([n for n in names if n != x])
    clue = {n: rng.choice(clues[n]) for n in (x, y)}
    return card, facts, kind, boss, reverse, order, x, y, clue


def boss_example(rng: random.Random, named: bool) -> BossExample:
    card, facts, kind, boss, reverse, order, x, y, clue = boss_parts(rng)
    notes = " ".join(f"{n}'s boss is {boss[n]}." for n in order)
    other_notes = " ".join(f"{n}'s boss is {reverse[n]}." for n in order)
    has = lambda n, part: WHO_HAS[clue[n]][part].format(v=facts[n][clue[n]])
    by_fact = lambda n: BOSS_QUESTIONS[kind].format(d=has(n, 0))
    by_name = lambda n: BOSS_NAMED[kind].format(n=n)
    return BossExample(card, notes, by_name(x) if named else by_fact(x), facts[boss[x]][kind], kind, other_notes,
                       facts[boss[y]][kind], x, has(x, 1), has(y, 1), by_name(x),
                       by_name(y) if named else by_fact(y), boss=boss[x], self_answer=facts[x][kind], other_person=y)


def make_boss_example(rng: random.Random, entities: int = 3) -> BossExample:
    """The whole question: "What is the lucky number of the boss of the person who lives in Lima?"."""
    if entities != 3:
        raise ValueError("boss chains are made for three people")
    return boss_example(rng, named=False)


def make_boss_named_example(rng: random.Random, entities: int = 3) -> BossExample:
    """Round 2 alone, the same draws: the person by name, "What is Draash's boss's lucky number?"."""
    if entities != 3:
        raise ValueError("boss chains are made for three people")
    return boss_example(rng, named=True)
