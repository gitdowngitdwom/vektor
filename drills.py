"""Drills for the memory maps: who has what, across one to three texts.

real.py's maps learned from one Wikipedia paragraph at a time and lose track of who has what (two.py --data people --steps 1:
Qwen gets 92% from the texts, 58 to 72% from memories). A drill is a few made-up people or studies with two or three kinds of facts,
spread over one to three short texts, and one-step questions in both directions ("Which instrument does Mira play?", "Who plays
the cello?"). real.py --mix trains on them next to SQuAD.

Kept out, because two.py tests on them: its names, its cities and jobs, and every sentence about where somebody lives or what
their job is.
"""
import random

FIRST = ("Mira Tobias Lena Oscar Paula Viktor Nadia Felix Ruth Emil Sara Anton Judith Marco Ines Philip Vera Luca Edith Robin Clea Matteo "
         "Agnes Joel Naomi Kurt Silvia Edgar Thea Milos Rebecca Gustav Flora Henrik Astrid Pablo Celia Dennis Ida Rafael Monika Owen").split()
LAST = ("Harlow Brandt Osei Novak Lindqvist Moreau Tanaka Keller Okafor Rossi Petrov Hansen Silva Dubois Larsen Weber Costa Ivanov Quinn "
        "Marsh Bauer Yilmaz Fontaine Kowalski Reyes Holm Sato Mercer Varga Nyberg").split()
FOODS = "lentil soup|fried rice|apple pie|goat cheese|mushroom risotto|potato salad|onion tart|fish stew|bean curry|plum cake|noodles|pancakes".split("|")
TOOLS = "violin|cello|trumpet|piano|flute|accordion|harp|clarinet|drums|guitar|oboe|banjo".split("|")
FIELDS = "chemistry|law|history|geology|economics|philosophy|astronomy|medicine|architecture|botany|music theory|statistics".split("|")
PETS = "parrot|tortoise|greyhound|hamster|pony|rabbit|goldfish|poodle|ferret|goose|lizard|kitten".split("|")
COLORS = "red|dark green|yellow|grey|light blue|orange|white|purple|brown|pink|black|turquoise".split("|")
LANDS = "Norway|Chile|Kenya|Portugal|Vietnam|Canada|Poland|Morocco|Iceland|Peru|Finland|Nepal|Ghana|Greece|Mexico|Austria".split("|")
FIRMS = "Nordwerk|Alto Foods|Brightline|Casa Verde|Delmont|Eastgate Bank|Fennec Air|Gridstone|Helios Labs|Ivory Press|Juno Shipping|Kestrel Media".split("|")
SPORTS = "badminton|rowing|fencing|judo|handball|archery|golf|rugby|sailing|curling|table tennis|water polo".split("|")
DRUGS = "vitamin D|caffeine|melatonin|fish oil|zinc|ibuprofen|green tea|magnesium|probiotics|creatine|aspirin|ginger".split("|")
ORGANS = "sleep|memory|blood pressure|bone density|mood|reaction time|body weight|back pain|hearing|balance|appetite|migraine".split("|")
METHODS = "a survey|a randomized trial|interviews|brain scans|blood tests|a field experiment|diaries|a computer model|eye tracking|motion sensors".split("|")
NUM = lambda lo, hi: (lambda r: str(r.randrange(lo, hi)))
ONE = lambda xs: (lambda r: r.choice(xs))
PEOPLE = [   # a sentence (or two ways to say it), the question for the value, the question for the name
    (["{n} plays the {v}.", "The {v} is {n}'s instrument."], "Which instrument does {n} play?", "Who plays the {v}?", ONE(TOOLS)),
    (["{n} works for {v}.", "{v} employs {n}."], "Which company does {n} work for?", "Who works for {v}?", ONE(FIRMS)),
    (["{n} comes from {v}.", "{n} grew up in {v}."], "Which country does {n} come from?", "Who comes from {v}?", ONE(LANDS)),
    (["{n} was born in {v}.", "In {v}, {n} was born."], "In which year was {n} born?", "Who was born in {v}?", NUM(1930, 2006)),
    (["{n} studied {v}.", "{n} has a degree in {v}."], "What did {n} study?", "Who studied {v}?", ONE(FIELDS)),
    (["{n} owns a {v}.", "The {v} belongs to {n}."], "Which animal does {n} own?", "Who owns the {v}?", ONE(PETS)),
    (["{n}'s favourite dish is {v}.", "{n} likes {v} best."], "What is {n}'s favourite dish?", "Whose favourite dish is {v}?", ONE(FOODS)),
    (["{n} drives a {v} car.", "The {v} car is {n}'s."], "What colour is {n}'s car?", "Who drives the {v} car?", ONE(COLORS)),
    (["{n} finished the race in {v} minutes.", "It took {n} {v} minutes to finish the race."], "How many minutes did {n} need for the race?",
     "Who finished the race in {v} minutes?", NUM(31, 98)),
    (["{n} trains {v} every week.", "{v} is {n}'s sport."], "Which sport does {n} do?", "Who does {v}?", ONE(SPORTS))]
STUDIES = [
    (["The {n} study tested {v} people.", "{v} people took part in the {n} study."], "How many people did the {n} study test?", "Which study tested {v} people?", NUM(12, 960)),
    (["The {n} study looked at {v}.", "The topic of the {n} study was {v}."], "What did the {n} study look at?", "Which study looked at {v}?", ONE(ORGANS)),
    (["The {n} study was done in {v}.", "In {v}, the {n} study was carried out."], "In which country was the {n} study done?", "Which study was done in {v}?", ONE(LANDS)),
    (["The {n} study appeared in {v}.", "The {n} study was published in {v}."], "In which year did the {n} study appear?", "Which study appeared in {v}?", NUM(1994, 2027)),
    (["Participants in the {n} study took {v}.", "The {n} study gave its participants {v}."], "What did participants in the {n} study take?", "In which study did participants take {v}?", ONE(DRUGS)),
    (["The {n} study used {v}.", "The method of the {n} study was {v}."], "Which method did the {n} study use?", "Which study used {v}?", ONE(METHODS)),
    (["The {n} study lasted {v} weeks.", "After {v} weeks, the {n} study ended."], "How many weeks did the {n} study last?", "Which study lasted {v} weeks?", NUM(2, 60)),
    (["The {n} study found an improvement of {v} percent.", "An improvement of {v} percent was found in the {n} study."],
     "What improvement did the {n} study find, in percent?", "Which study found an improvement of {v} percent?", NUM(1, 75))]


def drill(rng, questions=5):
    """{"texts": [one to three], "qs": [(id, question, [answer])]}."""
    studies = rng.random() < 0.5
    n, kinds, texts = rng.randint(2, 5), rng.sample(STUDIES if studies else PEOPLE, rng.randint(2, 3)), rng.randint(1, 3)
    who = rng.sample(LAST if studies else FIRST, n)
    if not studies and rng.random() < 0.3:
        who = [f"{a} {b}" for a, b in zip(who, rng.sample(LAST, n))]
    facts = []
    for k, (says, ask, back, value) in enumerate(kinds):
        vs, way = [], rng.choice(says)
        while len(vs) < n:   # no two the same, so that every question has one answer
            v = value(rng)
            if v not in vs:
                vs.append(v)
        for a, v in zip(who, vs):
            s = (way if rng.random() < 0.8 else rng.choice(says)).format(n=a, v=v)
            facts.append((k, s[0].upper() + s[1:], ask.format(n=a), v, back.format(v=v), f"the {a} study" if studies else a))
    if texts == 1:
        piles = [facts]
    elif rng.random() < 0.5:   # each text one or more kinds of facts about everyone
        home = {k: rng.randrange(texts) for k in range(len(kinds))}
        piles = [[f for f in facts if home[f[0]] == t] for t in range(texts)]
    else:   # each text some of the facts
        piles = [[] for _ in range(texts)]
        for f in facts:
            rng.choice(piles).append(f)
    out = []
    for p in filter(None, piles):
        if rng.random() < 0.5:
            rng.shuffle(p)
        out.append(" ".join(f[1] for f in p))
    qs = [(q, [a]) for _, _, ask, v, back, name in facts for q, a in ((ask, v), (back, name))]
    return {"texts": out, "qs": [(f"drill-{i}", q, a) for i, (q, a) in enumerate(rng.sample(qs, min(questions, len(qs))))]}


if __name__ == "__main__":
    r = random.Random(0)
    for _ in range(4):
        d = drill(r)
        print("\n".join(d["texts"]), *(f"   {q} -> {a[0]}" for _, q, a in d["qs"]), "", sep="\n")
