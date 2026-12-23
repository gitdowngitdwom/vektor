"""Practice in details: questions about any text, made by rules, for the memory maps (real.py --mix).

SQuAD's questions ask for names and dates in encyclopedia articles. A review of studies asks how many took part, what they got and
for how long; through maps that only knew SQuAD, 123 participants became "133" and the PFC the "PNF" (runs/review-practice).
Here every passage of an abstract (data/abstracts/fetch.py) asks for its own details:
  gaps       'Fill in the gap: "Ten elite ___ completed 10 trials"': a number with its unit, a name or short form, or other words
  what next  'What comes right after "and is well below"?'
  numbers    how many took part, which dose, how long, what age, where one pattern finds exactly one answer

    python3 -I gaps.py          # a few passages with their questions
"""
import json, random, re
from pathlib import Path

HERE = Path(__file__).resolve().parent / "data" / "abstracts"
TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
ONES = "one|two|three|four|five|six|seven|eight|nine"
WORD = rf"(?:(?:{TENS})(?:[- ](?:{ONES}))?|{ONES}|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|one hundred)"
NUM = rf"(?:\d{{1,3}}(?:,\d{{3}})+|\d+|{WORD})"
WHO = ("participants|patients|subjects|volunteers|women|men|children|adults|adolescents|students|athletes|players|infants|mothers|nurses|individuals|people|"
       "persons|rats|mice|dogs|birds|bees|animals|females|males|boys|girls|families|households|schools|clinics|hospitals|caregivers|veterans|residents|workers|teachers|couples")
SPAN = r"minutes?|hours?|h|days?|weeks?|months?|years?"
DOSE = r"\d+(?:\.\d+)?\s?(?:mg|g|µg|μg|mcg|IU|mL|ml|mmol|kcal)(?:\s?/\s?(?:kg(?:/(?:day|d))?|day|d|week|h|mL|ml|dose))?"


def passages(text, most):
    """The text in runs of whole sentences of at most `most` characters each, as even as possible."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text)
    k = -(-len(text) // most)
    while True:
        out, goal = [[]], len(text) / k
        for s in parts:
            if out[-1] and len(" ".join(out[-1])) + len(s) / 2 > goal and len(out) < k:
                out.append([])
            out[-1].append(s)
        out = [" ".join(p) for p in out]
        if max(map(len, out)) <= most or k >= len(parts):
            return out
        k += 1


def one(pattern, text, group=1):
    """The match, if the pattern finds exactly one value in the text."""
    found = list(re.finditer(pattern, text, re.I))
    return found[0] if len({m.group(group).lower() for m in found}) == 1 else None


def numbers(text):
    """[(question, answer)] a review would ask, where the answer is not in doubt."""
    out = []
    if m := one(rf"(?<![\w.,-])({NUM})\s+((?:[a-z][\w-]*\s+){{0,4}}?)({WHO})\b", text):
        kind = " ".join((m[2] + m[3]).split())
        out += [(f"How many {kind} took part?", m[1]), (f"How many {kind} were there?", m[1]), (f"How many {m[3]} were in the study?", m[1])]
    if m := one(rf"({DOSE})\s+(?:of\s+)?(?:oral\s+)?([a-zβα][\w-]{{3,}})\b", text):
        if m[2].lower() not in ("daily", "twice", "once", "each", "every", "body", "with", "from", "after", "during", "before", "were", "dose", "doses", "group", "intravenous", "orally", "and"):
            out += [(f"What dose of {m[2]} was given?", m[1]), (f"How much {m[2]} was given?", m[1])]
    if m := one(rf"\b(?:for|over|lasted|during)\s+(?:a period of\s+)?(({NUM})[- ]({SPAN}))\b", text):
        out += [("For how long?", m[1]), (f"For how many {m[3].rstrip('s') + 's' if m[3] != 'h' else 'hours'}?", m[2]), ("How long did it last?", m[1])]
    if m := one(r"\b(?:mean|average|median) age[^\d.;]{0,25}(\d+(?:\.\d+)?)", text):
        out += [("What was the average age?", m[1]), ("How old were they on average?", m[1])]
    if m := one(r"\b(\d+(?:\.\d+)?\s?%)", text):
        out += [("Which percentage is given?", m[1])]
    return out


def digits(text):
    """Number words as digits ("Twenty-nine" and "29" are the same answer)."""
    ones = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
    tens = {w: 10 * i for i, w in enumerate(TENS.split("|"), 2)}
    text = re.sub(rf"\b({TENS})(?:[- ]({ONES}))?\b", lambda m: str(tens[m[1].lower()] + ones.get((m[2] or "zero").lower(), 0)), text, flags=re.I)
    return re.sub(rf"\b({'|'.join(ones)})\b", lambda m: str(ones[m[1].lower()]), text, flags=re.I)


BARE = lambda w: w.strip(".,;:()[]\"'“”‘’")


def gap(rng, text):
    """(question, answer) from one sentence of the text."""
    words = rng.choice([s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text) if len(s.split()) >= 8] or [text]).split()
    n = len(words)
    exact = [i for i in range(1, n) if re.search(r"\d", words[i])]
    names = [i for i in range(1, n) if re.search(r"^[(\[]?[A-Z]", words[i]) or re.search(r"[a-z][A-Z]", words[i])]
    kind = rng.random()
    if kind < 0.45 and exact:   # a number, often with what follows it
        i = rng.choice(exact)
        j = min(n, i + rng.choice((1, 2, 2, 3)))
        if words[i][-1] in ".,;:)":
            j = i + 1
    elif kind < 0.65 and names:   # a name or a short form, whole
        i = j = rng.choice(names)
        while i - 1 in names and words[i - 1][-1] not in ".,;:)":
            i -= 1
        while j in names and j < i + 6:
            j += 1
            if words[j - 1][-1] in ".,;:)":
                break
    else:
        i = rng.randrange(1, n)
        j = min(n, i + rng.randint(1, 4))
    said = BARE(" ".join(words[i:j]))
    before = " ".join(words[max(0, i - rng.randint(4, 10)):i])
    after = " ".join(words[j:j + rng.randint(3, 8)])
    if not said or len(said) > 60:
        return None
    if rng.random() < 0.25 and len(before.split()) >= 4:
        return rng.choice(('What comes right after "{b}"?', 'How does this go on: "{b} ..."?')).format(b=before), said
    ask = ['Fill in the gap: "{b} ___ {a}"', 'What is missing here: "{b} ___ {a}"?', 'Which words belong in the gap: "{b} ___ {a}"?']
    if re.search(r"\d", said):
        ask.append('Which number belongs in the gap: "{b} ___ {a}"?')
    return rng.choice(ask).format(b=before, a=after).replace(' "', ' "').replace('___ "', '___"'), said


def quiz(rng, text, n=8):
    """n questions about the text's details: [(id, question, [answer])]. The title is not asked about, only the passage."""
    head, _, body = text.partition(": ")
    asks = numbers(body)
    asks = rng.sample(asks, min(len(asks), n // 3))
    for _ in range(4 * n):
        if len(asks) >= n:
            break
        if (g := gap(rng, body)) and g[1] not in {a for _, a in asks}:
            asks.append(g)
    return [(f"gap {i}", q, [a]) for i, (q, a) in enumerate(asks)]


def facts(rng, text, n=3):
    """At most n of the questions of numbers(), no two with the same answer: [(id, question, [answer])]."""
    asks = {}
    for q, a in rng.sample(got := numbers(text.partition(": ")[2]), len(got)):
        asks.setdefault(a, q)
    return [(f"number {i}", q, [a]) for i, (a, q) in enumerate(list(asks.items())[:n])]


def covid(papers="dev", most=1500):
    """People's questions about research papers, from 60 of them to choose maps with (dev) or from the rest, for the end (test): COVID-QA (data/covid/COVID-QA.json, Apache 2.0, https://github.com/deepset-ai/COVID-QA),
    questions by biomedical experts on 147 openly licensed papers. As [{"title", "id", "text": title and passage, "qs"}]: every passage of at
    most `most` characters that holds the answers, of at most five words, to some of them. Never trained on."""
    out = []
    for a in json.load(open(HERE.parent / "covid" / "COVID-QA.json"))["data"]:
        for p in a["paragraphs"]:
            whole = " ".join(p["context"].split())
            title = " ".join(next(line for line in p["context"].split("\n") if line.strip()).split())[:250]
            start, places = 0, []
            for part in passages(whole, most):
                places.append((start, start + len(part), part))
                start += len(part) + 1
            found = {}
            for q in p["qas"]:
                said = " ".join(q["answers"][0]["text"].split())
                at = whole.find(said, max(0, len(" ".join(p["context"][:q["answers"][0]["answer_start"]].split())) - 2))
                if 0 < len(BARE(said).split()) <= 5 and at >= 0:
                    n = next((i for i, (s, e, _) in enumerate(places) if s <= at and at + len(said) <= e), None)
                    if n is not None:
                        found.setdefault(n, []).append((f"covid {q['id']}", " ".join(q["question"].split()), [BARE(said)]))
            out += [{"title": title, "id": str(p.get("document_id", title)), "text": f"{title.replace(': ', ' - ')}: {places[n][2]}", "qs": qs} for n, qs in sorted(found.items())]
    names = sorted({e["title"] for e in out})
    random.Random(5).shuffle(names)
    mine = set(names[:60] if papers == "dev" else names[60:])
    return [e for e in out if e["title"] in mine]


def load(most=900, keep_out=()):
    """[{"title", "text": title and passage, "id"}] from the abstracts, but for those in keep_out (Europe PMC ids)."""
    out, seen = [], set(keep_out)
    for e in (json.loads(line) for f in sorted(HERE.glob("*.jsonl")) for line in open(f)):
        if e["id"] not in seen and len(e["title"]) <= 250:
            seen.add(e["id"])
            out += [{"title": e["title"], "id": e["id"], "text": f"{e['title'].replace(': ', ' - ')}: {p}"} for p in passages(e["text"], most) if len(p) >= 200]
    return out


if __name__ == "__main__":
    pool, rng = load(), random.Random(4)
    print(len(pool), "passages of", len({p["id"] for p in pool}), "abstracts")
    got = [numbers(p["text"].partition(": ")[2]) for p in rng.sample(pool, 1000)]
    print("of 1,000 passages,", sum(map(bool, got)), "answer a question of a review by rule")
    for p in rng.sample(pool, 5):
        print("\n" + p["text"])
        for _, q, a in quiz(rng, p["text"]):
            print("  ", q, "->", a[0])
