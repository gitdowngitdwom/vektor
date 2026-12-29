"""Longer questions for the asker's practice, put together from the steps of shorter ones, as MuSiQue's own were (https://arxiv.org/abs/2108.00573).

Of the 16,105 chains that converse.py's asker practises on only 336 have four turns, and a third of the conversations need four. So: take the last step of some chain ("Where did New Haven pizza style originate from?"), and instead of
the name in it say how one gets there, over two or three facts from other chains or from 2WikiMultihopQA: "Where did the city where the director of ... was born pizza style originate from?" Nobody would put it like that, but what has
to be asked first, second and third is known exactly. Nothing that is asked in the test, or among the watched, is used.

    python3 -I chains.py --out runs/converse-2          # composed.pt, for converse.py --ask --composed (a minute, no model)
"""
import argparse, json, random, re, sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import ASKING, plain

FACT = re.compile(r"^(.{2,80}?): ([a-z][a-z ]{2,60})$")   # "James Dwight Dana: place of death"
SAY = {   # how to speak of what a fact leads to; everything else is "the ... of ..."
    "director": ("the director of {}", "the person who directed {}", "{}'s director"), "performer": ("the performer of {}", "the artist who performed {}", "the singer of {}"), "composer": ("the composer of {}", "the person who composed {}"),
    "spouse": ("the spouse of {}", "{}'s spouse", "the person {} was married to"), "father": ("the father of {}", "{}'s father"), "mother": ("the mother of {}", "{}'s mother"), "child": ("the child of {}", "{}'s child"), "sibling": ("the sibling of {}", "{}'s sibling"),
    "place of birth": ("the place where {} was born", "the birthplace of {}", "{}'s birthplace", "the city where {} was born"), "place of death": ("the place where {} died", "the city where {} died", "{}'s place of death"), "place of burial": ("the place where {} is buried",),
    "country of citizenship": ("the country {} is a citizen of", "the country of citizenship of {}", "the country {} comes from"), "country": ("the country where {} is located", "the country {} is in", "the country that contains {}"),
    "located in the administrative territorial entity": ("the place where {} is located", "the administrative territorial entity {} is located in", "the state where {} is located", "the county where {} is located"), "location": ("the location of {}", "the place where {} is"),
    "shares border with": ("the place that shares a border with {}", "the region bordering {}"), "part of": ("what {} is part of", "the group {} is part of"), "employer": ("the employer of {}", "the organization {} works for"), "educated at": ("the school {} attended", "the university where {} was educated"),
    "member of sports team": ("the team {} plays for", "{}'s team"), "author": ("the author of {}", "the person who wrote {}"), "headquarters location": ("the city where {} is headquartered", "the headquarters location of {}"), "record label": ("the record label of {}", "{}'s record label"),
    "cast member": ("the cast member of {}", "the actor who appears in {}"), "capital": ("the capital of {}", "{}'s capital"), "capital of": ("the place {} is the capital of",), "location of formation": ("the city where {} was formed",), "owned by": ("the owner of {}", "the company that owns {}"),
    "founded by": ("the founder of {}", "the person who founded {}"), "continent": ("the continent where {} is located", "the continent {} is on"), "screenwriter": ("the screenwriter of {}", "the person who wrote the script of {}"), "original broadcaster": ("the original broadcaster of {}", "the network that first aired {}"),
    "lyrics by": ("the person who wrote the lyrics of {}",), "creator": ("the creator of {}", "the person who created {}"), "producer": ("the producer of {}",), "located in or next to body of water": ("the body of water by {}", "the body of water where {} is located"), "publisher": ("the publisher of {}", "the company that published {}"),
    "manufacturer": ("the manufacturer of {}", "the company that made {}"), "named after": ("the person {} is named after", "what {} is named after"), "residence": ("the place where {} lives",), "developer": ("the developer of {}",), "award received": ("the award {} received",), "cause of death": ("the cause of {}'s death",),
    "mouth of the watercourse": ("the body of water {} flows into",), "member of political party": ("the party {} belongs to",), "military branch": ("the military branch {} served in",), "genre": ("the genre of {}",), "language of work or name": ("the language of {}",)}
ASK = {   # a fact as the last step: a question of its own
    "place of birth": ("Where was {} born?", "What is the birthplace of {}?"), "place of death": ("Where did {} die?", "In what city did {} die?"), "date of birth": ("When was {} born?", "What is the date of birth of {}?"), "date of death": ("When did {} die?", "What is the date of death of {}?"),
    "spouse": ("Who is the spouse of {}?", "Who was {} married to?"), "country of citizenship": ("What country is {} from?", "What is the nationality of {}?"), "country": ("What country is {} in?", "In what country is {}?"), "director": ("Who directed {}?",), "performer": ("Who performed {}?", "Who is the performer of {}?"),
    "located in the administrative territorial entity": ("Where is {} located?", "In which state is {}?", "What county is {} in?"), "shares border with": ("What shares a border with {}?",), "capital": ("What is the capital of {}?",), "father": ("Who is the father of {}?",), "mother": ("Who is the mother of {}?",), "educated at": ("Where was {} educated?",),
    "headquarters location": ("Where is {} headquartered?",), "record label": ("What label was {} signed to?",), "founded by": ("Who founded {}?",), "cause of death": ("How did {} die?", "Why did {} die?")}



def named(q):
    """A question as a name for its answer: "Who fathered Vasco da Gama?" is "the person who fathered Vasco da Gama". None if none of the plain patterns fits."""
    q = re.sub(r"\s+", " ", q).strip(" ?.")
    for pattern, how in ((r"(?:who|what|which one) (?:is|was|are|were) (the .+)", "{0}"), (r"(?:who|what) (?:is|was) (.+?'s .+)", "{0}"), (r"where (?:was|were) (.+) (born|formed|founded|filmed|educated|buried|made|created|raised|recorded)", "the place where {0} was {1}"),
                         (r"where (?:is|are) (.+?)(?: located| based| headquartered| situated)?", "the place where {0} is located"), (r"where (?:did|does|do) (.+) (die|live|originate|come from|take place|play|work|start|begin|end)", "the place where {0} {1}s"),
                         (r"(?:in )?(?:what|which) (country|city|state|county|continent|region|district|province|town|territory|area|borough|municipality) (?:is|was) (.+?)(?: located| based| headquartered| situated)?(?: in)?", "the {0} where {1} is located"),
                         (r"(?:what|which) (country|city|state|county|continent|region|company|team|band|organization|record label|label|network|school|university|person|artist|singer|actor|actress|president|king|language|river|party) (.+)", "the {0} that {1}"),
                         (r"who (?!are |were )(.+)", "the person who {0}")):
        m = re.fullmatch(pattern, q, re.I)
        if m:
            return how.format(*m.groups())
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--three", type=int, default=9000)
    p.add_argument("--four", type=int, default=9000)
    p.add_argument("--alike", type=int, default=12, help="so often at most the same last step, and the same fact")
    args = p.parse_args()
    args.behind = {2: 2, 3: 6}   # so many further steps behind a question of two turns, and of three
    import torch
    out, rng = Path(args.out), random.Random(0)
    z = torch.load(out / "chains.pt")
    texts, many, often = z["texts"], len(z["texts"]), Counter(w for t in z["texts"] for w in set(plain(t)))
    test = {t["ask"].lower() for side in ("watched", "test") for c in z[side] for t in c["turns"]}
    facts, last, clean = {}, [], lambda t: t.strip(" .")
    for c in z["practice"]:
        for t in c["turns"]:
            if t["ask"].lower() in test:
                continue
            m = FACT.match(t["ask"])
            if m and len(clean(t["a"])) > 2:
                facts.setdefault(clean(t["a"]).lower(), []).append((m[1], m[2], clean(t["a"]), t["ask"], t["text"], texts[t["text"]]))
            of = (m and [m[1]] or [clean(k) for k in t["known"] if re.search(r"(?<!\w)" + re.escape(clean(k)) + r"(?!\w)", t["ask"], re.I)])[:1]
            for e in of:
                if len(e) > 2:
                    last.append((e, t, m and m[2]))
            name = None if m else named(t["ask"])
            if name and 2 < len(clean(t["a"])) < 40:   # (in the name stands what this step is about; a first step is about nothing that could be put in other words)
                facts.setdefault(clean(t["a"]).lower(), []).append((of[0] if of else "", (name, of[0] if of else None), clean(t["a"]), t["ask"], t["text"], texts[t["text"]]))
    for r in map(json.loads, open("data/2wiki/steps.jsonl")):
        for (a, what, b), text in zip(r["steps"], r["texts"]):
            a = re.sub(r"\s*\(.*?\)\s*$", "", a)
            if f"{a}: {what}".lower() not in test:
                facts.setdefault(clean(b).lower(), []).append((a, what, clean(b), f"{a}: {what}", -1, text))
    back = {1: set(facts)}   # to which names one can get over one fact, over two, over three
    for n in (2, 3):
        back[n] = {k for k, some in facts.items() if any(f[0].lower() in back[n - 1] for f in some)}
    last_all, last = last, [x for x in last if x[0].lower() in back[2]]
    used, some, tries = Counter(), [], 0
    want = {3: args.three, 4: args.four}
    while any(want.values()) and tries < 1_000_000:
        tries += 1
        n = rng.choice([k for k, v in want.items() if v])
        e, t, what = rng.choice(last)
        if used[t["ask"]] >= args.alike or e.lower() not in back[n - 1]:
            continue
        way, at, seen = [], e, {e.lower(), clean(t["a"]).lower()}
        while len(way) < n - 1:   # from the last step back to where one can begin
            more = [f for f in facts.get(at.lower(), ()) if f[0].lower() not in seen and used[f[3]] < args.alike and f[1] != (way[-1][1] if way else what) and (len(way) == n - 2 or f[0] and f[0].lower() in back[n - 2 - len(way)])]
            if not more:
                break
            by = {}
            for f in more:   # every kind of fact as often as every other
                by.setdefault(f[1] if isinstance(f[1], str) else "", []).append(f)
            f = rng.choice(by[rng.choice(list(by))])
            way.append(f)
            seen.add(f[0].lower())
            at = f[0]
        if len(way) < n - 1:
            continue
        way, name = way[::-1], None
        for f in way:
            if isinstance(f[1], str):
                name = rng.choice(SAY.get(f[1], ("the " + f[1] + " of {}",))).format(name or f[0])
            else:
                name = f[1][0] if name is None or not f[1][1] else re.sub(r"(?<!\w)" + re.escape(f[1][1]) + r"(?!\w)", lambda _: name, f[1][0], count=1, flags=re.I)
        q = rng.choice(ASK.get(what, ("What is the " + what + " of {}?",))).format(name) if what else re.sub(r"(?<!\w)" + re.escape(e) + r"(?!\w)", lambda _: name, t["ask"], count=1, flags=re.I)
        q = q[0].upper() + q[1:]
        known, turns = [], []
        for ask, a, text, passage in [*((f[3], f[2], f[4], f[5]) for f in way), (t["ask"], t["a"], t["text"], texts[t["text"]])]:
            here, inside = set(plain(" ".join([q, *known]))), set(plain(passage))
            words = [w for w in dict.fromkeys(plain(ask)) if w in here and (often[w] < 0.1 * many or w in ASKING)]
            turns.append({"known": known[:], "ask": ask, "text": text, "a": a, "words": words, "names": [w for w in words if w in inside and often[w] < 0.01 * many], "wrong": [], **({"passage": passage} if text < 0 else {})})
            known.append(clean(a))
        for ask in {x["ask"] for x in turns}:
            used[ask] += 1
        some.append({"q": q, "gold": [t["a"]], "turns": turns, "known": known})
        want[n] -= 1
    # and a whole question, with one step more behind it: its answer is what that step is about
    about = {}
    for e, t, what in last_all:
        about.setdefault(e.lower(), []).append((t["ask"], t["a"], t["text"], texts[t["text"]], what, e))
    for f in (f for rows in facts.values() for f in rows):
        if isinstance(f[1], str) and (f[0].lower() not in about or len(about[f[0].lower()]) < 200):
            about.setdefault(f[0].lower(), []).append((f[3], f[2], f[4], f[5], f[1], f[0]))
    behind, fits = Counter(), 0
    for c in rng.sample(z["practice"], len(z["practice"])):
        end, name = clean(c["turns"][-1]["a"]), named(c["q"])
        if name is None or end.lower() not in about or len(c["turns"]) > 3:
            continue
        fits += 1
        for ask, a, text, passage, what, e in rng.sample(about[end.lower()], min(len(about[end.lower()]), args.behind[len(c["turns"])])):
            if clean(a).lower() in {end.lower(), *(clean(t["a"]).lower() for t in c["turns"])} or used[ask] >= args.alike or any(t["ask"] == ask for t in c["turns"]):
                continue
            q = rng.choice(ASK.get(what, ("What is the " + what + " of {}?",))).format(name) if what else re.sub(r"(?<!\w)" + re.escape(e) + r"(?!\w)", lambda _: name, ask, count=1, flags=re.I)
            q, known, turns = q[0].upper() + q[1:], [], []
            for ask_, a_, text_, passage_ in [*((t["ask"], t["a"], t["text"], texts[t["text"]]) for t in c["turns"]), (ask, a, text, passage)]:
                here, inside = set(plain(" ".join([q, *known]))), set(plain(passage_))
                words = [w for w in dict.fromkeys(plain(ask_)) if w in here and (often[w] < 0.1 * many or w in ASKING)]
                turns.append({"known": known[:], "ask": ask_, "text": text_, "a": a_, "words": words, "names": [w for w in words if w in inside and often[w] < 0.01 * many], "wrong": [], **({"passage": passage_} if text_ < 0 else {})})
                known.append(clean(a_))
            if any(t["ask"].lower() in test for t in turns):
                continue
            used[ask] += 1
            behind[len(turns)] += 1
            some.append({"q": q, "gold": [a], "turns": turns, "known": known, "behind": True})
    print(f"{fits} questions that can be a name for their answer; with one step more {dict(behind)}")
    print("\n".join("  " + c["q"] + " | " + " || ".join(f"{t['ask']} -> {t['a']} [{' '.join(t['names'])}]" for t in c["turns"]) for c in rng.sample([c for c in some if c.get("behind")], 12)))
    rng.shuffle(some)
    torch.save(some, out / "composed.pt")
    print(f"{sum(map(len, facts.values()))} facts, {len(last)} last steps; made {Counter(len(c['turns']) for c in some)} in {tries} tries; {np.mean([bool(FACT.match(t['ask'])) for c in some for t in c['turns']]):.0%} of the steps are plain facts")
    for c in some[:10]:
        print(" ", c["q"], "|", " || ".join(f"{t['ask']} -> {t['a']} [{' '.join(t['names'])}]" for t in c["turns"]))
    print("done", flush=True)


if __name__ == "__main__":
    main()
