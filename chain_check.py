"""Chains in words (v18): can one model, reading everything, find the person through a fact, then answer?

The receiver's notes give each person's job through one of that person's facts ("The chef lives in
Lima. The tailor likes the color blue."); the question names a job ("What is the chef's lucky
number?"). Answering takes two steps over the card: find who lives in Lima, then that person's lucky
number. Here one model reads the card and the notes as words, with worked examples in front (DEMO_Q's
people, the jobs of rounds.DEMO_WHO):
  in one step:  Facts: <card>\\nQuestion: <notes> <question>\\nAnswer:                (DEMO_CHAIN)
  two rounds:   round 1, Facts: <card>\\nQuestion: <notes> Who is the chef?\\nAnswer:   (DEMO_WHO)
                round 2, the question with the name it gave: "What is Rutoka's lucky number?" (DEMO_Q)
  name given:   round 2 with the right name, as if round 1 never failed
In words, the two-round conversation of rounds.py comes to "two rounds": the receiver would only
pass the text on.

--task fact asks the same about rounds.py's fact chains: no notes, and the question names the person by
their fact ("What is the lucky number of the person who lives in Lima?"; DEMO_FACT in one step, round 1
"Who lives in Lima?" with rounds.DEMO_REV).

--task boss asks about rounds.py's boss chains (v19): three people, notes that give everyone's boss by name,
and the question asks about the boss of the person with a fact. In one step, Qwen reads the notes and the
whole question (DEMO_BOSS_ONE); in two rounds, round 1 asks "Who lives in Lima?" (rounds.DEMO_REV3), and
round 2 sends the notes with "What is <the name it gave>'s boss's lucky number?" (DEMO_BOSS). Wrong answers
are split into the person's own value (the boss skipped) and anything else.

--who looks only at round 1 of the job chains, Qwen naming the person, three ways:
  as in round 1:  both notes and "Who is the chef?"                        (DEMO_WHO)
  one note:       only the chef's note and "Who is the chef?"               (DEMO_WHO)
  by the fact:    "Who lives in Lima?", the chef's fact without the job     (DEMO_REV, DEMO_WHO's people)

    python3 chain_check.py
    python3 chain_check.py --task fact
    python3 chain_check.py --who
    python3 chain_check.py --task boss
"""
import argparse, random, re, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from cards import ATTRIBUTES, BOSS_NAMED, FACT, PREFIX, make_boss_example, make_chain_example, make_fact_chain_example
from exchange import DEMO_BOSS, DEMO_BOSS_ONE, DEMO_BOSS_WHO, DEMO_CHAIN, DEMO_FACT, DEMO_Q, DEMO_Q3
from rounds import DEMO_REV, DEMO_REV3, DEMO_WHO
from run import answer_words, is_correct, load_frozen, pick_device

BY_FACT = [(r"The (.+?) lives in (.+)\.$", "Who lives in {v}?"),
           (r"The (.+?) likes the color (.+)\.$", "Who likes the color {v}?"),
           (r"The (.+?)'s lucky number is (.+)\.$", "Whose lucky number is {v}?")]
device = pick_device()


def own_note(x):
    """The note about the job asked after: "The chef lives in Lima." for "Who is the chef?"."""
    job = x.who[len("Who is the "):-1]
    return next(s for s in re.split(r"(?<=\.)\s+", x.notes) if s.startswith((f"The {job} ", f"The {job}'s ")))


def by_fact(note):
    """ "The chef lives in Lima." -> "Who lives in Lima?" """
    for pattern, question in BY_FACT:
        m = re.match(pattern, note)
        if m:
            return question.format(v=m.group(2))
    raise ValueError(note)


def who_check(exs):
    tok, model = load_frozen("Qwen/Qwen2.5-0.5B-Instruct", torch.bfloat16, device)
    ways = {"as in round 1": lambda x: (DEMO_WHO, x.notes + " " + x.who),
            "one note": lambda x: (DEMO_WHO, own_note(x) + " " + x.who),
            "by the fact": lambda x: (DEMO_REV, by_fact(own_note(x)))}
    for way, make in ways.items():
        kinds = Counter()
        for x in exs:
            demo, q = make(x)
            word = (answer_words(answer(tok, model, demo, x.card, q), q) or ["-"])[0].capitalize()
            names = set(m.group("name") for m in FACT.finditer(x.card))
            kinds["right" if word == x.name else "the other person" if word in names else "neither"] += 1
        print(f"Qwen, round 1 {way:14s}: " + ", ".join(f"{k} {kinds[k]}" for k in ("right", "the other person", "neither")),
              flush=True)


def first_name(answer_text):
    """The first word of an answer, capitalized: the notes hold every name, so answer_words would drop it."""
    return (re.findall(r"[A-Za-z]+", answer_text) or ["nobody"])[0].capitalize()


def boss_check(exs, only_three=False):
    """The boss chains in words, both models: one step, two rounds, name given, and three rounds (only those
    with only_three)."""
    e = exs[0]
    print("example:", e.card, "|", e.notes, "|", e.question, "->", e.answer, f"({e.name}'s boss {e.boss})", flush=True)
    def verdicts(said, asked):
        v = Counter()
        for x, s, q in zip(exs, said, asked):
            v["right" if is_correct(s, x.answer, q) else "the person's own value" if is_correct(s, x.self_answer, q)
              else "something else"] += 1
        return ", ".join(f"{k} {v[k]}" for k in ("right", "the person's own value", "something else"))
    for name in ("Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"):
        tok, model = load_frozen(name, torch.bfloat16, device)
        short = name.split("/")[1]
        if not only_three:
            asked = [x.notes + " " + x.question for x in exs]
            said = [answer(tok, model, DEMO_BOSS_ONE, x.card, q) for x, q in zip(exs, asked)]
            print(f"{short:24s} in one step: {verdicts(said, asked)}", flush=True)
        who = [answer(tok, model, DEMO_REV3, x.card, x.who) for x in exs]
        named = [(answer_words(w, x.who) or ["nobody"])[0].capitalize() for x, w in zip(exs, who)]
        found = Counter("right" if n == x.name else "another of the three" if n in set(m.group("name") for m in FACT.finditer(x.card))
                        else "not a name" for x, n in zip(exs, named))
        if not only_three:
            asked = [x.notes + " " + BOSS_NAMED[x.kind].format(n=n) for x, n in zip(exs, named)]
            said = [answer(tok, model, DEMO_BOSS, x.card, q) for x, q in zip(exs, asked)]
            print(f"{short:24s} two rounds : round 1 names the right person {found['right']}/300 (another of the three "
                  f"{found['another of the three']}, not a name {found['not a name']}); then {verdicts(said, asked)}", flush=True)
            asked = [x.notes + " " + x.named for x in exs]
            said = [answer(tok, model, DEMO_BOSS, x.card, q) for x, q in zip(exs, asked)]
            print(f"{short:24s} name given : {verdicts(said, asked)}", flush=True)
        # Three rounds: who has the fact (card), who that person's boss is (notes), the boss's value (card).
        on_card = lambda x: set(m.group("name") for m in FACT.finditer(x.card))
        def boss_of(names):
            asked = [x.notes + f" Who is {n}'s boss?" for x, n in zip(exs, names)]
            said = [answer(tok, model, DEMO_BOSS_WHO, x.card, q) for x, q in zip(exs, asked)]
            return [first_name(w) for w in said]
        def value_of(names):
            asked = [ATTRIBUTES[x.kind][1].format(n=n) for x, n in zip(exs, names)]
            return [answer(tok, model, DEMO_Q3, x.card, q) for x, q in zip(exs, asked)], asked
        given = boss_of([x.name for x in exs])
        print(f"{short:24s} boss given the name: right {sum(b == x.boss for x, b in zip(exs, given))}/300, the person "
              f"named {sum(b == x.name for x, b in zip(exs, given))}, the third {sum(b in on_card(x) and b not in (x.boss, x.name) for x, b in zip(exs, given))}",
              flush=True)
        said, asked = value_of([x.boss for x in exs])
        print(f"{short:24s} value given the boss's name: {verdicts(said, asked)}", flush=True)
        bosses = boss_of(named)
        said, asked = value_of(bosses)
        print(f"{short:24s} three rounds: round 2 names the right boss {sum(b == x.boss for x, b in zip(exs, bosses))}/300; "
              f"then {verdicts(said, asked)}", flush=True)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()


@torch.no_grad()
def answer(tok, model, demo, card, question, max_new=8):
    text = demo + PREFIX + card + "\nQuestion: " + question + "\nAnswer:"
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="job", choices=["job", "fact", "boss"])
    p.add_argument("--who", action="store_true", help="round 1 of the job chains alone, three ways")
    p.add_argument("--three", action="store_true", help="--task boss: only the three-round lines")
    args = p.parse_args()
    rng = random.Random(10_000)   # rounds.py's held-out questions
    if args.task == "boss" and not args.who:
        return boss_check([make_boss_example(rng) for _ in range(300)], args.three)
    make = make_chain_example if args.who or args.task == "job" else make_fact_chain_example
    exs = [make(rng) for _ in range(300)]
    if args.who:
        return who_check(exs)
    demo_one, demo_who = (DEMO_FACT, DEMO_REV) if args.task == "fact" else (DEMO_CHAIN, DEMO_WHO)
    asked = lambda x, q: (x.notes + " " if x.notes else "") + q   # what the receiver would send: its notes, then q
    e = exs[0]
    print("example:", e.card, "|", e.notes, "|", e.question, "->", e.answer, flush=True)
    per_kind = lambda ok: "  ".join(f"{k} {sum(o for x, o in zip(exs, ok) if x.kind == k)}/{sum(x.kind == k for x in exs)}"
                                    for k in ATTRIBUTES)
    for name in ("Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"):
        tok, model = load_frozen(name, torch.bfloat16, device)
        short = name.split("/")[1]
        said = [answer(tok, model, demo_one, x.card, asked(x, x.question)) for x in exs]
        ok = [is_correct(s, x.answer, x.question) for x, s in zip(exs, said)]
        other = sum(not k and x.other_answer != x.answer and is_correct(s, x.other_answer, x.question)
                    for x, s, k in zip(exs, said, ok))
        print(f"{short:24s} in one step: {sum(ok)}/300 right, {other} the other person's value  ({per_kind(ok)})", flush=True)
        who = [answer(tok, model, demo_who, x.card, asked(x, x.who)) for x in exs]
        named = [(answer_words(w, asked(x, x.who)) or ["nobody"])[0].capitalize() for x, w in zip(exs, who)]
        said = [answer(tok, model, DEMO_Q, x.card, ATTRIBUTES[x.kind][1].format(n=n)) for x, n in zip(exs, named)]
        ok = [is_correct(s, x.answer, x.question) for x, s in zip(exs, said)]
        print(f"{short:24s} two rounds : round 1 names the right person {sum(n == x.name for x, n in zip(exs, named))}/300, "
              f"then {sum(ok)}/300 right  ({per_kind(ok)})", flush=True)
        said = [answer(tok, model, DEMO_Q, x.card, x.named) for x in exs]
        ok = [is_correct(s, x.answer, x.named) for x, s in zip(exs, said)]
        print(f"{short:24s} name given : {sum(ok)}/300 right  ({per_kind(ok)})", flush=True)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
