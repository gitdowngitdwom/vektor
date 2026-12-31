"""Do the signs carry the question? Two questions about the same paragraph, the same name in the message, and only the signs are different.

Until now the control was a stranger's signs: with them SmolLM2 gives wrong answers. That shows that the signs matter, but not that they say what they should. SQuAD's dev set has paragraphs about which people asked several questions. From
each of 300 paragraphs come two with different answers. Qwen has the question alone, SmolLM2 the paragraph. Both have practised on questions of this kind, from the other part of SQuAD (together.py: the
signs come from the Qwen that has learned it there; the one that plans conversations has never practised single questions). The right paragraph is given, so SmolLM2 may not say "nothing".

  the title alone                   both messages of a pair are the same, so at most one of the two answers can be right
  the title and the signs           both messages have the same words. If both answers are right, the signs have told the two questions apart
  the title and the question        the same in English
  words of one, signs of the other  the words that Qwen points at in one question, and beside them the signs of the other one: whom does SmolLM2 follow?
  it knows one question             and what if the question itself stands in front of it, with its words, and the signs belong to the other one (knows.py)?

    python3 -I swap.py --out runs/swap          # some ten minutes on the Mac's card, half an hour with --cpu
"""
import argparse, json, random, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import Asker
from reply import ASK, NAME, NOTHING, SHORT, SIGNS, Answerer
from want import DEPTHS

OWN_SIGNS, OTHERS = "words and signs of the same question", "words of one question, signs of the other"
KNOWS, KNOWS_WORDS, AGAINST = "it knows the question: words and signs", "it knows the question: words alone", "it knows one question and hears its words, but the signs of the other"


def pairs(many):
    """[(paragraph, title, (question, accepted answers), (question, accepted answers))], one pair per paragraph. Neither answer stands in the other one, and neither stands in one of the two questions."""
    from real import load, norm
    rng, some = random.Random(0), []
    arts = load("dev", 2, 1500)
    for p in rng.sample([p for t in sorted(arts) for p in arts[t]], sum(map(len, arts.values()))):
        inside = lambda a, t: f" {norm(a)} " in f" {norm(t)} "
        two = [((q1, a1), (q2, a2)) for n, (_, q1, a1) in enumerate(p["qs"]) for _, q2, a2 in p["qs"][n + 1:] if not any(inside(a, b) or inside(b, a) for a in a1 for b in a2) and not any(inside(a, q) for a in [*a1, *a2] for q in (q1, q2))]
        if two:
            some.append((p["text"], p["title"].replace("_", " "), *rng.choice(two)))
        if len(some) == many:
            break
    return some


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/swap")
    p.add_argument("--run", default="runs/one-look", help="the one that points at words, the one that says what is wanted, and the one that answers (onelook.py)")
    p.add_argument("--knows", default="runs/knows", help="the one that answers when it knows the question, too (knows.py)")
    p.add_argument("--many", type=int, default=300, help="so many paragraphs, with two questions each")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from knows import WHOLE_SIGNS, WHOLE_WORDS, reader
    from real import grade
    from together import Thinker
    out, run, t0 = Path(args.out), Path(args.run), time.time()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    some = pairs(args.many)
    asks = [{"q": q, "gold": gold, "other": other, "text": text, "title": title} for text, title, (q1, a1), (q2, a2) in some for q, gold, other in ((q1, a1, a2), (q2, a2, a1))]   # the two of a pair stand side by side
    A = Asker(SimpleNamespace(rank=16, cpu=args.cpu), torch.load(run / "asker.pt"))
    for x, g in zip(asks, A.looks([(x["q"], []) for x in asks])):
        x["words"] = g["words"]
    size, dev = A.size, A.dev
    del A
    T = Thinker(dev, 16, torch.load(run / "thinker.pt"))
    with torch.no_grad():
        minds = T.all([T.head + T.ask(x["q"]) for x in asks]).float()
    del T
    twin = [asks[i ^ 1] for i in range(len(asks))]
    said = {}

    def answers(B, name, way, rows):
        """Behind the right paragraph, and not "nothing"."""
        B.cut, says = (lambda t: B.enc(t)[:900]), B.model.generate
        mute = [B.enc(t)[0] for t in (f" {NOTHING}", f" {NOTHING.capitalize()}", NOTHING)]
        B.model.generate = lambda **kw: says(**kw, suppress_tokens=mute)
        said[name] = [a for a, *_ in B.answers([(way, x, y["text"]) for x, y in zip(rows, asks)], "test")]
        B.model.generate = says
        print(f"{name}: {(time.time() - t0) / 60:.1f} minutes", flush=True)
    B = Answerer(SimpleNamespace(who="S", ways=f"{SIGNS};{ASK};{SHORT};{NAME}", into="20,22,24", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * size)}]}, torch.load(run / "answerer.pt"))
    with torch.no_grad():
        z = B.signs.numbers(minds.to(dev))
        for x, v, k in zip(asks, z.flatten(1).cpu(), B.signs.kinds(z).tolist()):
            x["signs"], x["kinds"] = v, k
    message = lambda x, y, words: {"name": words, "short": words, "q": x["q"], "numbers": y["signs"], "whole": x["q"], "known": []}   # the words of x, the signs of y
    answers(B, "the title alone", NAME, [message(x, x, x["title"]) for x in asks])
    answers(B, "the title and the signs", SIGNS, [message(x, x, x["title"]) for x in asks])
    answers(B, "the title and the question", ASK, [message(x, x, x["title"]) for x in asks])
    answers(B, "words alone", SHORT, [message(x, x, x["words"]) for x in asks])
    answers(B, OWN_SIGNS, SIGNS, [message(x, x, x["words"]) for x in asks])
    answers(B, OTHERS, SIGNS, [message(x, y, x["words"]) for x, y in zip(asks, twin)])
    del B
    B = reader(args, torch.load(Path(args.knows) / "answerer.pt"))
    answers(B, KNOWS_WORDS, WHOLE_WORDS, [message(x, x, x["words"]) for x in asks])
    answers(B, KNOWS, WHOLE_SIGNS, [message(x, x, x["words"]) for x in asks])
    answers(B, AGAINST, WHOLE_SIGNS, [message(x, y, x["words"]) for x, y in zip(asks, twin)])
    rng, res = np.random.default_rng(0), {"pairs": len(some), "ways": {}}
    pick = rng.integers(0, len(some), (20000, len(some)))

    def spread(v):
        """A share of all pairs, in percent, with its range (95%); whole pairs are drawn again."""
        m = v[pick].mean(1)
        return [100 * float(x) for x in (v.mean(), *np.quantile(m, (0.025, 0.975)))]
    for name, got in said.items():
        own, other = (np.array([float(grade(a, x[k])[0]) for a, x in zip(got, asks)]).reshape(-1, 2) for k in ("gold", "other"))
        res["ways"][name] = {"answers this question": spread(own.mean(1)), "answers the other one": spread(other.mean(1)), "both of a pair right": spread(own.min(1)), "each": own.tolist(), "each, the other one": other.tolist()}
        r = res["ways"][name]
        print(f"{name:72s} answers this question {r['answers this question'][0]:.1f}%, the other one {r['answers the other one'][0]:.1f}%, both of a pair right {r['both of a pair right'][0]:.1f}%", flush=True)
    (out / "answers.jsonl").write_text("".join(json.dumps({"title": x["title"], "q": x["q"], "gold": x["gold"], "words": x["words"], "signs": x["kinds"], **{n: v[i] for n, v in said.items()}}, ensure_ascii=False) + "\n" for i, x in enumerate(asks)))
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
