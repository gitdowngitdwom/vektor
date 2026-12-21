"""Do crammed vectors hold facts, or only answers to the questions they were written for?

    python3 -I -u probe_cram.py --run runs/cram-b [--configs qa:1,both:1] [--device cpu --dtype float32]

cram.py writes each card's vectors so that Qwen answers that card's eight questions, each worded one
way. This asks the same vectors questions they were never written for:
  original  the eight questions cram.py used (a check that nothing changed on the way here)
  reworded  the same fact in other words: "Which city is Rutoka's home?", "Name the city Rutoka lives in."
  reverse   the value given, the person asked: "Who lives in Hsinchu?" (cards.WHO_HAS); right only if
            the answer names that person and not the other (2 people: a guess gets 50%)
  yes/no    one true and one false statement for every fact: "Does Rutoka live in Tongchuan?"
            (a guess gets 50%)
Every question goes to the vectors, to the card as text (Qwen reading it, one-shot, as in cram.py) and
to the next card's vectors (control: what the question alone gets). Writes probe.jsonl (every answer)
and probe.json (the rates) into the run's directory.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

import run
from run import Receiver, answer_words
from cards import WHO_HAS
from hub import MODELS
from open_hub import OLD, REWORDED, TEMPLATES, eval_set, vocab

REVERSE = {k: q for k, (_, q) in WHO_HAS.items()} | {"word": "Whose lucky word is {v}?"}
YES_NO = {"city": "Does {n} live in {v}?", "color": "Does {n} like the color {v}?",
          "number": "Is {n}'s lucky number {v}?", "word": "Is {n}'s lucky word {v}?"}
KINDS = ("original", "reworded", "reverse", "yes/no")


def questions(ex):
    """(kind of question, question, right answer, wrong answers, fact kind) for every fact on one card."""
    out = []
    for n, fs in ex.facts.items():
        others = [m for m in ex.facts if m != n]
        for k, v in fs.items():
            out.append(("original", TEMPLATES[k][1].format(n=n), v, [], k))
            out += [("reworded", t.format(n=n), v, [], k) for t in REWORDED[k]]
            if all(ex.facts[m][k].lower() != v.lower() for m in others):
                out.append(("reverse", REVERSE[k].format(v=v), n, others, k))
            out.append(("yes/no", YES_NO[k].format(n=n, v=v), "yes", ["no"], k))
            wrong = [ex.facts[m][k] for m in others if ex.facts[m][k].lower() != v.lower()]
            if wrong:
                out.append(("yes/no", YES_NO[k].format(n=n, v=wrong[0]), "no", ["yes"], k))
    return out


def correct(said, question, right, wrong):
    """The right answer among the first three words that do not echo the question, and no wrong one."""
    words = answer_words(said, question)
    return right.lower() in words and not any(w.lower() in words for w in wrong)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="a cram.py output directory")
    p.add_argument("--configs", default="", help="which of its vectors, comma-separated (default: all)")
    p.add_argument("--device", default="auto", help="auto (the GPU if there is one) or cpu")
    p.add_argument("--dtype", default="", help="default: the run's")
    args = p.parse_args()

    rdir = Path(args.run)
    cfg = json.loads((rdir / "config.json").read_text())
    msgs = torch.load(rdir / "msgs.pt")
    keys = args.configs.split(",") if args.configs else list(msgs)
    if cfg["words"] == "old":
        exs = eval_set(OLD, 300, cfg["people"], 10_000, kinds=("city", "color", "number"))[:cfg["cards"]]
    else:
        exs = eval_set(vocab()[cfg["words"]], 300, cfg["people"], 10_000)[:cfg["cards"]]
    device = run.pick_device() if args.device == "auto" else torch.device(args.device)
    R = Receiver(MODELS[cfg["receiver"]], getattr(torch, args.dtype or cfg["dtype"]), device)
    n = len(exs)
    print(f"{n} cards from {rdir}; vectors {keys}; {sum(len(questions(ex)) for ex in exs)} questions per source",
          flush=True)

    tally = {}

    def ask(rows, source, i, item, said):
        kind, q, right, wrong, fact = item
        ok = correct(said, q, right, wrong)
        tally.setdefault(source, {}).setdefault(kind, []).append(ok)
        rows.write(json.dumps({"from": source, "card": i, "kind": kind, "fact": fact, "question": q,
                               "answer": right, "said": said, "ok": ok}) + "\n")

    with open(rdir / "probe.jsonl", "w") as rows, torch.no_grad():
        for i, ex in enumerate(exs):
            for item in questions(ex):
                ask(rows, "text", i, item, R.answer_from_text(ex.card, item[1]))
        for key in keys:
            vecs = msgs[key].to(device)
            for i, ex in enumerate(exs):
                for item in questions(ex):
                    ask(rows, key, i, item, R.greedy(R.prompt(vecs[i], item[1])))
                    ask(rows, key + " control", i, item, R.greedy(R.prompt(vecs[(i + 1) % n], item[1])))
            print(key, "done", flush=True)

    res = {src: {**{k: round(sum(v) / len(v), 4) for k, v in kinds.items()},
                 **{f"{k} n": len(v) for k, v in kinds.items()}} for src, kinds in tally.items()}
    (rdir / "probe.json").write_text(json.dumps(res, indent=1))
    for src, r in res.items():
        print(src.ljust(16), "  ".join(f"{k} {r[k]:6.1%}" for k in KINDS if k in r), flush=True)


if __name__ == "__main__":
    main()
