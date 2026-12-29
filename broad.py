"""A language should be practised on everything that it is to say. together.py had one kind of question: two steps, Wikipedia, and Qwen always with a first text in front of it. elsewhere.py shows what becomes of the signs outside that. Here as many
questions of another kind join them: what people asked about single paragraphs of Wikipedia (SQuAD's training part, one step), and Qwen has nothing but the question. It writes a name with the pen that it has practised (writer.py), one, greedily.

    python3 -I broad.py --out runs/reply-broad --cpu     # an hour and a half

And a third kind: the turns of a conversation (converse.py, MuSiQue). There nobody hands Qwen the next question. It has a question that takes several steps and what is known so far, and has to have in mind what is needed next. The signs should say
that; the opponent is the next question in English. The name is made of the words among question and answers that name something and stand in the passage.

    python3 -I broad.py --out runs/reply-three --reply runs/reply-broad --turns 24000 --keep 12000,22000 --point --cpu     # so many turns, and so many of the two-step and of the one-step questions (a quarter of an hour)

What signs cannot say is a second name ("What role did an actress from The Secret of NIMH play in A Patch of Blue?"). With --point the names of the question that Qwen's state points at (converse.py) stand beside the one that it writes. And every question
gets the message of the rival that needs only one look, too: the name, and the words of the question that belong to what is needed next, pointed at.

Afterwards together.py goes on with --reply runs/reply-three, and elsewhere.py and converse.py --speaks test it on questions that it has not practised on.
"""
import argparse, json, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def beside(name, pointed):
    """The written name, and what is pointed at beside it."""
    from converse import plain
    have = set(plain(name))
    return "; ".join(n for n in (name, " ".join(w for w in pointed.split() if not set(plain(w)) <= have)) if n)


def turns(args):
    import torch
    from converse import Asker, plain
    from transformers import AutoTokenizer
    from want import VOCABULARIES
    out, rng = Path(args.out), random.Random(0)
    out.mkdir(parents=True, exist_ok=True)
    z, c = torch.load(Path(args.reply) / "questions.pt", weights_only=False), torch.load(args.chains)
    A = object.__new__(Asker)   # (only for what it has in front of it)
    A.tok = AutoTokenizer.from_pretrained(VOCABULARIES["Q"])
    base = len(z["texts"])

    def rows(chains, watched):
        some = []
        for x in chains:
            for t in x["turns"]:
                front, _, _, words = A.context(x["q"], t["known"])
                name, short = (A.pointed(front, words, [bool(set(plain(front[u:v])) & set(t[k])) for u, v in words]) for k in ("names", "words"))
                some.append({"q": t["ask"], "gold": [t["a"]], "start": None, "front": front, "whole": x["q"], "known": t["known"], "end": base + t["text"], "name": name, "short": short, "place": None, "wrong": [base + w for w in rng.sample(t["wrong"], min(5, len(t["wrong"])))], "watched": watched, "kind": "a turn"})
        return some
    new, seen = rng.sample(rows(c["practice"], False), args.turns), rng.sample(rows(c["watched"], True), args.watch)
    blank = torch.zeros_like(z["practice"][0]["mind"])   # (together.py --thinker works out what Qwen has in mind before it begins)
    for x in new + seen:
        x["mind"] = blank
    kinds, keep = ("two steps", "one step"), [int(n) for n in args.keep.split(",")]
    held = [x for k in kinds for x in [y for y in z["practice"] if y["watched"] and y["kind"] == k][:args.watch]] + seen
    rest = [x for k, n in zip(kinds, keep) for x in rng.sample([y for y in z["practice"] if not y["watched"] and y["kind"] == k], n)] + new
    test = z["test"]
    if args.point:
        P = Asker(args, torch.load(args.asker))
        for some in (held, rest, test):
            those = [x for x in some if "front" not in x]
            for x, g in zip(those, P.looks([(x["q"], [x["name"]] if x["start"] is not None else []) for x in those])):   # (who has read a first text knows the name that leads on)
                x["name"], x["short"] = beside(x["name"], g["names"]), beside(x["name"], g["words"])
            print(f"{len(those)} questions, {sum('; ' in x['name'] for x in those)} have more than one name; {[(x['q'], x['name']) for x in those[:4]]}", flush=True)
    torch.save({**z, "practice": held + rest, "texts": z["texts"] + c["texts"], "test": test}, out / ".questions.new")
    (out / ".questions.new").replace(out / "questions.pt")
    for f in ("found.pt", "found.json"):
        if not (out / f).exists():
            (out / f).symlink_to(Path("..") / Path(args.reply).name / f)
    print(f"{len(held)} watched, {len(rest)} to learn from: {keep} and {len(new)} turns; for example {[{k: x[k] for k in ('front', 'q', 'name', 'gold')} for x in new[:3]]}\ndone", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--reply", default="runs/reply-more", help="the questions so far, and what SmolLM2 has learned from them")
    p.add_argument("--thinker", default="", help="Qwen has this addition by now (its thoughts of the new questions are worked out with it)")
    p.add_argument("--pen", default="runs/writer/lora.pt")
    p.add_argument("--many", type=int, default=29000)
    p.add_argument("--watch", type=int, default=193)
    p.add_argument("--turns", type=int, default=0, help="add so many turns of conversations instead")
    p.add_argument("--keep", default="12000,22000", help="with --turns: so many of the questions of --reply, by kind")
    p.add_argument("--chains", default="runs/converse/chains.pt")
    p.add_argument("--point", action="store_true", help="with --turns: the names of the question that Qwen's state points at stand beside the one that it writes")
    p.add_argument("--asker", default="runs/converse/asker.pt", help="who points")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.turns:
        return turns(args)
    import torch
    import writer
    from real import load
    from together import Thinker
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vote import PROMPTS
    from want import VOCABULARIES
    out, rng, t0 = Path(args.out), random.Random(0), time.time()
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    z = torch.load(Path(args.reply) / "questions.pt", weights_only=False)
    texts, arts, some = list(z["texts"]), load("train", 1, 1200), []
    order = rng.sample(sorted(arts), len(arts))
    apart = set(order[:20])   # the watched questions come from articles of their own
    for t in order:
        at = range(len(texts), len(texts) + len(arts[t]))
        texts += [e["text"] for e in arts[t]]
        for i, e in zip(at, arts[t]):
            for _, q, gold in rng.sample(e["qs"], min(2, len(e["qs"]))):
                some.append({"q": q, "gold": gold, "start": None, "end": i, "short": "", "place": None, "wrong": rng.sample([j for j in at if j != i], min(5, len(at) - 1)), "watched": t in apart, "kind": "one step"})
    watched, rest = ([x for x in some if x["watched"] == w] for w in (True, False))
    some = rng.sample(watched, args.watch) + rng.sample(rest, min(args.many, len(rest)))
    print(f"{len(some) - args.watch} new questions about {len({x['end'] for x in some})} paragraphs, {args.watch} watched ones from {len(apart)} other articles; {len(texts)} texts", flush=True)
    tok, pen = AutoTokenizer.from_pretrained(VOCABULARIES["Q"]), AutoModelForCausalLM.from_pretrained(VOCABULARIES["Q"], dtype=torch.float32 if dev.type == "cpu" else torch.bfloat16).to(dev).eval()
    writer.add(pen, 16, dev, torch.load(args.pen))
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    for c in range(0, len(some), 2000):
        part = some[c:c + 2000]
        for x, s in zip(part, writer.write(tok, pen, [{"ids": enc(PROMPTS["one"][0]) + enc(writer.ASK.format(q=x["q"]))} for x in part], dev, at_once=32)):
            x["name"] = s
        print(f"  {c + len(part)} names, for example {[(x['q'], x['name']) for x in part[:2]]}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    del pen
    T = Thinker(dev, 16, torch.load(args.thinker) if args.thinker else None)
    for c in range(0, len(some), 2000):
        part = some[c:c + 2000]
        for x, v in zip(part, T.all(T.rows(part, texts), 32)):
            x["mind"] = v.half().clone()
        print(f"  {c + len(part)} thoughts, {(time.time() - t0) / 60:.1f} minutes", flush=True)
    old = [{**x, "kind": "two steps"} for x in z["practice"]]
    held, more = [x for x in old if x["watched"]], [x for x in old if not x["watched"]]
    torch.save({**z, "practice": held[:args.watch] + some[:args.watch] + more + some[args.watch:], "texts": texts}, out / "questions.pt")   # (watched: as many of either kind, one behind the other)
    for f in ("found.pt", "found.json"):
        if not (out / f).exists():
            (out / f).symlink_to(Path("..") / Path(args.reply).name / f)
    print("done", flush=True)


if __name__ == "__main__":
    main()
