"""Is it a language, or a code for one kind of question? The signs of together.py were practised on two-step questions about Wikipedia, and Qwen always had a first text in front of it. Here come questions of two other kinds, and Qwen has nothing
but the question: 300 that people asked about Wikipedia paragraphs (SQuAD, one step, one question per paragraph) and 215 by biomedical experts (BioASQ, data/mrqa). Nothing is practised for them. Qwen writes a name (writer.py, as it has
learned it), its state at the end of the question becomes 16 signs, and SmolLM2 answers from the right paragraph or abstract: told the name alone, the name and the signs, the name and the signs of another question of the same collection,
the name and the question in English. In practice one text in five was a wrong one and "nothing" the right answer, so everything is asked twice: as it is, and when SmolLM2 has to say something.

    python3 -I elsewhere.py --out runs/elsewhere --cpu     # half an hour
"""
import argparse, json, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reply import ASK, NAME, NOTHING, SHORT, SIGNS, Answerer


def collections(many):
    """{collection: [(question, accepted answers, text)]}"""
    from real import load
    rng, arts = random.Random(0), load("dev", 1, 1500)
    paragraphs = [p for t in sorted(arts) for p in arts[t]]
    some = [(p["text"], rng.choice(p["qs"])) for p in rng.sample(paragraphs, many)]
    z = json.loads(Path("data/mrqa/bioasq.json").read_text())
    return {"Wikipedia, one step (SQuAD)": [{"q": q, "gold": gold, "text": t} for t, (_, q, gold) in some],
            "biomedical experts (BioASQ)": [{"q": x["q"], "gold": x["a"], "text": z["texts"][min(x["texts"])]} for x in z["questions"]]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/elsewhere")
    p.add_argument("--reply", default="runs/together-more", help="the run whose language is spoken")
    p.add_argument("--pen", default="runs/writer/lora.pt")
    p.add_argument("--names", choices=("written", "pointed", "both"), default="written", help="the name that Qwen writes, the words of the question that its state points at (converse.py), or both")
    p.add_argument("--asker", default="runs/converse/asker.pt", help="who points")
    p.add_argument("--must", action="store_true", help="only the second time, when SmolLM2 has to say something")
    p.add_argument("--into", default="20,22,24")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--many", type=int, default=300)
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    import writer
    from real import grade
    from together import Thinker
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vote import PROMPTS
    from want import VOCABULARIES
    out, run, t0, rng, res = Path(args.out), Path(args.reply), time.time(), np.random.default_rng(0), {}
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    asked = {k: v[:args.few or None] for k, v in collections(args.many).items()}
    # Qwen: the name that it writes, and what it has in mind, from the question alone
    tok, pen = AutoTokenizer.from_pretrained(VOCABULARIES["Q"]), AutoModelForCausalLM.from_pretrained(VOCABULARIES["Q"], dtype=torch.float32 if dev.type == "cpu" else torch.bfloat16).to(dev).eval()
    writer.add(pen, args.rank, dev, torch.load(args.pen))
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    for some in asked.values():
        for x, s in zip(some, writer.write(tok, pen, [{"ids": enc(PROMPTS["one"][0]) + enc(writer.ASK.format(q=x["q"]))} for x in some], dev, best=3)):
            x["name"], x["short"] = s, ""
    del pen
    if args.names != "written":   # and, as a rival that needs only one look, too, all words of the question that it points at
        from broad import beside
        from converse import Asker
        P = Asker(args, torch.load(args.asker))
        for some in asked.values():
            for x, g in zip(some, P.looks([(x["q"], []) for x in some])):
                name = x["name"] if args.names == "both" else ""
                x["name"], x["short"] = beside(name, g["names"]), beside(name, g["words"])
        del P
    T = Thinker(dev, args.rank, torch.load(run / "thinker.pt") if (run / "thinker.pt").exists() else None)
    for some in asked.values():
        for x, m in zip(some, T.all([T.head + T.ask(x["q"]) for x in some])):
            x["mind"] = m
    del T
    z = torch.load(run / "questions.pt", weights_only=False)
    args.ways, args.who = ";".join((NAME, SIGNS, ASK)), "S"
    A = Answerer(args, {"texts": z["texts"], "library": z["library"], "practice": [x for x in z["practice"] if not x["watched"]][:300]}, torch.load(run / "answerer.pt"))
    A.cut = lambda t: A.enc(t)[:900]
    OTHER, says = "the signs of another question", A.model.generate
    mute = [A.enc(t)[0] for t in (f" {NOTHING}", f" {NOTHING.capitalize()}", NOTHING)]
    for what, some, must in [(k, v, must) for k, v in asked.items() for must in ((True,) if args.must else (False, True))]:   # as it has learned it; and when it may not say that the text has nothing to say (the text is always the right one here)
        A.model.generate = (lambda **kw: says(**kw, suppress_tokens=mute)) if must else says
        shift = [{**x, "mind": y["mind"]} for x, y in zip(some, some[len(some) // 2:] + some[:len(some) // 2])]
        each, said = {}, {}
        for way, rows in ((NAME, some), (SIGNS, some), (OTHER, shift), *([(SHORT, some)] if args.names != "written" else []), (ASK, some)):
            got = [a for a, *_ in A.answers([(SIGNS if way == OTHER else way, x, x["text"]) for x in rows], "test")]
            each[way], said[way] = np.array([float(grade(a, x["gold"])[0]) for a, x in zip(got, some)]), got

        def ahead(a, b):
            d = 100 * (each[a] - each[b])
            m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
            return f"{d.mean():+.1f} ({np.percentile(m, 2.5):.1f} to {np.percentile(m, 97.5):.1f})"
        name, what = "squad" if "SQuAD" in what else "medicine", what + ", it has to say something" * must
        res[what] = {"questions": len(some), "right": {w: float(v.mean()) for w, v in each.items()}, "says nothing": {w: float(np.mean([a.lower().startswith("nothing") for a in v])) for w, v in said.items()}, "signs minus the name": ahead(SIGNS, NAME),
                     "signs minus English": ahead(SIGNS, ASK), **({"signs minus the pointed words": ahead(SIGNS, SHORT), "bytes of the pointed words": float(np.mean([len(x["short"].encode()) for x in some]))} if SHORT in each else {}), "bytes of the name": float(np.mean([len(x["name"].encode()) for x in some])), "each": {w: v.tolist() for w, v in each.items()}}
        (out / f"answers-{name}{'-must' * must}.jsonl").write_text("".join(json.dumps({"q": x["q"], "gold": x["gold"], "name": x["name"], **{w: v[i] for w, v in said.items()}}, ensure_ascii=False) + "\n" for i, x in enumerate(some)))
        print(f"{what}, {len(some)} questions: " + "; ".join(f"{w} {v:.1%}" for w, v in res[what]["right"].items()) + f"; signs minus the name {res[what]['signs minus the name']}, minus English {res[what]['signs minus English']}, minus the pointed words {res[what].get('signs minus the pointed words')}; \"nothing\": "
              + ", ".join(f"{v:.0%}" for v in res[what]["says nothing"].values()) + f"; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
