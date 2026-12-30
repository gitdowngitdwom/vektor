"""Whole conversations about questions of another origin. HotpotQA's questions were written by people who had two paragraphs of Wikipedia in front of them; MuSiQue's, on which Qwen has practised asking, were put together from single questions.
Here are those of HotpotQA's dev set that truly need two steps (data/hotpot/make.py), each with its ten paragraphs, two of them needed. Qwen has never practised asking on HotpotQA, SmolLM2 has answered questions from its training set (more.py).
This makes a run for converse.py: the questions, their passages, and where SmolLM2 puts them.

    python3 -I other_talks.py --out runs/converse-hotpot --run runs/converse-4
    python3 -I converse.py --out runs/converse-hotpot --converse --folder --speaks runs/one-look-words --at-once --with-words
"""
import argparse, json, os, random, sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import WAYS, Knower


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/converse-4", help="whose asker and knower talk")
    p.add_argument("--many", type=int, default=600)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    out, run = Path(args.out), Path(args.run)
    out.mkdir(parents=True, exist_ok=True)
    pool = json.loads(Path("data/hotpot/steps-dev.json").read_text())
    some, library, at = random.Random(0).sample(pool, args.many), [], {}

    def place(title, text):
        t = f"{title}: {text}"
        if t not in at:
            at[t] = len(library)
            library.append(t)
        return at[t]
    test = []
    for e in some:
        start, end, *others = (place(t, e["texts"][t]) for t in (e["start"], e["end"], *e["others"]))
        blank = {"known": [], "ask": "", "words": [], "names": [], "a": ""}   # (only whole conversations; nobody has written down the steps in between)
        test.append({"q": e["q"], "gold": [e["a"]], "known": [], "turns": [{**blank, "text": start, "wrong": others}, {**blank, "known": [""], "text": end, "wrong": others, "a": e["a"]}]})
    torch.save({"texts": [], "library": library, "practice": [], "watched": [], "test": test}, out / "chains.pt")
    for f in ("asker.pt", "knower.pt", "results.json"):
        if not (out / f).exists():
            os.symlink(os.path.relpath((run / f).resolve(), out.resolve()), out / f)
    about = SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    K = Knower(about, torch.load(out / "knower.pt"))
    torch.save({"watched": torch.zeros(0, 384).half(), "at": [], "test": K.places(library).half()}, out / "places.pt")
    print(f"{len(test)} questions, {len(library)} passages", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
