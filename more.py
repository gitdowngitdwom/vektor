"""Five times as much practice. Until now the two learned from 5,519 questions, and had used them up (together.py: a second round only learns them by heart). HotpotQA has 24,000 more of the very same kind, which need two texts.

Left out is every question whose texts the test or the watched practice questions need. The name in a message is, as before, the one that the first text gives to what is needed next, as often as Qwen writes the right one on new questions (86%), and
else another name from that text. What Qwen has in mind at the end of each question is worked out here.

    python3 -I more.py --out runs/reply-more --cpu     # an hour; afterwards reply.py and together.py go on with --out runs/reply-more
"""
import argparse, json, random, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--reply", default="runs/reply")
    p.add_argument("--right", type=float, default=0.86)
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from second import named
    from together import Thinker
    out, rng, t0 = Path(args.out), random.Random(0), time.time()
    out.mkdir(parents=True, exist_ok=True)
    z = torch.load(Path(args.reply) / "questions.pt", weights_only=False)
    text = lambda side, x, k: (z["texts"] if side == "practice" else z["library"])[x[k]]
    kept = {text("test", x, k) for x in z["test"] for k in ("start", "end")} | {text("practice", x, k) for x in z["practice"] if x["watched"] for k in ("start", "end")}
    seen, texts = {x["q"] for x in z["practice"]}, list(z["texts"])
    at, some, wrong = {t: i for i, t in enumerate(texts)}, [], 0

    def place(t):
        if t not in at:
            at[t] = len(texts)
            texts.append(t)
        return at[t]
    for e in json.load(open("data/hotpot/steps-train.json")):
        first, second = e["texts"][e["start"]], e["texts"][e["end"]]
        if e["q"] in seen or first in kept or second in kept:
            continue
        seen.add(e["q"])
        name = named(first, e["end"]) or re.sub(r"\s*\(.*?\)\s*$", "", e["end"])
        if rng.random() > args.right:   # another name from the first text
            others = [m for m in re.findall(r"\b[A-Z][\w'-]+(?: [A-Z][\w'-]+)*", first) if m not in name and name not in m and m not in ("The", "It", "He", "She", "In", "A", "His", "Her", "They", "This")]
            name, wrong = (rng.choice(others), wrong + 1) if others else (name, wrong)
        some.append({"q": e["q"], "gold": [e["a"]], "start": place(first), "end": place(second), "name": name, "short": "", "place": None, "wrong": [place(e["texts"][t]) for t in e["others"] if t in e["texts"]][:5], "watched": False})
        if args.few and len(some) == args.few:
            break
    print(f"{len(some)} new questions, {wrong} of them with another name; {len(texts)} texts; for example {[{k: x[k] for k in ('q', 'name', 'gold')} for x in some[:3]]}", flush=True)
    T = Thinker(torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps"), 1)   # (the addition is zero: Qwen as it is)
    old = [x for x in z["practice"] if not x["watched"]][:8]
    m = T.all(T.rows(old, texts))
    print(f"as before: {torch.nn.functional.cosine_similarity(m, torch.stack([x['mind'] for x in old]).float()).min():.4f}", flush=True)
    for c in range(0, len(some), 1000):
        part = some[c:c + 1000]
        for x, v in zip(part, T.all(T.rows(part, texts))):
            x["mind"] = v.half().clone()
        print(f"  {c + len(part)} of {len(some)}, {(time.time() - t0) / 60:.1f} minutes", flush=True)
    torch.save({**z, "practice": z["practice"] + some, "texts": texts}, out / "questions.pt")
    for f in ("found.pt", "found.json"):
        if not (out / f).exists():
            (out / f).symlink_to(Path("..") / Path(args.reply).name / f)
    print("done", flush=True)


if __name__ == "__main__":
    main()
