"""Should the one that thinks have the last word?

In a tree (threads.py --at-end) Qwen never writes: SmolLM2 follows its threads by itself, Qwen nods once at all that it has found, and the answer at the best end is SmolLM2's. But when a bigger Qwen does everything by itself, it is ahead at the last step above all: with the
right name in hand it gets 71 of 100 of people's questions right, SmolLM2 and whoever nods at its answers 64 to 67. So here Qwen looks once more, at one passage: the one where the best way ends, with what was found before it. It reads all of it (or --around so many
sentences) and says the last answer itself. Nobody has to run the trees again, everything stands in their files.

    python3 -I last_word.py runs/threads-tree-early-other --reads runs/alone --out runs/last-word-other                  # the small Qwen
    python3 -I last_word.py runs/threads-big-tree-early-other --reads runs/big-alone --out runs/last-word-big-other
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="a run of threads.py --at-end")
    p.add_argument("--reads", default="runs/alone", help="who has the last word (alone.py)")
    p.add_argument("--around", type=int, default=0, help="only so many sentences around SmolLM2's answer (0: the whole passage)")
    p.add_argument("--side", default="test", choices=("test", "watched"))
    p.add_argument("--out", required=True)
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from alone import lone, practised
    from quote import Quotes, around
    from ranges import groups, spread
    from real import grade, norm
    from reply import NOTHING
    from threads import several
    t0, about = time.time(), json.loads((Path(args.run) / "config.json").read_text())
    f = sorted(Path(args.run).glob(f"{args.side}-*-a-plan-*.jsonl"))
    rows, z = [json.loads(x) for x in f[0].read_text().splitlines()][:args.few or None], torch.load(Path(about["run"]) / "chains.pt", weights_only=False)
    chains = z[args.side][:len(rows)]
    assert [x["q"] for x in rows] == [c["q"] for c in chains]
    texts = z["library"] if args.side == "test" else [z["texts"][t] for t in torch.load(Path(about["run"]) / "places.pt", weights_only=False)["at"]]
    C, way, jobs, of = lone(args.reads, args.cpu), practised(args.reads), [], []
    C.quotes = Quotes(C.tok, C.eos, NOTHING)
    for i, x in enumerate(rows):
        if x["log"] and norm(x["answer"]) not in ("", NOTHING) and x["log"][-1]["passage"] >= 0:
            last, known = x["log"][-1], [s["answer"] for s in x["log"][:-1]]
            text = texts[last["passage"]]
            jobs.append((way, {"name": "", "q": "", "short": last["says"], "whole": x["q"], "known": known, "of": len(x["log"])}, around(text, [last["answer"]], args.around) if args.around else text))
            of.append(i)
    heard, said = several(C, jobs, 2), [x["answer"] for x in rows]
    for i, s in zip(of, heard):
        a = next((a for a, *_ in s if norm(a) not in ("", NOTHING)), None)
        said[i] = a or said[i]   # (where it finds nothing to say, SmolLM2's answer stays)
    g = np.asarray(groups(chains))
    old, new = np.array([grade(x["answer"], c["gold"]) for x, c in zip(rows, chains)], float), np.array([grade(a, c["gold"]) for a, c in zip(said, chains)], float)
    other = np.array([norm(a) != norm(x["answer"]) for a, x in zip(said, rows)])
    res = {"SmolLM2's answer": old.mean(0).tolist(), "Qwen's last word": new.mean(0).tolist(), "difference": [spread(new[:, k] - old[:, k], g) for k in (0, 1)], "it says something else": float(other.mean()),
           "then right before, after": [float(old[other, 0].mean()), float(new[other, 0].mean())] if other.any() else None, "each": new[:, 0].tolist(), "answers": said}
    say = lambda d: "%+.1f (%.1f to %.1f)" % tuple(d)
    print(f"{args.run}, {args.side}: SmolLM2's answer {100 * old[:, 0].mean():.1f}% (half right counts half: {100 * old[:, 1].mean():.1f}); with Qwen's last word {100 * new[:, 0].mean():.1f}% ({100 * new[:, 1].mean():.1f}); difference {say(res['difference'][0])}; {say(res['difference'][1])}"
          f"; it says something else in {100 * other.mean():.1f}%, right there before {100 * old[other, 0].mean():.1f}%, after {100 * new[other, 0].mean():.1f}%; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
