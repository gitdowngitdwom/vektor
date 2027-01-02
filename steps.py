"""The usual way for a big model that is alone: it searches step by step, and writes down what it has learned.

Its fair rival in scout.py would be itself with a good search at every step. So here a practised ranker as big as SmolLM2 picks the eight sentences of the folder that fit the question and the notes best. The big one reads them, writes one line of notes ("George Milligan (politician): Des Moines."),
and either "Next." or the answer. With the new line the ranker picks again. Six worked examples stand in front, the same questions as in scout.py, each at one of its steps.

The first version was no rival (1 January, 22:30): in 59 of 150 first rounds it wrote nothing but "Next.", and so it never learned anything; 13.3% right. Then every line began with "Note:", which is put into its mouth, and it stopped too early: the first name that it found was its answer.
So now it is told at which step of how many it is, and it answers at the last one. How many there are says the small Qwen's plan (runs/plan-lengths.json), the same that SmolLM2 follows: right for 98 of 100 questions of two steps, for 66 and 38 of 100 with three and four.

    python3 -I steps.py --examples runs/steps-shots.json
    zsh jobs/seven-mac.sh 8                                          # the two take turns: for round in 1 2 3 4: steps.py --ranks, then --reads
    python3 -I scout.py --tell runs/scout-people                     # it stands there beside the others, as 7B-steps-itself
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ASKS = "Write \"Note:\", then the title of the one text that helps with this step, and what you learn from it: a name, a number or a few words. "
NEXT, LAST = ASKS + "Then write \"Next.\"", ASKS + "This is the last step: then write \"Answer:\" and the answer to the question, a name, a number or a short phrase only, as it stands in the texts. Always give an answer, even if you are not sure."


def front(q, notes, texts, step, of):
    return "\n\n".join(["You look for the answer to a question step by step. These texts were found for the next step.", *(f"[{i}] {t}" for i, t in enumerate(texts, 1)), f"Question: {q}", f"Notes: {' '.join(notes) or 'none yet'}", f"Step {step} of {of}. {LAST if step >= of else NEXT}"])


def examples(args):
    """The worked examples of scout.py (the same questions, by the same dice), each at one of its steps."""
    import random
    import torch
    from quote import around, guess, titled
    rng, pick, out = random.Random(0), random.Random(1), []
    z, theirs = torch.load("runs/converse-3/chains.pt", weights_only=False), torch.load("runs/people/chains.pt", weights_only=False)["practice"]
    short = lambda a: len(a.split()) <= 5
    some = [(rng.choice([c for c in z["practice"] if len(c["turns"]) == n and short(c["gold"][0])]), True) for n in (2, 3, 4)] + [(c, False) for c in rng.sample([c for c in theirs if short(c["turns"][-1]["a"])], 3)]
    at = iter((0, 1, 1, 0, 2, 1))   # (at which step each of them stands: first ones, middle ones, last ones)
    for c, mine in [some[i] for i in (0, 3, 1, 4, 2, 5)]:
        there = [(z["texts"][t["text"]] if mine else t["passage"], t["a"].strip(" .")) for t in c["turns"]]
        k = next(at)
        lines = [f"{titled(t)[0] or ' '.join(t.split()[:5])}: {a}." for t, a in there]
        wrong = [z["texts"][t] if mine else t for t in pick.sample([w for t in c["turns"] for w in t["wrong"]], 3)]
        texts = [around(there[k][0], [there[k][1]], 2)] + [around(t, [guess(t, pick)], 2) for t in wrong]
        out.append({"q": c["q"], "step": k + 1, "of": len(there), "notes": lines[:k], "texts": pick.sample(texts, len(texts)), "says": f"Note: {lines[k]}" + (f" Answer: {there[k][1]}" if k == len(there) - 1 else " Next.")})
    Path(args.examples).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("\n".join(f"{x['q']} | {' '.join(x['notes']) or '-'} | {x['says']}" for x in out))


def searched(args, d, rows, state, go):
    """In a library nobody can look at everything: for every step the search that our small ones use (their places and the words that are rare) brings the hundred passages that fit the question and the notes best, and the ranker looks at these."""
    import torch
    from types import SimpleNamespace
    from solo import found
    made = json.loads((d / "config.json").read_text())
    run = Path(json.loads((Path(made["make"]) / "config.json").read_text())["run"])
    z = torch.load(run / "chains.pt", weights_only=False)
    best = found(SimpleNamespace(library=100, search=str(run), cpu=True), z, [{"q": " ".join([rows[i]["q"], *state[i]["notes"]])} for i in go])
    return {i: [z["library"][t] for t in b] for i, b in zip(go, best)}


def ranks(args, d):
    """The sentences for the next round, for all questions that have no answer yet."""
    from sentence_transformers import CrossEncoder
    from quote import titled
    rows, state, t0 = [json.loads(x) for x in (d / "see.jsonl").read_text().splitlines()][::args.every], load(args, d), time.time()
    cut = lambda t: [f"{titled(t)[0]}: {u}" if titled(t)[0] else u for u in re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", titled(t)[1]) if u.strip()]
    M, go = CrossEncoder("BAAI/bge-reranker-base", max_length=512, **({"device": "cpu"} if args.cpu else {})), [i for i, s in enumerate(state) if not s["over"]]
    where = searched(args, d, rows, state, go) if go and "pool" in rows[0] else {i: rows[i]["folder"] for i in go}
    some = {i: [u for t in where[i] for u in cut(t)] for i in go}
    pairs, fit, n = sorted(((" ".join([rows[i]["q"], *state[i]["notes"]]), u, k) for k, (i, u) in enumerate((i, u) for i in go for u in some[i])), key=lambda v: len(v[0]) + len(v[1])), {}, 0
    for c in range(0, len(pairs), 1024):   # (this Mac's card keeps memory for every size that it has ever had: in parts, and the memory goes back after each)
        part = pairs[c:c + 1024]
        fit.update(zip((k for *_, k in part), M.predict([v[:2] for v in part], batch_size=32, show_progress_bar=False)))
        if M.device.type == "mps":
            import torch
            torch.mps.empty_cache()
    fit = [fit[k] for k in range(len(pairs))]
    for i in go:
        v = np.asarray(fit[n:n + len(some[i])])
        n += len(v)
        new = [some[i][j] for j in np.argsort(-v, kind="stable") if some[i][j] not in state[i]["seen"]][:args.many]   # (what it has read already need not come again)
        state[i]["texts"], state[i]["seen"] = new, state[i]["seen"] + new
        state[i]["round of the texts"] = state[i]["rounds"]
    keep(args, d, state)
    print(f"{len(go)} questions, {n} sentences; {(time.time() - t0) / 60:.1f} minutes\ndone", flush=True)


def reads(args, d):
    """The big one reads what was found for this step, writes a line, and goes on or answers."""
    import mlx.core as mx
    from mlx_lm import load as load_model, stream_generate
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
    rows, state, t0 = [json.loads(x) for x in (d / "see.jsonl").read_text().splitlines()][::args.every], load(args, d), time.time()
    model, tok = load_model(args.model)
    before = [m for e in json.loads(Path(args.shots).read_text()) for m in ({"role": "user", "content": front(e["q"], e["notes"], e["texts"], e["step"], e["of"])}, {"role": "assistant", "content": e["says"]})]

    def pieces(text, begins=""):
        ids = tok.apply_chat_template([*before, {"role": "user", "content": text}], add_generation_prompt=True, tokenize=True)
        return [*(ids if isinstance(ids, list) else ids["input_ids"]), *tok.encode(begins, add_special_tokens=False)]
    a, b = pieces("You"), pieces("Somebody")
    kept, cache = next(i for i, (u, v) in enumerate(zip(a, b)) if u != v), make_prompt_cache(model)
    for c in range(0, kept, 512):
        model(mx.array([a[c:min(c + 512, kept)]]), cache=cache)
        mx.eval([c_.state for c_ in cache])
    long = json.loads(Path(args.lengths).read_text())
    go = [i for i, s in enumerate(state) if not s["over"]]
    if any(state[i].get("round of the texts") != state[i]["rounds"] for i in go):
        raise SystemExit("the sentences for this round are missing (--ranks)")
    for i in go:
        s, t, said = state[i], time.time(), ""
        of = min(long[rows[i]["q"]], args.rounds)
        last = s["rounds"] + 1 >= of
        ids = pieces(front(rows[i]["q"], s["notes"], s["texts"], s["rounds"] + 1, of), "Note:")[kept:]
        for r in stream_generate(model, tok, prompt=ids, max_tokens=80, prefill_step_size=1024, prompt_cache=cache):
            said += r.text
            if "\n" in said.strip():
                break
        trim_prompt_cache(cache, cache[0].offset - kept)
        said, more, written = said.strip().split("\n")[0], 0, r.generation_tokens
        line, has, answer = said.partition("Answer:")
        line = line.replace("Next.", "").strip()
        if last and not has:   # (it has to settle for something, with all its notes in front of it)
            again, answer = pieces(front(rows[i]["q"], s["notes"], s["texts"], of, of), f"Note: {line} Answer:")[kept:], ""
            for r in stream_generate(model, tok, prompt=again, max_tokens=24, prefill_step_size=1024, prompt_cache=cache):
                answer += r.text
                if "\n" in answer.strip():
                    break
            trim_prompt_cache(cache, cache[0].offset - kept)
            answer, has, more, written, said = answer.strip().split("\n")[0], True, len(again), written + r.generation_tokens, f"{said} | Answer: {answer.strip()}"
        s.update(rounds=s["rounds"] + 1, pieces=s["pieces"] + len(ids) + more, said=s["said"] + written, seconds=s["seconds"] + time.time() - t, notes=s["notes"] + [line] * bool(line), aloud=s["aloud"] + [said])
        if last:
            s["over"], s["answer"] = True, answer.strip().strip("*\"").rstrip(".")
    keep(args, d, state)
    print(f"{len(go)} questions read; {sum(s['over'] for s in state)} of {len(state)} have an answer; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    if all(s["over"] for s in state):
        from real import grade
        (d / f"said{f'-every{args.every}' * (args.every > 1)}-{args.name}-itself.jsonl").write_text("".join(json.dumps({"q": x["q"], **{k: s[k] for k in ("answer", "pieces", "said", "seconds", "rounds", "aloud")}}, ensure_ascii=False) + "\n" for x, s in zip(rows, state)))
        g = np.array([grade(s["answer"], x["gold"]) for x, s in zip(rows, state)], float)
        print(f"{args.name}, it searches itself, step by step: right {g[:, 0].mean():.1%}, word for word {g[:, 2].mean():.1%}, half right counts half {g[:, 1].mean():.1%}; {np.mean([s['pieces'] for s in state]):.0f} pieces to read, {np.mean([s['said'] for s in state]):.1f} to say, in {np.mean([s['rounds'] for s in state]):.1f} rounds; "
              f"{np.mean([s['seconds'] for s in state]):.2f} s per question, without the ranker", flush=True)
    print("done", flush=True)


def load(args, d):
    f = d / f"steps-every{args.every}-{args.name}.json"
    return json.loads(f.read_text()) if f.exists() else [{"notes": [], "seen": [], "texts": [], "rounds": 0, "pieces": 0, "said": 0, "seconds": 0.0, "aloud": [], "over": False, "answer": ""} for _ in (d / "see.jsonl").read_text().splitlines()[::args.every]]


def keep(args, d, state):
    f = d / f"steps-every{args.every}-{args.name}.json"
    f.with_suffix(".new").write_text(json.dumps(state, ensure_ascii=False))
    f.with_suffix(".new").rename(f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--examples", default="", help="where the worked examples go")
    p.add_argument("--ranks", default="", help="a folder of scout.py --make: the sentences for the next round")
    p.add_argument("--reads", default="", help="the same folder: the big one reads them")
    p.add_argument("--shots", default="runs/steps-shots.json")
    p.add_argument("--model", default="../qwen7b/four-bit")
    p.add_argument("--name", default="7B-steps")
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--many", type=int, default=8, help="so many sentences for every step")
    p.add_argument("--rounds", type=int, default=4, help="so many at most")
    p.add_argument("--lengths", default="runs/plan-lengths.json", help="how many steps the plan of the small Qwen has, for every question")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    examples(args) if args.examples else ranks(args, Path(args.ranks)) if args.ranks else reads(args, Path(args.reads))


if __name__ == "__main__":
    main()
