"""How long does a conversation take? With the stopwatch, not in counted steps.

In converse.py sixteen conversations run side by side. Here there is one at a time, as when somebody asks, and the machine does nothing else: Qwen has the question, SmolLM2 a folder of some 20 passages. What is timed:

  Qwen        until its message is ready. A sentence is written piece by piece, and the names in front of it come from the look with which it begins; pointed words are there after one look; names and signs, too, if the asker has
              practised to say everything at once (converse.py --ask --teach, onelook.py). Otherwise two practices made two Qwens, and the signs for the answer take a second look (the time without it is told, too)
  finding     SmolLM2 looks for the message among its passages
  answering   SmolLM2 answers from the best passage, or from the next if there is nothing to say. Once it reads the passages anew for every message; and once it still has them in mind from the first time

With --plan every conversation is also timed as a plan: Qwen looks at all turns side by side in the beginning (sentences are written side by side, too, until all that are needed are finished), and SmolLM2 goes through them by itself.

Both models write with the same bare loop, the results stand on the processor when the watch stops, and everything is gone through once before it counts. The rival: Qwen reads the whole folder itself, for every question.

    python3 -I pace.py --out runs/pace                      # some ten minutes, and nothing else should run
    python3 -I pace.py --out runs/pace-one-look --converse runs/converse-3 --speaks runs/one-look --plan --ways "a sentence;words;names and signs"
"""
import argparse, json, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import DONE, NAMES, BARE, SENTENCE, WORDS, WAYS, Asker, Knower, beside, filled
from reply import ASK, NOTHING, SHORT, SIGNS, Answerer
from want import DEPTHS, VOCABULARIES

ALONE = "Qwen reads the whole folder"
QWEN, SECOND, FINDING, ANEW, KEPT = "Qwen", "Qwen, second look", "finding", "answering, read anew", "answering, still in mind"


def write(A, q, known, most=40):
    """The names that it points at, and the next question in plain English, from one and the same look; and in how many pieces it was written."""
    import torch
    from transformers import DynamicCache
    t, ids, of, words = A.context(q, known)
    pad, seen, out, line = -len(ids) % 32, DynamicCache(), [], A.tok("\n", add_special_tokens=False)["input_ids"][0]
    on = torch.tensor([[0] * pad + [1] * len(ids)], device=A.dev)
    with torch.no_grad():
        h = A.model.model(input_ids=torch.tensor([[A.eos] * pad + ids], device=A.dev), attention_mask=on, position_ids=(on.cumsum(1) - 1).clamp(min=0), past_key_values=seen, use_cache=True).last_hidden_state
        s = A.reads(h[:, pad:], torch.tensor([len(ids) - 1], device=A.dev))[1][0, 0].cpu().numpy()
        at = np.flatnonzero(np.array(of) >= 0)
        names = A.pointed(t, words, np.bincount(np.array(of)[at], s[at], len(words)) > 0)
        for n in range(most):
            k = int(A.model.lm_head(h[:, -1]).argmax(-1))
            out.append(k)
            if k in (A.eos, line):
                break
            on = torch.cat([on, on[:, -1:]], 1)
            h = A.model.model(input_ids=torch.tensor([[k]], device=A.dev), attention_mask=on, position_ids=torch.tensor([[len(ids) + n]], device=A.dev), past_key_values=seen, use_cache=True).last_hidden_state
    return {"names": names, "ask": A.tok.decode([k for k in out if k != A.eos]).split("\n")[0].strip(), "words": "", "wanted": None}, len(out)


def write_plan(A, q, turns, most=40):
    """The same for all turns of a plan side by side, until every sentence is finished before the first one that says that it is done."""
    import torch
    from transformers import DynamicCache
    from real import norm
    front, line = [A.context(q, [f"#{j}" for j in range(1, n + 1)]) for n in range(turns)], A.tok("\n", add_special_tokens=False)["input_ids"][0]
    w = max(len(f[1]) for f in front)
    w += -w % 32
    pad, seen, out, over = [w - len(f[1]) for f in front], DynamicCache(), [[] for _ in front], [False] * turns
    on = torch.tensor([[0] * p + [1] * (w - p) for p in pad], device=A.dev)
    at = (on.cumsum(1) - 1).clamp(min=0)
    with torch.no_grad():
        h = A.model.model(input_ids=torch.tensor([[A.eos] * p + f[1] for p, f in zip(pad, front)], device=A.dev), attention_mask=on, position_ids=at, past_key_values=seen, use_cache=True).last_hidden_state
        s, names = A.reads(h, torch.full((turns,), w - 1, device=A.dev))[1][0].cpu().numpy(), []
        for r, (p, (t, _, of, words)) in enumerate(zip(pad, front)):
            spots = np.flatnonzero(np.array(of) >= 0)
            names.append(A.pointed(t, words, np.bincount(np.array(of)[spots], s[r, p + spots], len(words)) > 0))
        for n in range(most):
            k = A.model.lm_head(h[:, -1]).argmax(-1).tolist()
            for r, v in enumerate(k):
                if not over[r]:
                    out[r].append(v)
                    over[r] = v in (A.eos, line)
            said = [A.tok.decode([v for v in o if v != A.eos]).split("\n")[0].strip() for o in out]
            end = next((r for r in range(1, turns) if over[r] and norm(said[r]) == DONE), turns)
            if all(over[:end]):
                break
            on = torch.cat([on, on[:, -1:]], 1)
            h = A.model.model(input_ids=torch.tensor(k, device=A.dev)[:, None], attention_mask=on, position_ids=at[:, -1:] + n + 1, past_key_values=seen, use_cache=True).last_hidden_state
    return [{"names": m, "ask": a, "words": "", "wanted": None, "done": float(norm(a) == DONE)} for m, a in zip(names, said)], n + 1


def answer(B, way, x, passage, seen=None, most=20):
    """What SmolLM2 says to a message behind a passage, and whether it has something to say. seen: its state after the passage, if it still has it."""
    import torch
    from transformers import DynamicCache
    way, x = {SENTENCE: ASK, WORDS: SHORT}.get(way, SIGNS), {"name": "" if way == BARE else x["names"], "q": x["ask"], "short": x["words"], "numbers" if "sought" in x else "mind": x.get("wanted")}   # (from one look come numbers)
    said, out = B.said(way, x, "test"), []
    ids, before, seen = said if seen else passage + said, seen.get_seq_length() if seen else 0, seen or DynamicCache()
    with torch.no_grad():
        e, _ = B.embedded(torch.tensor([ids], device=B.dev), {})
        B.put = B.felt_by([(0, way, x)], len(ids) - 1)
        if B.through and B.put is not None:
            m = len(said) - 1
            B.along = torch.zeros(m, dtype=torch.long, device=B.dev), torch.arange(len(ids) - len(said), len(ids) - 1, device=B.dev), torch.zeros(m, dtype=torch.long, device=B.dev)
        h = B.model.model(inputs_embeds=e.to(B.emb.dtype), past_key_values=seen, use_cache=True).last_hidden_state
        B.put = B.along = None   # (what the signs say is added once)
        for n in range(most):
            share = B.model.lm_head(h[:, -1]).float()
            k = int(share.argmax(-1))
            if not n:
                silent = float(share.softmax(-1)[0, B.enc(f" {NOTHING}")[0]])
            out.append(k)
            if k == B.eos or n == most - 1:
                break
            h = B.model.model(input_ids=torch.tensor([[k]], device=B.dev), past_key_values=seen, use_cache=True).last_hidden_state
    if before:
        seen.crop(before)
    return B.tok.decode(out, skip_special_tokens=True).split("\n")[0].strip(), silent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--converse", default="runs/converse", help="the asker, the one that finds, and the questions (converse.py)")
    p.add_argument("--speaks", default="runs/together-three", help="the one with the signs and the one that answers (together.py)")
    p.add_argument("--plan", action="store_true", help="and every conversation as a plan, too")
    p.add_argument("--ways", default=";".join(WAYS))
    p.add_argument("--many", type=int, default=30, help="so many questions of the test, as many of two turns as of three and of four")
    p.add_argument("--rounds", type=int, default=3, help="so many times through everything; the first does not count")
    p.add_argument("--most", type=int, default=5, help="so many turns at most")
    p.add_argument("--with-words", action="store_true", help="beside the signs stand all the words that the asker points at, not only the names")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from library import Counted
    from real import norm
    from together import Thinker
    from vote import PROMPTS
    out, run, speaks = Path(args.out), Path(args.converse), Path(args.speaks)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    z, about = torch.load(run / "chains.pt"), SimpleNamespace(**{**json.loads((run / "config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    A, K = Asker(about, torch.load(run / "asker.pt")), Knower(about, torch.load(run / "knower.pt"))
    one = "wanted" in A.x   # names and all signs from one look
    T = None if one else Thinker(A.dev, 16, torch.load(speaks / "thinker.pt"))
    B = Answerer(SimpleNamespace(who="S", ways=f"{SIGNS};{ASK}", into="20,22,24", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * A.size)}]}, torch.load(speaks / "answerer.pt"))
    there, texts = torch.load(run / "places.pt")["test"].float(), z["library"]
    count, weights = Counted(texts), {way: np.array(r["weights"]) for way, r in json.loads((run / "results.json").read_text())["watched"]["one turn"].items()}
    chains = [c for n in (2, 3, 4) for c in [c for c in z["test"] if len(c["turns"]) == n][:args.many // 3]]
    folders = [sorted({t for x in c["turns"] for t in (x["text"], *x["wrong"])}) for c in chains]
    free, torch.mps.empty_cache = torch.mps.empty_cache, lambda: None   # (what the models do for long runs side by side would only cost time here; memory is freed between two questions, when no watch runs)

    def finds(way, x, f):
        """The best three passages of the folder."""
        said = {SENTENCE: x["ask"], WORDS: x["words"], NAMES: x["names"], BARE: ""}[way]
        fit = [(K.looks_for(way, [x]) @ there[f].T).numpy()] + ([] if way == BARE else [count([said])[:, f]])
        return [f[i] for i in np.argsort(-np.tensordot(weights[way], np.array(fit), 1)[0])[:3]]

    ways, ahead = args.ways.split(";"), lambda n: [f"#{j}" for j in range(1, n + 1)]
    kinds = [(way, mind, plan) for plan in (False, True)[:1 + args.plan] for mind in (False, True) for way in ways]

    def talk(way, c, f, kept, plan):
        """One conversation, and how long every part of it took."""
        spent, known, steps = {}, [], 0

        def watch(what, work, *a):
            t = time.perf_counter()
            got = work(*a)
            spent[what] = spent.get(what, 0.0) + time.perf_counter() - t
            return got

        def replies(x, best):
            got = None
            for t in best:
                a, silent = answer(B, way, x, B.cut(texts[t]), kept and kept[t])
                empty = silent > 0.5 or not norm(a) or norm(a) == NOTHING
                if got is None or not empty:
                    got = a
                if not empty:
                    break
            return got
        if plan:
            if way == SENTENCE:
                whole, steps = watch(QWEN, write_plan, A, c["q"], args.most)
            else:
                whole, steps = watch(QWEN, lambda: [{**x, "ask": ""} for x in beside(way, A.looks([(c["q"], ahead(n)) for n in range(args.most)]), args.with_words)]), 1
        for turn in range(args.most):
            if plan:
                x = {**whole[turn], **{k: filled(whole[turn][k], known) for k in ("names", "words")}, "ask": re.sub(r"#(\d)", lambda m: known[int(m[1]) - 1] if 0 < int(m[1]) <= len(known) else m[0], whole[turn]["ask"])}
                done = x["done"] > 0.5
            elif way == SENTENCE:
                x, n = watch(QWEN, write, A, c["q"], known)
                done, steps = norm(x["ask"]) == DONE, steps + n
            else:
                x = watch(QWEN, lambda: {**beside(way, A.looks([(c["q"], known)]), args.with_words)[0], "ask": ""})
                done, steps = x["done"] > 0.5, steps + 1
            if turn and done:
                break
            if way in (NAMES, BARE) and not one:
                x["wanted"], steps = watch(SECOND, lambda: T.all([T.turn(c["q"], known)])[0]), steps + 1
            best = watch(FINDING, finds, way, x, f)
            known.append(watch(KEPT if kept else ANEW, replies, x, best).strip(" .") or NOTHING)
        return known, spent, steps
    times, said, first = {}, {}, {}
    for r in range(args.rounds):
        for i, (c, f) in enumerate(zip(chains, folders)):
            free()
            t, kept = time.perf_counter(), {}
            for j in f:   # SmolLM2 reads its folder once; what it has in mind afterwards stays
                kept[j] = DynamicCache()
                with torch.no_grad():
                    float(B.model.model(input_ids=torch.tensor([B.cut(texts[j])], device=B.dev), past_key_values=kept[j], use_cache=True).last_hidden_state[0, -1, 0])
            if r:
                first.setdefault(i, []).append(time.perf_counter() - t)
            for n in range(len(kinds)):   # every kind comes first, and last, about equally often
                way, mind, plan = kinds[(n * (1 if r % 2 else -1) + 5 * i + r) % len(kinds)]
                known, spent, steps = talk(way, c, f, kept if mind else None, plan)
                if r:
                    times.setdefault((way, mind, plan), {}).setdefault(i, []).append({**spent, "turns": len(known), "steps": steps})
                    said[way, mind, plan, i] = known
            del kept
        print(f"round {r + 1} of {args.rounds}", flush=True)
    # did the bare loop say the same as in the test?
    same, called = {}, lambda way, mind, plan: f"{way}, {'still in mind' if mind else 'read anew'}" + ", a plan" * plan
    for way, mind, plan in kinds:
        talks = run / f"test-talks{'-at-once' * plan}-folder-speaks{'-with-words' * args.with_words}.jsonl"
        then = {x["q"]: x["ways"] for x in map(json.loads, open(talks))} if talks.exists() else {}
        both = [norm(said[way, mind, plan, i][-1]) == norm(then[c["q"]][way]["answer"]) for i, c in enumerate(chains) if way in then.get(c["q"], {})]
        if both:
            same[called(way, mind, plan)] = float(np.mean(both))
    name = VOCABULARIES[A.who]   # (the rival is as big as the one who asks)
    del A, K, T, B
    free()
    tok, model = AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if args.cpu else torch.bfloat16)
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    model, enc, alone = model.to(dev).eval(), lambda t: tok(t, add_special_tokens=False)["input_ids"], {}
    for r in range(args.rounds):
        for i, (c, f) in enumerate(zip(chains, folders)):
            free()
            t = time.perf_counter()
            ids, seen, n = enc(PROMPTS["one"][0]) + enc("\n\n".join(texts[j] for j in f)) + enc(PROMPTS["three"][1].format(q=c["q"])), DynamicCache(), 0
            with torch.no_grad():
                for a in range(0, len(ids), 512):
                    h = model.model(input_ids=torch.tensor([ids[a:a + 512]], device=dev), past_key_values=seen, use_cache=True).last_hidden_state
                while (k := int(model.lm_head(h[:, -1]).argmax(-1))) != tok.eos_token_id and n < 24:
                    h, n = model.model(input_ids=torch.tensor([[k]], device=dev), past_key_values=seen, use_cache=True).last_hidden_state, n + 1
            if r:
                alone.setdefault(i, []).append({ALONE: time.perf_counter() - t, "pieces": len(ids), "steps": n + 1})
    # the median of the rounds for every question, then the mean over the questions
    res, g = {"questions": len(chains), "SmolLM2 reads the folder once": float(np.mean([np.median(v) for v in first.values()])), "the same last answer as in the test": same, "ways": {}}, np.random.default_rng(0)
    whole = {}
    for (way, mind, plan), v in times.items():
        parts = {k: np.array([np.median([x.get(k, 0.0) for x in v[i]]) for i in range(len(chains))]) for k in (QWEN, SECOND, FINDING, KEPT if mind else ANEW, "turns", "steps")}
        whole[way, mind, plan] = sum(x for k, x in parts.items() if k not in ("turns", "steps"))
        res["ways"][called(way, mind, plan)] = {"seconds": float(whole[way, mind, plan].mean()), **{k: float(x.mean()) for k, x in parts.items()}, "seconds without the second look": float((whole[way, mind, plan] - parts[SECOND]).mean()), "each": whole[way, mind, plan].tolist()}
    a = np.array([np.median([x[ALONE] for x in alone[i]]) for i in range(len(chains))])
    res["ways"][ALONE] = {"seconds": float(a.mean()), "pieces": float(np.mean([v[0]["pieces"] for v in alone.values()])), "steps": float(np.mean([v[0]["steps"] for v in alone.values()])), "each": a.tolist()}
    for way, mind, plan in kinds:   # (as fast as a conversation in English, turn by turn)
        if way != SENTENCE or plan:
            pick = g.integers(len(chains), size=(10000, len(chains)))
            q = whole[SENTENCE, mind, False][pick].mean(1) / whole[way, mind, plan][pick].mean(1)
            res["ways"][called(way, mind, plan)]["so many times as fast as a sentence"] = [float(whole[SENTENCE, mind, False].mean() / whole[way, mind, plan].mean()), float(np.quantile(q, 0.025)), float(np.quantile(q, 0.975))]
    for name, r in res["ways"].items():
        print(f"{name}: {r['seconds']:.2f} s" + (" (" + ", ".join(f"{k} {v:.2f}" for k, v in r.items() if k in (QWEN, SECOND, FINDING, ANEW, KEPT)) + f"), {r['turns']:.1f} turns, {r['steps']:.1f} steps" if "turns" in r else f", {r['pieces']:.0f} pieces")
              + ("; {:.2f} times as fast as a sentence ({:.2f} to {:.2f})".format(*r["so many times as fast as a sentence"]) if "so many times as fast as a sentence" in r else ""), flush=True)
    print("the same last answer as in the test:", {k: f"{v:.0%}" for k, v in same.items()}, f"; SmolLM2 reads a folder once in {res['SmolLM2 reads the folder once']:.2f} s", flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
