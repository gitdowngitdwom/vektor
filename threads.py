"""A conversation in several threads at once.

In converse.py a conversation has one thread: SmolLM2 answers from the first of its passages that has something to say, Qwen takes that for true and asks on. One wrong turn, and all that follows is about something else. But the
right passage is among the best three much more often than it is the first; and in four conversations of ten the first mistake is a wrong answer from the right passage. Here Qwen follows several threads side by side:

  offers        to every message SmolLM2 answers from each of its best passages, not only from one, and from each of them in two ways: the two likeliest beginnings both go on (it reads the passage once for both)
  how sure      from how well the passage fits, how clearly it has something to say, how likely its own words are to it, and whether they only repeat what stands in the question or is known, follows how likely the answer is right
                (a logistic regression, learned from the watched questions)
  asked again   if none of these passages has anything to say, Qwen asks once more, and then SmolLM2 looks through the next ones, not through the same again
  threads       every answer begins a thread of its own. Its weight is the chance that all of its answers so far are right; the heaviest threads go on, and those in which the same is known become one
  the end       where Qwen believes that it knows, the last answer gets the weight of its thread. In the end the answer with the most weight counts

Nothing practises for this. Qwen looks at all threads of a question side by side, and signs are there after one look; sentences have to be written for every thread. And once more with a plan (--modes plan): Qwen says everything
at once in the beginning, with "#1" and "#2" where the answers will stand, and then is not asked any more. SmolLM2 follows the threads by itself.

    python3 -I threads.py --out runs/threads --run runs/converse-3 --speaks runs/one-look

One thread alone (--width 1) is worth something already: SmolLM2 does not take the first answer that it finds but the one that it is surest of.

With --library it searches everything that there is for every message, some 21,100 passages, and not the question's own folder. (For one model alone, see solo.py --library.)

With --alone nobody is asked: Qwen itself reads the passages that its words, its signs or its sentences have found, with its own question in front of it, and answers (alone.py). Plan, search and table are the same.

With --due Qwen says in every step of its plan exactly what is due there: the words, or the sentence, from which the question was put together. No asker can do better than that, so it shows how much there is to gain from asking better.

With --beside there are two readers. Qwen reads the same passages as SmolLM2, too, with its own question in front of it (alone.py), and both say how sure they are; whether the other one says the same counts, too. The surest answer goes on.

With --knows SmolLM2 has the whole question in front of every message, and what has been found so far (knows.py).

With --together SmolLM2 has its best passages in one view and answers once, with its two likeliest beginnings (it has to have practised that: three.py).
"""
import argparse, json, math, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import BARE, NAMES, SENTENCE, WAYS, WORDS, Asker, Knower, beside, filled, planned
from reply import ASK, NOTHING, OWN, SHORT, SIGNS, Answerer
from want import DEPTHS


def odds(X, y):
    """Logistic regression: how much every column counts, and what is always added."""
    import torch
    mean, std = X.mean(0), X.std(0) + 1e-9
    x, y, w = torch.tensor((X - mean) / std), torch.tensor(y, dtype=torch.float64), torch.zeros(X.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w[:-1] + w[-1], y) + 1e-3 * w[:-1].square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    w = w.detach().numpy()
    return [*(w[:-1] / std), float(w[-1] - (w[:-1] / std * mean).sum())]


def several(B, jobs, many, most=20):
    """What SmolLM2 says to every job (way, question, text), with each of its likeliest first pieces: [(answer, how likely it finds that there is nothing to say, the logarithm of how likely the first piece is, and of all, per
    piece)]. A text that several messages are about is read only once."""
    import torch
    from transformers import DynamicCache
    said, cut, about, out, none = [B.said(way, x, "test") for way, x, _ in jobs], {}, {}, [None] * len(jobs), B.enc(f" {NOTHING}")[0]
    for i, (_, _, t) in enumerate(jobs):
        cut[t] = cut.get(t) or B.cut(t)
        about.setdefault(t, []).append(i)
    order, on_dev = sorted(cut, key=lambda t: len(cut[t])), lambda v: torch.tensor(v, device=B.dev)
    heavy = getattr(B, "heavy", OWN in B.ways)   # (the whole question stands in every row, and questions are of all lengths. The card keeps memory for every size that it has ever seen, some thousands of them were too many: so few sizes, and small ones)
    fill = lambda rows, w: (on_dev([[B.eos] * (w - len(x)) + x for x in rows]), on_dev([[0] * (w - len(x)) + [1] * len(x) for x in rows]))
    with torch.no_grad():
        for n in range(1000000):
            if not order:
                break
            texts = [order.pop()]   # (the longest first: if the card has too little memory, it shows at once)
            rows, far = lambda some: sum(len(about[t]) for t in some), len(cut[texts[0]]) > 352   # (several texts in one view: fewer of them at once)
            while order and len(texts) < 16 and rows((*texts, order[-1])) <= (16 if heavy else 48) and (not far or rows((*texts, order[-1])) * many * len(cut[texts[0]]) <= 16000):
                texts.append(order.pop())
            those = [(r, i) for r, t in enumerate(texts) for i in about[t]]
            those, texts = those + [those[-1]] * (-len(those) % (4 if far else 16)), texts + [texts[-1]] * (2 ** math.ceil(math.log2(len(texts))) - len(texts))   # (few sizes: the card keeps memory for every one of them)
            w = max(len(cut[t]) for t in texts)
            ids, on = fill([cut[t] for t in texts], w + -w % (64 if heavy else 32))
            seen, B.put, B.along = DynamicCache(), None, None
            B.model.model(input_ids=ids, attention_mask=on, position_ids=(on.cumsum(1) - 1).clamp(min=0), past_key_values=seen, use_cache=True)
            which, m = on_dev([r for r, _ in those]), max(len(said[i]) for _, i in those)
            seen.batch_select_indices(which)
            m += -m % (32 if heavy else 8)
            ids, more = fill([said[i] for _, i in those], m)
            on = torch.cat([on[which], more], 1)
            at = (on.cumsum(1) - 1).clamp(min=0)[:, -m:]
            e, _ = B.embedded(ids, {})
            B.put = B.felt_by([(r, *jobs[i][:2]) for r, (_, i) in enumerate(those)], m - 1)
            if B.through and B.put is not None:
                row = {r: k for k, r in enumerate(B.put[0].tolist())}
                B.along = tuple(on_dev(v) for v in zip(*[(r, j, row[r]) for r, (_, i) in enumerate(those) if r in row for j in range(m - len(said[i]), m - 1)]))
            share = B.model.lm_head(B.model.model(inputs_embeds=e.to(B.emb.dtype), attention_mask=on, position_ids=at, past_key_values=seen, use_cache=True).last_hidden_state[:, -1]).float().log_softmax(-1)
            B.put = B.along = None   # (what the signs say is added once)
            silent, (v, k) = share[:, none].exp().tolist(), share.topk(many, 1)
            seen.batch_repeat_interleave(many)
            on, at, got, each, alive = on.repeat_interleave(many, 0), at[:, -1:].repeat_interleave(many, 0), [k.flatten()], [v.flatten()], k.flatten() != B.eos
            for j in range(most - 1):
                if not alive.any():
                    break
                on = torch.cat([on, on[:, -1:]], 1)
                v, k = B.model.lm_head(B.model.model(input_ids=got[-1][:, None], attention_mask=on, position_ids=at + j + 1, past_key_values=seen, use_cache=True).last_hidden_state[:, -1]).float().log_softmax(-1).max(-1)
                got.append(torch.where(alive, k, B.eos)), each.append(torch.where(alive, v, 0.0))
                alive = alive & (k != B.eos)
            got, each = torch.stack(got, 1).view(len(those), many, -1).tolist(), torch.stack(each, 1).view(len(those), many, -1).tolist()
            for r, (_, i) in enumerate(those):
                out[i] = []
                for x, v in zip(got[r], each[r]):
                    j = x.index(B.eos) + 1 if B.eos in x else len(x)
                    out[i].append((B.tok.decode(x[:j], skip_special_tokens=True).split("\n")[0].strip(" ."), silent[r], v[0], sum(v[:j]) / j))
            del seen
            if (heavy or n % 4 == 0 or not order) and B.dev.type == "mps":
                torch.mps.empty_cache()
    return out


def origin(a, texts, norm):
    """In which of these texts an answer stands: the first one that has it, or none."""
    return next((n for n, t in enumerate(texts) if norm(a) and f" {norm(a)} " in f" {norm(t)} "), None)


def told(feels, first, end):
    """What SmolLM2's state says about its answer (sure.py): how far it lies in the direction that means right."""
    import torch
    from sure import AT
    l = AT.index(feels["layer"])
    x = {"end": end[l], "end - first": end[l] - first[l], "both": torch.cat([end[l], first[l]])}[feels["what"]].float()
    return [float(x @ feels["direction"]) + feels["always"]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/converse-3", help="the asker, the one that finds, and the questions (converse.py)")
    p.add_argument("--speaks", default="runs/one-look", help="the one that answers (onelook.py, together.py)")
    p.add_argument("--alone", default="", help="a run of alone.py: Qwen reads and answers itself")
    p.add_argument("--due", action="store_true", help="with --modes plan: in every step it says what is due (the ceiling for every asker)")
    p.add_argument("--beside", default="", help="a run of alone.py: beside the one that answers Qwen reads the same passages, too, and whoever is surer is believed")
    p.add_argument("--only-watched", action="store_true", help="only the single steps of the watched questions, and what everybody offers there (offers.jsonl)")
    p.add_argument("--knows", default="", help="a run of knows.py: SmolLM2 knows the whole question, too")
    p.add_argument("--ways", default=";".join((NAMES, SENTENCE, WORDS)))
    p.add_argument("--modes", default="turns,plan", help="turns: Qwen hears every answer and asks on; plan: it says everything in the beginning")
    p.add_argument("--width", default="1,4", help="so many threads at most")
    p.add_argument("--passages", type=int, default=3, help="so many passages are answered from")
    p.add_argument("--answers", type=int, default=2, help="and so many answers come from each")
    p.add_argument("--together", action="store_true", help="these passages stand in one row, and it answers from all of them at once (three.py)")
    p.add_argument("--most", type=int, default=5, help="so many turns at most")
    p.add_argument("--every", type=int, default=1, help="every so-manieth question of the test")
    p.add_argument("--library", action="store_true", help="SmolLM2 looks through all passages there are, 21,100 in the test, not only through the some 20 that belong to a question")
    p.add_argument("--watched", action="store_true", help="whole conversations about the watched questions, too")
    p.add_argument("--with-words", action="store_true", help="beside the signs stand all the words that the asker points at, not only the names")
    p.add_argument("--sure", default="", help="runs that have learned already how sure an answer is (with commas between them); then only the test")
    p.add_argument("--feels", default="", help="a run of sure.py: SmolLM2's own state has a say in how sure it is of an answer; then only the test")
    p.add_argument("--signs", default="own", choices=("own", "others", "none"), help="with --modes plan: the control. Every plan gets the signs of another question's plan, or signs that say nothing")
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from library import Counted
    from real import grade, norm
    out, run, speaks, t0 = Path(args.out), Path(args.run), Path(args.speaks), time.time()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    z, kept = torch.load(run / "chains.pt"), torch.load(run / "places.pt")
    about = SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    A, K = Asker(about, torch.load(run / "asker.pt")), Knower(about, torch.load(run / "knower.pt"))
    if "wanted" not in A.x:
        raise SystemExit("this asker does not say everything from one look")
    asked = lambda way: ASK if way == SENTENCE else OWN if args.alone else SHORT if way == WORDS else SIGNS
    if args.knows:
        from knows import WHOLE_ASK, WHOLE_SIGNS, WHOLE_WORDS, reader
        asked = lambda way: {SENTENCE: WHOLE_ASK, WORDS: WHOLE_WORDS}.get(way, WHOLE_SIGNS)
    B = reader(args, torch.load(Path(args.knows) / "answerer.pt")) if args.knows else Answerer(SimpleNamespace(who="Q", ways=f"{OWN};{ASK}", into="", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": []}, torch.load(Path(args.alone) / "answerer.pt")) if args.alone else Answerer(SimpleNamespace(who="S", ways=f"{SIGNS};{ASK};{SHORT}", into="20,22,24", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * A.size)}]}, torch.load(speaks / "answerer.pt"))
    C = Answerer(SimpleNamespace(who="Q", ways=f"{OWN};{ASK}", into="", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": []}, torch.load(Path(args.beside) / "answerer.pt")) if args.beside else None
    weights = {way: np.array(r["weights"]) for way, r in json.loads((run / "results.json").read_text())["watched"]["one turn"].items()}
    words = lambda way, x: {SENTENCE: x["ask"], WORDS: x["words"], NAMES: x["names"], BARE: ""}[way]
    sent = lambda way, x: len(words(way, x).encode()) + 40 * (way in (NAMES, BARE)) + (len(x["names"].encode()) + 2) * (way == SENTENCE)

    due = {}   # (for --due: what every step of a plan should say)

    def side(name, every=1):
        """The questions of one side, their passages, and which of them belong to each."""
        chains = z[name][::every][:args.few or None]
        texts, where = ([z["texts"][t] for t in kept["at"]], {t: i for i, t in enumerate(kept["at"])}) if name == "watched" else (z["library"], {i: i for i in range(len(z["library"]))})
        due.update({(c["q"], len(t["known"])): planned({"q": c["q"], **t}) for c in chains for t in c["turns"]})
        return SimpleNamespace(chains=chains, texts=texts, where=where, there=kept[name].float(), count=Counted(texts), folder=[np.arange(len(texts)) if args.library else np.array(sorted({where[t] for x in c["turns"] for t in (x["text"], *x["wrong"]) if t in where})) for c in chains])

    def messages(way, front):
        looks = beside(way, A.looks(front), args.with_words)
        if args.signs != "own":   # (a plan is args.most + 1 looks, one after the other)
            far = len(looks) // (args.most + 1) // 2 * (args.most + 1)
            theirs = [{k: g[k] for k in ("wanted", "sought")} for g in looks[far:] + looks[:far]] if args.signs == "others" else [{k: torch.stack([g[k] for g in looks]).mean(0) for k in ("wanted", "sought")}] * len(looks)
            looks = [{**g, **x} for g, x in zip(looks, theirs)]
        wrote = A.writes(front) if way == SENTENCE and not args.due else [("", 1)] * len(front)
        if args.due:
            from alone import spelled
            steps = [due.get((q, len(known))) for q, known in front]
            return [{**g, "names": spelled(t, "words" if args.with_words and way == NAMES else "names") if t else "", "words": spelled(t, "words") if t else "", "ask": t["ask"] if t else "", "done": float(not t), "steps": 1} for g, t in zip(looks, steps)]
        return [{**g, "ask": w, "steps": n} for g, (w, n) in zip(looks, wrote)]

    def put(x, known):
        """A message of a plan, with the answers in their places."""
        return {**x, **{k: filled(x[k], known) for k in ("names", "words")}, "ask": re.sub(r"#(\d)", lambda m: known[int(m[1]) - 1] if 0 < int(m[1]) <= len(known) else m[0], x["ask"])}
    ahead = lambda n: [f"#{j}" for j in range(1, n + 1)]

    def offers(way, some, whose, S, known, tried=None):
        """To every message the answers from its best passages (without those that it has tried in vain): (passage, answer, [how well the passage fits, how clearly it has something to say, how likely the first piece of the answer
        is, how likely all of it, whether it only repeats something])."""
        fit = np.tensordot(weights[way], np.array([(K.looks_for(way, some) @ S.there.T).numpy()] + ([] if way == BARE else [S.count([words(way, x) for x in some])])), 1)
        jobs, of, got = [], [], [[] for _ in some]
        for i, c in enumerate(whose):
            v = fit[i, S.folder[c]]
            v = v - v.max() - np.log(np.exp(v - v.max()).sum())
            those = [n for n in np.argsort(-v) if not tried or int(S.folder[c][n]) not in tried[i]][:args.passages]
            for n in [those] * bool(those) if args.together else those:
                x = some[i]
                jobs.append((asked(way), {"name": "" if way == BARE else x["names"], "q": x["ask"], "short": x["words"], "numbers": x["wanted"], "whole": S.chains[c]["q"], "known": known[i]}, tuple(S.texts[t] for t in S.folder[c][n]) if args.together else S.texts[S.folder[c][n]]))
                of.append((i, tuple(S.folder[c][n].tolist()), v[n].tolist()) if args.together else (i, int(S.folder[c][n]), float(v[n])))
        if way in feels:
            from sure import several as with_states
        heard = [(0, *x) for x in zip(of, (with_states if way in feels else several)(B, jobs, args.answers))] + ([(1, *x) for x in zip(of, several(C, [(OWN, x, t) for _, x, t in jobs], args.answers))] if C else [])
        for who, (i, t, v), said in heard:
            for n, (a, silent, first, each, *states) in enumerate(said):
                if norm(a) in [norm(b) for b, *_ in said[:n]]:
                    continue
                again = f" {norm(a)} " in f" {norm(S.chains[whose[i]]['q'])} " or norm(a) in map(norm, known[i])
                at = origin(a, [S.texts[j] for j in t], norm) if args.together else None   # (how well a passage fits: that one in which the answer stands)
                got[i].append(((t[at or 0], *t) if args.together else t, a, [v if not args.together else min(v) if at is None else v[at], float(np.clip(np.log(max(1 - silent, 1e-9) / max(silent, 1e-9)), -8, 8)), max(first, -8.0), max(each, -5.0), float(again), *(told(feels[way], *states) if states else ())], *((who,) if C else ())))
        if C:   # how sure either is it learns for itself, and whether the other one says the same, too
            for some in got:
                some[:] = [(t, a, [*(f if not who else [0.0] * len(f)), *(f if who else [0.0] * len(f)), float(who), *(float(who == w and any(norm(a) == norm(b) for _, b, _, o in some if o != who)) for w in (0, 1))]) for t, a, f, who in list(some)]
        return got
    empty = lambda a: norm(a) in ("", NOTHING)

    def talk(way, S, width, sure, plan):
        """All conversations of one side, each in so many threads."""
        threads, ends, used = [[(1.0, [], [])] for _ in S.chains], [{} for _ in S.chains], np.zeros((len(S.chains), 5))   # used: messages, bytes there, answers, bytes back, steps of the asker
        if plan:   # all turns that there could be, side by side; what is sent goes as far as the first one in which Qwen believes that it knows
            all_ = messages(way, [(c["q"], ahead(n)) for c in S.chains for n in range(args.most + 1)])
            plans = [all_[c:c + args.most + 1] for c in range(0, len(all_), args.most + 1)]
            for u, x in zip(used, plans):
                n = next((n for n in range(1, args.most) if x[n]["done"] > 0.5), args.most)
                u += [1, sum(sent(way, y) for y in x[:n]), 0, 0, max(y["steps"] for y in x[:n])]
        for turn in range(args.most + 1):
            at = [(i, *x) for i, some in enumerate(threads) for x in some]
            if not at:
                break
            go = []
            for (i, w, known, log), x in zip(at, [put(plans[i][turn], known) for i, _, known, _ in at] if plan else messages(way, [(S.chains[i]["q"], known) for i, _, known, _ in at])):
                used[i] += [0, 0, 0, 0, 0 if plan else x["steps"]]
                d = 0.0 if not turn else 1.0 if turn == args.most else x["done"]
                if known and d > 0.01:
                    old = ends[i].get(norm(known[-1]), (0.0, "", []))
                    ends[i][norm(known[-1])] = old[0] + w * d * (0.01 if empty(known[-1]) else 1.0), known[-1], max(old[2], log, key=len)
                if 1 - d > 0.01:
                    go.append((i, w * (1 - d), known, log, x))
                    used[i] += [0 if plan else 1, 0 if plan else sent(way, x), 0, 0, 0]
            new, tried = [{} for _ in S.chains], []
            for _, _, known, log, _ in go:   # what has been tried since something was said the last time
                n = next((n for n, a in enumerate(reversed(known)) if not empty(a)), len(known))
                tried.append({t for x in log[len(log) - n:] for t in x["tried"]})
            for (i, w, known, log, x), some in zip(go, offers(way, [x for *_, x in go], [i for i, *_ in go], S, [known for _, _, known, _, _ in go], tried) if go else ()):
                used[i] += [0, 0, len(some), 0 if plan else sum(len(a.encode()) for _, a, _ in some), 0]
                say = [(a, t, 1 / (1 + math.exp(-(np.dot(sure[:-1], f) + sure[-1])))) for t, a, f in some if not empty(a)] or [(NOTHING, some[0][0] if some else -1, 0.02)]
                for a, t, q in say:
                    key = tuple(norm(k) for k in [*known, a])
                    old = new[i].get(key, (0.0,))
                    new[i][key] = max(old[0], w * q) if C else old[0] + w * q, [*known, a], [*log, {"says": words(way, x), "passage": t[0] if isinstance(t, tuple) else t, "answer": a, "sure": round(q, 3), "tried": sorted({j for t, *_ in some for j in (t if isinstance(t, tuple) else (t,))})}]
            threads = [sorted(n.values(), key=lambda v: -v[0])[:width] for n in new]
            if B.dev.type == "mps":
                print(f"  turn {turn + 1}: {len(go)} messages; {torch.mps.current_allocated_memory() / 2**30:.2f} GB in use, {torch.mps.driver_allocated_memory() / 2**30:.2f} with the rest", flush=True)
        out = []
        for c, e, u in zip(S.chains, ends, used):
            best = max(e.values(), key=lambda v: v[0]) if e else (0.0, "", [])
            whole = sum(v[0] for v in e.values()) or 1.0
            u[3] += len(best[1].encode()) * plan   # (then only the last answer goes back)
            out.append({"answer": best[1], "right": bool(grade(best[1], c["gold"])[0]), "sure": best[0] / whole, "weight": best[0], "log": best[2], "others": [(v[1], v[0] / whole) for v in sorted(e.values(), key=lambda v: -v[0])[1:4]], "used": u.tolist()})
        return out
    res, sure = {"odds": {}, "watched": {}, "test": {}}, {}
    for f in filter(None, args.sure.split(",")):
        sure |= {k: next(x for x in v.values() if isinstance(x, list)) for k, v in json.loads((Path(f) / "results.json").read_text())["odds"].items()}
    feels = torch.load(Path(args.feels) / "directions.pt") if args.feels else {}
    sure |= {f"{way}{m}": [*x["counts"], x["and"]] for way, x in feels.items() for m in ("", ", a plan")}
    for name, every in (("watched", 1), ("test", args.every))[bool(args.sure or args.feels):1 if args.only_watched else 2]:
        S = side(name, every)
        long, turns = np.array([len(c["turns"]) for c in S.chains]), [(i, c["q"], t) for i, c in enumerate(S.chains) for t in c["turns"]]
        for mode, way in ((mode, way) for mode in args.modes.split(",") for way in args.ways.split(";")):
            plan, which = mode == "plan", f"{way}, a plan" if mode == "plan" else way
            if name == "watched":   # with the right answers so far: how likely an offered answer is right
                some = [put(x, t["known"]) for x, (_, _, t) in zip(messages(way, [(q, ahead(len(t["known"]))) for _, q, t in turns]), turns)] if plan else messages(way, [(q, t["known"]) for _, q, t in turns])
                got = offers(way, some, [i for i, *_ in turns], S, [t["known"] for _, _, t in turns])
                X, y = [], []
                for some, (_, _, t) in zip(got, turns):
                    for _, a, f in some:
                        if not empty(a):
                            X.append(f), y.append(float(grade(a, [t["a"]])[0]))
                sure[which] = odds(np.array(X), np.array(y))
                if C or args.only_watched:
                    (out / f"offers-{way.replace(' ', '-')}.jsonl").write_text("".join(json.dumps({"q": q, "known": t["known"], "gold": t["a"], "offers": [(p, a, f, float(grade(a, [t["a"]])[0])) for p, a, f in some]}, ensure_ascii=False) + "\n" for some, (_, q, t) in zip(got, turns)))
                chance = 1 / (1 + np.exp(-(np.array(X) @ sure[which][:-1] + sure[which][-1])))
                first = [next((a for _, a, _ in some if not empty(a)), "") for some in got]
                best = [max(((np.dot(sure[which][:-1], f), a) for _, a, f in some if not empty(a)), default=(0, ""))[1] for some in got]
                right = lambda said: float(np.mean([grade(a, [t["a"]])[0] for a, (_, _, t) in zip(said, turns)]))
                res["odds"][which] = {"fits, has something to say, likely first piece, likely words, only repeats, always": sure[which], "offers": len(y), "right": float(np.mean(y)), "sure of the right ones": float(chance[np.array(y) == 1].mean()), "sure of the wrong ones": float(chance[np.array(y) == 0].mean()),
                                    "one turn: the first that says something": right(first), "one turn: the surest": right(best), "one turn: any of them": float(np.mean([max([grade(a, [t["a"]])[0] for _, a, _ in some], default=0) for some, (_, _, t) in zip(got, turns)]))}
                print(f"{which}: of {len(y)} offers {np.mean(y):.1%} are right; one turn: the first that says something {res['odds'][which]['one turn: the first that says something']:.1%}, the surest {res['odds'][which]['one turn: the surest']:.1%}, any of them {res['odds'][which]['one turn: any of them']:.1%}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
            for width in map(int, args.width.split(",") if (name == "test" or args.watched) and not args.only_watched else ()):
                said = talk(way, S, width, sure[which], plan)
                right, used = np.array([float(x["right"]) for x in said]), np.array([x["used"] for x in said]).mean(0)
                r = res[name].setdefault(which, {})[f"{width} threads"] = {"right": float(right.mean()), **{f"{n} turns": float(right[long == n].mean()) for n in (2, 3, 4) if (long == n).any()}, **dict(zip(("messages", "bytes there", "answers", "bytes back", "steps of the asker"), used.tolist())), "each": right.tolist()}
                print(f"{name}, {which}, {width} thread{'s' * (width > 1)}: right {r['right']:.1%} (" + ", ".join(f"{n} turns {r[f'{n} turns']:.1%}" for n in (2, 3, 4) if f"{n} turns" in r) + f"); {used[0]:.1f} messages with {used[1]:.0f} bytes, {used[2]:.1f} answers; {(time.time() - t0) / 60:.1f} minutes", flush=True)
                (out / f"{name}-{which.replace(',', '').replace(' ', '-')}-{width}.jsonl").write_text("".join(json.dumps({"q": c["q"], "gold": c["gold"], "turns": len(c["turns"]), **x}, ensure_ascii=False) + "\n" for c, x in zip(S.chains, said)))
                (out / "results.json").write_text(json.dumps(res, indent=1))
    if args.only_watched:
        (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
