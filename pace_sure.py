"""How long does a plan take when SmolLM2 takes the answer that it is surest of (threads.py --modes plan --width 1)? With the stopwatch, one conversation at a time, as in pace.py.

Qwen looks once at all turns side by side (sentences are then written side by side, as many as the plan has turns). For every turn SmolLM2 looks for its three best passages and answers from all three at once, from each in two ways; how sure it is of an
answer comes from the table that threads.py has learned. It goes on as long as a later answer could still be the surest one of the whole conversation. Once it reads the three passages anew for every turn; and once it still has them in mind.

    python3 -I pace_sure.py --out runs/pace-sure --converse runs/converse-3 --speaks runs/one-look --with-words --sure runs/threads-signs,runs/threads-plan      # some ten minutes, and nothing else should run
    python3 -I pace_sure.py --out runs/pace-sure-alone --alone runs/alone --with-words --ways "a sentence;names and signs" --sure runs/threads-alone-a-sentence,runs/threads-alone-names-and-signs      # Qwen does everything by itself (alone.py)

If what --alone has practised is to answer from another model's memory (borrow.py), then SmolLM2 reads the three passages, or has read all of them before; Qwen never does. --step: it is told at which step of its plan it is.

With --looks-up SmolLM2 only skims its passages (--passages of them) and points at the places where it is surest, and a Qwen (--beside) looks there and answers, too (threads.py --looks-up). Whatever the thinker computes is counted as well, in pieces: seconds say how
long somebody waits, pieces say how much work it is.

With --library it looks through all 21,100 passages for every message, and has none of them in mind (for one model alone that reads the twenty best of them: solo.py --pace --library 20). With --together it has its three passages in one view and answers once (three.py).
"""
import argparse, json, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import NAMES, SENTENCE, WAYS, WORDS, Asker, Knower, beside, filled
from pace import FINDING, QWEN, ANEW, KEPT
from reply import ASK, NOTHING, OWN, OWN_STEP, SHORT, SIGNS, Answerer
from threads import origin
from want import DEPTHS

LOOKS, WORK = "of that, Qwen looks there", "pieces computed for the answers"


def look_and_write(A, q, turns, most=40):
    """One look at all turns of a plan, and from there the sentences of those that come before Qwen believes that it is done, side by side."""
    import torch
    from transformers import DynamicCache
    front, line = [A.context(q, [f"#{j}" for j in range(1, n + 1)]) for n in range(turns + 1)], A.tok("\n", add_special_tokens=False)["input_ids"][0]
    w = max(len(f[1]) for f in front)
    w += -w % 32
    pad, seen = [w - len(f[1]) for f in front], DynamicCache()
    on = torch.tensor([[0] * p + [1] * (w - p) for p in pad], device=A.dev)
    at = (on.cumsum(1) - 1).clamp(min=0)
    with torch.no_grad():
        h = A.model.model(input_ids=torch.tensor([[A.eos] * p + f[1] for p, f in zip(pad, front)], device=A.dev), attention_mask=on, position_ids=at, past_key_values=seen, use_cache=True).last_hidden_state
        _, s, done, _ = A.reads(h, torch.full((turns + 1,), w - 1, device=A.dev))
        s, done, names = s[0].cpu().numpy(), done.sigmoid().tolist(), []
        for r, (p, (t, _, of, words)) in enumerate(zip(pad, front)):
            spots = np.flatnonzero(np.array(of) >= 0)
            names.append(A.pointed(t, words, np.bincount(np.array(of)[spots], s[r, p + spots], len(words)) > 0))
        end = next((n for n in range(1, turns) if done[n] > 0.5), turns)
        seen.batch_select_indices(torch.arange(end, device=A.dev))
        on, at, h, out, over = on[:end], at[:end], h[:end], [[] for _ in range(end)], [False] * end
        for n in range(most):
            k = A.model.lm_head(h[:, -1]).argmax(-1).tolist()
            for r, v in enumerate(k):
                if not over[r]:
                    out[r].append(v)
                    over[r] = v in (A.eos, line)
            if all(over) or n == most - 1:
                break
            on = torch.cat([on, on[:, -1:]], 1)
            h = A.model.model(input_ids=torch.tensor(k, device=A.dev)[:, None], attention_mask=on, position_ids=at[:, -1:] + n + 1, past_key_values=seen, use_cache=True).last_hidden_state
    said = [A.tok.decode([v for v in o if v != A.eos]).split("\n")[0].strip() for o in out]
    return [{"names": m, "ask": said[r] if r < end else None, "words": "", "wanted": None, "done": d} for r, (m, d) in enumerate(zip(names, done))], n + 1


def side_by_side(B, way, x, passages, seen=None, many=2, most=20, judge=None, texts=None):
    """What SmolLM2 says to one message behind several passages at once, from each with its likeliest first pieces: for every passage [(answer, how likely it finds that there is nothing to say, the logarithm of how likely the first piece is, and of all, per
    piece)]. seen: its state after each of these passages, if it still has them in mind. judge(passage, answer, nothing, first, all), how sure it would be of an answer (None: not known yet, at most): then no answer is finished that cannot win any more. texts: an answer has to stand in its passage (quote.py; if B has quotes).
    How many pieces it has computed is added to B.pieces."""
    import torch
    from transformers import DynamicCache
    said, w, rows, cache, dev = B.said(way, x, "test"), max(map(len, passages)), len(passages), DynamicCache(), B.dev
    m = len(said)
    on = torch.tensor([[0] * (w - len(p)) + [1] * (len(p) + m) for p in passages], device=dev)
    at = (on.cumsum(1) - 1).clamp(min=0)
    with torch.no_grad():
        if seen:
            for l in range(len(seen[0].layers)):
                cache.update(*(torch.cat([torch.nn.functional.pad(getattr(s.layers[l], k), (0, 0, w - len(p), 0)) for s, p in zip(seen, passages)]) for k in ("keys", "values")), l)
            ids, start = [said] * rows, w
        else:
            ids, start = [[B.eos] * (w - len(p)) + p + said for p in passages], 0
        e, _ = B.embedded(torch.tensor(ids, device=dev), {})
        B.put = B.felt_by([(r, way, x) for r in range(rows)], len(ids[0]) - 1)
        if B.through and B.put is not None:
            spots = [(r, j) for r in range(rows) for j in range(len(ids[0]) - m, len(ids[0]) - 1)]
            B.along = tuple(torch.tensor(v, device=dev) for v in zip(*[(r, j, r) for r, j in spots]))
        share = B.model.lm_head(B.model.model(inputs_embeds=e.to(B.emb.dtype), attention_mask=on, position_ids=at[:, start:], past_key_values=cache, use_cache=True).last_hidden_state[:, -1]).float().log_softmax(-1)
        B.put = B.along = None   # (what the signs say is added once)
        quotes = getattr(B, "quotes", None) if texts else None
        where = quotes.begin(texts) if quotes else None
        silent, (v, k) = share[:, B.enc(f" {NOTHING}")[0]].exp().tolist(), quotes.best(share, where, many) if quotes else share.topk(many, 1)
        where = quotes.go([x for x in where for _ in range(many)], k.flatten().tolist()) if quotes else None
        B.pieces = getattr(B, "pieces", 0) + rows * m + (0 if seen else sum(map(len, passages)))
        cache.batch_repeat_interleave(many)
        on, last, got, each, alive = on.repeat_interleave(many, 0), at[:, -1:].repeat_interleave(many, 0), [k.flatten()], [v.flatten()], k.flatten() != B.eos
        given_up = set()
        if judge:
            lead, runs, begins = -1e9, alive.tolist(), v.flatten().tolist()
            most_ = [judge(n // many, None, silent[n // many], begins[n], None) for n in range(rows * many)]
        for j in range(most - 1):
            if not alive.any():
                break
            on = torch.cat([on, on[:, -1:]], 1)
            B.pieces += rows * many
            share = B.model.lm_head(B.model.model(input_ids=got[-1][:, None], attention_mask=on, position_ids=last + j + 1, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]).float().log_softmax(-1)
            v, k = (x[:, 0] for x in quotes.best(share, where)) if quotes else share.max(-1)
            got.append(torch.where(alive, k, B.eos)), each.append(torch.where(alive, v, 0.0))
            alive = alive & (k != B.eos)
            where = quotes.go(where, got[-1].tolist()) if quotes else None
            if judge:
                now, x_, v_ = alive.tolist(), None, None
                for n in [n for n in range(rows * many) if runs[n] and not now[n]]:   # these are finished
                    x_, v_ = (x_, v_) if x_ else (torch.stack(got, 1).tolist(), torch.stack(each, 1).tolist())
                    a = B.tok.decode([k for k in x_[n] if k != B.eos], skip_special_tokens=True).split("\n")[0].strip(" .")
                    lead = max(lead, judge(n // many, a, silent[n // many], begins[n], sum(v_[n]) / len(v_[n])))
                stop = [n for n in range(rows * many) if now[n] and most_[n] <= lead]
                if stop:
                    given_up |= set(stop)
                    now = [r and n not in given_up for n, r in enumerate(now)]
                    alive = torch.tensor(now, device=dev)
                runs = now
        got, each = torch.stack(got, 1).view(rows, many, -1).tolist(), torch.stack(each, 1).view(rows, many, -1).tolist()
    out = []
    for r in range(rows):
        out.append([])
        for a, (x, v) in enumerate(zip(got[r], each[r])):
            if r * many + a in given_up:
                continue
            j = x.index(B.eos) + 1 if B.eos in x else len(x)
            out[r].append((B.tok.decode(x[:j], skip_special_tokens=True).split("\n")[0].strip(" ."), silent[r], v[0], sum(v[:j]) / j))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--converse", default="runs/converse-3", help="the asker, the one that finds, and the questions (converse.py)")
    p.add_argument("--speaks", default="runs/one-look", help="the one that answers (onelook.py)")
    p.add_argument("--alone", default="", help="a run of alone.py: Qwen reads and answers itself")
    p.add_argument("--knows", default="", help="a run of knows.py: SmolLM2 knows the whole question, too")
    p.add_argument("--beside", default="", help="with --looks-up: a run of alone.py, the Qwen that looks where the first one points")
    p.add_argument("--looks-up", type=int, default=0, help="so many places it looks at (threads.py)")
    p.add_argument("--nods", type=int, default=0, help="with --beside: it writes nothing and only nods at so many of the first one's surest answers (threads.py --nods)")
    p.add_argument("--trusts", default="", help="with --looks-up or --nods: a run of threads.py; how sure the first one is of its answers")
    p.add_argument("--around", type=int, default=0, help="with --looks-up: only so many sentences there (0: the whole passage)")
    p.add_argument("--one-view", action="store_true", help="with --looks-up: all places in one view")
    p.add_argument("--passages", type=int, default=3, help="so many passages are answered from")
    p.add_argument("--quotes", action="store_true", help="an answer has to stand in the passage, word for word (quote.py)")
    p.add_argument("--step", action="store_true", help="with --alone: it is told at which step of the plan it is (it has to have practised that: alone.py --step)")
    p.add_argument("--sure", default="runs/threads-signs,runs/threads-plan", help="runs of threads.py that have learned how sure an answer is, for every way")
    p.add_argument("--ways", default=";".join((SENTENCE, WORDS, NAMES)))
    p.add_argument("--with-words", action="store_true", help="beside the signs stand all the words that the asker points at, not only the names")
    p.add_argument("--together", action="store_true", help="its three passages stand in one row, and it answers from all of them at once (three.py)")
    p.add_argument("--library", action="store_true", help="for every message it looks through all passages there are, not through the folder of the question")
    p.add_argument("--many", type=int, default=30, help="so many questions of the test, as many of two turns as of three and of four")
    p.add_argument("--rounds", type=int, default=3, help="so many times through everything; the first does not count")
    p.add_argument("--most", type=int, default=5, help="so many turns at most")
    p.add_argument("--finish", action="store_true", help="it finishes every answer, also those that cannot win any more")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from transformers import DynamicCache
    from alone import lone, practised
    from library import Counted
    from quote import Quotes, around
    from real import norm
    out, run, speaks = Path(args.out), Path(args.converse), Path(args.speaks)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    sure, then = {}, {}
    for f in args.sure.split(","):
        for k, v in json.loads((Path(f) / "results.json").read_text())["odds"].items():
            if k.endswith(", a plan"):
                way = k[:-len(", a plan")]
                sure[way], t = next(x for x in v.values() if isinstance(x, list)), Path(f) / f"test-{k.replace(',', '').replace(' ', '-')}-1.jsonl"
                then[way] = {x["q"]: x["answer"] for x in map(json.loads, open(t))} if t.exists() else {}
    z, about = torch.load(run / "chains.pt"), SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    A, K = Asker(about, torch.load(run / "asker.pt")), Knower(about, torch.load(run / "knower.pt"))
    asked = lambda way: OWN_STEP if args.step else ASK if way == SENTENCE else OWN if args.alone else SHORT if way == WORDS else SIGNS
    if args.knows:
        from knows import WHOLE_ASK, WHOLE_SIGNS, WHOLE_WORDS, reader
        asked = lambda way: {SENTENCE: WHOLE_ASK, WORDS: WHOLE_WORDS}.get(way, WHOLE_SIGNS)
    B = reader(args, torch.load(Path(args.knows) / "answerer.pt")) if args.knows else lone(args.alone, args.cpu) if args.alone else Answerer(SimpleNamespace(who="S", ways=f"{SIGNS};{ASK};{SHORT}", into="20,22,24", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * A.size)}]}, torch.load(speaks / "answerer.pt"))
    C = lone(args.beside, args.cpu) if args.looks_up or args.nods else None
    trusts = {k[:-len(", a plan")]: next(x for x in v.values() if isinstance(x, list)) for k, v in json.loads((Path(args.trusts) / "results.json").read_text())["odds"].items() if k.endswith(", a plan")} if C else {}
    if args.quotes:
        for X in filter(None, (B, C)):
            X.quotes = Quotes(X.tok, X.eos, NOTHING)
    there, texts = torch.load(run / "places.pt")["test"].float(), z["library"]
    count, weights = Counted(texts), {way: np.array(r["weights"]) for way, r in json.loads((run / "results.json").read_text())["watched"]["one turn"].items()}
    chains = [c for n in (2, 3, 4) for c in [c for c in z["test"] if len(c["turns"]) == n][:args.many // 3]]
    folders = [np.arange(len(texts)) if args.library else np.array(sorted({t for x in c["turns"] for t in (x["text"], *x["wrong"])})) for c in chains]
    free = torch.mps.empty_cache if B.dev.type == "mps" else torch.cuda.empty_cache if B.dev.type == "cuda" else lambda: None
    torch.mps.empty_cache = lambda: None   # (see pace.py)
    ways, ahead, empty = args.ways.split(";"), lambda n: [f"#{j}" for j in range(1, n + 1)], lambda a: norm(a) in ("", NOTHING)
    kinds = [(way, mind) for mind in (False, True)[:2 - (args.library or args.together)] for way in ways]

    def talk(way, c, f, kept):
        """One conversation, and how long every part of it took."""
        spent, known, tried, weight, ends = {}, [], set(), 1.0, {}

        def watch(what, work, *a):
            t = time.perf_counter()
            got = work(*a)
            spent[what] = spent.get(what, 0.0) + time.perf_counter() - t
            return got

        def best(x):
            """Its three best passages, and the logarithm of how well each fits, among all of its folder."""
            fit = np.tensordot(weights[way], np.array([(K.looks_for(way, [x]) @ (there if args.library else there[f]).T).numpy(), count([{SENTENCE: x["ask"], WORDS: x["words"], NAMES: x["names"]}[way]])[:, f]]), 1)[0]
            v = fit - fit.max() - np.log(np.exp(fit - fit.max()).sum())
            return [(int(f[n]), float(v[n])) for n in np.argsort(-v) if int(f[n]) not in tried][:args.passages]

        def looks_there(x, some, m, seen):
            """SmolLM2 answers from all of them, and Qwen looks where SmolLM2 is surest (threads.py, points): the surest answer of the two, and how sure."""
            def offers(passages, heard, *more):
                for (t, v, _), said, extra in zip(passages, heard, *more or [[()] * len(passages)]):
                    for n, (a, silent, first, each) in enumerate(said):
                        if norm(a) not in [norm(b) for b, *_ in said[:n]]:
                            yield t, a, [v, float(np.clip(np.log(max(1 - silent, 1e-9) / max(silent, 1e-9)), -8, 8)), max(first, -8.0), max(each, -5.0), float(f" {norm(a)} " in f" {norm(c['q'])} " or norm(a) in map(norm, known)), *extra]
            passages = [(t, v, texts[t]) for t, v in some]
            mine, w = list(offers(passages, side_by_side(B, asked(way), m, [B.cut(p) for *_, p in passages], seen, texts=[p for *_, p in passages] if args.quotes else None))), trusts[way]
            if args.nods:
                from nods import nod
                best = []
                for y, t, a, f_ in sorted(((float(np.dot(w[:-1], f_)) + w[-1], t, a, f_) for t, a, f_ in mine if not empty(a)), key=lambda q: -q[0]):
                    if norm(a) not in [norm(b[1]) for b in best] and len(best) < args.nods:
                        best.append((t, a, f_, y))
                t0 = time.perf_counter()
                heard = nod(C, [({**m, "name": "", "q": ""}, around(texts[t], [a], args.around) if args.around else texts[t], a) for t, a, *_ in best], practised(args.beside)) if best else []
                spent[LOOKS] = spent.get(LOOKS, 0.0) + time.perf_counter() - t0
                say = [(float(1 / (1 + np.exp(-(np.dot(sure[way][:-1], [*f_, *h, y]) + sure[way][-1])))), a) for (_, a, f_, y), h in zip(best, heard)]
                return max(say, key=lambda q: q[0]) if say else (0.02, NOTHING)
            best = {}
            for y, t, a, v in sorted(((float(np.dot(w[:-1], f_)) + w[-1] if not empty(a) else -7.0, t, a, f_[0]) for t, a, f_ in mine), key=lambda q: -q[0]):
                if t in best or len(best) < args.looks_up:
                    best.setdefault(t, (y, v, []))[2].extend([a] * (not empty(a)))
            seen_ = [(t, v, around(texts[t], said, args.around) if args.around else texts[t], y) for t, (y, v, said) in best.items()]
            t0, views = time.perf_counter(), ["\n\n".join(p for _, _, p, _ in seen_)] if args.one_view else [p for _, _, p, _ in seen_]
            heard = side_by_side(C, practised(args.beside), {**m, "name": "", "q": ""}, [C.cut(p) for p in views], None, texts=views if args.quotes else None)
            if args.one_view:   # (an answer belongs to the place in which it stands)
                theirs = []
                for t, a, f_ in offers([(0, 0.0, "")], heard):
                    t, v, _, y = next((s for s in seen_ if norm(a) and f" {norm(a)} " in f" {norm(s[2])} "), seen_[0])
                    theirs.append((t, a, [v, *f_[1:], y]))
            else:
                theirs = list(offers([s[:3] for s in seen_], heard, [(y,) for *_, y in seen_]))
            spent[LOOKS] = spent.get(LOOKS, 0.0) + time.perf_counter() - t0
            says, w, say = lambda a, others: float(not empty(a) and any(norm(a) == norm(b) for _, b, _ in others)), sure[way], {}
            for a, f_ in [(a, [*f_, *[0.0] * 6, 0.0, says(a, theirs)]) for _, a, f_ in mine] + [(a, [*[0.0] * 5, *f_, 1.0, says(a, mine)]) for _, a, f_ in theirs]:
                if not empty(a):
                    say[norm(a)] = max(say.get(norm(a), (0.0,))[0], float(1 / (1 + np.exp(-(np.dot(w[:-1], f_) + w[-1]))))), a
            return max(say.values(), key=lambda q: q[0]) if say else (0.02, NOTHING)

        def surest(x, some):
            """The answer that it is surest of (threads.py), and how sure. The same answer from several passages counts together."""
            say, m, w, seen = {}, {"name": x["names"], "q": x["ask"], "short": x["words"], "numbers": x["wanted"], "whole": c["q"], "known": known, "of": next((n for n in range(1, args.most) if whole[n]["done"] > 0.5), args.most)}, sure[way], kept and [kept[t] for t, _ in some]
            if not kept and hasattr(B, "handed"):   # (another model reads these passages now, and hands its memory over)
                seen = B.handed([texts[t] for t, _ in some])

            if C:
                return looks_there(x, some, m, seen)

            def judge(r, a, silent, first, each):
                if a is not None and empty(a):
                    return -1e9
                again = a is not None and (f" {norm(a)} " in f" {norm(c['q'])} " or norm(a) in map(norm, known))
                fits = some[r][1]
                if args.together:   # that one in which the answer stands
                    at = None if a is None else origin(a, [texts[t] for t, _ in some], norm)
                    fits = (max if w[0] > 0 else min)(v for _, v in some) if a is None else min(v for _, v in some) if at is None else some[at][1]
                return w[0] * fits + w[1] * float(np.clip(np.log(max(1 - silent, 1e-9) / max(silent, 1e-9)), -8, 8)) + w[2] * max(first, -8.0) + (max(0.0, -5 * w[3]) if each is None else w[3] * max(each, -5.0)) + (max(0.0, w[4]) if a is None else w[4] * again) + w[5]
            for r, said in enumerate(side_by_side(B, asked(way), m, [B.cut(tuple(texts[t] for t, _ in some))] if args.together else [B.cut(texts[t]) for t, _ in some], seen, judge=None if args.finish else judge, texts=[tuple(texts[t] for t, _ in some)] if args.together and args.quotes else [texts[t] for t, _ in some] if args.quotes else None)):
                for n, (a, silent, first, each) in enumerate(said):
                    if not empty(a) and norm(a) not in [norm(b) for b, *_ in said[:n]]:
                        say[norm(a)] = say.get(norm(a), (0.0,))[0] + float(1 / (1 + np.exp(-judge(r, a, silent, first, each)))), a
            return max(say.values(), key=lambda q: q[0]) if say else (0.02, NOTHING)
        whole, steps = watch(QWEN, look_and_write, A, c["q"], args.most) if way == SENTENCE else (watch(QWEN, lambda: [{**x, "ask": ""} for x in beside(way, A.looks([(c["q"], ahead(n)) for n in range(args.most + 1)]), args.with_words)]), 1)
        for X in filter(None, (B, C)):
            X.pieces = 0
        for turn in range(args.most + 1):
            x = whole[turn]
            d = 0.0 if not turn else 1.0 if turn == args.most else x["done"]
            if known and d > 0.01:
                ends[known[-1]] = ends.get(known[-1], 0.0) + weight * d * (0.01 if empty(known[-1]) else 1.0)
            weight *= 1 - d
            if d > 0.99 or ends and weight <= max(ends.values()):   # nothing that is still to come could count more
                break
            if x["ask"] is None:   # (a sentence that was not in the plan; seldom)
                x["ask"] = watch(QWEN, lambda: A.writes([(c["q"], ahead(turn))])[0][0])
            x = {**x, **{k: filled(x[k], known) for k in ("names", "words")}, "ask": re.sub(r"#(\d)", lambda m: known[int(m[1]) - 1] if 0 < int(m[1]) <= len(known) else m[0], x["ask"])}
            some = watch(FINDING, best, x)
            q, a = watch(KEPT if kept else ANEW, surest, x, some)
            tried = tried | {t for t, _ in some} if empty(a) else set()
            weight *= q
            known.append(a)
        spent[WORK] = (C or B).pieces   # (what the one computes that has the last word; not a time)
        return max(ends, key=ends.get), spent, steps, len(known)
    times, said, first = {}, {}, {}
    for r in range(args.rounds):
        for i, (c, f) in enumerate(zip(chains, folders)):
            free()
            t, kept = time.perf_counter(), {}
            for j in f.tolist() if not args.library else ():   # SmolLM2 reads its folder once; what it has in mind afterwards stays
                if hasattr(B, "handed"):
                    continue
                kept[j] = DynamicCache()
                with torch.no_grad():
                    float(B.model.model(input_ids=torch.tensor([B.cut(texts[j])], device=B.dev), past_key_values=kept[j], use_cache=True).last_hidden_state[0, -1, 0])
            if hasattr(B, "handed") and not args.library:
                kept = dict(zip(f.tolist(), B.handed([texts[j] for j in f.tolist()])))
                float(kept[int(f[-1])].layers[-1].keys[0, 0, -1, 0])
            if r:
                first.setdefault(i, []).append(time.perf_counter() - t)
            for n in range(len(kinds)):   # every kind comes first, and last, about equally often
                way, mind = kinds[(n * (1 if r % 2 else -1) + 5 * i + r) % len(kinds)]
                last, spent, steps, long = talk(way, c, f, kept if mind else None)
                if r:
                    times.setdefault((way, mind), {}).setdefault(i, []).append({**spent, "turns": long, "steps": steps})
                    said[way, mind, i] = last
            del kept
        print(f"round {r + 1} of {args.rounds}", flush=True)
    called = lambda way, mind: f"{way}, {'still in mind' if mind else 'read anew'}, a plan, the surest answer"
    same = {called(way, mind): float(np.mean([norm(said[way, mind, i]) == norm(then[way][c["q"]]) for i, c in enumerate(chains) if c["q"] in then[way]])) for way, mind in kinds if any(c["q"] in then.get(way, ()) for c in chains)}
    res, whole, g = {"questions": len(chains), "SmolLM2 reads the folder once": None if args.library else float(np.mean([np.median(v) for v in first.values()])), "the same last answer as in the test": same, "ways": {}}, {}, np.random.default_rng(0)
    for (way, mind), v in times.items():   # the median of the rounds for every question, then the mean over the questions
        parts = {k: np.array([np.median([x.get(k, 0.0) for x in v[i]]) for i in range(len(chains))]) for k in (QWEN, FINDING, KEPT if mind else ANEW, *[LOOKS] * bool(C), WORK, "turns", "steps")}
        whole[way, mind] = sum(x for k, x in parts.items() if k in (QWEN, FINDING, KEPT, ANEW))
        res["ways"][called(way, mind)] = {"seconds": float(whole[way, mind].mean()), **{k: float(x.mean()) for k, x in parts.items()}, "each": whole[way, mind].tolist()}
    for way, mind in kinds:
        if way != SENTENCE and (SENTENCE, mind) in whole:
            pick = g.integers(len(chains), size=(10000, len(chains)))
            q = whole[SENTENCE, mind][pick].mean(1) / whole[way, mind][pick].mean(1)
            res["ways"][called(way, mind)]["so many times as fast as the plan in sentences"] = [float(whole[SENTENCE, mind].mean() / whole[way, mind].mean()), float(np.quantile(q, 0.025)), float(np.quantile(q, 0.975))]
    for name, r in res["ways"].items():
        print(f"{name}: {r['seconds']:.2f} s (" + ", ".join(f"{k} {v:.2f}" for k, v in r.items() if k in (QWEN, FINDING, ANEW, KEPT, LOOKS)) + f"), {r['turns']:.1f} turns, {r['steps']:.1f} steps, {r[WORK]:.0f} {WORK}"
              + ("; {:.2f} times as fast as the plan in sentences ({:.2f} to {:.2f})".format(*r["so many times as fast as the plan in sentences"]) if "so many times as fast as the plan in sentences" in r else ""), flush=True)
    print("the same last answer as in the test:", {k: f"{v:.0%}" for k, v in same.items()}, "" if args.library else f"; SmolLM2 reads a folder once in {res['SmolLM2 reads the folder once']:.2f} s", flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
