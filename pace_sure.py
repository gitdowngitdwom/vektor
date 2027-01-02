"""How long does a plan take when SmolLM2 takes the answer that it is surest of (threads.py --modes plan --width 1)? With the stopwatch, one conversation at a time, as in pace.py.

Qwen looks once at all turns side by side (sentences are then written side by side, as many as the plan has turns). For every turn SmolLM2 looks for its three best passages and answers from all three at once, from each in two ways; how sure it is of an
answer comes from the table that threads.py has learned. It goes on as long as a later answer could still be the surest one of the whole conversation. Once it reads the three passages anew for every turn; and once it still has them in mind.

    python3 -I pace_sure.py --out runs/pace-sure --converse runs/converse-3 --speaks runs/one-look --with-words --sure runs/threads-signs,runs/threads-plan      # some ten minutes, and nothing else should run
    python3 -I pace_sure.py --out runs/pace-sure-alone --alone runs/alone --with-words --ways "a sentence;names and signs" --sure runs/threads-alone-a-sentence,runs/threads-alone-names-and-signs      # Qwen does everything by itself (alone.py)

If what --alone has practised is to answer from another model's memory (borrow.py), then SmolLM2 reads the three passages, or has read all of them before; Qwen never does. --step: it is told at which step of its plan it is.

With --looks-up SmolLM2 only skims its passages (--passages of them) and points at the places where it is surest, and a Qwen (--beside) looks there and answers, too (threads.py --looks-up). Whatever the thinker computes is counted as well, in pieces: seconds say how
long somebody waits, pieces say how much work it is.

With --width 4 it follows four threads (threads.py), all messages of a turn side by side, and a passage that several of them are about is read once. With --at-end as well nobody looks at anything before the end: then Qwen nods once at all answers on the way
to the likeliest ends (the tree). Both kinds stop as soon as nothing that is still to come could change what is decided. And with --last-word it looks once more, at the whole passage where the best way ends, and says the last answer itself (last_word.py).

With --library it looks through all 21,100 passages for every message, and has none of them in mind (for one model alone that reads the twenty best of them: solo.py --pace --library 20). With --together it has its three passages in one view and answers once (three.py).
"""
import argparse, json, math, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import NAMES, SENTENCE, WAYS, WORDS, Asker, Knower, beside, filled
from pace import FINDING, QWEN, ANEW, KEPT
from reply import ASK, NOTHING, OWN, OWN_STEP, SHORT, SIGNS, Answerer
from threads import origin
from want import DEPTHS

LOOKS, LAST, WORK, SKIMS = "of that, Qwen looks there", "of that, for the last word", "pieces computed for the answers", "pieces computed by the one that skims"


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


def chooser(B, quotes, where, first, many):
    """For room.py: the likeliest next piece of every answer, out of those that may come (quote.py), and how many pieces that costs."""
    where, over = quotes.go([x for x in where for _ in range(many)], first) if quotes else None, ((None, None), None, 0)

    def choose(share, rows):
        B.pieces += sum(r is not None for r in rows)
        if not quotes:
            return share.max(-1)
        v, k = quotes.best(share, [where[r] if r is not None else over for r in rows])
        for r, x in zip(rows, k[:, 0].tolist()):
            if r is not None:
                where[r] = quotes.go([where[r]], [x])[0]
        return v[:, 0], k[:, 0]
    return choose


def side_by_side(B, way, x, passages, seen=None, many=2, most=20, judge=None, texts=None):
    """What SmolLM2 says to one message behind several passages at once, from each with its likeliest first pieces: for every passage [(answer, how likely it finds that there is nothing to say, the logarithm of how likely the first piece is, and of all, per
    piece)]. seen: its state after each of these passages, if it still has them in mind. judge(passage, answer, nothing, first, all), how sure it would be of an answer (None: not known yet, at most): then no answer is finished that cannot win any more. texts: an answer has to stand in its passage (quote.py; if B has quotes).
    How many pieces it has computed is added to B.pieces."""
    import torch
    from room import share_heads, write
    from transformers import DynamicCache
    share_heads()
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
        B.pieces = getattr(B, "pieces", 0) + rows * m + (0 if seen else sum(map(len, passages)))
        first, begins, given_up, over = k.flatten().tolist(), v.flatten().tolist(), set(), {n for n, x in enumerate(k.flatten().tolist()) if x == B.eos}
        lead, most_ = [-1e9], [judge(n // many, None, silent[n // many], begins[n], None) for n in range(rows * many)] if judge else None

        def stop(words, sure):
            """What cannot win any more is given up."""
            for n in range(rows * many):
                if n not in over and words[n] and words[n][-1] == B.eos:   # this one is finished
                    over.add(n)
                    a = B.tok.decode([first[n], *words[n][:-1]], skip_special_tokens=True).split("\n")[0].strip(" .")
                    lead[0] = max(lead[0], judge(n // many, a, silent[n // many], begins[n], (begins[n] + sum(sure[n])) / (1 + len(sure[n]))))
            given_up.update(n for n in range(rows * many) if n not in over and most_[n] <= lead[0])
            return given_up
        words, sure = write(B.model, cache, on, at[:, -1:], k.flatten(), many, most, B.eos, chooser(B, quotes, where, first, many), stop if judge else None)
        got, each = [[[first[n], *words[n]] for n in range(r * many, (r + 1) * many)] for r in range(rows)], [[[begins[n], *sure[n]] for n in range(r * many, (r + 1) * many)] for r in range(rows)]
    out = []
    for r in range(rows):
        out.append([])
        for a, (x, v) in enumerate(zip(got[r], each[r])):
            if r * many + a in given_up:
                continue
            j = x.index(B.eos) + 1 if B.eos in x else len(x)
            out[r].append((B.tok.decode(x[:j], skip_special_tokens=True).split("\n")[0].strip(" ."), silent[r], v[0], sum(v[:j]) / j))
    return out


def all_at_once(B, way, some, passages, seen=None, many=2, most=20, texts=None):
    """As side_by_side, for several messages: some [(message, the number of the passage behind which it stands)]. A passage that several messages are about is read only once (seen: not even that)."""
    import torch
    from room import share_heads, write
    from transformers import DynamicCache
    share_heads()
    said, w, rows, cache, dev = [B.said(way, x, "test") for x, _ in some], max(map(len, passages)), len(some), DynamicCache(), B.dev
    m, pick = max(map(len, said)), [i for _, i in some]
    with torch.no_grad():
        if seen:
            for l in range(len(seen[0].layers)):
                cache.update(*(torch.cat([torch.nn.functional.pad(getattr(s.layers[l], k), (0, 0, w - len(p), 0)) for s, p in zip(seen, passages)]) for k in ("keys", "values")), l)
        else:
            on = torch.tensor([[0] * (w - len(p)) + [1] * len(p) for p in passages], device=dev)
            B.model.model(input_ids=torch.tensor([[B.eos] * (w - len(p)) + p for p in passages], device=dev), attention_mask=on, position_ids=(on.cumsum(1) - 1).clamp(min=0), past_key_values=cache, use_cache=True)
        cache.batch_select_indices(torch.tensor(pick, device=dev))
        on = torch.tensor([[0] * (w - len(passages[i])) + [1] * len(passages[i]) + [0] * (m - len(s)) + [1] * len(s) for i, s in zip(pick, said)], device=dev)
        at = (on.cumsum(1) - 1).clamp(min=0)
        e, _ = B.embedded(torch.tensor([[B.eos] * (m - len(s)) + s for s in said], device=dev), {})
        B.put = B.felt_by([(r, way, x) for r, (x, _) in enumerate(some)], m - 1)
        if B.through and B.put is not None:
            row = {r: k for k, r in enumerate(B.put[0].tolist())}
            B.along = tuple(torch.tensor(v, device=dev) for v in zip(*[(r, j, row[r]) for r, s in enumerate(said) if r in row for j in range(m - len(s), m - 1)]))
        share = B.model.lm_head(B.model.model(inputs_embeds=e.to(B.emb.dtype), attention_mask=on, position_ids=at[:, w:], past_key_values=cache, use_cache=True).last_hidden_state[:, -1]).float().log_softmax(-1)
        B.put = B.along = None
        quotes = getattr(B, "quotes", None) if texts else None
        where = quotes.begin([texts[i] for i in pick]) if quotes else None
        silent, (v, k) = share[:, B.enc(f" {NOTHING}")[0]].exp().tolist(), quotes.best(share, where, many) if quotes else share.topk(many, 1)
        B.pieces = getattr(B, "pieces", 0) + sum(map(len, said)) + (0 if seen else sum(map(len, passages)))
        first, begins = k.flatten().tolist(), v.flatten().tolist()
        words, sure = write(B.model, cache, on, at[:, -1:], k.flatten(), many, most, B.eos, chooser(B, quotes, where, first, many))
        got, each = [[[first[n], *words[n]] for n in range(r * many, (r + 1) * many)] for r in range(rows)], [[[begins[n], *sure[n]] for n in range(r * many, (r + 1) * many)] for r in range(rows)]
    out = []
    for r in range(rows):
        out.append([])
        for x, v in zip(got[r], each[r]):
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
    p.add_argument("--width", type=int, default=1, help="so many threads at most (threads.py)")
    p.add_argument("--at-end", type=int, default=0, help="with --nods and --width: it nods only once, at the end, at all answers on the way to so many of the likeliest ends (threads.py --at-end)")
    p.add_argument("--last-word", action="store_true", help="with --at-end: then it reads the passage where the best way ends, and says the last answer itself (last_word.py)")
    p.add_argument("--quotes", action="store_true", help="an answer has to stand in the passage, word for word (quote.py)")
    p.add_argument("--step", action="store_true", help="with --alone: it is told at which step of the plan it is (it has to have practised that: alone.py --step)")
    p.add_argument("--sure", default="runs/threads-signs,runs/threads-plan", help="runs of threads.py that have learned how sure an answer is, for every way")
    p.add_argument("--same-as", default="", help="a run of threads.py whose answers should come out here, too (nothing: that of --sure)")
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
    if args.last_word and not args.at_end or args.at_end and not args.nods or args.width > 1 and (args.together or (args.looks_up or args.nods) and not args.at_end):
        raise SystemExit("--last-word needs --at-end, and --at-end needs --nods; --width goes without --together, and with --nods only together with --at-end")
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
                sure[way], t = next(x for x in v.values() if isinstance(x, list)), Path(args.same_as or f) / f"test-{k.replace(',', '').replace(' ', '-')}-{args.width}.jsonl"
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
    tidy = lambda: free() if B.dev.type == "mps" and torch.mps.driver_allocated_memory() > 4.3e9 else None   # (this Mac's card keeps memory for every size that it has ever had, and with four threads there are many. It gives it back while the watch stands still)
    ways, ahead, empty = args.ways.split(";"), lambda n: [f"#{j}" for j in range(1, n + 1)], lambda a: norm(a) in ("", NOTHING)
    kinds = [(way, mind) for mind in (False, True)[:2 - (args.library or args.together)] for way in ways]

    def talk(way, c, f, kept):
        """One conversation, and how long every part of it took."""
        spent, known, tried, weight, ends = {}, [], set(), 1.0, {}

        def watch(what, work, *a):
            tidy()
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

    def follow(way, c, f, kept):
        """One conversation in several threads, and how long every part of it took: as talk in threads.py, or with --at-end as tree there."""
        spent, READ = {}, KEPT if kept else ANEW
        chance = lambda w, v: 1 / (1 + math.exp(-(float(np.dot(w[:-1], v)) + w[-1])))

        def watch(what, work, *a):
            tidy()
            t = time.perf_counter()
            got = work(*a)
            spent[what] = spent.get(what, 0.0) + time.perf_counter() - t
            return got

        def best(xs, tried):
            """For every message its best passages, and the logarithm of how well each fits, among all of the folder."""
            fit, some = np.tensordot(weights[way], np.array([(K.looks_for(way, xs) @ (there if args.library else there[f]).T).numpy(), count([{SENTENCE: x["ask"], WORDS: x["words"], NAMES: x["names"]}[way] for x in xs])[:, f]]), 1), []
            for v, no in zip(fit, tried):
                v = v - v.max() - np.log(np.exp(v - v.max()).sum())
                some.append([(int(f[n]), float(v[n])) for n in np.argsort(-v) if int(f[n]) not in no][:args.passages])
            return some

        def answers(some, go):
            """What is offered for every message: [(passage, answer, what is known about it)]."""
            those = sorted({t for s in some for t, _ in s})
            at, out = {t: i for i, t in enumerate(those)}, []
            say = lambda x, known: {"name": x["names"], "q": x["ask"], "short": x["words"], "numbers": x["wanted"], "whole": c["q"], "known": known, "of": long}
            cut, seen = [B.cut(texts[t]) for t in those], kept and [kept[t] for t in those]
            if len(go) == 1:   # (one message: passage and message in one pass)
                cut, seen = [cut[at[t]] for t, _ in some[0]], seen and [seen[at[t]] for t, _ in some[0]]
                heard = side_by_side(B, asked(way), say(go[0][4], go[0][2]), cut, seen, texts=[texts[t] for t, _ in some[0]] if args.quotes else None)
            else:
                heard = all_at_once(B, asked(way), [(say(x, known), at[t]) for (_, _, known, _, x), s in zip(go, some) for t, _ in s], cut, seen, texts=[texts[t] for t in those] if args.quotes else None)
            heard = iter(heard)
            for (_, _, known, _, _), s in zip(go, some):
                out.append([])
                for t, v in s:
                    said = next(heard)
                    for n, (a, silent, first, each) in enumerate(said):
                        if norm(a) not in [norm(b) for b, *_ in said[:n]]:
                            again = f" {norm(a)} " in f" {norm(c['q'])} " or norm(a) in map(norm, known)
                            out[-1].append((t, a, [v, float(np.clip(np.log(max(1 - silent, 1e-9) / max(silent, 1e-9)), -8, 8)), max(first, -8.0), max(each, -5.0), float(again)]))
            return out
        whole, steps = watch(QWEN, look_and_write, A, c["q"], args.most) if way == SENTENCE else (watch(QWEN, lambda: [{**x, "ask": ""} for x in beside(way, A.looks([(c["q"], ahead(n)) for n in range(args.most + 1)]), args.with_words)]), 1)
        for X in filter(None, (B, C)):
            X.pieces = 0
        long, threads, ends, turns, by = next((n for n in range(1, args.most) if whole[n]["done"] > 0.5), args.most), [(1.0, 1.0, [], [])], [], 0, trusts[way] if args.at_end else sure[way]
        for turn in range(args.most + 1):
            go, x = [], whole[turn]
            d = 0.0 if not turn else 1.0 if turn == args.most else x["done"]
            for w, goes, known, log in threads:
                if known and d > 0.01:
                    less = d * (0.01 if empty(known[-1]) else 1.0)
                    ends.append((w * less, goes * less, known, log))
                if 1 - d > 0.01:
                    go.append((w * (1 - d), goes * (1 - d), known, log))
            if not go:
                break
            if args.at_end:   # (what is still to come would not be among the ends that are looked at)
                if len(ends) >= args.at_end and max(w for w, *_ in go) <= sorted((w for w, *_ in ends), reverse=True)[args.at_end - 1]:
                    break
            elif ends:   # (nobody could overtake the first one any more)
                so = {}
                for w, _, known, _ in ends:
                    so[norm(known[-1])] = so.get(norm(known[-1]), 0.0) + w
                so = sorted(so.values(), reverse=True) + [0.0]
                if so[1] + sum(w for w, *_ in go) <= so[0]:
                    break
            if x["ask"] is None:
                x["ask"] = watch(QWEN, lambda: A.writes([(c["q"], ahead(turn))])[0][0])
            go = [(w, goes, known, log, {**x, **{k: filled(x[k], known) for k in ("names", "words")}, "ask": re.sub(r"#(\d)", lambda m: known[int(m[1]) - 1] if 0 < int(m[1]) <= len(known) else m[0], x["ask"])}) for w, goes, known, log in go]
            tried = []
            for _, _, known, log, _ in go:
                n = next((n for n, a in enumerate(reversed(known)) if not empty(a)), len(known))
                tried.append({t for y in log[len(log) - n:] for t in y["tried"]})
            some = watch(FINDING, best, [x for *_, x in go], tried)
            new, turns = {}, turns + 1
            for (w, goes, known, log, x), offered in zip(go, watch(READ, answers, some, go)):
                say, at = {}, sorted({t for t, *_ in offered})
                for t, a, v in offered:
                    if not empty(a):   # (the same answer from several passages counts together)
                        q, old = chance(by, v), say.get(norm(a), (0.0, 0.0))
                        say[norm(a)] = (old[0] + q, *((q, t, a, v) if q > old[1] else old[1:]))
                for q, _, t, a, v in list(say.values()) or [(0.02, 0.0, -1, NOTHING, None)]:
                    key, one = tuple(norm(k) for k in [*known, a]), (goes, [*known, a], [*log, {"short": x["words"], "passage": t, "answer": a, "f": v, "tried": at}])
                    old = new.get(key, (0.0,))[0]
                    if args.at_end:
                        new[key] = (w * q, *one) if key not in new or w * q > old else new[key]
                    else:
                        new[key] = (old + w * q, *one)
            threads = sorted(new.values(), key=lambda v: -v[0])[:args.width]
        tell = {}
        if args.at_end:
            ends, jobs, of = sorted(ends, key=lambda v: -v[0])[:args.at_end], [], {}
            for _, _, known, log in ends:
                for n, x in enumerate(log):
                    key = tuple(norm(k) for k in known[:n + 1])
                    if x["f"] is not None and key not in of:
                        of[key] = len(jobs)
                        jobs.append(({"name": "", "q": "", "short": x["short"], "whole": c["q"], "known": known[:n], "of": long}, around(texts[x["passage"]], [x["answer"]], args.around) if args.around else texts[x["passage"]], x["answer"]))
            from nods import nod
            tidy()
            t0 = time.perf_counter()
            heard = nod(C, jobs, practised(args.beside)) if jobs else []
            spent[LOOKS] = time.perf_counter() - t0
            spent[READ] = spent.get(READ, 0.0) + spent[LOOKS]
            for _, goes, known, log in ends:
                v = goes * math.prod(chance(sure[way], [*x["f"], *heard[of[tuple(norm(k) for k in known[:n + 1])]], float(np.dot(by[:-1], x["f"])) + by[-1]]) if x["f"] is not None else 0.02 for n, x in enumerate(log))
                old = tell.get(norm(known[-1]), (0.0, "", [], []))
                tell[norm(known[-1])] = old[0] + v, *((known[-1], known, log) if v > old[0] or not old[1] else old[1:])
            if args.last_word and tell:
                _, a, known, log = max(tell.values(), key=lambda v: v[0])
                if not empty(a) and log[-1]["passage"] >= 0:
                    t0, text = time.perf_counter(), texts[log[-1]["passage"]]
                    heard = side_by_side(C, practised(args.beside), {"name": "", "q": "", "short": log[-1]["short"], "whole": c["q"], "known": known[:-1], "of": len(log)}, [C.cut(text)], None, texts=[text] if args.quotes else None)[0]
                    spent[LAST] = time.perf_counter() - t0
                    spent[READ] += spent[LAST]
                    tell = {"": (1.0, next((b for b, *_ in heard if not empty(b)), a))}   # (where it finds nothing to say, SmolLM2's answer stays)
        else:
            for w, _, known, _ in ends:
                tell[norm(known[-1])] = tell.get(norm(known[-1]), (0.0,))[0] + w, known[-1]
        spent[WORK], spent[SKIMS] = (C or B).pieces, B.pieces if C else 0
        return max(tell.values(), key=lambda v: v[0])[1] if tell else "", spent, steps, turns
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
                last, spent, steps, long = (follow if args.width > 1 else talk)(way, c, f, kept if mind else None)
                if r:
                    times.setdefault((way, mind), {}).setdefault(i, []).append({**spent, "turns": long, "steps": steps})
                    said[way, mind, i] = last
            del kept
        print(f"round {r + 1} of {args.rounds}", flush=True)
    called = lambda way, mind: f"{way}, {'still in mind' if mind else 'read anew'}, a plan, {'the surest answer' if args.width == 1 else f'{args.width} threads' + ', one nod at the end' * bool(args.at_end) + ', and the last word' * args.last_word}"
    same = {called(way, mind): float(np.mean([norm(said[way, mind, i]) == norm(then[way][c["q"]]) for i, c in enumerate(chains) if c["q"] in then[way]])) for way, mind in kinds if any(c["q"] in then.get(way, ()) for c in chains)}
    look = float(np.mean([sum(len(A.context(c["q"], ahead(n))[1]) for n in range(args.most + 1)) for c in chains]))   # (the same for all: what Qwen takes in for the plan, every turn in a row of its own)
    res, whole, g = {"questions": len(chains), "pieces computed for the plan, for every way": look, "SmolLM2 reads the folder once": None if args.library else float(np.mean([np.median(v) for v in first.values()])), "the same last answer as in the test": same, "said": {called(way, mind): [[c["q"], said[way, mind, i]] for i, c in enumerate(chains)] for way, mind in kinds}, "ways": {}}, {}, np.random.default_rng(0)
    for (way, mind), v in times.items():   # the median of the rounds for every question, then the mean over the questions
        parts = {k: np.array([np.median([x.get(k, 0.0) for x in v[i]]) for i in range(len(chains))]) for k in (QWEN, FINDING, KEPT if mind else ANEW, *[LOOKS] * bool(C), *[LAST] * args.last_word, WORK, *[SKIMS] * (bool(C) and args.width > 1), "turns", "steps")}
        whole[way, mind] = sum(x for k, x in parts.items() if k in (QWEN, FINDING, KEPT, ANEW))
        res["ways"][called(way, mind)] = {"seconds": float(whole[way, mind].mean()), **{k: float(x.mean()) for k, x in parts.items()}, "each": whole[way, mind].tolist()}
    for way, mind in kinds:
        if way != SENTENCE and (SENTENCE, mind) in whole:
            pick = g.integers(len(chains), size=(10000, len(chains)))
            q = whole[SENTENCE, mind][pick].mean(1) / whole[way, mind][pick].mean(1)
            res["ways"][called(way, mind)]["so many times as fast as the plan in sentences"] = [float(whole[SENTENCE, mind].mean() / whole[way, mind].mean()), float(np.quantile(q, 0.025)), float(np.quantile(q, 0.975))]
    for name, r in res["ways"].items():
        print(f"{name}: {r['seconds']:.2f} s (" + ", ".join(f"{k} {v:.2f}" for k, v in r.items() if k in (QWEN, FINDING, ANEW, KEPT, LOOKS, LAST)) + f"), {r['turns']:.1f} turns, {r['steps']:.1f} steps, {r[WORK]:.0f} {WORK}" + (f", {r[SKIMS]:.0f} {SKIMS}" if SKIMS in r else "")
              + ("; {:.2f} times as fast as the plan in sentences ({:.2f} to {:.2f})".format(*r["so many times as fast as the plan in sentences"]) if "so many times as fast as the plan in sentences" in r else ""), flush=True)
    print(f"for the plan Qwen computes {look:.0f} pieces more, for every way", flush=True)
    print("the same last answer as in the test:", {k: f"{v:.0%}" for k, v in same.items()}, "" if args.library else f"; SmolLM2 reads a folder once in {res['SmolLM2 reads the folder once']:.2f} s", flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
