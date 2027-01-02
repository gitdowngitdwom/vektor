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

With --memory it does not even read them: SmolLM2 has read them, and its memory stands in their place (borrow.py).

With --due Qwen says in every step of its plan exactly what is due there: the words, or the sentence, from which the question was put together. No asker can do better than that, so it shows how much there is to gain from asking better.

With --beside there are two readers. Qwen reads the same passages as SmolLM2, too, with its own question in front of it (alone.py), and both say how sure they are; whether the other one says the same counts, too. The surest answer goes on.

With --looks-up the second one does not read them all. The first one has skimmed them (all --passages of them, that may be more now) and points at the places where it is surest of its answer; the second one looks only there, at the passage or
at the sentences around the place (--around), and answers, too. Nobody writes a sentence: signs go one way, and a finger comes back (skim.py).

With --nods the second one does not even write an answer. It looks at the places of the first one's surest answers with these answers in front of it, once, and how likely it would have said the same is its nod (nods.py).

With --at-end it does not nod at every step but once, when all is done. SmolLM2 follows its threads (--width) by itself, to the end of the plan: a small tree of answers. Then the other one looks at all of them at once, at every answer where it stands,
with what was known before it, and the end with the best way there counts. So only one message goes there, the signs, and one comes back, the tree; and the one that thinks looks twice in all, at the question and at the tree. --whole-way: for every end it
also looks at all places of the way there at once, with the last answer behind its question. That decides nothing yet, it is written down for which_end.py.

With --knows SmolLM2 has the whole question in front of every message, and what has been found so far (knows.py).

With --step it is told as well at which step of the plan it is, "1 of 2" (it has to have practised that: knows.py --step). With --last question it is told when the last step of a plan has come: then it hears the question itself, not what Qwen says there. That costs nothing, both know where a plan ends. A rival for the signs: do they say more than "now answer the question"?

With --together SmolLM2 has its best passages in one view and answers once, with its two likeliest beginnings (it has to have practised that: three.py).

With --quotes an answer has to stand in the passage, word for word (quote.py).
"""
import argparse, gc, json, math, os, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import BARE, NAMES, SENTENCE, WAYS, WORDS, Asker, Knower, beside, filled, planned
from reply import ASK, NOTHING, OWN, OWN_STEP, SHORT, SIGNS, Answerer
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
    from room import share_heads, write
    from transformers import DynamicCache
    share_heads()
    said, cut, about, out, none = [B.said(way, x, "test") for way, x, _ in jobs], {}, {}, [None] * len(jobs), B.enc(f" {NOTHING}")[0]
    for i, (_, _, t) in enumerate(jobs):
        cut[t] = cut.get(t) or B.cut(t)
        about.setdefault(t, []).append(i)
    on_dev = lambda v: torch.tensor(v, device=B.dev)
    quotes = getattr(B, "quotes", None)   # (quote.py: only what stands in the text may be said)
    heavy = getattr(B, "heavy", OWN in B.ways)   # (the whole question stands in every row, and questions are of all lengths. The card keeps memory for every size that it has ever seen, some thousands of them were too many: so few sizes, and small ones)
    side = int(os.environ.get("ROWS", 16)) if heavy else 48   # (so many rows side by side at most)
    order = sorted(((t, c) for t in cut for c in range(0, len(about[t]), side)), key=lambda v: len(cut[v[0]]))   # (a text that more messages are about than that is read again for the next ones: in a tree of four threads some passages of MuSiQue have a hundred of them)
    fill = lambda rows, w: (on_dev([[B.eos] * (w - len(x)) + x for x in rows]), on_dev([[0] * (w - len(x)) + [1] * len(x) for x in rows]))
    with torch.no_grad():
        for n in range(1000000):
            if not order:
                break
            parts = [order.pop()]   # (the longest first: if the card has too little memory, it shows at once)
            rows, far = lambda some: sum(len(about[t][c:c + side]) for t, c in some), len(cut[parts[0][0]]) > 352   # (several texts in one view: fewer of them at once)
            while order and len(parts) < (side if heavy else 16) and rows((*parts, order[-1])) <= side and (not far or rows((*parts, order[-1])) * many * len(cut[parts[0][0]]) <= 16000):
                parts.append(order.pop())
            texts = [t for t, _ in parts]
            those = [(r, i) for r, (t, c) in enumerate(parts) for i in about[t][c:c + side]]
            those, texts = those + [those[-1]] * (-len(those) % (4 if far else 16)), texts + [texts[-1]] * (2 ** math.ceil(math.log2(len(texts))) - len(texts))   # (few sizes: the card keeps memory for every one of them)
            B.put = B.along = None
            if hasattr(B, "remembers"):   # (borrow.py: another model has read these texts, and its memory stands in their place)
                seen, on = B.remembers(texts)
            else:
                w = max(len(cut[t]) for t in texts)
                ids, on = fill([cut[t] for t in texts], w + -w % (64 if heavy else 32))
                seen = DynamicCache()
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
            where = quotes.begin([jobs[i][2] for _, i in those]) if quotes else None
            silent, (v, k) = share[:, none].exp().tolist(), quotes.best(share, where, many) if quotes else share.topk(many, 1)
            begins, odds_ = k.flatten().tolist(), v.flatten().tolist()
            where = quotes.go([x for x in where for _ in range(many)], begins) if quotes else None

            def choose(share, rows):
                """The next piece of these answers."""
                if not quotes:
                    return share.max(-1)
                v, k = quotes.best(share, [where[r] if r is not None else over for r in rows])
                for r, x in zip(rows, k[:, 0].tolist()):
                    if r is not None:
                        where[r] = quotes.go([where[r]], [x])[0]
                return v[:, 0], k[:, 0]
            over = (None, None), None, 0   # (for a row whose answer has ended: quote.py, may)
            words, sure = write(B.model, seen, on, at[:, -1:], k.flatten(), many, most, B.eos, choose)
            for r, (_, i) in enumerate(those):
                out[i] = []
                for a in range(r * many, (r + 1) * many):
                    x, v = [begins[a], *words[a]], [odds_[a], *sure[a]]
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
    p.add_argument("--memory", default="", help="with --alone: sender:receiver:maps. It reads no passage, another model's memory stands in the place of every one (borrow.py)")
    p.add_argument("--front", default="", help="with --memory: what stands in front of every memory")
    p.add_argument("--says", default="", help="with --modes plan: what another model says to these questions after one look (joins.py), instead of the asker of --run")
    p.add_argument("--free", action="store_true", help="with --modes plan: the asker says everything first and then leaves the memory (always so with the big one)")
    p.add_argument("--due", action="store_true", help="with --modes plan: in every step it says what is due (the ceiling for every asker)")
    p.add_argument("--beside", default="", help="a run of alone.py: beside the one that answers Qwen reads the same passages, too, and whoever is surer is believed")
    p.add_argument("--looks-up", type=int, default=0, help="with --beside: that one reads only so many of the passages, those where the first one is surest of its answer")
    p.add_argument("--nods", type=int, default=0, help="with --beside: that one writes nothing. It only says how likely it would have given so many of the first one's surest answers, too (one pass)")
    p.add_argument("--at-end", type=int, default=0, help="with --nods and --modes plan: the first one follows its threads by itself, and that one nods only once, at the end, at all answers on the way to so many of the likeliest ends")
    p.add_argument("--whole-way", action="store_true", help="with --at-end: and once more at all places of the way to every end, side by side in one view (for which_end.py)")
    p.add_argument("--trusts", default="", help="with --looks-up or --nods: how sure the first one is of an answer it has learned in this run, when it was alone with as many passages")
    p.add_argument("--around", type=int, default=0, help="with --looks-up or --nods: and there only the title and so many sentences around the answer (0: the whole passage)")
    p.add_argument("--one-view", action="store_true", help="with --looks-up: all these places in one view, one answer (two beginnings) from all of them")
    p.add_argument("--show", action="store_true", help="with --looks-up or --nods: what was pointed at, and what either of them said there, goes into views.json")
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
    p.add_argument("--finds", default="", help="it looks for its passages by this part of the message alone (such as words), whatever else it hears for the answer: so two ways of asking read the same passages")
    p.add_argument("--step", action="store_true", help="with --knows or --alone and --modes plan: it is told at which step of the plan it is, too (it has to have practised that: knows.py --step, alone.py --step)")
    p.add_argument("--last", default="", choices=("", "question"), help="with --knows and --modes plan: at the last step of the plan it hears the whole question instead of what Qwen says there (its passages are found as before)")
    p.add_argument("--quotes", action="store_true", help="an answer has to stand in the passage, word for word (quote.py)")
    p.add_argument("--keep-ways", type=int, default=0, help="write down the ways to so many of the likeliest ends, too (the lone one goes through a folder for a big one: scout.py)")
    p.add_argument("--signs", default="own", choices=("own", "others", "none"), help="with --modes plan: the control. Every plan gets the signs of another question's plan, or signs that say nothing")
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from alone import lone, practised
    from library import Counted
    from real import grade, norm
    out, run, speaks, t0 = Path(args.out), Path(args.run), Path(args.speaks), time.time()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    z, kept = torch.load(run / "chains.pt"), torch.load(run / "places.pt")
    about = SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    K = Knower(about, torch.load(run / "knower.pt"))
    if args.says:   # (somebody else has looked at all of these questions already: joins.py)
        if args.modes != "plan":
            raise SystemExit("--says: what is kept there are whole plans (--modes plan)")
        kept_ = {k: {**v, "wanted": v["wanted"].float(), "sought": v["sought"].float()} for k, v in torch.load(args.says, weights_only=False).items()}
        A = SimpleNamespace(who="Q", x={"wanted": None}, looks=lambda front: [kept_[q, len(known)] for q, known in front])
    else:
        A = Asker(about, torch.load(run / "asker.pt"))
    if "wanted" not in A.x:
        raise SystemExit("this asker does not say everything from one look")
    if args.modes != "plan" and (args.last or args.step) or args.last and not args.knows or args.step and not (args.knows or args.alone):
        raise SystemExit("--step needs --knows or --alone, --last needs --knows, and both --modes plan")
    points_ = bool(args.looks_up or args.nods)
    if points_ != bool(args.trusts) or points_ and not args.beside or args.looks_up and args.nods:
        raise SystemExit("--looks-up and --nods need --beside and --trusts, and only one of them can be")
    if args.whole_way and not args.at_end or args.at_end and (not args.nods or args.modes != "plan" or args.show):
        raise SystemExit("--at-end needs --nods and --modes plan")
    asked = lambda way: ASK if way == SENTENCE else (OWN_STEP if args.step else OWN) if args.alone else SHORT if way == WORDS else SIGNS
    if args.knows:
        from knows import STEPS, WHOLE_ASK, WHOLE_SIGNS, WHOLE_WORDS, reader
        asked = lambda way: (lambda w: STEPS[w] if args.step else w)({SENTENCE: WHOLE_ASK, WORDS: WHOLE_WORDS}.get(way, WHOLE_SIGNS))
    B = reader(args, torch.load(Path(args.knows) / "answerer.pt")) if args.knows else lone(args.alone, args.cpu, args.memory, args.front) if args.alone else Answerer(SimpleNamespace(who="S", ways=f"{SIGNS};{ASK};{SHORT}", into="20,22,24", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * A.size)}]}, torch.load(speaks / "answerer.pt"))
    C, theirs_ = lone(args.beside, args.cpu) if args.beside else None, practised(args.beside) if args.beside else OWN
    for X in (B, C) if args.quotes else ():
        if X:
            from quote import Quotes
            X.quotes = Quotes(X.tok, X.eos, NOTHING)
    weights = {way: np.array(r["weights"]) for way, r in json.loads((run / "results.json").read_text())["watched"]["one turn"].items()}
    words = lambda way, x: {SENTENCE: x["ask"], WORDS: x["words"], NAMES: x["names"], BARE: ""}[way]
    sent = lambda way, x: len(words(way, x).encode()) + 40 * (way in (NAMES, BARE)) + (len(x["names"].encode()) + 2) * (way == SENTENCE)

    due, views = {}, []   # (for --due: what every step of a plan should say; for --show: what was pointed at)

    def side(name, every=1):
        """The questions of one side, their passages, and which of them belong to each."""
        chains = z[name][::every][:args.few or None]
        texts, where = ([z["texts"][t] for t in kept["at"]], {t: i for i, t in enumerate(kept["at"])}) if name == "watched" else (z["library"], {i: i for i in range(len(z["library"]))})
        due.update({(c["q"], len(t["known"])): planned({"q": c["q"], **t}) for c in chains for t in c["turns"]})
        return SimpleNamespace(chains=chains, texts=texts, where=where, there=kept[name].float(), count=Counted(texts), folder=[np.arange(len(texts)) if args.library else np.array(sorted({where[t] for x in c["turns"] for t in (x["text"], *x["wrong"]) if t in where})) for c in chains])

    alone_ = []   # (--at-end: not empty while the first one follows its threads by itself)
    made = {}   # (what has been said once is kept: with --modes plan the asker can go before the reading begins)

    def messages(way, front):
        if args.modes != "plan":
            return says(way, front)
        key = way, hash(repr(front))
        if key not in made:
            made[key] = says(way, front)
        return made[key]

    def says(way, front):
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

    def offers(way, some, whose, S, known, tried=None, long=None):
        """To every message the answers from its best passages (without those that it has tried in vain): (passage, answer, [how well the passage fits, how clearly it has something to say, how likely the first piece of the answer
        is, how likely all of it, whether it only repeats something])."""
        by = args.finds or way
        fit = np.tensordot(weights[by], np.array([(K.looks_for(by, some) @ S.there.T).numpy()] + ([] if by == BARE else [S.count([words(by, x) for x in some])])), 1)
        jobs, of, got = [], [], [[] for _ in some]
        for i, c in enumerate(whose):
            v = fit[i, S.folder[c]]
            v = v - v.max() - np.log(np.exp(v - v.max()).sum())
            those = [n for n in np.argsort(-v) if not tried or int(S.folder[c][n]) not in tried[i]][:args.passages]
            for n in [those] * bool(those) if args.together else those:
                x, of_all = some[i], long[i] if long else 0   # (how many steps the plan has)
                ends = bool(args.last) and len(known[i]) + 1 >= of_all
                jobs.append((WHOLE_ASK if ends else asked(way), {"name": "" if way == BARE else x["names"], "q": S.chains[c]["q"] if ends else x["ask"], "short": x["words"], "numbers": x["wanted"], "whole": S.chains[c]["q"], "known": known[i], "of": of_all}, tuple(S.texts[t] for t in S.folder[c][n]) if args.together else S.texts[S.folder[c][n]]))
                of.append((i, tuple(S.folder[c][n].tolist()), v[n].tolist()) if args.together else (i, int(S.folder[c][n]), float(v[n])))
        if way in feels:
            from sure import several as with_states
        heard = [(0, *x) for x in zip(of, (with_states if way in feels else several)(B, jobs, args.answers))] + ([(1, *x) for x in zip(of, several(C, [(theirs_, x, t) for _, x, t in jobs], args.answers))] if C and not points_ else [])
        for who, (i, t, v), said in heard:
            for n, (a, silent, first, each, *states) in enumerate(said):
                if norm(a) in [norm(b) for b, *_ in said[:n]]:
                    continue
                again = f" {norm(a)} " in f" {norm(S.chains[whose[i]]['q'])} " or norm(a) in map(norm, known[i])
                at = origin(a, [S.texts[j] for j in t], norm) if args.together else None   # (how well a passage fits: that one in which the answer stands)
                got[i].append(((t[at or 0], *t) if args.together else t, a, [v if not args.together else min(v) if at is None else v[at], float(np.clip(np.log(max(1 - silent, 1e-9) / max(silent, 1e-9)), -8, 8)), max(first, -8.0), max(each, -5.0), float(again), *(told(feels[way], *states) if states else ())], *((who,) if C else ())))
        if points_ and alone_:   # (--at-end: nobody looks yet)
            return [[x[:3] for x in some] for some in got]
        if points_:
            return (nodded if args.nods else points)(way, got, some, whose, S, known, long)
        if C:   # how sure either is it learns for itself, and whether the other one says the same, too
            for some in got:
                some[:] = [(t, a, [*(f if not who else [0.0] * len(f)), *(f if who else [0.0] * len(f)), float(who), *(float(who == w and any(norm(a) == norm(b) for _, b, _, o in some if o != who)) for w in (0, 1))]) for t, a, f, who in list(some)]
        return got
    empty = lambda a: norm(a) in ("", NOTHING)

    def points(way, got, some, whose, S, known, long):
        """The first one points at the places where it is surest of its answers, and the second one looks there and answers, too. How sure either is, is learned for itself; how sure the first one was of a place counts for the second one's answer from there,
        and for both whether the other one says the same."""
        from quote import around
        t_, w_, jobs, of = trusts[f"{way}, a plan" if args.modes == "plan" else way][:-1], trusts[f"{way}, a plan" if args.modes == "plan" else way][-1], [], []
        for i, offered in enumerate(got):
            best = {}   # (the places, the surest one first: how sure it is there, how well the passage fits, and its answers from there)
            for x, t, a, f in sorted(((float(np.dot(t_, f)) + w_ if not empty(a) else -7.0, t, a, f) for t, a, f, _ in offered), key=lambda v: -v[0]):
                if t in best or len(best) < args.looks_up:
                    best.setdefault(t, (x, f[0], []))[2].extend([a] * (not empty(a)))
            parts = [(t, S.texts[t] if not args.around else around(S.texts[t], said, args.around), x, v) for t, (x, v, said) in best.items()]
            for those in ([parts] if args.one_view else [[x] for x in parts]) if parts else []:
                jobs.append((theirs_, {"name": "", "q": "", "short": some[i]["words"], "whole": S.chains[whose[i]]["q"], "known": known[i], "of": long[i] if long else 0}, "\n\n".join(x[1] for x in those)))
                of.append((i, those))
        new = [[] for _ in got]
        for (i, those), said in zip(of, several(C, jobs, args.answers)):
            for n, (a, silent, first, each) in enumerate(said):
                if norm(a) not in [norm(b) for b, *_ in said[:n]]:
                    t, _, x, v = next((s for s in those if norm(a) and f" {norm(a)} " in f" {norm(s[1])} "), those[0])
                    again = f" {norm(a)} " in f" {norm(S.chains[whose[i]]['q'])} " or norm(a) in map(norm, known[i])
                    new[i].append((t, a, [v, float(np.clip(np.log(max(1 - silent, 1e-9) / max(silent, 1e-9)), -8, 8)), max(first, -8.0), max(each, -5.0), float(again), x]))
        says = lambda a, others: float(not empty(a) and any(norm(a) == norm(b) for _, b, *_ in others))
        if args.show:
            for i, (offered, theirs) in enumerate(zip(got, new)):
                views.append({"q": S.chains[whose[i]]["q"], "known": list(known[i]), "words": some[i]["words"], "names": some[i]["names"], "skimmed": [{"passage": t, "text": S.texts[t], "answers": [[a, float(np.dot(t_, f)) + w_] for t2, a, f, _ in offered if t2 == t]} for t in dict.fromkeys(t for t, *_ in offered)],
                              "pointed at": [{"passage": t, "there": there} for (j, those) in of if j == i for t, there, *_ in those], "Qwen": [[t, a, f] for t, a, f in theirs]})
        return [[(t, a, [*f, *[0.0] * 6, 0.0, says(a, theirs)]) for t, a, f, _ in mine] + [(t, a, [*[0.0] * 5, *f, 1.0, says(a, mine)]) for t, a, f in theirs] for mine, theirs in zip(got, new)]

    def nodded(way, got, some, whose, S, known, long):
        """The first one says what it is surest of, and where it stands, and the second one nods or shakes its head: it looks there once, with this answer behind its own question. It writes nothing."""
        from nods import nod
        from quote import around
        t_, w_, jobs, of, new = trusts[f"{way}, a plan" if args.modes == "plan" else way][:-1], trusts[f"{way}, a plan" if args.modes == "plan" else way][-1], [], [], [[] for _ in got]
        for i, offered in enumerate(got):
            best = []
            for x, t, a, f in sorted(((float(np.dot(t_, f)) + w_, t, a, f) for t, a, f, _ in offered if not empty(a)), key=lambda v: -v[0]):
                if norm(a) not in [norm(b[1]) for b in best] and len(best) < args.nods:
                    best.append((t, a, f, x))
            jobs += [({"name": "", "q": "", "short": some[i]["words"], "whole": S.chains[whose[i]]["q"], "known": known[i], "of": long[i] if long else 0}, around(S.texts[t], [a], args.around) if args.around else S.texts[t], a) for t, a, *_ in best]
            of += [(i, *b) for b in best]
        for (i, t, a, f, x), h, (_, there, _) in zip(of, nod(C, jobs, theirs_), jobs):
            new[i].append((t, a, [*f, *h, x]))
            if args.show:
                views.append({"q": S.chains[whose[i]]["q"], "known": list(known[i]), "words": some[i]["words"], "passage": t, "title": S.texts[t].partition(": ")[0], "answer": a, "there": there, "sure": x, "nod": h,
                              "skimmed": [[S.texts[u].partition(": ")[0], max((float(np.dot(t_, f2)) + w_ for t2, b, f2, _ in got[i] if t2 == u and not empty(b)), default=None)] for u in dict.fromkeys(u for u, *_ in got[i])]})
        for some_, offered in zip(new, got):   # (where the first one says nothing, there is nothing to nod at, but these passages count as tried)
            some_ += [(t, a, [*f, 0.0, 0.0, 0.0, -7.0]) for t, a, f, _ in offered if empty(a)]
        return new

    def talk(way, S, width, sure, plan):
        """All conversations of one side, each in so many threads."""
        ways_ = [[] for _ in S.chains]   # (--keep-ways)
        threads, ends, used = [[(1.0, [], [])] for _ in S.chains], [{} for _ in S.chains], np.zeros((len(S.chains), 5))   # used: messages, bytes there, answers, bytes back, steps of the asker
        if plan:   # all turns that there could be, side by side; what is sent goes as far as the first one in which Qwen believes that it knows
            all_ = messages(way, [(c["q"], ahead(n)) for c in S.chains for n in range(args.most + 1)])
            plans = [all_[c:c + args.most + 1] for c in range(0, len(all_), args.most + 1)]
            steps_of = [next((n for n in range(1, args.most) if x[n]["done"] > 0.5), args.most) for x in plans]
            for u, x, n in zip(used, plans, steps_of):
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
                    ways_[i].append((w * d * (0.01 if empty(known[-1]) else 1.0), log))
                if 1 - d > 0.01:
                    go.append((i, w * (1 - d), known, log, x))
                    used[i] += [0 if plan else 1, 0 if plan else sent(way, x), 0, 0, 0]
            new, tried = [{} for _ in S.chains], []
            for _, _, known, log, _ in go:   # what has been tried since something was said the last time
                n = next((n for n, a in enumerate(reversed(known)) if not empty(a)), len(known))
                tried.append({t for x in log[len(log) - n:] for t in x["tried"]})
            for (i, w, known, log, x), some in zip(go, offers(way, [x for *_, x in go], [i for i, *_ in go], S, [known for _, _, known, _, _ in go], tried, [steps_of[i] for i, *_ in go] if plan else None) if go else ()):
                used[i] += [0, 0, len(some), 0 if plan else sum(len(a.encode()) for _, a, _ in some), 0]
                say = [(a, t, 1 / (1 + math.exp(-(np.dot(sure[:-1], f) + sure[-1])))) for t, a, f in some if not empty(a)] or [(NOTHING, some[0][0] if some else -1, 0.02)]
                for a, t, q in say:
                    key = tuple(norm(k) for k in [*known, a])
                    old = new[i].get(key, (0.0,))
                    new[i][key] = max(old[0], w * q) if C else old[0] + w * q, [*known, a], [*log, {"says": words(way, x), "passage": t[0] if isinstance(t, tuple) else t, "answer": a, "sure": round(q, 3), "tried": sorted({j for t, *_ in some for j in (t if isinstance(t, tuple) else (t,))})}]
            threads = [sorted(n.values(), key=lambda v: -v[0])[:width] for n in new]
            print(f"  turn {turn + 1}: {len(go)} messages; " + (f"{torch.mps.current_allocated_memory() / 2**30:.2f} GB in use, {torch.mps.driver_allocated_memory() / 2**30:.2f} with the rest; " if B.dev.type == "mps" else "") + f"{(time.time() - t0) / 60:.1f} minutes", flush=True)
        out = []
        for c, e, u, some in zip(S.chains, ends, used, ways_):
            best = max(e.values(), key=lambda v: v[0]) if e else (0.0, "", [])
            whole = sum(v[0] for v in e.values()) or 1.0
            u[3] += len(best[1].encode()) * plan   # (then only the last answer goes back)
            out.append({"answer": best[1], "right": bool(grade(best[1], c["gold"])[0]), "sure": best[0] / whole, "weight": best[0], "log": best[2], "others": [(v[1], v[0] / whole) for v in sorted(e.values(), key=lambda v: -v[0])[1:4]], "used": u.tolist(),
                        **({"ways": [{"weight": w, "log": log} for w, log in sorted(some, key=lambda v: -v[0])[:args.keep_ways]]} if args.keep_ways else {})})
        return out

    def tree(way, S, width, sure):
        """All conversations of one side. The first one follows so many threads by itself, and at the end the other one looks once at all that it says: at every answer on the way to the likeliest ends, where it stands, with what was known before it."""
        from nods import nod
        from quote import around
        t_, w_ = trusts[f"{way}, a plan"][:-1], trusts[f"{way}, a plan"][-1]
        chance = lambda w, f: 1 / (1 + math.exp(-(float(np.dot(w[:-1], f)) + w[-1])))
        all_ = messages(way, [(c["q"], ahead(n)) for c in S.chains for n in range(args.most + 1)])
        plans = [all_[c:c + args.most + 1] for c in range(0, len(all_), args.most + 1)]
        steps_of = [next((n for n in range(1, args.most) if x[n]["done"] > 0.5), args.most) for x in plans]
        used = np.array([[1, sum(sent(way, y) for y in x[:n]), 0, 0, max(y["steps"] for y in x[:n])] for x, n in zip(plans, steps_of)], float)
        threads, ends = [[(1.0, 1.0, [], [])] for _ in S.chains], [[] for _ in S.chains]   # (how likely all is right so far, how likely the plan goes on until here, what is known, and how each of it came about)
        for turn in range(args.most + 1):
            go = []
            for i, some in enumerate(threads):
                for w, goes, known, log in some:
                    x = put(plans[i][turn], known)
                    d = 0.0 if not turn else 1.0 if turn == args.most else x["done"]
                    if known and d > 0.01:
                        ends[i].append((w * d * (0.01 if empty(known[-1]) else 1.0), goes * d * (0.01 if empty(known[-1]) else 1.0), known, log))
                    if 1 - d > 0.01:
                        go.append((i, w * (1 - d), goes * (1 - d), known, log, x))
            if not go:
                break
            tried = []
            for *_, known, log, _ in go:
                n = next((n for n, a in enumerate(reversed(known)) if not empty(a)), len(known))
                tried.append({t for x in log[len(log) - n:] for t in x["tried"]})
            alone_.append(1)
            got = offers(way, [x for *_, x in go], [i for i, *_ in go], S, [known for *_, known, _, _ in go], tried, [steps_of[i] for i, *_ in go])
            alone_.clear()
            new = [{} for _ in S.chains]
            for (i, w, goes, known, log, x), some in zip(go, got):
                used[i, 2] += len(some)
                say, at = {}, sorted({t for t, *_ in some})
                offered = [(t, a, round(chance([*t_, w_], f), 4)) for t, a, f in some if not empty(a)]   # (everything that it would have said at this step: scout.py --wide)
                for t, a, f in some:
                    if not empty(a):   # (the same answer from several passages counts together; it is looked at where the first one is surest of it)
                        q, old = chance([*t_, w_], f), say.get(norm(a), (0.0, 0.0))
                        say[norm(a)] = (old[0] + q, *((q, t, a, f) if q > old[1] else old[1:]))
                for q, _, t, a, f in list(say.values()) or [(0.02, 0.0, some[0][0] if some else -1, NOTHING, None)]:
                    key = tuple(norm(k) for k in [*known, a])
                    if key not in new[i] or w * q > new[i][key][0]:
                        new[i][key] = w * q, goes, [*known, a], [*log, {"says": words(way, x), "names": x["names"], "short": x["words"], "passage": t, "answer": a, "sure": q, "f": f, "tried": at, "offers": offered}]
            threads = [sorted(n.values(), key=lambda v: -v[0])[:width] for n in new]
            print(f"  turn {turn + 1}: {len(go)} messages; " + (f"{torch.mps.current_allocated_memory() / 2**30:.2f} GB in use, {torch.mps.driver_allocated_memory() / 2**30:.2f} with the rest; " if B.dev.type == "mps" else "") + f"{(time.time() - t0) / 60:.1f} minutes", flush=True)
        ends, jobs, of = [sorted(some, key=lambda v: -v[0])[:args.at_end] for some in ends], [], {}
        for i, some in enumerate(ends):
            for *_, known, log in some:
                for n, x in enumerate(log):
                    key = i, tuple(norm(k) for k in known[:n + 1])
                    if x["f"] is not None and key not in of:
                        of[key] = len(jobs)
                        jobs.append(({"name": "", "q": "", "short": x["short"], "whole": S.chains[i]["q"], "known": known[:n], "of": steps_of[i]}, around(S.texts[x["passage"]], [x["answer"]], args.around) if args.around else S.texts[x["passage"]], x["answer"]))
        C.pieces = 0
        heard = nod(C, jobs, theirs_)
        print(f"  at the end: {len(jobs) / len(S.chains):.1f} answers per question to look at, {C.pieces / len(S.chains):.0f} pieces; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        if args.whole_way:
            C.pieces, views_, whose_ = 0, [], []
            for i, some in enumerate(ends):
                for e, (*_, known, log) in enumerate(some):
                    places = list(dict.fromkeys(around(S.texts[x["passage"]], [x["answer"]], args.around) if args.around else S.texts[x["passage"]] for x in log if x["f"] is not None))
                    if log[-1]["f"] is not None:
                        whose_.append((i, e))
                        views_.append(({"name": "", "q": "", "short": log[-1]["short"], "whole": S.chains[i]["q"], "known": known[:-1], "of": steps_of[i]}, tuple(places), known[-1]))
            ways_seen = dict(zip(whose_, nod(C, views_, theirs_)))
            print(f"  and at {len(views_) / len(S.chains):.1f} whole ways, {C.pieces / len(S.chains):.0f} pieces; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        out = []
        for i, (c, some, u) in enumerate(zip(S.chains, ends, used)):
            tell, itself, ways_, last_ = {}, {}, [], []
            for e, (w, goes, known, log) in enumerate(some):
                own, both = [], []
                for n, x in enumerate(log):
                    h = heard[of[i, tuple(norm(k) for k in known[:n + 1])]] if x["f"] is not None else None
                    own.append(x["sure"]), both.append(chance(sure, [*x["f"], *h, float(np.dot(t_, x["f"])) + w_]) if h else 0.02)
                    ways_.append({"known": known[:n + 1], "passage": x["passage"], "offers": x.get("offers", []), "f": x["f"], "nod": h, "sure": round(own[-1], 4), "with the nod": round(both[-1], 4)})
                last_.append({"answer": known[-1], "right": bool(grade(known[-1], c["gold"])[0]), "by itself": w, "the plan ends there": goes, "steps": len(log), **({"way": ways_seen.get((i, e))} if args.whole_way else {})})   # (its steps stand in "tree", in this order)
                for told_, v in ((itself, w), (tell, goes * math.prod(both))):
                    old = told_.get(norm(known[-1]), (0.0, "", [], []))
                    told_[norm(known[-1])] = old[0] + v, *((known[-1], log, both) if v > old[0] or not old[1] else old[1:])
            best, alone_best = (max(x.values(), key=lambda v: v[0]) if x else (0.0, "", [], []) for x in (tell, itself))
            whole = sum(v[0] for v in tell.values()) or 1.0
            u[3] += sum(len(a.encode()) for a in {k["known"][-1] for k in ways_})
            out.append({"answer": best[1], "right": bool(grade(best[1], c["gold"])[0]), "sure": best[0] / whole, "weight": best[0], "log": [{**{k: v for k, v in x.items() if k in ("says", "passage", "answer", "tried")}, "sure": round(q, 3)} for x, q in zip(best[2], best[3])],
                        "others": [(v[1], v[0] / whole) for v in sorted(tell.values(), key=lambda v: -v[0])[1:4]], "used": u.tolist(), "by itself": alone_best[1], "by itself, right": bool(grade(alone_best[1], c["gold"])[0]), "one of the ends is right": any(x["right"] for x in last_), "ends": last_, "tree": ways_})
        for what in ("by itself, right", "one of the ends is right"):
            print(f"  {what}: {np.mean([x[what] for x in out]):.1%}", flush=True)
        return out
    res, sure = {"odds": {}, "watched": {}, "test": {}}, {}
    for f in filter(None, args.sure.split(",")):
        sure |= {k: next(x for x in v.values() if isinstance(x, list)) for k, v in json.loads((Path(f) / "results.json").read_text())["odds"].items()}
    feels = torch.load(Path(args.feels) / "directions.pt") if args.feels else {}
    trusts = {k: next(x for x in v.values() if isinstance(x, list)) for k, v in json.loads((Path(args.trusts) / "results.json").read_text())["odds"].items()} if args.trusts else {}
    sure |= {f"{way}{m}": [*x["counts"], x["and"]] for way, x in feels.items() for m in ("", ", a plan")}
    sides = {name: side(name, every) for name, every in (("watched", 1), ("test", args.every))[bool(args.sure or args.feels):1 if args.only_watched else 2]}
    if args.modes == "plan" and (args.free or A.who != "Q"):   # it says everything before anybody reads: then a big asker does not lie in the memory beside the reader
        for name, S in sides.items():
            for way in args.ways.split(";"):
                if name == "watched":
                    messages(way, [(q, ahead(len(t["known"]))) for q, t in ((c["q"], t) for c in S.chains for t in c["turns"])])
                if name == "test" or args.watched:
                    messages(way, [(c["q"], ahead(n)) for c in S.chains for n in range(args.most + 1)])
        A = None
        gc.collect()
        if B.dev.type == "mps":
            torch.mps.empty_cache()
            print(f"everything is said; {torch.mps.current_allocated_memory() / 2**30:.2f} GB in use, {torch.mps.driver_allocated_memory() / 2**30:.2f} with the rest; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    for name, S in sides.items():
        long, turns = np.array([len(c["turns"]) for c in S.chains]), [(i, c["q"], t) for i, c in enumerate(S.chains) for t in c["turns"]]
        for mode, way in ((mode, way) for mode in args.modes.split(",") for way in args.ways.split(";")):
            plan, which = mode == "plan", f"{way}, a plan" if mode == "plan" else way
            if name == "watched":   # with the right answers so far: how likely an offered answer is right
                some = [put(x, t["known"]) for x, (_, _, t) in zip(messages(way, [(q, ahead(len(t["known"]))) for _, q, t in turns]), turns)] if plan else messages(way, [(q, t["known"]) for _, q, t in turns])
                got = offers(way, some, [i for i, *_ in turns], S, [t["known"] for _, _, t in turns], None, [len(S.chains[i]["turns"]) for i, *_ in turns])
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
                said = tree(way, S, width, sure[which]) if args.at_end else talk(way, S, width, sure[which], plan)
                right, used = np.array([float(x["right"]) for x in said]), np.array([x["used"] for x in said]).mean(0)
                r = res[name].setdefault(which, {})[f"{width} threads"] = {"right": float(right.mean()), **{f"{n} turns": float(right[long == n].mean()) for n in (2, 3, 4) if (long == n).any()}, **dict(zip(("messages", "bytes there", "answers", "bytes back", "steps of the asker"), used.tolist())), "each": right.tolist()}
                print(f"{name}, {which}, {width} thread{'s' * (width > 1)}: right {r['right']:.1%} (" + ", ".join(f"{n} turns {r[f'{n} turns']:.1%}" for n in (2, 3, 4) if f"{n} turns" in r) + f"); {used[0]:.1f} messages with {used[1]:.0f} bytes, {used[2]:.1f} answers; {(time.time() - t0) / 60:.1f} minutes", flush=True)
                (out / f"{name}-{which.replace(',', '').replace(' ', '-')}-{width}.jsonl").write_text("".join(json.dumps({"q": c["q"], "gold": c["gold"], "turns": len(c["turns"]), **x}, ensure_ascii=False) + "\n" for c, x in zip(S.chains, said)))
                (out / "results.json").write_text(json.dumps(res, indent=1))
    if args.only_watched:
        (out / "results.json").write_text(json.dumps(res, indent=1))
    if args.show:
        (out / "views.json").write_text(json.dumps(views, indent=1, ensure_ascii=False))
    print("done", flush=True)


if __name__ == "__main__":
    main()
