"""One Qwen does everything by itself, step by step: the toughest rival for the two.

When there are far more texts than one model can read at once, the two are right twice as often as Qwen alone (solo.py --library). But there Qwen alone looks once at twenty passages, and the two search again at every step. One model can
do that, too: it makes its plan, searches, reads its three best passages, answers, and goes on. Nobody has to be asked, so no message is needed; the whole question and all that is known stay in front of it:

    <a passage>
    Question: <the whole question>
    Known: <the answers so far>
    About: <the words that it points at in its plan>
    Answer:

Here Qwen practises what SmolLM2 has practised in onelook.py: to answer single turns of conversations, behind the right passage, or behind a wrong one of the same folder, and then "nothing" is right. In every row stands the same turn once
more as an English sentence, as SmolLM2 gets it. Qwen does not begin from nothing: it goes on from what it learned when it was the reader in reply.py (runs/reader-more). The plan, the search and the way to the surest answer are the same as
for the two:

    python3 -I alone.py --out runs/alone                # some three hours
    python3 -I threads.py --out runs/threads-alone-names-and-signs --alone runs/alone --with-words --modes plan --width 1 --ways "names and signs"      # from one look: it searches with its words and its 24 signs, as the two do
    python3 -I threads.py --out runs/threads-alone-a-sentence --alone runs/alone --modes plan --width 1 --ways "a sentence"                          # with sentences that it writes for itself
    python3 -I pace_sure.py --out runs/pace-sure-alone --alone runs/alone --with-words --ways "a sentence;names and signs" --sure runs/threads-alone-a-sentence,runs/threads-alone-names-and-signs
"""
import argparse, gc, json, math, random, re, sys, time
from bisect import bisect
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from converse import DONE, WORD, Asker, filled
from reply import ASK, NOTHING, OWN, Answerer


def spelled(x, which):
    """The words that it should point at, as they stand in its question and in the answers so far."""
    t, those = f"{x['q']}\n{'; '.join(x['known'])}", set(x["names"]) | set(x[which])
    words = [m.span() for m in WORD.finditer(t)]
    return Asker.pointed(t, words, [t[u:v].lower() in those for u, v in words])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", default="runs/converse-3", help="its plans, and the questions (converse.py)")
    p.add_argument("--start", default="runs/reader-more", help="what it has learned about reading before (reply.py --who Q)")
    p.add_argument("--first", default="runs/converse", help="what it pointed at after its first practice (converse.py --think)")
    p.add_argument("--wrote", default="runs/one-look/sentences.pt", help="and what it wrote then (onelook.py --write)")
    p.add_argument("--more", default="runs/converse-2", help="further chains of questions (chains.py; converse.py --further)")
    p.add_argument("--questions", default="runs/together-three", help="whole questions of one step and of two (together.py)")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--turns", type=int, default=3, help="so many turns at once")
    p.add_argument("--whole", type=int, default=1, help="and so many whole questions")
    p.add_argument("--gather-steps", type=int, default=4, help="so many times per step")
    p.add_argument("--plain", type=int, default=2200, help="up to about so many pieces at once every step of its reading stays in memory; with more it takes the steps twice, which is slower, but fits")
    p.add_argument("--composed", type=float, default=0.5, help="this share of the questions of chains.py is among the turns, too")
    p.add_argument("--further", type=float, default=0.33, help="and this share of the further chains")
    p.add_argument("--many-whole", type=int, default=8000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--astray", type=float, default=0.35, help="so often the passage is a wrong one")
    p.add_argument("--nothing", type=float, default=0.1, help="so often one of the answers so far is nothing")
    p.add_argument("--blur", type=float, default=0.35, help="so often a word of the names, and of the pointed words, is missing or too much")
    p.add_argument("--look", type=int, default=500)
    p.add_argument("--watched", type=int, default=200, help="so many of the watched turns are looked at")
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    import torch.nn.functional as F
    from real import norm
    out, rng, t0 = Path(args.out), random.Random(0), time.time()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"learn": vars(args)}, indent=1))
    z = torch.load(Path(args.run) / "chains.pt")
    texts = z["texts"]

    def turns(chains):
        """The turns of the chains with their passages, the wrong ones of the same folder, and those of the other turns, as far as the answer does not stand there."""
        some, passage = [], lambda t: texts[t["text"]] if t["text"] >= 0 else t["passage"]
        for c in chains:
            for t in c["turns"]:
                mine, a = passage(t), norm(t["a"])
                some.append({"q": c["q"], **t, "passage": mine, "long": len(c["turns"]), "hard": [p for p in map(passage, c["turns"]) if p != mine and a not in norm(p)], "wrong": [texts[i] for i in t["wrong"]]})
        return some
    more = [c for f, share in (("composed.pt", args.composed), ("further.pt", args.further)) if share for c in torch.load(Path(args.more) / f)[::round(1 / share)]]
    rest, watch = turns(z["practice"]), turns(z["watched"])
    old, wrote = torch.load(Path(args.first) / "thoughts.pt")["practice"], torch.load(args.wrote)   # what it pointed at and wrote when it had seen every one of these questions only once: more like what it does with new ones
    for i, (x, names, words) in enumerate(zip(rest, old["names"], old["words"])):
        x["once"] = names, words, x["ask"] if norm(wrote.get(i, "")) in ("", DONE) else wrote[i]
    rest += [x for x in rest for _ in range({3: 1, 4: 3}.get(x["long"], 0))] + turns(more)
    watch = [watch[i] for i in sorted(random.Random(7).sample(range(len(watch)), min(len(watch), args.watched)))]
    w = torch.load(Path(args.questions) / "questions.pt", weights_only=False)
    whole = [x for x in w["practice"] if "whole" not in x and not x["watched"]]
    whole = [{"q": x["q"], "name": x["name"], "short": x["short"], "text": w["texts"][x["end"]], "gold": x["gold"][0], "wrong": [w["texts"][t] for t in x["wrong"]]} for x in random.Random(6).sample(whole, min(len(whole), args.many_whole))]
    del w, more
    if args.few:
        rest, watch, whole = rng.sample(rest, args.few), watch[:: max(1, len(watch) // args.few)], whole[:args.few]
    A = Asker(SimpleNamespace(rank=16, cpu=args.cpu), torch.load(Path(args.run) / "asker.pt"))   # what it points at in its plans for the watched questions; it stays as it is
    for x, g in zip(watch, A.looks([(x["q"], [f"#{j}" for j in range(1, len(x["known"]) + 1)]) for x in watch])):
        x["now"] = {k: filled(g[k], x["known"]) for k in ("names", "words")}
    del A
    gc.collect()
    B = Answerer(SimpleNamespace(who="Q", ways=f"{OWN};{ASK}", into="", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": []}, torch.load(Path(args.start) / "answerer.pt"))
    dev, B.grid, many, none = B.dev, 32, len(B.ways), B.enc(f" {NOTHING}")[0]
    if dev.type == "mps":
        torch.mps.empty_cache()
    B.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW(B.learned.values(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    pick, size_of = random.Random(5), {}
    lost = [pick.choice(x["hard"] or x["wrong"]) for x in watch]   # for the watched turns: one of the wrong passages, a hard one if there is any

    def blurred(said, x):
        """With new questions it points at exactly the right words less often than with those of its practice. So now and then a word is missing here, or one from the question too much."""
        if rng.random() >= args.blur:
            return said
        w, more = said.split(), [v for v in re.findall(r"[^\W_]{4,}", " ".join([x["q"], *x["known"]])) if v not in said]
        if len(w) > 1 and rng.random() < 0.6:
            w.pop(rng.randrange(len(w)))
        elif more:
            w.insert(rng.randrange(len(w) + 1), rng.choice(more))
        return " ".join(w)

    def look():
        """The watched turns, with the words of its own plan, and with the sentence that is due. Behind the right passage: is every piece of the answer the likeliest one? And how often "nothing" is, there and behind a wrong one."""
        B.model.eval()
        right, silent, order = np.zeros((len(watch), many)), np.zeros((2, len(watch), many)), sorted(range(len(watch)), key=lambda i: len(watch[i]["passage"]))
        with torch.no_grad():
            for astray in (0, 1):
                for c in range(0, len(order), 8):
                    part = order[c:c + 8]
                    s, goal, i, k, _ = B.packed([({"q": x["ask"], "name": x["now"]["names"], "short": x["now"]["words"], "whole": x["q"], "known": x["known"]}, lost[j] if astray else x["passage"], x["a"]) for j in part for x in [watch[j]]], "practice")
                    first = torch.ones(len(i), dtype=torch.bool, device=dev)
                    first[1:] = (i[1:] != i[:-1]) | (k[1:] != k[:-1])
                    silent[astray, part] = s[first, none].exp().view(len(part), many).cpu().numpy() > 0.5
                    if not astray:
                        right[part] = torch.zeros(len(part), many, device=dev).index_put_((i, k), (s.argmax(1) != goal).float(), accumulate=True).cpu().numpy() == 0
                if dev.type == "mps":
                    torch.mps.empty_cache()
        return {w: {"word for word": float(right[:, k].mean()), "nothing, behind the right passage": float(silent[0, :, k].mean()), "behind a wrong one": float(silent[1, :, k].mean())} for k, w in enumerate(B.ways)}
    tell = lambda told: "; ".join(f"{w}: {v['word for word']:.1%} (nothing: {v['nothing, behind the right passage']:.0%}, {v['behind a wrong one']:.0%})" for w, v in told.items())

    def pieces(t):
        if t not in size_of:
            size_of[t] = len(B.cut(t))
        return size_of[t]

    def deal():
        """For one time through all turns: behind which passage each of them is asked, often a wrong one; passages of similar length together, in chance order."""
        jobs = []
        for i in rng.sample(range(len(rest)), len(rest)):
            x = rest[i]
            jobs.append((i, rng.choice(x["hard"] if x["hard"] and rng.random() < 0.5 else x["wrong"] or [rest[rng.randrange(len(rest))]["passage"]]) if rng.random() < args.astray else None))
        jobs.sort(key=lambda j: pieces(j[1] or rest[j[0]]["passage"]) // 8)
        hands = [jobs[c:c + args.turns] for c in range(0, len(jobs) - args.turns + 1, args.turns)]
        return rng.sample(hands, len(hands))
    shelf = [sorted((pieces(t), i, t) for i, x in enumerate(whole) for t in ([rng.choice(x["wrong"])] if wrong and x["wrong"] else [] if wrong else [x["text"]])) for wrong in (False, True)]

    def beside(n):
        """A whole question with a passage of about so many pieces, the right one or a wrong one."""
        wrong = rng.random() < args.astray
        a, b = bisect(shelf[wrong], (n - 24,)), bisect(shelf[wrong], (n + 8,))
        a = max(0, min(a, b - 40))
        _, i, t = shelf[wrong][min(len(shelf[wrong]) - 1, rng.randrange(a, max(b, a + 40)))]
        return {"q": whole[i]["q"], "name": whole[i]["name"], "short": whole[i]["short"], "whole": whole[i]["q"], "known": []}, t, NOTHING if wrong else whole[i]["gold"]
    log = [{"step": 0, "watched": look()}]
    print(f"{len(rest)} turns and {len(whole)} whole questions to learn from, {args.steps} steps, {sum(v.numel() for v in B.learned.values()):,} numbers; {len(watch)} watched\n  before, word for word: {tell(log[0]['watched'])}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
    mean, hands, left_out, t0 = {}, deal(), 0, time.time()

    def practise():
        """One step's reading and its way back. All that it makes lives only in here: when the memory does not suffice, nothing of it may stay."""
        nonlocal hands
        for _ in range(args.gather_steps):
            hands = hands or deal()
            hand, rows = hands.pop(), []
            n = max(pieces(t or rest[i]["passage"]) for i, t in hand)
            B.model.train((n + 160) * (args.turns + args.whole) > args.plain)   # (there is no dropout in it; "train" means only that the steps are not kept but taken again on the way back)
            for i, text in hand:
                x = rest[i]
                names, words, asks = x["once"] if "once" in x and rng.random() < 0.5 else (spelled(x, "names"), spelled(x, "words"), x["ask"])
                known = list(x["known"])
                if known and rng.random() < args.nothing:   # (in a plan nobody asks again when there was nothing: it goes on without)
                    known[rng.randrange(len(known))] = NOTHING
                rows.append(({"q": asks, "name": blurred(names, x), "short": blurred(words, x), "whole": x["q"], "known": known}, text or x["passage"], NOTHING if text else x["a"]))
            rows += [beside(n) for _ in range(args.whole)]
            s, goal, _, k, _ = B.packed(rows, "practice")
            loss = F.nll_loss(s, goal, reduction="none")
            (loss.mean() / args.gather_steps).backward()
            for w, v in zip(B.ways, (torch.zeros(many, device=dev).index_add_(0, k, loss.detach()) * many / len(loss)).tolist()):
                mean[w] = v if w not in mean else 0.99 * mean[w] + 0.01 * v
    for step in range(1, args.steps + 1):
        opt.zero_grad()
        short_of = False
        try:
            practise()
        except RuntimeError as e:
            if "out of memory" not in str(e) or left_out >= 40:
                raise
            short_of = True
        if short_of:   # this step is left out (only here, where the error and all that it holds is gone, can its memory be freed)
            left_out += 1
            opt.zero_grad()
            gc.collect()
            if dev.type == "mps":
                torch.mps.empty_cache()
            print(f"step {step}: too little memory, left out", flush=True)
            continue
        torch.nn.utils.clip_grad_norm_(B.learned.values(), 1.0)
        opt.step()
        sched.step()
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % 25 == 0:
            print(f"step {step} of {args.steps}: " + ", ".join(f"{w} {v:.3f}" for w, v in mean.items()) + f"; {(time.time() - t0) / step:.2f} s per step" + (f"; {torch.mps.current_allocated_memory() / 2**30:.2f} GB in use, {torch.mps.driver_allocated_memory() / 2**30:.2f} with the rest" if dev.type == "mps" else ""), flush=True)
        if step % args.look == 0 or step == args.steps:
            log.append({"step": step, "loss": dict(mean), "watched": look()})
            print(f"  after {step} steps, word for word: {tell(log[-1]['watched'])}", flush=True)
            torch.save({"lora": {n: v.detach().cpu() for n, v in B.learned.items()}, "signs": None, "felt": {}, "ears": {}}, out / "answerer.pt")
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


if __name__ == "__main__":
    main()
