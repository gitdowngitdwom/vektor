"""Practice without people: Qwen asks about a text, and what it would say with the text in front of it is the target for its memory.

gaps.py's questions by rule taught the maps a style, not the studies: the loss on them fell from 2.7 to 0.4, and people's questions about
studies were answered no better (runs/review-practice-sq5). So let the reader set its own exam. For every text Qwen
  own      writes questions about it, answers them from it, and only those stay whose answer needs the text and is sure enough
  foreign  is asked the questions of other texts on a similar topic: what it makes of those behind this text
  retell   goes on after a few words of the text, word for word
and at every piece of question and answer its most likely next pieces and their shares are kept. In training (real.py --echo) Qwen behind the
memory has to spread its bets the same way as Qwen behind the text, whatever is asked. No person has to write or answer a question.
With --kind squad the questions are people's and their answers count as certain; only the pieces of the question carry Qwen's shares.

    python3 -I asks.py --kind abstracts --texts 1200 --out data/asks/abstracts-a.pt
    python3 -I asks.py --kind squad --texts 1200 --out data/asks/squad-a.pt
"""
import argparse, json, random, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import NOTHING, load as load_squad, norm

STUDY = ("Magnesium and sleep in shift workers - a randomised trial: Forty-three nurses working night shifts took 300 mg of magnesium citrate or "
         "cellulose tablets every evening for eight weeks. Sleep was measured with a wrist actigraph and the Insomnia Severity Index. Total sleep "
         "time rose by 27 minutes with magnesium (p = 0.03), but reaction time in the Stroop test did not change. Three nurses in the magnesium "
         "group reported diarrhoea.")   # made up
STUDY_ASKS = [("How many nurses took part?", "Forty-three"), ("How much magnesium did the nurses take every evening?", "300 mg"),
              ("What did the control group take?", "cellulose tablets"), ("How long did the trial last?", "eight weeks"),
              ("What measured the sleep of the nurses?", "a wrist actigraph"), ("By how much did total sleep time rise?", "27 minutes"),
              ("In which test did reaction time not change?", "Stroop test"), ("Which side effect was reported?", "diarrhoea")]
ROWS, SIZE, TOP, WIDE = 96, 4, 32, 64   # rows per GPU call, texts per topic, pieces kept, room behind a text


def similar(texts, rng, size=SIZE):
    """Groups of `size` texts on a similar topic: each drawn text with those that share the most rare words with it."""
    words = [set(re.findall(r"[a-z][a-z-]{3,}", t["text"].lower())) for t in texts]
    count = Counter(w for ws in words for w in ws)
    where = defaultdict(list)
    for i, ws in enumerate(words):
        for w in ws:
            if 1 < count[w] <= 200:
                where[w].append(i)
    order = rng.sample(range(len(texts)), len(texts))
    used = set()
    for i in order:
        if i in used:
            continue
        near = Counter()
        for w in words[i]:
            for j in where.get(w, ()):
                near[j] += 1 / count[w] ** 0.5
        group = [i]
        for j, _ in near.most_common():
            if j not in used and all(texts[j]["id"] != texts[k]["id"] for k in group):
                group.append(j)
            if len(group) == size:
                break
        if len(group) == size:
            used.update(group)
            yield [texts[j] for j in group]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--kind", choices=["abstracts", "squad"], default="abstracts")
    p.add_argument("--texts", type=int, default=1200)
    p.add_argument("--held-out", action="store_true", help="the texts that are never trained on (real.py's 200 abstracts or 12 articles)")
    p.add_argument("--keep", type=int, default=5, help="own questions per text, at most")
    p.add_argument("--heat", type=float, default=0.8)
    p.add_argument("--abstract-chars", type=int, default=2000)
    p.add_argument("--max-chars", type=int, default=1000)
    p.add_argument("--reader", default="Q", help="who asks: the model that will stand behind the memories (hub.py's letters)")
    p.add_argument("--join", type=int, default=1, help="longer texts: this many abstracts on a similar topic, or two to this many neighbouring paragraphs, as one")
    p.add_argument("--part", default="0/1", help="1/4: only the second quarter of the topics, so that four processes can share the work")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    if args.cpu:
        torch.backends.mps.is_available = lambda: False
    from gaps import load as load_abstracts
    from vote import PROMPTS, Reader, patch
    patch()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed + 11)
    reader = Reader(args.reader, torch.float32, "three")
    R, dev = reader.R, reader.R.device

    if args.kind == "abstracts":   # the same 200 held-out abstracts as real.py
        every = load_abstracts(args.abstract_chars)
        away = set(random.Random(78).sample(sorted({e["id"] for e in every}), 200))
        texts = [e for e in every if (e["id"] in away) == args.held_out]
        if args.join > 1:   # several abstracts on a similar topic as one text
            texts = [{"text": " ".join(e["text"] for e in g), "id": "+".join(str(e["id"]) for e in g), "title": g[0]["title"]} for g in similar(texts, random.Random(args.seed + 50), args.join)]
    else:   # the same 12 held-out articles
        arts = load_squad("train", 1, min(1000, args.max_chars))
        away = set(random.Random(5).sample(sorted(arts), 12))
        texts = [{"text": q["text"], "id": f"{t} {i}", "title": t, "qs": q["qs"]} for t, ps in sorted(arts.items()) if (t in away) == args.held_out
                 for i, q in enumerate(ps)]
        if args.join > 1:   # two to --join neighbouring paragraphs as one text, with everybody's questions, up to --max-chars
            texts, jr = [], random.Random(args.seed + 50)
            for t, ps in sorted(load_squad("train", 0, 10 ** 9).items()):
                i = 0
                while i < len(ps) and (t in away) == args.held_out:
                    some, k = [ps[i]], jr.randint(2, args.join)
                    i += 1
                    while len(some) < k and i < len(ps) and sum(len(p_["text"]) + 1 for p_ in some) + len(ps[i]["text"]) <= args.max_chars:
                        some.append(ps[i])
                        i += 1
                    qs = [q for p_ in some for q in p_["qs"]]
                    if qs and sum(len(p_["text"]) for p_ in some) <= args.max_chars:
                        texts.append({"text": " ".join(p_["text"] for p_ in some), "id": f"{t} {i}", "title": t, "qs": qs})
    print(f"{len(texts)} texts, {sorted(len(e['text']) for e in texts)[len(texts) // 2]} characters (median)", flush=True)
    groups = similar(texts, rng)
    ends = torch.zeros(R.emb.weight.shape[0], dtype=torch.bool)   # pieces that end a line, and those that end a question
    marks = torch.zeros_like(ends)
    for tok in range(len(R.tok)):
        s = R.tok.decode([tok])
        ends[tok], marks[tok] = "\n" in s or tok in R.tok.all_special_ids, "?" in s
    ends, marks = ends.to(dev), marks.to(dev)

    spot, clock = torch.arange(ROWS, device=dev), Counter()

    def timed(name, f, *a):
        t = time.time()
        got = f(*a)
        if dev.type == "mps":
            torch.mps.synchronize()
        clock[name] += time.time() - t
        return got

    def best_of(z, k):
        """z.topk(k), which sorts whole rows here: first the k blocks of 128 pieces with the highest peaks (every one of the k best lies in one)."""
        n, v = z.shape
        blocks = torch.nn.functional.pad(z, (0, -v % 128), value=-torch.inf).view(n, -1, 128)
        which = blocks.amax(-1).topk(k).indices
        value, at = blocks.gather(1, which[..., None].expand(-1, -1, 128)).flatten(1).topk(k)
        return value, which.gather(1, at // 128) * 128 + at % 128

    @torch.no_grad()
    def write_on(places, seqs, most, heat, question):
        """Goes on after seqs, one per row, each behind its text: drawn at the given heat (0: the likeliest), until the line or the question ends."""
        shelf, rows, count = places[0].shelf, [p_.row for p_ in places], torch.tensor([len(q) for q in seqs])
        w = max(map(len, seqs))
        w += -w % 16
        h, fresh, _ = reader.go(shelf, rows, seqs, w)
        h = h[spot, count.to(dev) - 1]
        tail = fresh.new_zeros(*fresh.shape[:4], WIDE, fresh.shape[5])   # room for every later piece from the start: every new size costs memory
        tail[..., :w, :] = fresh
        said, live = [[] for _ in seqs], torch.ones(len(seqs), dtype=torch.bool, device=dev)
        for _ in range(min(most, WIDE - count.max().item())):
            z = R.model.lm_head(h).float()
            if heat:
                top, which = best_of(z, 50)
                share = (top / heat).softmax(-1)
                share = share.masked_fill((share.cumsum(-1) - share) > 0.95, 0)
                nxt = which.gather(1, torch.multinomial(share, 1))[:, 0]
            else:
                nxt = z.argmax(-1)
            stop = ends[nxt] | marks[nxt] if question else ends[nxt]
            for x, t, k in zip(said, nxt.tolist(), (live & (~stop | (marks[nxt] if question else stop & ~stop))).tolist()):
                if k:
                    x.append(t)
            live = live & ~stop
            if not live.any():
                break
            h, fresh, _ = reader.go(shelf, rows, [[t] for t in nxt.tolist()], 1, None, tail, count.tolist())
            tail[spot, :, :, :, count.to(dev)] = fresh[:, :, :, :, 0]
            count, h = count + 1, h[:, 0]
        said = [R.tok.decode(x).strip() for x in said]
        return [x.partition("?")[0] + "?" if "?" in x else x for x in said] if question else said

    @torch.no_grad()
    def judge(places, asks, top=True):
        """asks: (question's pieces, answer's pieces with the end) per row. For each: the likeliest TOP pieces and their shares after every piece
        but the last; the mean log share of the answer's pieces (without the end), and the summed one of the question's."""
        parts, order = {}, sorted(range(len(asks)), key=lambda i: len(asks[i][0]) + len(asks[i][1]))
        for c in range(0, len(asks), 32):   # rows of similar length together
            rows = order[c:c + 32]
            w = max(len(asks[i][0]) + len(asks[i][1]) for i in rows)
            h, _, _ = reader.go(places[0].shelf, [places[i].row for i in rows], [asks[i][0] + asks[i][1] for i in rows], w + -w % 32)
            mine = [(n, j, t) for n, i in enumerate(rows) for j, t in enumerate((asks[i][0] + asks[i][1])[1:])]
            for m in range(0, len(mine), 256):   # every piece's shares over the whole vocabulary would be a gigabyte
                part = mine[m:m + 256]
                b, at, want = (torch.tensor(x + x[-1:] * (256 - len(part)), device=dev) for x in map(list, zip(*part)))
                z = R.model.lm_head(h[b, at]).float().log_softmax(-1)
                got = [z.gather(1, want[:, None])[:, 0], *(best_of(z, TOP) if top else [])]
                for n, row in enumerate(zip(*(x[:len(part)].cpu() for x in got))):
                    parts[(rows[part[n][0]], part[n][1])] = row
                del z
            del h
        out = []
        for i, (q, a) in enumerate(asks):
            got, *best = (torch.stack(x) for x in zip(*(parts[(i, j)] for j in range(len(q) + len(a) - 1))))
            out.append({"ll": got[len(q) - 1:-1].mean().item(), "asked": got[:len(q) - 1].sum().item(),
                        **({"top": best[1].int(), "p": best[0].exp().half()} if top else {})})
        return out

    leads = [PROMPTS["three"][0]] + [f"Message: {STUDY}\n" + "\n".join(f"Question: {q}\nAnswer: {a}" for q, a in rng.sample(STUDY_ASKS, 4)) + "\n\nMessage:" for _ in range(3)]
    ask_ids = lambda q: R.ids(f"\nQuestion: {q}\nAnswer:")
    say_ids = lambda a: R.ids(" " + a) + [R.eos]
    nothing, out, stats, t0 = None, [], Counter(), time.time()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        torch.save({"items": out, "config": vars(args), "stats": dict(stats)}, path)

    per, often, share = ROWS // (4 * SIZE), Counter(), tuple(map(int, args.part.split("/")))
    for g, batch in enumerate(zip(groups, groups, groups, groups)):   # four topics at a time
        if len(out) >= args.texts:
            break
        if g % share[1] != share[0]:
            continue
        group = [e for texts_ in batch for e in texts_]
        spread_ = lambda places: [p_ for p_ in places for _ in range(per)]
        if args.kind == "abstracts":
            nothing = nothing or reader.read([NOTHING]) * ROWS
            before = timed("read", reader.read, [e["text"] for e in group], [leads[g % 4]] * len(group))
            asked = timed("ask", write_on, spread_(before), [R.ids("\nQuestion:")] * ROWS, 30, args.heat, True)
            del before
        else:
            asked = [q for e in group for q in ([q for _, q, _ in rng.sample(e["qs"], min(per, len(e["qs"])))] + [""] * per)[:per]]
        shelf = spread_(timed("read", reader.read, [e["text"] for e in group]))
        fine, seen = [], [set() for _ in group]
        for r, q in enumerate(asked):
            asked[r] = q = " ".join(q.split())
            ok = args.kind == "squad" or (q.endswith("?") and 4 <= len(q.split()) <= 25 and norm(q) not in seen[r // per] and "message" not in q.lower())
            fine.append(bool(q) and ok and len(ask_ids(q)) <= 44)
            seen[r // per].add(norm(q))
        asked = [q if f else "What is it about?" for q, f in zip(asked, fine)]
        if args.kind == "abstracts":
            said = timed("answer", write_on, shelf, [ask_ids(q) for q in asked], 16, 0, False)
        else:
            gold = {(e["id"], q): a[0] for e in group for _, q, a in e["qs"]}
            said = [gold.get((group[r // per]["id"], q), "?") for r, q in enumerate(asked)]
        fine = [f and bool(norm(s)) and len(say_ids(s)) <= 18 and len(ask_ids(q)) + len(say_ids(s)) <= WIDE for f, q, s in zip(fine, asked, said)]
        asks = [(ask_ids(q), say_ids(s)) if f else (ask_ids("What is it about?"), say_ids("A study")) for q, s, f in zip(asked, said, fine)]
        with_text = timed("judge", judge, shelf, asks)
        without = timed("judge", judge, nothing, asks, False) if args.kind == "abstracts" else None
        chosen = []
        for i, e in enumerate(group):
            good, answers = [], set()
            for r in range(i * per, (i + 1) * per):
                stats["written"] += 1
                if not fine[r]:
                    stats["malformed"] += 1
                    continue
                if without is not None:
                    if with_text[r]["ll"] < -0.6:
                        stats["unsure"] += 1
                        continue
                    if with_text[r]["ll"] - without[r]["ll"] < 0.5:
                        stats["needs no text"] += 1
                        continue
                    if norm(said[r]) in answers:
                        stats["same answer again"] += 1
                        continue
                answers.add(norm(said[r]))
                good.append({"kind": "own", "q": asked[r], "a": said[r], "ids": asks[r][0] + asks[r][1], "cut": len(asks[r][0]), **with_text[r]})
            # the short answers first, and none of the questions that fit every study ("What was the purpose?") more than now and then
            good = [r for r in sorted(good, key=lambda r: len(r["a"].split()) > 6) if args.kind == "squad" or often[norm(r["q"])] < 5][:args.keep]
            often.update(norm(r["q"]) for r in good)
            chosen.append(good)
        # the others' questions behind this text, and going on word for word
        more = []
        for i, e in enumerate(group):
            others = [(row["q"], row["a"]) for j in range(i - i % SIZE, i - i % SIZE + SIZE) if j != i for row in chosen[j]]
            picks = [("foreign", *x) for x in rng.sample(others, min(per - 2, len(others), 3))]
            words = e["text"].split()
            for _ in range(2):
                n, m = rng.randint(5, 8), rng.randint(15, 24)
                s = rng.randrange(0, max(1, len(words) - n - m))
                a, b = " ".join(words[s:s + n]), " ".join(words[s + n:s + n + m])
                while b and len(ask_ids(f'What comes right after "{a}"?')) + len(say_ids(b)) > WIDE:
                    b = " ".join(b.split()[:-1])
                if b:
                    picks.append(("retell", f'What comes right after "{a}"?', b))
            picks += [("fill", "What is it about?", "A study")] * (per - len(picks))
            more += picks[:per]
        judged = timed("judge", judge, shelf, [(ask_ids(q), say_ids(a)) for _, q, a in more])
        for i, e in enumerate(group):
            rows = chosen[i]
            for r in range(i * per, (i + 1) * per):
                kind, q, a = more[r]
                if kind != "fill":
                    rows.append({"kind": kind, "q": q, "a": a, "ids": ask_ids(q) + say_ids(a), "cut": len(ask_ids(q)), **judged[r]})
            stats.update(row["kind"] for row in rows)
            if rows:
                out.append({"text": e["text"], "id": e["id"], "title": e["title"], "rows": rows})
        if (g + 1) % 5 == 0:
            print(f"{len(out)} texts, {time.time() - t0:.0f} s ({', '.join(f'{k} {v:.0f}' for k, v in clock.items())}): {dict(stats)}", flush=True)
            save()
            if dev.type == "mps":
                torch.mps.empty_cache()
    save()
    print(f"{len(out)} texts, {time.time() - t0:.0f} s: {dict(stats)}", flush=True)
    for e in rng.sample(out, min(6, len(out))):
        print("\n" + e["text"][:160] + " ...")
        for row in e["rows"]:
            print(f"   {row['kind']:7s} {row['q'][:110]} -> {row['a'][:70]!r}  ll {row['ll']:.2f} asked {row['asked']:.1f}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
