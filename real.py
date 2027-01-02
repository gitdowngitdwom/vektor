"""Real text: a model answers questions about Wikipedia paragraphs it never sees, from another model's memory of them.

Step 1 of the "silent research team". Until here every text was a card of eight invented facts; these are SQuAD 2.0's
paragraphs (data/squad/, CC BY-SA 4.0, https://rajpurkar.github.io/SQuAD-explorer/) with the questions people wrote
about them. The scored paragraphs come from the dev split's 35 articles. The maps only see the train split's articles;
--watch paragraphs of 12 other train articles pick the best maps.

Each route puts something in the place of the paragraph for the reader (--receiver, SmolLM2), then asks:
  none         "No text is available.": what the reader knew before
  text         the paragraph as text
  text sender  the sender (Qwen) reads the paragraph and answers itself
  note         a note on the paragraph written by the sender (greedy, its chat template, at most --note-tokens)
  memory       the sender's residual stream over the paragraph, mapped to the reader's keys and values (stitch.py's maps,
               --positions sender): the reader gets one " the" piece per sender piece, all keys and values replaced,
               so it never sees the text, not even how its own pieces would split it
  other        the same, for a paragraph of another article (through the last maps): the control
  sibling      the same, for another paragraph of the same article: what knowing the topic alone is worth
An answer (greedy, at most --max-new pieces, up to a line break) is right when it contains one of SQuAD's accepted
answers, compared as SQuAD does (lower case, no punctuation or articles). F1 and exact match are SQuAD's.

--maps a.pt,b.pt scores existing maps, each as "memory <run>". --fit N fits new ones in closed form on N train paragraphs
(as stitch.py), --train-steps then trains them on the reader's answers to train questions (as stitch.py; --noise too).
--sender S --receiver S with --fit and --train-steps is the fair text baseline: the reader's own memory of the paragraph,
through maps that got the same training.
--mix A,B,C,D trains on A SQuAD paragraphs, B pairs of paragraphs of one article (two memories side by side, questions about both),
C drills (drills.py: who has what, over one to three memories) and D study abstracts with questions made by rules (gaps.py) per
step, and keeps the maps that do best on held-out ones of each kind, weighted the same way.
--echo adds texts with questions the reader wrote itself (asks.py): behind the memory it has to say what it says behind the text.
--wide lets every map read several depths of the sender side by side, and the last piece of each word; --cuts reader makes one
place in the memory for every piece the reader would cut the text into. --test-on covid scores experts' questions about papers.
--check only tests the plumbing: the reader's own keys and values put back through the hooks, and answering with a cache,
must give the answers it gives from the text without either.

Writes config.json, results.json (scores and median handoff times per route), answers.jsonl (question ids, not texts),
notes.jsonl, log.jsonl, maps.pt and maps-trained.pt.

    python3 -I real.py --out runs/real-a --maps runs/stitch-dc/maps-trained.pt
"""
import argparse, json, math, random, re, statistics, string, sys, time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "squad"
DEMO = ("Message: The Eiffel Tower is a wrought-iron tower in Paris, France. It was completed in 1889 for the World's Fair "
        "and is 330 metres tall. It is named after the engineer Gustave Eiffel, whose company built it.\n"
        "Question: When was the tower completed?\nAnswer: 1889\n\n")
NOTE_PROMPT = ("Here is a text:\n{text}\n\nA colleague who has not seen the text will be asked questions about it. "
               "Write them a short note with the facts they will need. Only the facts: no greeting, no comments.")
NOTHING = "No text is available."


def norm(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def grade(said, gold):
    """(right: contains an accepted answer, F1, exact match), the best over the accepted answers."""
    s, golds = norm(said), [g for g in map(norm, gold) if g]
    right = any(f" {g} " in f" {s} " for g in golds)
    f1 = 0.0
    for g in golds:
        a, b = s.split(), g.split()
        same = sum(min(a.count(w), b.count(w)) for w in set(a))
        if same:
            f1 = max(f1, 2 * same / (len(a) + len(b)))
    return right, f1, s in golds


def load(split, min_q, max_chars):
    """{article title: [{"title", "text", "qs": [(id, question, accepted answers)]}]}: paragraphs of at most max_chars
    characters with at least min_q answerable questions whose first accepted answer has at most five words. No model's
    pieces decide, so every run scores the same questions."""
    arts = {}
    for a in json.load(open(DATA / f"{split}-v2.0.json"))["data"]:
        for p in a["paragraphs"]:
            qs = [(q["id"], " ".join(q["question"].split()), list(dict.fromkeys(x["text"].strip() for x in q["answers"])))
                  for q in p["qas"] if not q["is_impossible"]]
            qs = [q for q in qs if len(q[2][0].split()) <= 5]
            text = " ".join(p["context"].split())
            if len(qs) >= min_q and len(text) <= max_chars:
                arts.setdefault(a["title"], []).append({"title": a["title"], "text": text, "qs": qs})
    return arts


def depths_of(maps):
    """Every depth of the sender that these maps read."""
    return sorted({d for m in maps for d in ([m["depth"]] if isinstance(m["depth"], int) else m["depth"])})


AHEAD = 1000   # "depth" 1000 + d: the sender's state at depth d at the last piece of the word; 2000 + d and 3000 + d: only for places() below
WORDS = re.compile(r"[^\W\d_]+|\d+|[^\w\s]+|_+|\s+")


BOOK, BOOKS = 9000, {}   # "depth" 9000 (--wide's "book"): no state of the sender but the reader's own vector for the same letters, looked up in BOOKS;
#                        9001 ("book2"): the rest of that vector, if the reader's are longer than the sender's

def open_book(mine, R, by_reader=False):
    """A dictionary from the sender's pieces to the reader's vectors: for every piece of the sender's vocabulary the reader's vector for the same letters (the
    mean, where the reader cuts them into several pieces; nothing for half a letter). by_reader: for every piece of the reader's own, see --cuts reader.
    A formula from vector to vector (depth 0) blurs rare pieces; a lookup does not."""
    import torch
    import torch.nn.functional as F
    key = (id(mine.tok), by_reader)
    if key in BOOKS:
        return
    E = R.emb.weight.detach().float()
    if by_reader:
        rows = E
    else:
        said = mine.tok.batch_decode([[i] for i in range(len(mine.tok))])
        cut = [x if "\ufffd" not in t else [] for t, x in zip(said, R.tok(said, add_special_tokens=False)["input_ids"])]
        at = torch.tensor([i for i, x in enumerate(cut) for _ in x], device=E.device)
        rows = E.new_zeros(len(cut), E.shape[1]).index_add_(0, at, E[torch.tensor([j for x in cut for j in x], device=E.device)])
        print(f"dictionary: {sum(len(x) == 1 for x in cut)} of the sender's {len(cut)} pieces are one piece for the reader, {sum(len(x) > 1 for x in cut)} several", flush=True)
    BOOKS[key] = F.layer_norm(rows, (E.shape[1],)).half()


def pieces(tok, text, digits=False):
    """The pieces of " " + text and the characters each one covers. digits: numbers digit by digit (LFM2 has a piece for "123", but Qwen
    writes it with three, so its memory needs three places, each knowing its own digit)."""
    text = " " + text
    got = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, spans = [], []
    for i, (s, e) in zip(got["input_ids"], got["offset_mapping"]):
        if digits and e - s > 1 and text[s:e].isdecimal():
            one = [tok(c, add_special_tokens=False)["input_ids"] for c in text[s:e]]
            assert all(len(x) == 1 for x in one), text[s:e]
            ids += [x[0] for x in one]
            spans += [(c, c + 1) for c in range(s, e)]
        else:
            ids.append(i)
            spans.append((s, e))
    return ids, spans


def places(tok, text, reader=None):
    """Which of the sender's pieces of " " + text each place of the memory reads, the last piece of that piece's word, and how many places
    before it read the same piece. One place per piece of the sender; or, given the reader's tokenizer, one per piece the reader would cut
    (the sender then reads numbers digit by digit, see pieces()). The word's last piece, because the sender has read everything when it
    hands over its memory: the place of " de" may already say that the word is "dextrose", which Qwen cuts " d", "ext", "rose"."""
    mine, word = pieces(tok, text, reader is not None)[1], [w for w, m in enumerate(WORDS.finditer(" " + text)) for _ in m[0]]
    words = [word[max(s, e - 1)] for s, e in mine]
    last = {w: i for i, w in enumerate(words)}
    own = list(range(len(mine)))
    if reader is not None:
        holds = {c: i for i, (s, e) in enumerate(mine) for c in range(s, e)}
        own = [holds.get(e - 1, 0) for _, e in pieces(reader, text)[1]]
    nth = [0] * len(own)
    for j in range(1, len(own)):
        nth[j] = nth[j - 1] + 1 if own[j] == own[j - 1] else 0
    return own, [last[words[i]] for i in own], nth


def seen_at(hidden, first, end, depths, tok, text, room=0, reader=None):
    """What the maps read: {depth: normalized states}, a row per place, from the sender's hidden states of the pieces first to end (the
    text's); and the number of places. With room: filled up to a multiple of that many."""
    import torch
    import torch.nn.functional as F
    own, ends, nth = places(tok, text, reader)
    assert end - first == max(ends) + 1, "the text is cut in another way"
    more, dev, out = (-len(own) % room if room else 0), hidden[0].device, {}
    own_, ends_ = (torch.tensor(x + x[-1:] * more, device=dev) for x in (own, ends))
    for d in depths:
        if d >= BOOK:
            ids, size = torch.tensor(pieces(tok, text)[0] if reader is None else pieces(reader, text)[0], device=dev), hidden[0].shape[-1]
            at = own_ if reader is None else torch.arange(len(own_), device=dev).clamp(max=len(ids) - 1)
            part = BOOKS[(id(tok), reader is not None)][ids[at]].float()[:, (d - BOOK) * size:(d - BOOK + 1) * size]
            out[d] = F.pad(part, (0, size - part.shape[1]))
            continue
        kind, base = divmod(d, AHEAD)
        out[d] = F.layer_norm(hidden[base][0, first:end].float(), (hidden[0].shape[-1],))[ends_ if kind == 1 else own_]
        if kind > 1:   # the second place on the same piece (2000), any later one (3000): elsewhere nothing
            out[d] = out[d] * torch.tensor([float(n == 1 if kind == 2 else n > 1) for n in nth + [0] * more], device=dev)[:, None]
    return out, len(own)


def at_depth(x, depth):
    """The sender's states {depth: [pieces, size]} as a map reads them: at one depth, or at several side by side (--wide)."""
    import torch
    return x[depth] if isinstance(depth, int) else torch.cat([x[d] for d in depth], 1)


def spread(arts, n, per, rng):
    """n paragraphs, one article after another in a fixed random order, each with at most `per` of its questions."""
    piles = {t: rng.sample(ps, len(ps)) for t, ps in sorted(arts.items())}
    order, out = rng.sample(sorted(piles), len(piles)), []
    while len(out) < n and any(piles.values()):
        for t in order:
            if piles[t] and len(out) < n:
                p = piles[t].pop()
                out.append({**p, "qs": rng.sample(p["qs"], min(per, len(p["qs"])))})
    return out


def neighbours(test, join, seed=0):
    """The same questions, but their paragraph now stands somewhere among its neighbours: every text becomes `join` paragraphs in a row ("parts"),
    of which number "at" is the one asked about."""
    whole, rng = load("dev", 0, 10 ** 9), random.Random(seed + 60)
    for e in test:
        ps = [q["text"] for q in whole[e["title"]]]
        at = ps.index(e["text"])
        lo = rng.randint(max(0, at - join + 1), min(at, max(0, len(ps) - join)))
        e["parts"], e["at"] = ps[lo:lo + join], at - lo
        e["text"] = " ".join(e["parts"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--sender", default="Q", choices=["Q", "S", "L"], help="who reads the paragraph: Qwen, SmolLM2 or LFM2")
    p.add_argument("--receiver", default="S", choices=["Q", "S", "R", "U"], help="who answers from the sender's memory (R and U: Qwen2.5-1.5B and 7B)")
    p.add_argument("--maps", help="score these maps (comma-separated files); with --train-steps, start from the first")
    p.add_argument("--fit", type=int, default=0, help="fit new maps in closed form on this many train paragraphs")
    p.add_argument("--wide", default="", help="with --fit: each layer's map reads the sender at several depths, e.g. 1,near-5,near,near+5; "
                   "wnear: at that depth, but at the last piece of the word; snear, tnear: only for the second and the third place on one piece")
    p.add_argument("--cuts", default="sender", choices=["sender", "reader"], help="a place in the memory for every piece of the sender, or for every piece "
                   "that the reader would cut the text into, and the sender reads numbers digit by digit (it has to know the reader's tokenizer)")
    p.add_argument("--graft", default="", help="new.pt,old.pt: with --train-steps, start from --maps plus the difference of these two fits, where the new one "
                   "reads more of the sender than the old one and --maps")
    p.add_argument("--rels", default="1e-3,1e-2,1e-1", help="ridge strengths to try (relative to the mean eigenvalue)")
    p.add_argument("--train-steps", type=int, default=0, help="then train the maps on the reader's answers")
    p.add_argument("--noise", type=float, default=0.0, help="noise on the sender's states while training (as stitch.py)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--mix", default="", help="paragraphs, pairs of paragraphs, drills, passages of study abstracts with gaps.py's questions "
                   "per step (in place of --batch paragraphs; missing numbers are 0)")
    p.add_argument("--echo", default="", help="files of asks.py, each with how many of its texts per step (a.pt:4,b.pt:4), in place of --mix: behind the memory "
                   "the reader has to say what it says behind the text, whatever is asked")
    p.add_argument("--echo-watch", default="", help="the same of held-out texts, to pick the maps with")
    p.add_argument("--asked", type=float, default=1.0, help="with --echo: what the pieces of the questions count, next to those of the answers")
    p.add_argument("--fit-abstracts", type=int, default=0, help="with --fit: also this many passages of study abstracts")
    p.add_argument("--abstract-chars", type=int, default=2000, help="longest passage of an abstract (most abstracts stay whole)")
    p.add_argument("--test-on", default="squad", choices=["squad", "abstracts", "numbers", "covid", "covid-test"], help="passages of held-out abstracts, with gaps.py's "
                   "questions (abstracts) or only those on how many, how much and how long (numbers); passages of papers with experts' questions (covid: 60 papers to choose maps with, covid-test: the others)")
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--check-direct", action="store_true", help="with --train-steps: compare the two ways to the training loss, then stop")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--routes", default="none,text,text sender,note,memory,other,sibling")
    p.add_argument("--test", type=int, default=96, help="scored paragraphs, spread over the dev articles")
    p.add_argument("--watch", type=int, default=24, help="paragraphs of 12 held-out train articles that pick the maps")
    p.add_argument("--join", type=int, default=1, help="score on longer texts: this many neighbouring paragraphs of an article as one text")
    p.add_argument("--per", type=int, default=5, help="questions per paragraph, at most")
    p.add_argument("--max-chars", type=int, default=1000, help="longest paragraph, in characters")
    p.add_argument("--max-new", type=int, default=16)
    p.add_argument("--note-tokens", type=int, default=120)
    p.add_argument("--check", action="store_true", help="only test the hooks and the cached answering (needs S to S)")
    p.add_argument("--cpu", action="store_true", help="float32 on the CPU instead of bfloat16 on the GPU")
    p.add_argument("--float32", action="store_true", help="float32 on the GPU (for training: bfloat16 gradients were poor)")
    p.add_argument("--sender-bf16", action="store_true", help="with --float32: only the sender in bfloat16 (no gradient passes it; 0.7 GB less)")
    p.add_argument("--free-every", type=int, default=5, help="hand unused GPU memory back every so many training steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--average", type=float, default=0.0, help="score and keep a running average of the maps (0.998: over about 500 steps), calmer than those of any one step")
    p.add_argument("--resume-every", type=int, default=0, help="save everything every so many steps, and go on from there after an interruption (a rented card can be taken away at any time)")
    p.add_argument("--rows", type=int, default=4, help="questions that go through the reader together in training: 4 for the Mac's memory, 8 on a rented card (faster, same result)")
    p.add_argument("--end-as-shown", action="store_true", help="in practice an answer ends with an empty line, as in the example, and not with the model's special end piece. That piece costs a big model so much there (Qwen2.5-7B 22.6, the empty line 0.9) that it learns nothing else")
    p.add_argument("--order", type=int, default=0, help="another order of the training texts, everything else the same: to repeat a run")
    args = p.parse_args()
    if args.sender == "L" and "text sender" in args.routes.split(","):
        p.error("LFM2 cannot answer here (its cache does not split over questions): vote.py scores it reading the text")
    import torch
    if args.cpu:
        torch.backends.mps.is_available = lambda: False
        torch.cuda.is_available = lambda: False
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    import torch.nn.functional as F
    import pack
    from bridge import answer_ce
    from hub import Party
    from drills import drill
    from gaps import covid, digits, facts, load as load_abstracts, quiz
    from run import POST, PRE

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    torch.manual_seed(args.seed)
    dtype = torch.float32 if args.cpu or args.float32 else torch.bfloat16
    RS = Party(args.receiver, 0.5, dtype)
    RQ = RS if args.sender == args.receiver else Party(args.sender, 0.5, torch.bfloat16 if args.sender_bf16 else dtype)
    for R in {id(RS): RS, id(RQ): RQ}.values():
        R.demo_pre_ids = R.bos + R.ids(DEMO + PRE)
    end_of = lambda R: R.ids("\n\n") if args.end_as_shown else [R.eos]   # what stands behind a right answer in practice
    dev, nQ, nS, D = RS.device, len(RQ.model.model.layers), len(RS.model.model.layers), RQ.dim
    kd = RS.model.model.layers[0].self_attn.k_proj.out_features
    sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)
    dev_arts, train_arts = load("dev", 3, args.max_chars), load("train", 1, args.max_chars)
    watch_titles = set(random.Random(args.seed + 5).sample(sorted(train_arts), 12))
    test = spread(dev_arts, args.test, args.per, random.Random(args.seed + 6))
    if args.join > 1:   # what does a longer text cost?
        neighbours(test, args.join, args.seed)
        print(f"texts of {args.join} paragraphs, {sorted(len(e['text']) for e in test)[len(test) // 2]} characters (median)", flush=True)
    watch = spread({t: train_arts[t] for t in watch_titles}, args.watch, args.per, random.Random(args.seed + 7))
    pool = [q for t, ps in sorted(train_arts.items()) if t not in watch_titles for q in ps]
    science, science_watch = [], []   # passages of study abstracts; those of 200 abstracts are never trained on
    if args.fit_abstracts or args.test_on != "squad" or len(args.mix.split(",")) > 3:
        every = load_abstracts(args.abstract_chars)
        away = set(random.Random(args.seed + 78).sample(sorted({e["id"] for e in every}), 200))
        science, kept = [e for e in every if e["id"] not in away], [e for e in every if e["id"] in away]
        krng = random.Random(args.seed + 79)
        krng.shuffle(kept)
        kept = [{**e, "qs": quiz(krng, e["text"], 8)} for e in kept]
        science_watch = kept[:12]
        if args.test_on == "abstracts":
            test = kept[12:12 + args.test]
        if args.test_on == "numbers":
            test = [e for e in ({**e, "qs": facts(krng, e["text"])} for e in kept[12:]) if e["qs"]][:args.test]
        if args.test_on.startswith("covid"):
            kept = covid("test" if args.test_on == "covid-test" else "dev")
            krng.shuffle(kept)
            test = [{**e, "qs": e["qs"][:args.per]} for e in kept[:args.test]]
    print(f"{args.sender} reads, {args.receiver} answers, on {dev}. Scored: {len(test)} paragraphs of {len({q['title'] for q in test})} "
          f"{ {'squad': 'dev articles', 'covid': 'papers', 'covid-test': 'papers'}.get(args.test_on, 'held-out abstracts')}, {sum(len(q['qs']) for q in test)} questions. Train: {len(pool)} paragraphs of "
          f"{len(train_arts) - 12} articles" + (f", {len(science)} passages of abstracts" if science else ""),
          flush=True)

    # the reader's hooks: capture its keys and values, or replace them at the card positions
    hs = {"cap": None, "rows": None, "at": None}

    def make(l, w):
        def hook(mod, inp, o):
            if hs["cap"] is not None:
                hs["cap"][(l, w)] = o.detach()
            if hs["rows"] is not None:
                o = o.clone()
                for b, kv in enumerate(hs["rows"]):
                    if kv is not None:
                        o[b, hs["at"]:hs["at"] + kv[l][w].shape[0]] = kv[l][w].to(o.dtype)
            return o
        return hook
    for l, layer in enumerate(RS.model.model.layers):
        layer.self_attn.k_proj.register_forward_hook(make(l, 0))
        layer.self_attn.v_proj.register_forward_hook(make(l, 1))

    fills = {}

    def fill(n):
        """A text of n plain " the" pieces: positions whose keys and values all get replaced."""
        if n not in fills:
            f = "the" + " the" * (n - 1)
            assert len(RS.ids(" " + f)) == n
            fills[n] = f
        return fills[n]

    @torch.no_grad()
    def states(R, text, depths, room=0, cuts=args.cuts):
        """R's residual stream over the text's pieces at the given depths (layer norm without weights), after the example. With room:
        filled up to a multiple of that many places, and the text's own number of places."""
        if max(depths) >= BOOK:
            open_book(R, RS, cuts == "reader")
        ids, P = R.demo_pre_ids + pieces(R.tok, text, cuts == "reader")[0], len(R.demo_pre_ids)
        n = len(ids)   # filled up at the end, where nothing looks: every new length costs the GPU memory for good
        ids = ids + [R.eos] * (-(n - P) % room if room else -n % 32)
        hs_ = R.model.model(inputs_embeds=R.embed(ids)[None], use_cache=False, output_hidden_states=True).hidden_states
        got = seen_at(hs_, P, n, depths, R.tok, text, room, RS.tok if cuts == "reader" else None)
        return got if room else got[0]

    @torch.no_grad()
    def own_kv(text):
        """The reader's own keys and values over the text's pieces, per layer."""
        hs["cap"] = {}
        ids, P = RS.demo_pre_ids + RS.ids(" " + text), len(RS.demo_pre_ids)
        RS.model.model(inputs_embeds=RS.embed(ids + [RS.eos] * (-len(ids) % 32))[None], use_cache=False)
        cap, hs["cap"] = hs["cap"], None
        return [(cap[(l, 0)][0, P:len(ids)].float(), cap[(l, 1)][0, P:len(ids)].float()) for l in range(nS)]

    def through(M, x, noise=0.0):
        """The reader's keys and values from the sender's states x {depth: [n, D]} through the maps M."""
        if noise:
            x = {d: F.layer_norm(v + noise ** 0.5 * torch.randn_like(v), (D,)) for d, v in x.items()}
        kv = []
        for m in M:
            y = at_depth(x, m["depth"]) @ m["W"] + m["b"]
            kv.append((y[:, :kd], y[:, kd:]))
        return kv

    @torch.no_grad()
    def ask(R, text, kv, questions):
        """R's greedy answers to questions about the text, or about kv in its place; and the milliseconds it took to take
        the text (or kv) in. One pass over the example and the text fills a cache that all questions share."""
        body = R.ids(" " + text) if kv is None else RS.ids(" " + fill(kv[0][0].shape[0]))
        ids = R.demo_pre_ids + body
        gap = -len(ids) % 64   # hidden pieces in front: every new length costs the GPU memory for good
        at = torch.arange(gap + len(ids), device=R.device)[None]
        sync()
        t = time.perf_counter()
        hs["rows"], hs["at"] = (None if kv is None else [kv]), gap + len(R.demo_pre_ids)
        cache = R.model.model(inputs_embeds=R.embed([R.eos] * gap + ids)[None], attention_mask=(at >= gap).long(), position_ids=(at - gap).clamp(min=0),
                              use_cache=True).past_key_values
        hs["rows"] = None
        sync()
        took = 1000 * (time.perf_counter() - t)
        q = [R.ids(POST.format(q=x)) for x in questions]
        w, n, P = max(map(len, q)), len(q), len(ids)
        w += -w % 8
        cache.batch_repeat_interleave(n)
        cur = torch.tensor([[R.eos] * (w - len(x)) + x for x in q], device=R.device)
        mask = torch.tensor([[0] * gap + [1] * P + [0] * (w - len(x)) + [1] * len(x) for x in q], device=R.device)
        pos = torch.tensor([[P] * (w - len(x)) + list(range(P, P + len(x))) for x in q], device=R.device)
        said, live = [[] for _ in q], [True] * n
        for _ in range(args.max_new):
            o = R.model(input_ids=cur, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
            nxt = o.logits[:, -1].argmax(-1).tolist()
            for i, tok in enumerate(nxt):
                if live[i]:
                    live[i] = tok != R.eos and "\n" not in R.tok.decode([tok])
                    if live[i]:
                        said[i].append(tok)
            if not any(live):
                break
            cur = torch.tensor(nxt, device=R.device)[:, None]
            mask = torch.cat([mask, mask.new_ones(n, 1)], 1)
            pos = pos[:, -1:] + 1
        return [R.tok.decode(s).strip() for s in said], took

    if args.check:
        assert RS is RQ, "--check compares the reader with itself: --sender S --receiver S"
        same_kv = same_cache = n = 0
        for e in test[:8]:
            qs = [q for _, q, _ in e["qs"]]
            plain = pack.answers(RS, [(e["text"], qs)], lambda rows: pack.batch(RS, rows, None, "card"), args.max_new)[0]
            cached, _ = ask(RS, e["text"], None, qs)
            put, _ = ask(RS, None, own_kv(e["text"]), qs)
            same_cache += sum(a == b for a, b in zip(plain, cached))
            same_kv += sum(a == b for a, b in zip(cached, put))
            n += len(qs)
            print(f"{e['title']}: {qs[0]} -> {cached[0]!r} (accepted: {e['qs'][0][2]})", flush=True)
        print(f"check: of {n} answers, {same_cache} the same with and without the cache, {same_kv} the same from its own "
              f"memory put back through the hooks", flush=True)
        (out / "results.json").write_text(json.dumps({"check": {"questions": n, "same with cache": same_cache,
                                                                "same through hooks": same_kv}}, indent=1))
        return

    @torch.no_grad()
    def write_note(text):
        enc = RQ.tok.apply_chat_template([{"role": "user", "content": NOTE_PROMPT.format(text=text)}],
                                         add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids, mask = enc["input_ids"].to(RQ.device), enc["attention_mask"].to(RQ.device)
        got = RQ.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=args.note_tokens, do_sample=False,
                                pad_token_id=RQ.tok.eos_token_id)
        return " ".join(RQ.tok.decode(got[0, ids.shape[1]:], skip_special_tokens=True).split())

    def timed(f, *a):
        """f(*a), and the milliseconds it took."""
        sync()
        t = time.perf_counter()
        r = f(*a)
        sync()
        return r, 1000 * (time.perf_counter() - t)

    # the maps: loaded, fitted, trained
    def load_maps(path):
        saved = torch.load(path)
        assert (saved.get("sender", args.sender), saved["kd"], saved["layers"][0]["W"].shape[0] % D) == (args.sender, kd, 0), f"{path}: maps for another pair"
        return [{"depth": m["depth"], "W": m["W"].to(dev), "b": m["b"].to(dev), "cuts": saved.get("cuts", "sender")} for m in saved["layers"]]

    sets = {f"memory {Path(f).parent.name}": load_maps(f) for f in args.maps.split(",")} if args.maps else {}
    res, n_fit, rel = {"train paragraphs": len(pool)}, 0, None
    near = [round(l * nQ / nS) for l in range(nS)]
    cand = {l: sorted({max(0, min(nQ, near[l] + o)) for o in (-2, -1, 0, 1, 2)}) for l in range(nS)}   # one of them, or (--wide) all
    if args.wide:
        level_ = lambda l, v: BOOK + int(v[4:] or 1) - 1 if v.startswith("book") else AHEAD * "wst".index(v[0]) + AHEAD + level_(l, v[1:]) if v[0] in "wst" else max(0, min(nQ, near[l] + int(v[4:] or 0) if v.startswith("near") else int(v)))
        cand = {l: sorted({level_(l, v) for v in args.wide.split(",")}) for l in range(nS)}
    if args.fit:
        depths, f64, t0 = sorted(set(sum(cand.values(), []))), dict(dtype=torch.float64), time.time()

        def pairs(text):
            """The sender's states, and the reader's own keys and values at the piece holding each sender piece's last character
            (or, with --cuts reader, at every piece)."""
            oq, os_ = [R.tok(" " + text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"] for R in (RQ, RS)]
            owner = {c: j for j, (s, e) in enumerate(os_) for c in range(s, e)}
            t = list(range(len(os_))) if args.cuts == "reader" else [owner.get(e - 1, 0) for s, e in oq]
            x = states(RQ, text, depths)
            assert len(t) == len(x[depths[0]])
            return x, [torch.cat(kv, 1)[t] for kv in own_kv(text)]

        both = {(a, b) for l in range(nS) for a in cand[l] for b in cand[l] if a == b or (args.wide and a < b)}
        XtX, Sx = {k: torch.zeros(D, D, device=dev) for k in both}, {d: torch.zeros(D, **f64) for d in depths}   # single precision: gigabytes, and fast
        XtY = {(l, d): torch.zeros(D, 2 * kd, device=dev) for l in range(nS) for d in cand[l]}
        Sy, rng = [torch.zeros(2 * kd, **f64) for _ in range(nS)], random.Random(args.seed + 1)
        fit_on = rng.sample(pool, args.fit)
        if args.fit_abstracts:
            fit_on += rng.sample(science, args.fit_abstracts)
            rng.shuffle(fit_on)
        some_, held = 0, []
        for i, e in enumerate(fit_on):
            held.append(pairs(e["text"]))
            some_ += len(held[-1][1][0])
            if some_ >= 2048 or i + 1 == len(fit_on):   # several texts at once: fewer sums over gigabytes
                X, Y = {d: torch.cat([x[d] for x, _ in held]) for d in depths}, [torch.cat([y[l] for _, y in held]) for l in range(nS)]
                held = []
                fill_ = lambda v: torch.cat([v, v.new_zeros(-len(v) % 512, v.shape[1])])
                for d, x in X.items():
                    Sx[d] += x.sum(0).cpu().double()
                for l in range(nS):
                    Sy[l] += Y[l].sum(0).cpu().double()
                X, Y = {d: fill_(x) for d, x in X.items()}, [fill_(y) for y in Y]
                for a, b in both:
                    XtX[(a, b)] += X[a].T @ X[b]
                for l in range(nS):
                    for d in cand[l]:
                        XtY[(l, d)] += X[d].T @ Y[l]
                n_fit, some_ = n_fit + some_, 0
                del X, Y
                pack.free(RS)
            if (i + 1) % 100 == 0:
                print(f"fit paragraph {i + 1}: {n_fit} positions, {time.time() - t0:.0f} s", flush=True)
        XtX, XtY = ({k: v.cpu() for k, v in x.items()} for x in (XtX, XtY))
        pack.free(RS)
        val = [({d: v.cpu().double() for d, v in x.items()}, [v.cpu().double() for v in y]) for x, y in (pairs(e["text"]) for e in watch[:12])]
        best, report = None, {}
        for r_ in [float(r) for r in args.rels.split(",")]:
            got, r2 = [], []
            for l in range(nS):
                my, tries = Sy[l] / n_fit, []
                sst = sum(((y[l] - my) ** 2).sum().item() for _, y in val)
                for d in [cand[l]] if args.wide else cand[l]:
                    ds = d if args.wide else [d]
                    mx = torch.cat([Sx[a] for a in ds]) / n_fit
                    C = torch.cat([torch.cat([XtX[(a, b)] if (a, b) in XtX else XtX[(b, a)].T for b in ds], 1) for a in ds]).double() - n_fit * torch.outer(mx, mx)
                    W = torch.linalg.solve(C + r_ * C.trace() / len(C) * torch.eye(len(C), **f64), torch.cat([XtY[(l, a)] for a in ds]).double() - n_fit * torch.outer(mx, my))
                    b = my - mx @ W
                    tries.append((1 - sum(((at_depth(x, d) @ W + b - y[l]) ** 2).sum().item() for x, y in val) / sst, d, W, b))
                r, d, W, b = max(tries, key=lambda z: z[0])
                got.append({"depth": d, "W": W.float().to(dev), "b": b.float().to(dev)})
                r2.append(r)
            report[str(r_)] = {"mean R2": sum(r2) / nS, "R2 by layer": [round(r, 3) for r in r2], "depth": [m["depth"] for m in got]}
            print(f"ridge {r_}: R2 of keys and values on watch paragraphs, mean {sum(r2) / nS:.3f}; by layer "
                  + " ".join(f"{r:.2f}" for r in r2), flush=True)
            if best is None or sum(r2) / nS > best[0]:
                best = (sum(r2) / nS, r_, got)
        _, rel, sets["memory, fit only"] = best
        del XtX, XtY, Sx, Sy, val, tries, got
        pack.free(RS)   # the fit's GPU pools would leave training too little room
        res["fit"] = {"paragraphs": args.fit, "positions": n_fit, "ridge": rel, "validation": report}
        print(f"ridge {rel}; sender depth for each reader layer: {[m['depth'] for m in sets['memory, fit only']]}", flush=True)

    def save(M, path, **extra):
        torch.save({"kd": kd, "rel": rel, "fit positions": n_fit, "sender": args.sender, "receiver": args.receiver, "cuts": args.cuts, **extra,
                    "layers": [{"depth": m["depth"], "W": m["W"].cpu(), "b": m["b"].cpu()} for m in M]}, path)
    if args.fit:
        save(sets["memory, fit only"], out / "maps.pt")

    if args.train_steps:
        start = sets["memory, fit only"] if args.fit else next(iter(sets.values()))
        if args.graft:
            new, old = (load_maps(f) for f in args.graft.split(","))
            block = lambda m, d: m["W"][D * m["depth"].index(d):][:D] if d in m["depth"] else 0
            assert all(m["depth"] == o["depth"] for m, o in zip(start, old))
            start = [{"depth": n["depth"], "W": torch.cat([block(m, d) + block(n, d) - block(o, d) for d in n["depth"]]), "b": m["b"] + n["b"] - o["b"]}
                     for m, n, o in zip(start, new, old)]
            sets["memory, grafted"] = start
        M = [{"depth": m["depth"], "W": torch.nn.Parameter(m["W"].clone()), "b": torch.nn.Parameter(m["b"].clone())} for m in start]
        params, depths = [m[k] for m in M for k in ("W", "b")], depths_of(M)
        opt = torch.optim.Adam(params, lr=args.lr)
        warm = min(50, args.train_steps)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / warm) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(st, args.train_steps) / args.train_steps))))

        def batch_loss(exs, noise=0.0):
            """The reader's answer loss (each question's first accepted answer), each text read on its own through the maps."""
            rows = [(e.get("texts") or [e["text"]], [(RS.ids(POST.format(q=q)), RS.ids(" " + g[0]) + end_of(RS)) for _, q, g in e["qs"]]) for e in exs]
            kvs = []
            for ts, _ in rows:   # several memories lie side by side
                each = [through(M, states(RQ, t, depths), noise) for t in ts]
                kvs.append(each[0] if len(each) == 1 else [tuple(torch.cat([kv[l][w] for kv in each]) for w in (0, 1)) for l in range(nS)])
            hs["rows"], hs["at"] = kvs, len(RS.demo_pre_ids)
            emb, mask, pos, starts = pack.batch(RS, [(fill(kv[0][0].shape[0]), [q + a for q, a in bl]) for kv, (_, bl) in zip(kvs, rows)],
                                                None, "card")
            h = pack.hidden(RS, emb, mask, pos)
            hs["rows"] = None
            return answer_ce(RS, h, starts, [bl for _, bl in rows])

        from transformers import DynamicCache
        def example(ids):
            """What comes before the text, read once: how many pieces, and per layer its keys (turned to their positions) and values."""
            with torch.no_grad():
                got = RS.model.model(input_ids=torch.tensor([ids], device=dev), use_cache=True).past_key_values
            return len(ids), [(l.keys, l.values) for l in got.layers]
        first, first3 = example(RS.demo_pre_ids), None
        if args.echo:   # asks.py's reader has three questions in its example
            from vote import PROMPTS
            first3 = example(RS.bos + RS.ids(PROMPTS["three"][0]))

        def lay(read, example):
            """Where the memories [(states, pieces)] lie in the reader's cache, one after another behind the example: the example, the place
            after the last, every piece's place, which places count, and the turns for the keys."""
            H, before = example
            starts = np.cumsum([H] + [n for _, n in read]).tolist()
            place = torch.cat([torch.arange(s, s + x[depths[0]].shape[0]) for (x, _), s in zip(read, starts)])
            seen_ = torch.cat([torch.ones(H, dtype=torch.bool)] + [torch.arange(x[depths[0]].shape[0]) < n for x, n in read])
            return before, starts[-1], place, seen_, RS.model.model.rotary_emb(before[0][0], place[None].to(dev))

        def behind(read, spot, part, w, noise=0.0):
            """The reader's final states over some rows of pieces, filled up to w, behind the memories."""
            before, start_, place, seen_, (cos, sin) = spot
            G = before[0][0].shape[1]
            each = [through(M, x, noise) for x, _ in read]
            cache = DynamicCache()
            for l in range(nS):
                k, v = (torch.cat([kv[l][i] for kv in each]).view(len(place), G, -1).transpose(0, 1)[None] for i in (0, 1))
                half = k.shape[-1] // 2
                k = k * cos + torch.cat((-k[..., half:], k[..., :half]), -1) * sin
                k, v = (torch.cat([a, b.to(a.dtype)], 2).expand(len(part), -1, -1, -1) for a, b in zip(before[l], (k, v)))
                cache.update(k, v, l)
            see = torch.cat([seen_.expand(w, -1), torch.ones(w, w, dtype=torch.bool).tril()], 1)
            mask = torch.zeros(len(part), 1, w, see.shape[1]).masked_fill(~see, torch.finfo(torch.float32).min).to(dev, before[0][0].dtype)
            return RS.model.model(input_ids=torch.tensor([p_ + [RS.eos] * (w - len(p_)) for p_ in part], device=dev),
                                  position_ids=torch.arange(start_, start_ + w, device=dev)[None].expand(len(part), -1), attention_mask=mask,
                                  past_key_values=cache, use_cache=True).last_hidden_state

        def echo_loss(exs, noise=0.0, scale=None, kinds=None):
            """How far the reader's bets behind the memory are from those behind the text (asks.py), at every piece of the answers and
            (times --asked) of the questions: the divergence over the likeliest pieces and the rest as one. kinds: {} to be filled with
            [sum, count] per kind of question, for its pieces and its answer's."""
            total, count = 0.0, sum(len(e["rows"]) for e in exs)
            for e in exs:
                read = [states(RQ, e["text"], depths, 128)]
                spot, asks_ = lay(read, first3), sorted(e["rows"], key=lambda r_: len(r_["ids"]))
                for c in range(0, len(asks_), args.rows):
                    part = asks_[c:c + args.rows]
                    w = max(len(r_["ids"]) for r_ in part)
                    w += -w % 32
                    at = [(i, j, r_, j - r_["cut"] + 1 >= 0) for i, r_ in enumerate(part) for j in range(2, len(r_["ids"]) - 1)]
                    share = torch.tensor([1 / (len(r_["ids"]) - r_["cut"]) if a else args.asked / (r_["cut"] - 3) for _, _, r_, a in at] + [0.0] * (-len(at) % 64), device=dev)
                    fill_ = at + at[-1:] * (-len(at) % 64)
                    top = torch.stack([r_["top"][j] for _, j, r_, _ in fill_]).long().to(dev)
                    p_ = torch.stack([r_["p"][j] for _, j, r_, _ in fill_]).float().to(dev)
                    h = behind(read, spot, [r_["ids"] for r_ in part] + [part[-1]["ids"]] * (args.rows - len(part)), w, noise)
                    q_ = RS.model.lm_head(h[[a[0] for a in fill_], [a[1] for a in fill_]]).float().log_softmax(-1).gather(1, top)
                    left, over = (1 - p_.sum(1)).clamp(min=0), (1 - q_.exp().sum(1)).clamp(min=1e-6)
                    kl = (torch.xlogy(p_, p_) - p_ * q_).sum(1) + torch.xlogy(left, left) - left * over.log()
                    loss = (kl * share).sum() / count
                    if scale is not None:
                        (scale * loss).backward()
                    if kinds is not None:
                        for (_, _, r_, a), k_ in zip(at, kl.tolist()):
                            s_ = kinds.setdefault(f"{r_['kind']} {'answers' if a else 'questions'}", [0.0, 0])
                            s_[0], s_[1] = s_[0] + k_, s_[1] + 1
                    total = total + (loss.detach() if scale is not None else loss)
                    del h, q_, kl, loss
                if args.free_every == 1:
                    pack.free(RS)
            return total

        def direct_loss(exs, noise=0.0, scale=None):
            """batch_loss without the reader's work on the text: the memory is written straight into its cache, as in memory.py, and only
            the questions run through it, one row each. The same loss and gradient for less than half the memory and time. With scale,
            it also adds up the gradient of scale * loss, --rows questions at a time. All arrays come in a few sizes, because the GPU
            keeps some memory for each new one for as long as the process lives."""
            total, count = 0.0, sum(len(e["qs"]) for e in exs)
            for e in exs:
                read = [states(RQ, t, depths, 128) for t in e.get("texts") or [e["text"]]]
                spot = lay(read, first)
                qa = [(RS.ids(POST.format(q=q)), RS.ids(" " + g[0]) + end_of(RS)) for _, q, g in e["qs"]]
                for c in range(0, len(qa), args.rows):
                    part = qa[c:c + args.rows]
                    w = max(len(q) + len(a) for q, a in part)
                    w += -w % 32
                    rows, at, want, share = zip(*[(i, len(q) - 1 + j, t, 1 / len(a)) for i, (q, a) in enumerate(part) for j, t in enumerate(a)])
                    more = -len(rows) % 16
                    rows, at, want, share = rows + (0,) * more, at + (0,) * more, want + (0,) * more, share + (0.0,) * more
                    h = behind(read, spot, [q + a for q, a in part] + [part[-1][0] + part[-1][1]] * (args.rows - len(part)), w, noise)
                    ce = F.cross_entropy(RS.model.lm_head(h[list(rows), list(at)]).float(), torch.tensor(want, device=dev), reduction="none")
                    loss = (ce * torch.tensor(share, device=dev)).sum() / count
                    if scale is not None:
                        (scale * loss).backward()
                    total = total + (loss.detach() if scale is not None else loss)
                    del h, ce, loss
                if args.free_every == 1:
                    pack.free(RS)
            return total

        mix = [int(v) for v in args.mix.split(",")] if args.mix else [0 if args.echo else args.batch]
        mix += [0] * (4 - len(mix))

        def echoes(spec):
            """[(texts, how many per step, kind)] of asks.py's files; people's answers count as certain."""
            got = []
            for path, _, k_ in (s_.partition(":") for s_ in filter(None, spec.split(","))):
                saved = torch.load(path)
                if saved["config"]["kind"] == "squad":
                    for r_ in (r_ for e in saved["items"] for r_ in e["rows"] if r_["kind"] == "own"):
                        r_["p"][r_["cut"] - 1:] = 0
                        r_["p"][r_["cut"] - 1:, 0] = 1
                        r_["top"][r_["cut"] - 1:, 0] = torch.tensor(r_["ids"][r_["cut"]:])
                got.append((saved["items"], int(k_ or 1), saved["config"]["kind"]))
            return got
        echo, echo_watch = echoes(args.echo), [e for es, _, _ in echoes(args.echo_watch) for e in es]
        assert not echo or args.micro == 1, "--echo goes one text at a time: --micro 1"

        def some(rng, e):
            """At most four of the text's own questions, two of the others', two places to go on from."""
            pick = []
            for kind, n in (("own", 4), ("foreign", 2), ("retell", 2)):
                of = [r_ for r_ in e["rows"] if r_["kind"] == kind]
                pick += rng.sample(of, min(n, len(of)))
            return {**e, "rows": pick}
        short = {}   # for pairs: an article's paragraphs of at most half the length
        for e in pool:
            if len(e["text"]) <= args.max_chars // 2:
                short.setdefault(e["title"], []).append(e)
        short = {t: es for t, es in short.items() if len(es) > 1}

        def pair(rng, arts):
            a, b = rng.sample(arts[rng.choice(sorted(arts))], 2)
            return {"texts": [a["text"], b["text"]], "qs": [q for e, n in ((a, args.per - args.per // 2), (b, args.per // 2)) for q in rng.sample(e["qs"], min(n, len(e["qs"])))]}
        if args.check_direct:
            for e in [*watch[:2], *science_watch[:2], pair(random.Random(1), short), {**watch[0], "qs": watch[0]["qs"][:1]}]:
                got = []
                for loss in (batch_loss, direct_loss):
                    t = time.time()
                    opt.zero_grad()
                    x = loss([e]) if loss is batch_loss else loss([e], scale=1.0)
                    if loss is batch_loss:
                        x.backward()
                    sync()
                    got.append((x.item(), torch.cat([p_.grad.flatten() for p_ in params]).cpu(), time.time() - t))
                    pack.free(RS)
                (a, ga, ta), (b, gb, tb) = got
                print(f"{len(e.get('text') or ''.join(e['texts']))} characters: loss {a:.6f} and {b:.6f}, gradients differ by {(ga - gb).norm() / ga.norm():.1e} of their size, "
                      f"{ta:.2f} and {tb:.2f} s", flush=True)
            return
        batch_loss = direct_loss
        wrng, near_ = random.Random(args.seed + 77), {}
        for t in sorted(watch_titles):
            es = [e for e in train_arts[t] if len(e["text"]) <= args.max_chars // 2]
            if len(es) > 1:
                near_[t] = es
        watches = {"held-out answer loss": (mix[0] + sum(k_ for _, k_, kind in echo if kind == "squad"), watch),
                   "held-out echo": (sum(k_ for _, k_, kind in echo if kind != "squad") if echo_watch else 0, echo_watch), "held-out pairs": (mix[1], [pair(wrng, near_) for _ in range(12)] if mix[1] else []),
                   "held-out drills": (mix[2], [drill(wrng, args.per) for _ in range(12)] if mix[2] else []),
                   "held-out abstracts": (mix[3], science_watch if mix[3] else [])}

        def watch_loss():
            """{kind: loss}, and over all kinds, weighted as in training."""
            got, kinds = {}, {}
            with torch.no_grad():
                for kind, (share, ws) in watches.items():
                    if share and kind == "held-out echo":
                        got[kind] = sum(echo_loss([e], kinds=kinds).item() for e in ws) / len(ws)
                    elif share:
                        got[kind] = sum(batch_loss(ws[m:m + 4]).item() * len(ws[m:m + 4]) for m in range(0, len(ws), 4)) / len(ws)
                    pack.free(RS)
            both_ = sum(watches[k][0] * v for k, v in got.items()) / sum(watches[k][0] for k in got)
            return {**got, **{k_: a / n for k_, (a, n) in kinds.items()}}, both_

        log = open(out / "log.jsonl", "a")

        def show(row):
            print(" ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items()), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        clone = lambda ms: [{"depth": m["depth"], "W": m["W"].detach().clone(), "b": m["b"].detach().clone()} for m in ms]
        copy = lambda: clone(M)

        def put(ms, into=M):
            with torch.no_grad():
                for m, g in zip(into, ms):
                    m["W"].copy_(g["W"])
                    m["b"].copy_(g["b"])
        rng, seen, went_on = random.Random(args.seed + 3 + 1000 * args.order), [], 0
        saved_ = out / "resume.pt"
        if args.resume_every and saved_.exists():
            s_ = torch.load(saved_, map_location=dev, weights_only=False)
            put(s_["maps"])
            opt.load_state_dict(s_["opt"]), sched.load_state_dict(s_["sched"]), rng.setstate(s_["rng"])
            went_on, best, good, low, mean_ = s_["step"], s_["best"], s_["good"], s_["low"], s_["mean"]
            print(f"interrupted: going on after step {went_on}", flush=True)
            del s_
        else:
            mean_ = copy() if args.average else None
            got, all_ = watch_loss()
            best = (all_, 0, copy())
            show({"step": 0, **got})
            good, low = (0, copy(), mean_ and clone(mean_)), None   # the last maps before any jump of the loss, and the lowest loss of 25 steps so far
        t1 = time.time()
        for step in range(went_on + 1, args.train_steps + 1):
            exs = [{**e, "qs": rng.sample(e["qs"], min(args.per, len(e["qs"])))} for e in rng.sample(pool, mix[0])]
            exs += [pair(rng, short) for _ in range(mix[1])] + [drill(rng, args.per) for _ in range(mix[2])]
            exs += [{"text": e["text"], "qs": quiz(rng, e["text"], 8)} for e in (rng.sample(science, mix[3]) if mix[3] else [])]
            exs += [some(rng, e) for es, k_, _ in echo for e in rng.sample(es, k_)]
            opt.zero_grad()
            total = 0.0
            for m in range(0, len(exs), args.micro):
                part = exs[m:m + args.micro]
                total += (echo_loss if "rows" in part[0] else batch_loss)(part, args.noise, len(part) / len(exs)).item() * len(part) / len(exs)
            gn = torch.nn.utils.clip_grad_norm_(params, args.clip).item() if args.clip > 0 else None
            opt.step()
            sched.step()
            seen.append(total)
            if args.average:
                part_ = 1 - min(args.average, (step + 1) / (step + 10))
                with torch.no_grad():
                    for m, a in zip(M, mean_):
                        a["W"].lerp_(m["W"], part_)
                        a["b"].lerp_(m["b"], part_)
            if step % args.free_every == 0:   # rows of many lengths: the GPU's pools grow until it runs out
                pack.free(RS)
            if step % 25 == 0 or step == args.train_steps:
                row = {"step": step, "answer loss": sum(seen) / len(seen), "s_per_step": (time.time() - t1) / (step - went_on)}
                if gn is not None:
                    row["gradient norm"] = gn
                if step % args.eval_every == 0 or step == args.train_steps:
                    if args.average:
                        own_, _ = copy(), put(mean_)
                    got, all_ = watch_loss()
                    row.update(got)
                    if all_ < best[0]:
                        best = (all_, step, copy())
                        save(best[2], out / "maps-trained.pt", **{"trained steps": step, "kept step": step})   # crash insurance
                    if args.average:
                        put(own_)
                show(row)
                mean = row["answer loss"]
                if low is None or mean < 2 * low + 0.5:
                    good, low = (step, copy(), mean_ and clone(mean_)), mean if low is None else min(low, mean)
                elif step < args.train_steps:   # one bad step can throw the maps off for good: go back, and on at half the pace
                    put(good[1])
                    if args.average:
                        put(good[2], mean_)
                    opt.state.clear()
                    sched.base_lrs = [r / 2 for r in sched.base_lrs]
                    print(f"the loss jumped: back to the maps of step {good[0]}, learning rate halved to {sched.base_lrs[0]:.1e}", flush=True)
                seen = []
                pack.free(RS)
                if args.resume_every and (step % args.resume_every == 0 or step == args.train_steps):
                    torch.save({"step": step, "maps": copy(), "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.getstate(), "best": best, "good": good, "low": low, "mean": mean_},
                               saved_.with_suffix(".new"))
                    saved_.with_suffix(".new").replace(saved_)
        print(f"kept the maps of step {best[1]} (held-out answer loss {best[0]:.3f})", flush=True)
        res["kept step"] = best[1]
        sets["memory, trained"] = best[2]
        save(best[2], out / "maps-trained.pt", **{"trained steps": args.train_steps, "kept step": best[1]})
        del opt, M, params

    # the routes
    names = []
    for r in filter(None, args.routes.split(",")):   # --routes "": no scoring
        names += list(sets) if r == "memory" else [list(sets)[-1].replace("memory", r, 1)] if r in ("other", "sibling") else [r]
    foreign = {i: next(j for j in [*range(i + 1, len(test)), *range(i)] if test[j]["title"] != test[i]["title"]) for i in range(len(test))}
    srng = random.Random(args.seed + 8)
    if any("sibling" in name for name in names):
        near_by = (lambda e: dev_arts[e["title"]]) if args.test_on == "squad" else (lambda e: [q for q in kept if q["id"] == e["id"]])
        sibling = [srng.choice([q for q in near_by(e) if q["text"] != e["text"]] or [e]) for e in test]
        assert args.test_on != "squad" or all(q["text"] != e["text"] for q, e in zip(sibling, test)), "an article with one paragraph"
    sink, notes, t0 = open(out / "answers.jsonl", "w"), {}, time.time()
    for name in names:
        got, took = [], []
        for i, e in enumerate(test):
            qs = [q for _, q, _ in e["qs"]]
            if name.startswith(("memory", "other", "sibling")):
                M = sets[re.sub("^(other|sibling)", "memory", name)]
                src = e if name.startswith("memory") else test[foreign[i]] if name.startswith("other") else sibling[i]
                need = depths_of(M)
                kv, before = timed(lambda: through(M, states(RQ, src["text"], need, cuts=M[0].get("cuts", args.cuts))))
                said, t_in = ask(RS, None, kv, qs)
            elif name == "note":
                if i not in notes:
                    notes[i] = timed(write_note, e["text"])
                before = notes[i][1]
                said, t_in = ask(RS, notes[i][0], None, qs)
            else:
                before = 0.0
                said, t_in = ask(RQ if name == "text sender" else RS, NOTHING if name == "none" else e["text"], None, qs)
            took.append(before + t_in)
            for (qid, _, gold), s in zip(e["qs"], said):
                right, f1, em = grade(s, gold) if args.test_on == "squad" else grade(digits(s), [digits(g) for g in gold])
                got.append((right, f1, em))
                sink.write(json.dumps({"route": name, "id": qid, "title": e["title"], "said": s, "right": right,
                                       "f1": round(f1, 3), "em": em}) + "\n")
            if (i + 1) % 32 == 0:
                pack.free(RS)
        sink.flush()
        n = len(got)
        res[name] = {"right": sum(g[0] for g in got) / n, "f1": sum(g[1] for g in got) / n, "em": sum(g[2] for g in got) / n,
                     "questions": n, "handoff ms, median": statistics.median(took)}
        print(f"  {name}: right {res[name]['right']:.3f}, F1 {res[name]['f1']:.3f}, exact {res[name]['em']:.3f}; "
              f"handoff {res[name]['handoff ms, median']:.0f} ms  ({time.time() - t0:.0f} s)", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))
    if notes:
        kept = {i: [norm(g[0]) in norm(note) for _, _, g in test[i]["qs"]] for i, (note, _) in notes.items()}
        res["notes keep answers"] = sum(map(sum, kept.values())) / sum(map(len, kept.values()))
        with open(out / "notes.jsonl", "w") as f:
            for i, (note, t) in notes.items():
                f.write(json.dumps({"title": test[i]["title"], "first question": test[i]["qs"][0][0], "note": note, "ms": round(t),
                                    "answers kept": sum(kept[i]) / len(kept[i])}) + "\n")
    res["done"] = True
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
