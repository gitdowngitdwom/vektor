"""A conversation: one asks until it knows, the other looks up and answers, and only a few bytes pass between them.

Until now a question took one step or two, and what was found went back as text or as places of a memory. MuSiQue's questions (https://arxiv.org/abs/2108.00573, CC BY 4.0) take two to four: "Who is the father of Wenceslaus
II of the city where John Jonston died?" The asker (Qwen) has the question and not a single text. The knower (SmolLM2) has a library of passages and never learns the question. In every turn the asker says what it needs next,
the knower looks for a passage and answers from it in a few words, and the asker takes that in, until it believes that it knows. What can be said in a turn:

  a sentence        the next question in plain English ("At what location did John Jonston die?"), written piece by piece
  words             the words of the question, and of the answers so far, that its state points at: one look, nothing has to be written
  names and signs   only the names among them, and for all the rest signs that nobody can read
  signs alone       nothing that is a word

All four learn from the same chains. The asker practises to write the sentences, to point, to notice that it is done, and to think where the passage that it needs should stand, with one small addition to its attention
(writer.py). The knower practises to give its passages a place, to look for one with each kind of message, and to answer from it; first with the words and sentences alone. Then it learns to feel the signs, as in reply.py: a
straight map, in closed form, from the asker's state to what the sentence would change in the knower's own state where a message ends, and in what it looks for; and from there on all four practise together. A ready-made
search model gives the passages their first places, in practice only: in the conversation there are the two models and a count of words.

    python3 -I converse.py --out runs/converse --gather     # the chains, and the first places of all practice passages (ten minutes)
    python3 -I converse.py --out runs/converse --ask        # the asker practises
    python3 -I converse.py --out runs/converse --think      # what it has in mind in every practice turn (minutes)
    python3 -I converse.py --out runs/converse --know --ways "a sentence;words"   # the knower practises
    python3 -I converse.py --out runs/converse --know --go-on                     # and once more, with the signs
    python3 -I converse.py --out runs/converse --keep       # where it has its passages
    python3 -I converse.py --out runs/converse --converse   # 600 questions that nobody has seen, a conversation about each, in every way
    python3 -I converse.py --out runs/converse --converse --folder   # the same when the knower has only a folder of some 20 passages, and one model that reads all of it
"""
import argparse, json, math, random, re, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reply import LONGEST, NOTHING, Answerer, Signs, straight
from want import DEPTHS, VOCABULARIES

SENTENCE, WORDS, NAMES, BARE = WAYS = ("a sentence", "words", "names and signs", "signs alone")
DONE, POINT, WORD = "done", 128, re.compile(r"[^\W_]+")
ASKING = {"who", "whom", "whose", "when", "where", "what", "which", "why", "how"}
plain = lambda t: [w.lower() for w in WORD.findall(t)]


def gather(args, out):
    """The chains, turn by turn: what has to be asked, which passage has the answer, which of the words in front of the asker belong to that question (words), and which of them are rare and stand in the passage (names)."""
    import torch
    from names import embedder
    key, rng, sides = lambda p: f"{p['title']}: {p['paragraph_text']}", random.Random(0), {}
    for part in ("train", "dev"):
        rows = [json.loads(x) for x in open(f"data/musique/musique_ans_v1.0_{part}.jsonl")]
        rows = rows[::len(rows) // args.few] if args.few else rows
        texts = list(dict.fromkeys(key(p) for r in rows for p in r["paragraphs"]))
        sides[part] = rows, texts, {t: i for i, t in enumerate(texts)}
    many, often = len(sides["train"][1]), Counter(w for t in sides["train"][1] for w in set(plain(t)))

    def chain(r, at):
        known, turns, q = [], [], r["question"]
        for d in r["question_decomposition"]:
            ask, p = d["question"], r["paragraphs"][d["paragraph_support_idx"]]
            for j, a in enumerate(known, 1):
                ask = ask.replace(f"#{j}", a)
            ask = re.sub(r"\s*>>\s*", ": ", ask).strip()   # ("Georges Doriot >> educated at")
            here, there = set(plain(" ".join([q, *known]))), set(plain(key(p)))
            words = [w for w in dict.fromkeys(plain(ask)) if w in here and (often[w] < 0.1 * many or w in ASKING)]
            turns.append({"known": known[:], "ask": ask, "text": at[key(p)], "a": d["answer"].strip(), "words": words, "names": [w for w in words if w in there and often[w] < 0.01 * many],
                          "wrong": [at[key(o)] for o in r["paragraphs"] if not o["is_supporting"]]})
            known.append(d["answer"].strip(" ."))
        return {"q": q, "gold": [r["answer"], *r["answer_aliases"]], "turns": turns, "known": known}

    def some(part, many):
        """As many chains of two turns as of three and of four."""
        rows, _, at = sides[part]
        return [chain(r, at) for n in (2, 3, 4) for r in rng.sample([r for r in rows if len(r["question_decomposition"]) == n], many // 3)]
    watched, test = some("train", args.watch), some("dev", args.test)
    near, (rows, texts, at) = {t["text"] for c in watched for t in c["turns"]}, sides["train"]
    practice = [c for c in (chain(r, at) for r in rows) if not near & {t["text"] for t in c["turns"]}]
    torch.save({"texts": texts, "library": sides["dev"][1], "practice": practice, "watched": watched, "test": test}, out / "chains.pt")
    seen, asked = {texts[t["text"]] for c in practice for t in c["turns"]}, {t["ask"].lower() for c in practice for t in c["turns"]}
    turns = [t for c in test for t in c["turns"]]
    print(f"{len(practice)} chains to learn from ({sum(len(c['turns']) for c in practice)} turns, {len(texts):,} passages), {len(watched)} watched, {len(test)} of the test ({len(sides['dev'][1]):,} passages); of the {len(turns)} turns of the test "
          f"{np.mean([sides['dev'][1][t['text']] in seen for t in turns]):.1%} need a passage that practice needed, too, and {np.mean([t['ask'].lower() in asked for t in turns]):.1%} ask the same; for example {json.dumps(practice[7]['turns'], ensure_ascii=False)[:900]}", flush=True)
    dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    torch.save(embedder("bge", dev)(texts).half(), out / "first.pt")
    print("done", flush=True)


class Asker:
    """The one with the question: a small addition to its attention, and what reads its state at the end: where it points, whether it is done, and where the passage that it needs should stand."""

    def __init__(self, args, state=None):
        import torch
        import writer
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
        self.tok, self.model = AutoTokenizer.from_pretrained(VOCABULARIES["Q"]), AutoModelForCausalLM.from_pretrained(VOCABULARIES["Q"], dtype=torch.float32 if args.cpu else torch.bfloat16).to(self.dev).eval()
        self.learned, self.size, self.eos, g = writer.add(self.model, args.rank, self.dev, state and state["lora"]), self.model.config.hidden_size, self.tok.eos_token_id, torch.Generator().manual_seed(0)
        draw = lambda *s: torch.randn(*s, generator=g) / math.sqrt(self.size)
        x = state["heads"] if state else {"from": draw(2, self.size, POINT), "to": draw(2, self.size, POINT), "each": torch.zeros(2, self.size), "often": torch.full((2,), -1.0), "done": torch.zeros(self.size), "seldom": torch.zeros(1),
                                          "map": draw(self.size, 384), "loud": torch.tensor(math.log(30.0))}
        self.x = {k: v.to(self.dev).requires_grad_() for k, v in x.items()}

    def context(self, q, known):
        """What it has in front of it: the text, its pieces, for every piece the word that it belongs to (-1: none), and from where to where every word goes."""
        t = f"Question: {q}\nKnown: {'; '.join(known) or 'nothing yet'}\nNext:"
        enc, first = self.tok(t, add_special_tokens=False, return_offsets_mapping=True), len("Question: ")
        behind = first + len(q)
        words = [m.span() for m in WORD.finditer(t) if first <= m.start() < behind or known and behind + len("\nKnown: ") <= m.start() < len(t) - len("\nNext:")]
        return t, enc["input_ids"], [next((w for w, (u, v) in enumerate(words) if a < v and b > u), -1) for a, b in enc["offset_mapping"]], words

    @staticmethod
    def pointed(t, words, on):
        """The words that it points at, in their order; neighbours as they stand there."""
        out, last = "", -9
        for w, (u, v) in enumerate(words):
            if on[w]:
                between = t[words[last][1]:u] if last == w - 1 else " "
                out, last = out + (between if len(between) <= 2 else " ") * bool(out) + t[u:v], w
        return out

    def states(self, rows, deep=False):
        import torch
        w = max(map(len, rows))
        w += -w % 32
        got = self.model.model(input_ids=torch.tensor([x + [self.eos] * (w - len(x)) for x in rows], device=self.dev), use_cache=False, output_hidden_states=deep)
        return (got.last_hidden_state, [got.hidden_states[d] for d in DEPTHS]) if deep else got.last_hidden_state

    def reads(self, h, end):
        """From the states of all pieces, and where the context ends: the state there, how strongly it points at every piece [names and words, rows, pieces], whether it is done, and where the passage should stand."""
        import torch
        h = torch.nn.functional.layer_norm(h.float(), (self.size,))
        m = h[torch.arange(len(h), device=self.dev), end]
        s = ((h[None] @ self.x["to"][:, None]) * (m @ self.x["from"])[:, :, None]).sum(-1) / math.sqrt(POINT) + (h @ self.x["each"].T).permute(2, 0, 1) + self.x["often"][:, None, None]
        return m, s, m @ self.x["done"] + self.x["seldom"], torch.nn.functional.normalize(m @ self.x["map"], dim=1)

    def looks(self, some):
        """some: [(question, what is known)]. One look each: what it has in mind, the names and the words that it points at, how sure it is that it is done, and the place of the passage."""
        import torch
        out, front = [None] * len(some), [self.context(*x) for x in some]
        order = sorted(range(len(some)), key=lambda i: len(front[i][1]))
        with torch.no_grad():
            for c in range(0, len(order), 32):
                part = order[c:c + 32]
                (h, deep), end = self.states([front[i][1] for i in part], True), torch.tensor([len(front[i][1]) - 1 for i in part], device=self.dev)
                m, s, done, place = self.reads(h, end)
                m = torch.cat([*(x[torch.arange(len(part), device=self.dev), end].float() for x in deep), m], 1).half().cpu()   # what it has in mind: its state at the end, at some depths and at last
                s, done, place = s.cpu().numpy(), done.sigmoid().tolist(), place.cpu()
                for r, i in enumerate(part):
                    t, _, of, words = front[i]
                    at = np.flatnonzero(np.array(of) >= 0)
                    on = [np.bincount(np.array(of)[at], s[k, r, at], len(words)) > 0 for k in (0, 1)]   # a word: all of its pieces together
                    out[i] = {"mind": m[r].clone(), "names": self.pointed(t, words, on[0]), "words": self.pointed(t, words, on[0] | on[1]), "done": done[r], "place": place[r].clone()}
                if c % 640 == 0 and self.dev.type == "mps":
                    torch.mps.empty_cache()
        return out

    def writes(self, some, most=40):
        """The next question in plain English, and in how many pieces it was written."""
        import torch
        out, front = [None] * len(some), [self.context(*x)[1] for x in some]
        order = sorted(range(len(some)), key=lambda i: len(front[i]))
        for c in range(0, len(order), 16):
            part = order[c:c + 16]
            w = max(len(front[i]) for i in part)
            w += -w % 32
            ids = torch.tensor([[self.eos] * (w - len(front[i])) + front[i] for i in part], device=self.dev)
            on = torch.tensor([[0] * (w - len(front[i])) + [1] * len(front[i]) for i in part], device=self.dev)
            with torch.no_grad():
                got = self.model.generate(input_ids=ids, attention_mask=on, max_new_tokens=most, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=self.eos, eos_token_id=self.eos)[:, w:]
            for x, i in zip(got.tolist(), part):
                n = x.index(self.eos) if self.eos in x else len(x)
                out[i] = self.tok.decode(x[:n]).split("\n")[0].strip(), n
        return out


def ask(args, out):
    """The asker practises: in every turn of every chain the sentence, the pointing, whether it is done, and the place of the passage among all others."""
    import torch
    import torch.nn.functional as F
    z, there, rng = torch.load(out / "chains.pt"), torch.load(out / "first.pt"), random.Random(0)
    A, t0 = Asker(args), time.time()
    A.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    T, enc, dev = there.float().to(A.dev), lambda t: A.tok(t, add_special_tokens=False)["input_ids"], A.dev
    turns = lambda chains: [{"q": c["q"], **t} for c in chains for t in [*c["turns"], {"known": c["known"], "ask": DONE, "text": -1, "words": [], "names": []}]]
    rest, watch = turns(z["practice"]), turns(z["watched"])
    opt = torch.optim.AdamW([{"params": list(A.learned.values()), "lr": args.lr}, {"params": [v for k, v in A.x.items() if k != "loud"], "lr": 3 * args.lr}, {"params": [A.x["loud"]], "lr": 3e-3, "weight_decay": 0.0}], weight_decay=0.01)
    steps = args.steps or args.rounds * len(rest) // args.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))

    def losses(part):
        front, goal = [A.context(x["q"], x["known"]) for x in part], [enc(f" {x['ask']}") + enc("\n") + [A.eos] for x in part]
        h = A.states([f[1] + g[:-1] for f, g in zip(front, goal)])
        at = [(r, len(f[1]) - 1 + j, t) for r, (f, g) in enumerate(zip(front, goal)) for j, t in enumerate(g)]
        i, j, t = (torch.tensor(v, device=dev) for v in zip(*at, *[(0, 0, -100)] * (-len(at) % 64)))   # (few sizes: these tables have 150,000 columns, and the card keeps one of every size; -100 does not count)
        _, s, done, place = A.reads(h, torch.tensor([len(f[1]) - 1 for f in front], device=dev))
        now = [r for r, x in enumerate(part) if x["ask"] != DONE]
        spots = [(r, p, f[3][w]) for r, f in enumerate(front) if part[r]["ask"] != DONE for p, w in enumerate(f[2]) if w >= 0]
        r, p = (torch.tensor([x[k] for x in spots], device=dev) for k in (0, 1))
        want = torch.tensor([[float(front[a][0][u:v].lower() in part[a][k]) for a, _, (u, v) in spots] for k in ("names", "words")], device=dev)
        near, gold = A.x["loud"].exp() * place[now] @ T.T, torch.tensor([part[a]["text"] for a in now], device=dev)
        return {"sentence": F.cross_entropy(A.model.lm_head(h[i, j]).float(), t), "pointing": F.binary_cross_entropy_with_logits(s[:, r, p], want), "done": F.binary_cross_entropy_with_logits(done, torch.tensor([float(x["ask"] == DONE) for x in part], device=dev)),
                "place": F.cross_entropy(near, gold)}

    def look():
        A.model.eval()
        got, hit = A.looks([(x["q"], x["known"]) for x in watch]), []
        now = [i for i, x in enumerate(watch) if x["ask"] != DONE]
        with torch.no_grad():
            for c in range(0, len(now), 64):
                hit += ((torch.stack([got[i]["place"] for i in now[c:c + 64]]).to(dev) @ T.T).argmax(1).cpu() == torch.tensor([watch[i]["text"] for i in now[c:c + 64]])).tolist()
        right = {k: float(np.mean([set(plain(got[i][k])) == set(watch[i][k]) for i in now])) for k in ("names", "words")}
        return {"done or not": float(np.mean([(g["done"] > 0.5) == (x["ask"] == DONE) for g, x in zip(got, watch)])), **{f"exactly the right {k}": v for k, v in right.items()}, f"the right passage first of {len(T):,}": float(np.mean(hit))}
    print(f"{len(rest)} turns to learn from, {steps} steps of {args.batch}; {len(watch)} watched", flush=True)
    mean, pile, log = {}, [], []
    for step in range(1, steps + 1):
        opt.zero_grad()
        A.model.train()   # (there is no dropout in it; only so the steps are not kept)
        for _ in range(2):
            if len(pile) < args.batch // 2:   # contexts of similar length together, in chance order
                pile = sorted(rng.sample(range(len(rest)), len(rest)), key=lambda i: (len(rest[i]["q"]) + sum(map(len, rest[i]["known"])) + len(rest[i]["ask"])) // 32)
                n = args.batch // 2
                pile = [i for c in rng.sample(range(0, len(pile) - n + 1, n), len(pile) // n) for i in pile[c:c + n]]
            part, pile = [rest[i] for i in pile[:args.batch // 2]], pile[args.batch // 2:]
            if all(x["ask"] == DONE for x in part):
                continue
            loss = losses(part)
            (sum(loss.values()) / 2).backward()
            for k, v in loss.items():
                mean[k] = v.item() if k not in mean else 0.99 * mean[k] + 0.01 * v.item()
        torch.nn.utils.clip_grad_norm_([*A.learned.values(), *A.x.values()], 1.0)
        opt.step()
        sched.step()
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % 50 == 0:
            print(f"step {step} of {steps}: " + ", ".join(f"{k} {v:.3f}" for k, v in mean.items()) + f"; {(time.time() - t0) / step:.2f} s per step", flush=True)
        if step % args.look == 0 or step == steps:
            told = look()
            log.append({"step": step, "loss": dict(mean), "watched": told})
            print(f"  after {step} steps: " + ", ".join(f"{k} {v:.1%}" for k, v in told.items()), flush=True)
            torch.save({"lora": {k: v.detach().cpu() for k, v in A.learned.items()}, "heads": {k: v.detach().cpu() for k, v in A.x.items()}}, out / "asker.pt")
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def think(args, out):
    """What the asker has in mind in every practice turn, and what it points at then."""
    import torch
    z, A, t0 = torch.load(out / "chains.pt"), Asker(args, torch.load(out / "asker.pt")), time.time()
    got = {}
    for side in ("practice", "watched"):
        some = [(c["q"], t["known"]) for c in z[side] for t in c["turns"]][:args.few or None]
        looks = A.looks(some)
        got[side] = {"mind": torch.stack([x["mind"] for x in looks]), "names": [x["names"] for x in looks], "words": [x["words"] for x in looks]}
        print(f"{side}: {len(some)} turns, {(time.time() - t0) / 60:.1f} minutes; for example {got[side]['names'][:4]} and {got[side]['words'][:4]}", flush=True)
    torch.save(got, out / "thoughts.pt")
    print("done", flush=True)


class Knower(Answerer):
    """The one with the library: a small addition to its attention, and where its state at the end of a passage, or of a message, stands among all others. Signs it feels: they are added to its state where a message ends, in
    front of a few layers, and to what it looks for."""

    def __init__(self, args, state=None):
        import torch
        import writer
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.dev = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
        self.tok, self.model = AutoTokenizer.from_pretrained(VOCABULARIES["S"]), AutoModelForCausalLM.from_pretrained(VOCABULARIES["S"], dtype=torch.float32 if args.cpu else torch.bfloat16).to(self.dev).eval()
        self.learned, self.emb, self.eos = writer.add(self.model, args.rank, self.dev, state and state["lora"]), self.model.model.embed_tokens.weight, self.tok.eos_token_id
        self.enc, self.size, self.parts, self.ways, self.into = lambda t: self.tok(t, add_special_tokens=False)["input_ids"], self.model.config.hidden_size, args.parts, args.ways.split(";"), [int(l) for l in args.into.split(",")]
        g = torch.Generator().manual_seed(1)
        draw = lambda *s: torch.randn(*s, generator=g) / math.sqrt(self.size)
        put = lambda some: {k: v.to(self.dev).requires_grad_() for k, v in some.items()}
        self.x = put(state["heads"] if state else {"there": draw(self.size, 384), "asked": draw(self.size, 384), "loud": torch.tensor(math.log(30.0))})
        self.signs, self.felt = Signs(None, self.dev, state["signs"], parts=args.parts) if state and state["signs"] else None, put(state["felt"] if state else {})
        self.ears, self.put, self.kept = {}, [], {}
        self.about, self.answer, self.where = (self.enc(t) for t in ("\nThis text is about:", "\nAnswer:", "\nWhere:"))
        for l in self.into:
            self.model.model.layers[l].register_forward_pre_hook(self.feels(l), with_kwargs=True)

    def feels(self, l):
        """In front of layer l: what the signs say is added where a message with signs ends, once, before the answer begins. self.put: [(rows, where the message ends, the numbers of the signs, the way of asking)]"""
        def f(module, a, kw):
            h = self.kept[l] = a[0]
            if h.shape[1] == 1 or not self.put:
                return None
            for rows, spots, z, way in self.put:
                h = h.index_put((rows, spots), h[rows, spots] + (z @ self.felt[f"{way} {l}"] + self.felt[f"{way} {l} always"]).to(h.dtype))
            return (h, *a[1:]), kw
        return f

    def heard(self, some, drop=0.0):
        import torch
        return self.signs(torch.stack([x["mind"] for x in some]).float().to(self.dev), drop)

    def felt_by(self, some, spot):
        import torch
        out = []
        for way in (NAMES, BARE):
            those = [(r, x) for r, w, x in some if w == way]
            if those and self.signs:
                out.append((torch.tensor([r for r, _ in those], device=self.dev), torch.full((len(those),), spot, device=self.dev), self.heard([x for _, x in those])[0], way))
        return out

    def message(self, way, x):
        cut = lambda t: self.tok.decode(self.enc(t)[:64])
        return self.enc("\nAsked:" + {SENTENCE: lambda: f" {cut(x['ask'])}", WORDS: lambda: f" {cut(x['words'])}", NAMES: lambda: f" {cut(x['names'])}", BARE: lambda: ""}[way]())

    def said(self, way, x, side):
        return self.message(way, x) + self.answer

    def stands(self, h, which):
        import torch
        return torch.nn.functional.normalize(torch.nn.functional.layer_norm(h.float(), (self.size,)) @ self.x[which], dim=1)

    def packed(self, part, drop=0.0):
        """part: [(turn, the passage that is shown, the answer)]. In a row stands the passage; behind it, and none of them sees another, the question what it is about (the state at its end is the passage's place) and every
        message with the answer; and then every message once more, which does not see the passage (the state at its end is what the knower looks for). Returns the logarithms of the shares wherever a piece of an answer is
        due, those pieces, (row, way) of each, the places of the passages, those that are looked for [rows * ways], and how far the asker's numbers are from its signs."""
        import torch
        rows, block, place, at, goal, there, asked = [], [], [], [], [], [], []
        for r, (x, text, answer) in enumerate(part):
            ids, g = self.cut(text), self.enc(f" {answer}") + [self.eos]
            n, b = len(ids), [0] * len(ids)
            p = list(range(n))

            def put(new, first, which):
                nonlocal ids, b, p
                ids, b, p = ids + new, b + [which] * len(new), p + list(range(first, first + len(new)))
            put(self.about, n, 1)
            there.append((r, len(ids) - 1))
            for k, way in enumerate(self.ways):
                a = self.said(way, x, "")
                at += [(r, len(ids) + len(a) - 1 + j, k) for j in range(len(g))]
                goal += g
                put(a + g[:-1], n, 2 + k)
            for k, way in enumerate(self.ways):
                put(self.message(way, x) + self.where, 0, 100 + k)
                asked.append((r, len(ids) - 1))
            rows, block, place = rows + [ids], block + [b], place + [p]
        w = max(map(len, rows))
        w += -w % 64
        fill = lambda some, v: torch.tensor([x + [v] * (w - len(x)) for x in some], device=self.dev)
        ids, b, p = fill(rows, self.eos), fill(block, -9), fill(place, 0)
        on = torch.ones(w, w, dtype=torch.bool, device=self.dev).tril() & (((b[:, None] == 0) & (b[:, :, None] < 100)) | (b[:, None] == b[:, :, None]))
        begins, felt, far = {(r, k): j for r, j, k in reversed(at)}, [w for w in self.ways if w in (NAMES, BARE) and self.signs], 0.0
        self.begins = [[begins[r, k] for k in range(len(self.ways))] for r in range(len(part))]   # where every message ends and the answer is due
        if felt:
            z, far = self.heard([x for x, *_ in part], drop)
        every = torch.arange(len(part), device=self.dev)
        self.put = [(every, torch.tensor([begins[r, self.ways.index(way)] for r in range(len(part))], device=self.dev), z, way) for way in felt]   # (it stays there until the way back is done)
        h = self.model.model(inputs_embeds=self.emb[ids], attention_mask=on[:, None], position_ids=p, use_cache=False).last_hidden_state
        i, j, k = (torch.tensor(v, device=self.dev) for v in zip(*at))
        spot = lambda some: h[tuple(torch.tensor(v, device=self.dev) for v in zip(*some))]
        look = self.stands(spot(asked), "asked").view(len(part), len(self.ways), -1)
        self.plain = look
        look = torch.stack([self.with_signs(look[:, n], z, way) if way in felt else look[:, n] for n, way in enumerate(self.ways)], 1)
        return self.model.lm_head(h[i, j]).float().log_softmax(-1), torch.tensor(goal, device=self.dev), i, k, self.stands(spot(there), "there"), look.flatten(0, 1), far

    def with_signs(self, look, z, way):
        """What the knower looks for, with what the signs add to it."""
        import torch
        return torch.nn.functional.normalize(look + z @ self.felt[f"{way} where"] + self.felt[f"{way} where always"], dim=1)

    def warm(self, rest, texts, many=2000):
        """The signs begin with what a straight map can say (closed form): from the asker's state to what the sentence changes in the knower's state where a message ends, and in what it looks for; once for messages that have the
        names, once for those that have nothing."""
        import torch
        some, ways, told = random.Random(1).sample(rest, min(many, len(rest))), self.ways, {}
        self.ways = [SENTENCE, NAMES, BARE]
        with torch.no_grad():
            for c in range(0, len(some), 4):
                part = some[c:c + 4]
                self.packed([(x, texts[x["text"]], x["a"]) for x in part])
                for k, way in ((1, NAMES), (2, BARE)):
                    for l in self.into:
                        h = self.kept[l][torch.arange(len(part), device=self.dev)[:, None], torch.tensor(self.begins, device=self.dev)].float()
                        told.setdefault(f"{way} {l}", []).append((h[:, 0] - h[:, k]).cpu())
                    told.setdefault(f"{way} where", []).append((self.plain[:, 0] - self.plain[:, k]).cpu())
                if c % 400 == 0 and self.dev.type == "mps":
                    torch.mps.empty_cache()
        self.ways = ways
        begin, felt, note = straight(torch.stack([x["mind"] for x in some]).float(), {k: torch.cat(v) for k, v in told.items()}, self.parts)
        minds = torch.stack([x["mind"] for x in random.Random(2).sample(rest, min(12000, len(rest)))]).float()
        self.signs, self.felt = Signs(minds, self.dev, begin, parts=self.parts), {k: v.to(self.dev).requires_grad_() for k, v in felt.items()}
        print(f"closed form, from {len(some)} turns, what a sentence changes in front of the layers {self.into} and in what is looked for: {note}", flush=True)
        return minds

    def last(self, some, which):
        """Where the last states of some rows of pieces stand."""
        import torch
        w = max(map(len, some))
        w += -w % 32
        ids = torch.tensor([x + [self.eos] * (w - len(x)) for x in some], device=self.dev)
        self.put = []
        h = self.model.model(inputs_embeds=self.emb[ids], use_cache=False).last_hidden_state
        return self.stands(h[torch.arange(len(some), device=self.dev), torch.tensor([len(x) - 1 for x in some], device=self.dev)], which)

    def places(self, texts):
        import torch
        ids, out, t0 = [self.cut(t) + self.about for t in texts], torch.zeros(len(texts), 384), time.time()
        order = sorted(range(len(texts)), key=lambda i: len(ids[i]))
        with torch.no_grad():
            for c in range(0, len(order), 16):
                part = order[c:c + 16]
                out[part] = self.last([ids[i] for i in part], "there").cpu()
                if c % 1600 == 0:
                    print(f"  {c + len(part)} of {len(texts)} passages, {(time.time() - t0) / 60:.1f} minutes", flush=True)
                    if self.dev.type == "mps":
                        torch.mps.empty_cache()
        return out

    def looks_for(self, way, some):
        """Where the passages stand that these messages ask for."""
        import torch
        out = []
        with torch.no_grad():
            for c in range(0, len(some), 32):
                part = some[c:c + 32]
                look = self.last([self.message(way, x) + self.where for x in part], "asked")
                out.append((self.with_signs(look, self.heard(part)[0], way) if way in (NAMES, BARE) else look).cpu())
        return torch.cat(out)


def those(z, thoughts, side, few=0):
    """The turns of one side, with what the asker has in mind and points at."""
    some = [t for c in z[side] for t in c["turns"]][:few or None]
    return [{**t, "mind": m, "names": n, "words": w} for t, m, n, w in zip(some, *(thoughts[side][k] for k in ("mind", "names", "words")))]


def know(args, out):
    """The knower practises: where its passages stand, what every message looks for among all of them, and the answers."""
    import torch
    import torch.nn.functional as F
    z, thoughts, rng = torch.load(out / "chains.pt"), torch.load(out / "thoughts.pt"), random.Random(0)
    rest, watch, texts = those(z, thoughts, "practice", args.few), those(z, thoughts, "watched", args.watched), z["texts"]
    before = torch.load(out / "knower.pt") if args.go_on else None
    K, t0 = Knower(args, before), time.time()
    K.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    dev, many, none = K.dev, len(K.ways), K.enc(f" {NOTHING}")[0]
    T, f = F.normalize(torch.load(out / "first.pt").float(), dim=1).to(dev), out / "asked.pt"   # where the search model has every passage; that is where the two meet
    if not f.exists():   # and where it looks when it is asked in English
        from names import embedder
        embed = embedder("bge", torch.device("cpu"))
        torch.save({side: embed([t["ask"] for c in z[side] for t in c["turns"]], True).half() for side in ("practice", "watched")}, f)
    theirs = F.normalize(torch.load(f)["practice"].float(), dim=1).to(dev)[:len(rest)]
    minds = K.warm(rest, texts).to(dev) if before else None
    groups = [{"params": list(K.learned.values()), "lr": args.lr}, {"params": [K.x["there"], K.x["asked"], *K.felt.values()], "lr": 3 * args.lr}, {"params": [K.signs.turn] if before else [], "lr": 1e-3, "weight_decay": 0.0}, {"params": [K.x["loud"]], "lr": 3e-3, "weight_decay": 0.0}]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = args.steps or args.rounds * len(rest) // args.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    if before:
        K.signs.drawn(minds, 25)

    def look():
        """Watched turns with the right passage in front of the knower: how often every piece of the answer is the likeliest one, how often it would rather say "nothing", there and behind a wrong one; how often a message
        looks for the right passage first, among all where the search model has them; and how many passages have their own place, by that measure."""
        K.model.eval()
        right, silent, hit, own = np.zeros((len(watch), many)), np.zeros((2, len(watch), many)), np.zeros((len(watch), many)), []
        order = sorted(range(len(watch)), key=lambda i: len(texts[watch[i]["text"]]))
        with torch.no_grad():
            for turn in (0, 1):
                for c in range(0, len(order), 4):
                    part = order[c:c + 4]
                    shown = [watch[j]["wrong"][0] if turn else watch[j]["text"] for j in part]
                    s, goal, i, k, there, asked, _ = K.packed([(watch[j], texts[t], watch[j]["a"]) for j, t in zip(part, shown)])
                    begins = torch.ones(len(i), dtype=torch.bool, device=dev)
                    begins[1:] = (i[1:] != i[:-1]) | (k[1:] != k[:-1])
                    silent[turn, part] = s[begins, none].exp().view(len(part), many).cpu().numpy() > 0.5
                    if not turn:
                        right[part] = torch.zeros(len(part), many, device=dev).index_put_((i, k), (s.argmax(1) != goal).float(), accumulate=True).cpu().numpy() == 0
                        hit[part] = ((asked @ T.T).argmax(1) == torch.tensor(shown, device=dev).repeat_interleave(many)).view(len(part), many).cpu().numpy()
                        own += ((there @ T.T).argmax(1) == torch.tensor(shown, device=dev)).tolist()
        K.own = float(np.mean(own))
        return {w: {"finds": float(hit[:, k].mean()), "word for word": float(right[:, k].mean()), "nothing, behind the right text": float(silent[0, :, k].mean()), "behind a wrong one": float(silent[1, :, k].mean())} for k, w in enumerate(K.ways)}
    tell = lambda told: f"{K.own:.1%} of its passages in their own place; " + "; ".join(f"{w}: finds {v['finds']:.1%}, word for word {v['word for word']:.1%} (nothing: {v['nothing, behind the right text']:.0%}, {v['behind a wrong one']:.0%})" for w, v in told.items())
    print(f"{len(rest)} turns to learn from, {steps} steps of {args.batch}; {len(watch)} watched, {len(texts):,} passages" + (f"\n  before: {tell(look())}" if before else ""), flush=True)
    mean, pile, log = {}, [], [json.loads(x) for x in open(out / "log-knower.jsonl")] if before else []

    def stands(v, at, near=None):
        """How badly some vectors stand: the right passage should be the nearest of all, and the vector itself like the search model's. (An earlier version held them against the places that the knower gave its passages
        itself, new ones against old ones. Then it learned what new places have in common, and put all passages into nearly the same.)"""
        near = T[at] if near is None else near
        return F.cross_entropy(K.x["loud"].exp() * v @ T.T, at, reduction="none") + args.teacher * (1 - (v * near).sum(1))
    for step in range(1, steps + 1):
        opt.zero_grad()
        K.model.train()   # (there is no dropout in it; only so the steps are not kept)
        for _ in range(args.batch // 4):
            if len(pile) < 4:   # passages of similar length together, in chance order
                pile = sorted(rng.sample(range(len(rest)), len(rest)), key=lambda i: len(texts[rest[i]["text"]]) // 128)
                pile = [i for c in rng.sample(range(0, len(pile) - 3, 4), len(pile) // 4) for i in pile[c:c + 4]]
            here, pile = pile[:4], pile[4:]
            part = [rest[i] for i in here]
            astray = [bool(x["wrong"]) and rng.random() < args.astray for x in part]
            shown = [rng.choice(x["wrong"]) if a else x["text"] for x, a in zip(part, astray)]
            s, goal, i, k, there, asked, far = K.packed([(x, texts[t], NOTHING if a else x["a"]) for x, t, a in zip(part, shown, astray)], args.drop)
            loss, gold = F.nll_loss(s, goal, reduction="none"), torch.tensor([x["text"] for x in part], device=dev).repeat_interleave(many)
            finds, place = stands(asked, gold, theirs[torch.tensor(here, device=dev)].repeat_interleave(many, 0)).view(len(part), many), stands(there, torch.tensor(shown, device=dev))
            ((loss.mean() + (finds.mean() + place.mean()) / 2 + args.near * far) * 4 / args.batch).backward()
            for w, a, b in zip(K.ways, (torch.zeros(many, device=dev).index_add_(0, k, loss.detach()) * many / len(loss)).tolist(), finds.detach().mean(0).tolist()):
                mean[w] = [a, b] if w not in mean else [0.99 * u + 0.01 * v for u, v in zip(mean[w], (a, b))]
        if args.more:   # finding takes more practice than answering, and less room: messages alone, and passages alone
            some, extra = rng.sample(range(len(rest)), args.more), rng.sample(range(len(texts)), args.more // 2)
            gold, like = torch.tensor([rest[i]["text"] for i in some], device=dev), theirs[torch.tensor(some, device=dev)]
            for way in K.ways:
                look_ = K.last([K.message(way, rest[i]) + K.where for i in some], "asked")
                v = stands(K.with_signs(look_, K.heard([rest[i] for i in some], args.drop)[0], way) if way in (NAMES, BARE) else look_, gold, like).mean()
                (v / many).backward()
                mean[f"{way}, alone"] = [0.0, v.item()] if f"{way}, alone" not in mean else [0.0, 0.95 * mean[f"{way}, alone"][1] + 0.05 * v.item()]
            v = stands(K.last([K.cut(texts[i]) + K.about for i in extra], "there"), torch.tensor(extra, device=dev)).mean()
            v.backward()
            mean["passages"] = [0.0, v.item()] if "passages" not in mean else [0.0, 0.95 * mean["passages"][1] + 0.05 * v.item()]
        for g in groups:
            torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0 and before:
            K.signs.drawn(minds, 2)
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % 50 == 0:
            print(f"step {step} of {steps}: " + ", ".join((f"{w} answers {a:.3f} finds {b:.3f}" if a else f"{w} {b:.3f}") for w, (a, b) in mean.items()) + f"; {(time.time() - t0) / step:.2f} s per step", flush=True)
        if step % args.look == 0 or step == steps:
            told = look()
            log.append({"step": step + (args.first_steps if before else 0), "loss": {w: dict(zip(("answers", "finds"), v)) for w, v in mean.items()}, "watched": told})
            print(f"  after {step} steps: {tell(told)}", flush=True)
            torch.save({"lora": {n: v.detach().cpu() for n, v in K.learned.items()}, "signs": K.signs and K.signs.state(), "felt": {n: v.detach().cpu() for n, v in K.felt.items()}, "heads": {n: v.detach().cpu() for n, v in K.x.items()}},
                       out / "knower.pt")
            (out / "log-knower.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def shelf(z, args):
    """The library of the watched questions: all passages that belong to them, and others by chance, 8,000 in all."""
    own = list(dict.fromkeys(t for c in z["watched"] for x in c["turns"] for t in (x["text"], *x["wrong"])))
    more = [t for t in random.Random(1).sample(range(len(z["texts"])), len(z["texts"])) if t not in set(own)]
    return own + more[:max(0, (args.few or 8000) - len(own))]


def keep(args, out):
    import torch
    z = torch.load(out / "chains.pt")
    K, at = Knower(args, torch.load(out / "knower.pt")), shelf(z, args)
    torch.save({"watched": K.places([z["texts"][t] for t in at]).half(), "at": at, "test": K.places(z["library"][:args.few or None]).half()}, out / "places.pt")
    print("done", flush=True)


def converse(args, out):
    """Every way of asking has its own conversation about every question."""
    import torch
    from library import Counted
    from real import grade, norm
    from turns import worth
    z, kept = torch.load(out / "chains.pt"), torch.load(out / "places.pt")
    A, K = Asker(args, torch.load(out / "asker.pt")), Knower(args, torch.load(out / "knower.pt"))
    t0, res, weights = time.time(), {}, {}
    words = lambda way, x: {SENTENCE: x.get("ask", ""), WORDS: x["words"], NAMES: x["names"], BARE: ""}[way]
    short = args.folder or args.speaks
    says, kind = (lambda jobs: K.answers(jobs, "")), "-folder" * args.folder + "-speaks" * bool(args.speaks)
    if args.speaks:   # what is wanted goes along in sixteen signs more, and the knower answers with what it has learned from all kinds of questions (together.py)
        import reply
        from types import SimpleNamespace
        from together import Thinker
        run = Path(args.speaks)
        T = Thinker(A.dev, 16, torch.load(run / "thinker.pt"))
        B = Answerer(SimpleNamespace(who="S", ways=f"{reply.SIGNS};{reply.ASK}", into=args.felt_into, rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * T.model.config.hidden_size)}]}, torch.load(run / "answerer.pt"))
        says = lambda jobs: B.answers([(reply.ASK if way == SENTENCE else reply.SIGNS, {"name": x["names"], "q": x["ask"], "short": "", "mind": x["wanted"]}, t) for way, x, t in jobs], "test")

    def look(front):
        """One look of the asker at every question and what is known so far; and what the one who has practised the sixteen signs has in mind there."""
        some = A.looks(front)
        if args.speaks:
            for g, m in zip(some, T.all([T.tok(A.context(*f)[0], add_special_tokens=False)["input_ids"] for f in front])):
                g["wanted"] = m
        return some
    signs = lambda way: (K.parts + 16 * bool(args.speaks)) * (way in (NAMES, BARE))
    if short:   # the weights as they were found with the whole library
        weights = {way: np.array(r["weights"]) for way, r in json.loads((out / "results.json").read_text())["watched"]["one turn"].items()}
    for side in ("test",) if short else ("watched", "test"):
        chains = z[side][:args.few or None]
        texts = [z["texts"][t] for t in kept["at"]] if side == "watched" else z["library"][:0 if short else args.few or None] or z["library"]
        where = {t: i for i, t in enumerate(kept["at"])} if side == "watched" else {i: i for i in range(len(texts))}
        there, count, res[side] = kept[side].float(), Counted(texts), {}
        folder = [sorted({where[t] for x in c["turns"] for t in (x["text"], *x["wrong"]) if t in where}) for c in chains]   # the passages that belong to a question, some 20

        def ranked(way, some, whose):
            """The best three passages for every message: of the whole library, or of the folder that belongs to the question."""
            f = np.tensordot(weights[way], np.array(fits(way, some)), 1)
            if args.folder:
                for row, c in zip(f, whose):
                    row[np.setdiff1d(np.arange(len(texts)), folder[c])] = -np.inf
            return np.argsort(-f, 1)[:, :3]

        def fits(way, some):
            """How well every passage fits every message: where it stands, and which words it shares."""
            return [(K.looks_for(way, some) @ there.T).numpy()] + ([] if way == BARE else [count([words(way, x) for x in some])])

        def replies(way, some, order):
            """The knower looks through its best three until one of them has something to say: (which passage, what it says)."""
            got, left = [None] * len(some), list(range(len(some)))
            for n in range(order.shape[1]):
                said = says([(way, some[i], texts[order[i, n]]) for i in left])
                again = []
                for i, (a, silent, _) in zip(left, said):
                    empty = silent > 0.5 or not norm(a) or norm(a) == NOTHING
                    if got[i] is None or not empty:
                        got[i] = int(order[i, n]), a
                    if empty:
                        again.append(i)
                left = again
                if not left:
                    break
            return got
        # one turn at a time, with the right answers of the turns before it
        turns, whose = [(c["q"], t) for c in chains for t in c["turns"] if t["text"] in where], [i for i, c in enumerate(chains) for t in c["turns"] if t["text"] in where]
        looks, wrote = look([(q, t["known"]) for q, t in turns]), A.writes([(q, t["known"]) for q, t in turns])
        some, gold = [{**g, "ask": w} for g, (w, _) in zip(looks, wrote)], np.array([where[t["text"]] for _, t in turns])
        for way in K.ways:
            if way not in weights:   # (from the watched questions, also for the test)
                weights[way] = worth(np.array(fits(way, some)), gold)
            order = ranked(way, some, whose)
            got, given = replies(way, some, order), says([(way, x, texts[g]) for x, g in zip(some, gold)])
            right = lambda said: float(np.mean([grade(a, [t["a"]])[0] for a, (_, t) in zip(said, turns)]))
            r = res[side].setdefault("one turn", {})[way] = {"the right passage first": float(np.mean(order[:, 0] == gold)), "among three": float(np.mean((order == gold[:, None]).any(1))), "right answers": right([a for _, a in got]),
                                                           "right answers from the right passage": right([a for a, *_ in given]), "bytes": float(np.mean([len(words(way, x).encode()) for x in some])) + signs(way), "weights": list(weights[way])}
            print(f"{side}, one turn, {way}: " + ", ".join(f"{k} {v:.1%}" for k, v in r.items() if k not in ("bytes", "weights")) + f", {r['bytes']:.0f} bytes; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        # and the whole conversation
        talks = [{"q": c["q"], "gold": c["gold"], "turns": len(c["turns"]), "ways": {}} for c in chains]
        for way in K.ways:
            state, left = [{"known": [], "log": []} for _ in chains], list(range(len(chains)))
            for turn in range(args.most):
                front = [(chains[i]["q"], state[i]["known"]) for i in left]
                looks, wrote = look(front), A.writes(front) if way == SENTENCE else [("", 1 + bool(args.speaks))] * len(front)
                go = [(i, {**g, "ask": w}, n) for i, g, (w, n) in zip(left, looks, wrote) if not turn or not (norm(w) == DONE if way == SENTENCE else g["done"] > 0.5)]
                left = [i for i, *_ in go]
                if not left:
                    break
                some = [x for _, x, _ in go]
                order = ranked(way, some, [i for i, *_ in go])
                for (i, x, n), (t, a) in zip(go, replies(way, some, order)):
                    state[i]["known"].append(a.strip(" .") or NOTHING)
                    state[i]["log"].append({"says": words(way, x), "bytes": len(words(way, x).encode()) + signs(way), "steps": n, "passage": t, "answer": a})
            for x, s in zip(talks, state):
                x["ways"][way] = {"answer": s["known"][-1], "right": bool(grade(s["known"][-1], x["gold"])[0]), "F1": grade(s["known"][-1], x["gold"])[1], "log": s["log"]}
            mine, long = [x["ways"][way] for x in talks], np.array([x["turns"] for x in talks])
            r = res[side].setdefault("conversations", {})[way] = {"right": float(np.mean([x["right"] for x in mine])), **{f"{n} turns": float(np.mean([x["right"] for x, m in zip(mine, long) if m == n])) for n in (2, 3, 4) if (long == n).any()}, "F1": float(np.mean([x["F1"] for x in mine])),
                                                                "as many turns as needed": float(np.mean([len(x["log"]) == m for x, m in zip(mine, long)])), "turns": float(np.mean([len(x["log"]) for x in mine])), "bytes there": float(np.mean([sum(y["bytes"] for y in x["log"]) for x in mine])),
                                                                "bytes back": float(np.mean([sum(len(y["answer"].encode()) for y in x["log"]) for x in mine])), "steps of the asker": float(np.mean([sum(y["steps"] for y in x["log"]) for x in mine]))}
            print(f"{side}, conversations, {way}: right {r['right']:.1%} (" + ", ".join(f"{n} turns {r[f'{n} turns']:.1%}" for n in (2, 3, 4) if f"{n} turns" in r) + f"), F1 {r['F1']:.1%}; {r['turns']:.1f} turns, as many as needed {r['as many turns as needed']:.1%}; "
                  f"{r['bytes there']:.0f} bytes there, {r['bytes back']:.0f} back, {r['steps of the asker']:.1f} steps of the asker; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        if SENTENCE in K.ways:   # and without a conversation: the whole question at once, in English
            some, long = [{"ask": c["q"], "names": "", "words": "", "wanted": None} for c in chains], np.array([len(c["turns"]) for c in chains])
            order = ranked(SENTENCE, some, range(len(some)))
            right = np.array([float(grade(a, c["gold"])[0]) for (_, a), c in zip(replies(SENTENCE, some, order), chains)])
            res[side]["the whole question, asked once"] = {"right": float(right.mean()), **{f"{n} turns": float(right[long == n].mean()) for n in (2, 3, 4) if (long == n).any()}, "each": right.tolist()}
            print(f"{side}, the whole question asked once: right {right.mean():.1%}", flush=True)
        if args.folder and not args.speaks:   # and one model that reads the whole folder itself, as it was downloaded
            del K
            reads(args, chains, [[texts[t] for t in random.Random(i).sample(f, len(f))] for i, f in enumerate(folder)], res[side], out)
        (out / f"{side}-talks{kind}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in talks))
        (out / f"results{kind}.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


def reads(args, chains, folders, res, out):
    """The rival for a folder: Qwen has all of its passages in view, in chance order, and the question, and answers in one go."""
    import torch
    from real import grade
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vote import PROMPTS
    dev, name, t0 = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps"), VOCABULARIES["Q"], time.time()
    tok, model = AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if args.cpu else torch.bfloat16).to(dev).eval()
    enc, said, long = lambda t: tok(t, add_special_tokens=False)["input_ids"], [None] * len(chains), np.array([len(c["turns"]) for c in chains])
    rows = [enc(PROMPTS["one"][0]) + enc("\n\n".join(f)) + enc(PROMPTS["three"][1].format(q=c["q"])) for f, c in zip(folders, chains)]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    with torch.no_grad():
        for c in range(0, len(order), 4):
            part = order[c:c + 4]
            w = max(len(rows[i]) for i in part)
            w += -w % 256
            got = model.generate(input_ids=torch.tensor([[tok.eos_token_id] * (w - len(rows[i])) + rows[i] for i in part], device=dev), attention_mask=torch.tensor([[0] * (w - len(rows[i])) + [1] * len(rows[i]) for i in part], device=dev),
                                 max_new_tokens=24, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=tok.eos_token_id)[:, w:]
            for i, g in zip(part, got.tolist()):
                said[i] = tok.decode(g, skip_special_tokens=True).split("\n")[0].strip()
            if dev.type == "mps" and c % 40 == 0:
                torch.mps.empty_cache()
    right = np.array([float(grade(a, c["gold"])[0]) for a, c in zip(said, chains)])
    res["Qwen reads the whole folder"] = {"right": float(right.mean()), **{f"{n} turns": float(right[long == n].mean()) for n in (2, 3, 4) if (long == n).any()}, "pieces": float(np.mean([len(r) for r in rows])), "bytes": float(np.mean([len("\n\n".join(f).encode()) for f in folders])), "each": right.tolist(), "said": said}
    print(f"Qwen reads the whole folder ({res['Qwen reads the whole folder']['pieces']:.0f} pieces, {res['Qwen reads the whole folder']['bytes']:.0f} bytes): right {right.mean():.1%} (" + ", ".join(f"{n} turns {right[long == n].mean():.1%}" for n in (2, 3, 4) if (long == n).any()) + f"); {(time.time() - t0) / 60:.1f} minutes", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    for step in ("gather", "ask", "think", "know", "keep", "converse"):
        p.add_argument(f"--{step}", action="store_true")
    p.add_argument("--ways", default=";".join(WAYS))
    p.add_argument("--parts", type=int, default=24, help="so many signs, a byte each")
    p.add_argument("--into", default="20,22,24", help="the signs are added to the knower's state in front of these layers")
    p.add_argument("--go-on", action="store_true", help="with --know: from where it stands, now with the signs")
    p.add_argument("--first-steps", type=int, default=0, help="with --go-on: so many steps came before (for the log)")
    p.add_argument("--test", type=int, default=600)
    p.add_argument("--watch", type=int, default=180)
    p.add_argument("--watched", type=int, default=200, help="with --know: so many of the watched turns are looked at")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--rounds", type=int, default=1, help="so many times through all turns")
    p.add_argument("--steps", type=int, default=0, help="or so many steps")
    p.add_argument("--batch", type=int, default=32, help="turns per step (--know: 16 is enough)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--near", type=float, default=0.1, help="how much it counts that the asker's numbers are near their signs")
    p.add_argument("--teacher", type=float, default=1.0, help="how much it counts that a passage stays near its first place")
    p.add_argument("--more", type=int, default=32, help="with --know: so many messages of every kind, and half as many passages, are held against all places in every step besides")
    p.add_argument("--astray", type=float, default=0.2, help="so often the passage is a wrong one, and the right answer is that there is nothing")
    p.add_argument("--most", type=int, default=5, help="so many turns at most")
    p.add_argument("--speaks", default="", help="with --converse: a run of together.py that has practised turns, too. Its Qwen says what is wanted in sixteen signs more, its SmolLM2 answers (ways: a sentence; names and signs)")
    p.add_argument("--felt-into", default="20,22,24", help="with --speaks: where those sixteen are felt")
    p.add_argument("--folder", action="store_true", help="with --converse: the knower has only the passages that belong to a question, some 20, and a rival reads all of them itself")
    p.add_argument("--look", type=int, default=300)
    p.add_argument("--few", type=int, default=0, help="only so many of everything, for a trial")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("gather", "ask", "think", "know", "keep", "converse"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
