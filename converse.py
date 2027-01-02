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
    python3 -I converse.py --out runs/converse --converse --folder   # the same when the knower has only a folder of some 20 passages
    python3 -I converse.py --out runs/converse --reads      # and one model that reads all of such a folder itself

Most of what goes wrong is what the asker asks. It can practise on, and then everything comes from one look: the names, the signs for the search and those for the answer, as if it had been told the next question.

    python3 -I converse.py --out runs/converse-2 --ask --start runs/converse --teach runs/together-three --wider 64 --rounds 3 --quick
    python3 -I converse.py --out runs/converse-2 --converse --folder --speaks runs/together-three

And a conversation may not need its turns at all. With --at-once the asker says its whole plan in the beginning: it looks at all turns side by side, with "#1" and "#2" where the answers will stand, and the knower goes through the plan by
itself and puts in what it has found (onelook.py practises that). In words this is known: ReWOO (https://arxiv.org/abs/2305.18323) plans with #E1 and #E2, LLMCompiler (https://arxiv.org/abs/2312.04511) with $1 and $2.

    python3 -I converse.py --out runs/converse-3 --converse --folder --speaks runs/one-look --at-once

The asker can be a bigger Qwen. It learns the signs that are already there: the goals are those of the small one, nothing changes for the knower. For the first --signs-after steps it only practises to ask; then its signs begin with a straight
map in closed form. Half of its later turns come as they would stand in a plan.

    python3 -I converse.py --out runs/converse-big --ask --who R --teach runs/together-three --signs-after 1000 --plans 0.5 --further --composed --longer --nothing 0.2 --point 3 --plain 1400

Does it matter what the signs say? LatentCommBench (https://arxiv.org/abs/2612.03355) found that for most ways of talking without words it hardly does. So every message can get the signs of another question, or signs that say nothing:

    python3 -I converse.py --out runs/converse-3 --converse --folder --speaks runs/one-look --at-once --ways "names and signs" --signs others
"""
import argparse, gc, json, math, random, re, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reply import LONGEST, NOTHING, Answerer, Signs, straight
from want import DEPTHS, VOCABULARIES, chip

SENTENCE, WORDS, NAMES, BARE = WAYS = ("a sentence", "words", "names and signs", "signs alone")
DONE, POINT, WORD = "done", 128, re.compile(r"[^\W_]+")
ASKING = {"who", "whom", "whose", "when", "where", "what", "which", "why", "how"}
plain = lambda t: [w.lower() for w in WORD.findall(t)]


def planned(x):
    """The same turn as it stands in a plan: of the answers before it is only known that there will be some, #1, #2."""
    ask = x["ask"]
    for j, a in sorted(enumerate(x["known"], 1), key=lambda v: -len(v[1])):   # (the longest first: one may stand in another)
        ask = re.sub(rf"(?<!\w){re.escape(a)}(?!\w)", f"#{j}", ask) if a else ask
    here, they = set(plain(ask)), [str(j) for j in range(1, len(x["known"]) + 1) if f"#{j}" in ask]
    return {**x, "known": [f"#{j}" for j in range(1, len(x["known"]) + 1)], "ask": ask, **{k: [w for w in x[k] if w in here and w not in they] + they for k in ("words", "names")}, "text": -1}


def beside(way, some, words=True):
    """Messages of names and signs in which all the words that the asker points at stand beside the signs, not only the names."""
    return [{**x, "names": x["words"]} for x in some] if words and way == NAMES else some


def filled(said, known):
    """Words that the asker points at in its plan, with the answers in their places ("1" is the first one)."""
    return " ".join(known[int(w) - 1] if w.isdigit() and 0 < int(w) <= len(known) else w for w in said.split())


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
    dev = chip(args)
    torch.save(embedder("bge", dev)(texts).half(), out / "first.pt")
    print("done", flush=True)


def further(args, out):
    """More chains for the asker alone: 2WikiMultihopQA's questions of two steps (data/2wiki/make.py), at most --alike of every pair of relations. Their passages are not in the library, so nobody looks for them."""
    import torch
    z, rng = torch.load(out / "chains.pt"), random.Random(0)
    many, often, alike, some, test = len(z["texts"]), Counter(w for t in z["texts"] for w in set(plain(t))), {}, [], {t["ask"].lower() for side in ("watched", "test") for c in z[side] for t in c["turns"]}
    for r in map(json.loads, open("data/2wiki/steps.jsonl")):
        alike.setdefault(tuple(s[1] for s in r["steps"]), []).append(r)
    for rows in alike.values():
        for r in rng.sample(rows, min(len(rows), args.alike)):
            known, turns, about = [], [], re.sub(r"\s*\(.*?\)\s*$", "", r["steps"][0][0])
            for (_, what, a), text in zip(r["steps"], r["texts"]):
                ask = f"{known[-1] if known else about}: {what}"
                here, there = set(plain(" ".join([r["q"], *known]))), set(plain(text))
                words = [w for w in dict.fromkeys(plain(ask)) if w in here and (often[w] < 0.1 * many or w in ASKING)]
                turns.append({"known": known[:], "ask": ask, "text": -1, "a": a, "words": words, "names": [w for w in words if w in there and often[w] < 0.01 * many], "wrong": [], "passage": text})
                known.append(a.strip(" ."))
            if not test & {t["ask"].lower() for t in turns}:   # nothing that is asked in the test, or among the watched
                some.append({"q": r["q"], "gold": [r["a"]], "turns": turns, "known": known})
    rng.shuffle(some)
    torch.save(some, out / "further.pt")
    print(f"{len(some)} further chains of {len(alike)} pairs of relations, none of which asks what is asked in the test; for example {json.dumps(some[:3], ensure_ascii=False)[:1200]}\ndone", flush=True)


class Asker:
    """The one with the question: a small addition to its attention, and what reads its state at the end: where it points, whether it is done, and where the passage that it needs should stand."""

    def __init__(self, args, state=None):
        import torch
        import writer
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.dev, self.who = chip(args), (state or {}).get("who") or getattr(args, "who", "Q")
        self.tok, self.model = AutoTokenizer.from_pretrained(VOCABULARIES[self.who]), AutoModelForCausalLM.from_pretrained(VOCABULARIES[self.who], dtype=torch.float32 if args.cpu else torch.bfloat16).to(self.dev).eval()
        self.depths = DEPTHS if self.who == "Q" else [round(self.model.config.num_hidden_layers * d / 24) for d in DEPTHS]   # (as far up as in the small Qwen, which has 24 layers)
        self.learned, self.size, self.eos, g = writer.add(self.model, args.rank, self.dev, state and wider(state["lora"], getattr(args, "wider", 0))), self.model.config.hidden_size, self.tok.eos_token_id, torch.Generator().manual_seed(0)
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
        return (got.last_hidden_state, [got.hidden_states[d] for d in self.depths]) if deep else got.last_hidden_state

    def kept(self):
        """All that it has learned, to be stored."""
        return {"who": self.who, "lora": {k: v.detach().cpu() for k, v in self.learned.items()}, "heads": {k: v.detach().cpu() for k, v in self.x.items()}}

    def reads(self, h, end):
        """From the states of all pieces, and where the context ends: the state there, how strongly it points at every piece [names and words, rows, pieces], whether it is done, and where the passage should stand."""
        import torch
        h = torch.nn.functional.layer_norm(h.float(), (self.size,))
        m = h[torch.arange(len(h), device=self.dev), end]
        s = ((h[None] @ self.x["to"][:, None]) * (m @ self.x["from"])[:, :, None]).sum(-1) / math.sqrt(POINT) + (h @ self.x["each"].T).permute(2, 0, 1) + self.x["often"][:, None, None]
        return m, s, m @ self.x["done"] + self.x["seldom"], torch.nn.functional.normalize(m @ self.x["map"], dim=1)

    def says(self, deep, m, end):
        """From the same look the numbers of both kinds of signs: what is wanted (64), and what the knower should look for (96)."""
        import torch
        mind = torch.cat([*(torch.nn.functional.layer_norm(x[torch.arange(len(m), device=self.dev), end].float(), (self.size,)) for x in deep), m], 1)
        mind = (mind - self.x["usual"]) / self.x["wide"]
        return mind @ self.x["wanted"] + self.x["wanted always"], mind @ self.x["sought"] + self.x["sought always"]

    def points_at(self, front, points, r):
        """The names and the words that it points at in row r."""
        t, _, of, words = front[r]
        at = np.flatnonzero(np.array(of) >= 0)
        on = [np.bincount(np.array(of)[at], points[k, r, at], len(words)) > 0 for k in (0, 1)]   # a word: all of its pieces together
        return self.pointed(t, words, on[0]), self.pointed(t, words, on[0] | on[1])

    def losses(self, part, T, both):
        """What was wrong in some turns (or in the last look, that finds that nothing is missing): the sentence, the pointing, whether it is done, the place of the passage among all of T; and the numbers of the signs against those that they should be, as far
        as both has them (how widely they spread). What it said in these looks stays in self.now."""
        import torch
        import torch.nn.functional as F
        A, dev, enc = self, self.dev, lambda t: self.tok(t, add_special_tokens=False)["input_ids"]
        front, goal = [A.context(x["q"], x["known"]) for x in part], [enc(f" {x['ask']}") + enc("\n") + [A.eos] for x in part]
        h = A.states([f[1] + g[:-1] for f, g in zip(front, goal)], "wanted" in A.x)
        h, deep = h if "wanted" in A.x else (h, None)
        at = [(r, len(f[1]) - 1 + j, t if part[r]["ask"] else -100) for r, (f, g) in enumerate(zip(front, goal)) for j, t in enumerate(g)]   # (where nobody has written down a question for the step there is none to learn: success.py)
        i, j, t = (torch.tensor(v, device=dev) for v in zip(*at, *[(0, 0, -100)] * (-len(at) % 64)))   # (few sizes: these tables have 150,000 columns, and the card keeps one of every size; -100 does not count)
        end = torch.tensor([len(f[1]) - 1 for f in front], device=dev)
        m, s, done, place = A.reads(h, end)
        says = dict(zip(("wanted", "sought"), A.says(deep, m, end))) if deep else {}
        self.now = {"front": front, "points": s.detach(), **says}
        now = [r for r, x in enumerate(part) if x["ask"] != DONE]
        spots = [(r, p, f[3][w]) for r, f in enumerate(front) if part[r]["ask"] != DONE for p, w in enumerate(f[2]) if w >= 0]
        r, p = (torch.tensor([x[k] for x in spots], device=dev) for k in (0, 1))
        due = lambda some, w: some.get(w, 0.0) if isinstance(some, dict) else float(w in some)   # (a list: these words are due; success.py knows how much every word is worth)
        want = torch.tensor([[due(part[a][k], front[a][0][u:v].lower()) for a, _, (u, v) in spots] for k in ("names", "words")], device=dev)
        near, gold = A.x["loud"].exp() * place[now] @ T.T, torch.tensor([part[a]["text"] for a in now], device=dev)
        return {"sentence": F.cross_entropy(A.model.lm_head(h[i, j]).float(), t), "pointing": F.binary_cross_entropy_with_logits(s[:, r, p], want), "done": F.binary_cross_entropy_with_logits(done, torch.tensor([float(x["ask"] == DONE) for x in part], device=dev)),
                "place": F.cross_entropy(near, gold, ignore_index=-1, reduction="sum") / max(1, sum(part[a]["text"] >= 0 for a in now)), **{k: (((says[k][some] - torch.stack([part[a][k] for a in some]).to(dev)) / wide) ** 2).mean() for k, wide in both.items() for some in [[a for a in now if k in part[a]]] if some}}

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
                signs = [v.cpu() for v in self.says(deep, m, end)] if "wanted" in self.x else None
                m = torch.cat([*(x[torch.arange(len(part), device=self.dev), end].float() for x in deep), m], 1).half().cpu()   # what it has in mind: its state at the end, at some depths and at last
                s, done, place = s.cpu().numpy(), done.sigmoid().tolist(), place.cpu()
                for r, i in enumerate(part):
                    t, _, of, words = front[i]
                    at = np.flatnonzero(np.array(of) >= 0)
                    on = [np.bincount(np.array(of)[at], s[k, r, at], len(words)) > 0 for k in (0, 1)]   # a word: all of its pieces together
                    out[i] = {"mind": m[r].clone(), "names": self.pointed(t, words, on[0]), "words": self.pointed(t, words, on[0] | on[1]), "done": done[r], "place": place[r].clone(), **({"wanted": signs[0][r].clone(), "sought": signs[1][r].clone()} if signs else {})}
                if (c % 128 == 0 or c + 32 >= len(order)) and self.dev.type == "mps":
                    torch.mps.empty_cache()
        return out

    def writes(self, some, most=40):
        """The next question in plain English, and in how many pieces it was written."""
        import torch
        out, front = [None] * len(some), [self.context(*x)[1] for x in some]
        order = sorted(range(len(some)), key=lambda i: len(front[i]))
        for c in range(0, len(order), 16):
            part = order[c:c + 16]
            part = part + [part[-1]] * (2 ** math.ceil(math.log2(len(part))) - len(part))   # (few sizes: the card keeps memory for every one of them)
            w = max(len(front[i]) for i in part)
            w += -w % 32
            ids = torch.tensor([[self.eos] * (w - len(front[i])) + front[i] for i in part], device=self.dev)
            on = torch.tensor([[0] * (w - len(front[i])) + [1] * len(front[i]) for i in part], device=self.dev)
            with torch.no_grad():
                got = self.model.generate(input_ids=ids, attention_mask=on, max_new_tokens=most, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=self.eos, eos_token_id=self.eos)[:, w:]
            for x, i in zip(got.tolist(), part):
                n = x.index(self.eos) if self.eos in x else len(x)
                out[i] = self.tok.decode(x[:n]).split("\n")[0].strip(), n
            if (c % 64 == 0 or c + 16 >= len(order)) and self.dev.type == "mps":
                torch.mps.empty_cache()
        return out


def wider(lora, rank):
    """The addition with more room in it: it says the same as before until it has learned more."""
    import torch
    g, out = torch.Generator().manual_seed(2), {}
    for k, v in lora.items():
        more = rank - (v.shape[1] if k.endswith(".a") else v.shape[0])
        out[k] = v if more <= 0 else torch.cat([v, torch.randn(len(v), more, generator=g) / math.sqrt(len(v))], 1) if k.endswith(".a") else torch.cat([v, torch.zeros(more, v.shape[1])])
    return out


def goals(args, out, rest, watch):
    """What the asker should say from one look: the numbers that it, and the Qwen of together.py, have in mind when they are told the next question. For all turns but the last look, that finds that nothing is missing."""
    import torch
    from together import Thinker
    f = out / "goals.pt"
    if f.exists():
        return torch.load(f)
    dev, start = chip(args), Path(args.start)
    told, got = {k: [x["ask"] for x in some if x["ask"] != DONE] for k, some in (("rest", rest), ("watch", watch))}, {}
    T, signs = Thinker(dev, 16, torch.load(Path(args.teach) / "thinker.pt")), {"wanted": Signs(None, dev, torch.load(Path(args.teach) / "answerer.pt")["signs"]), "sought": Signs(None, dev, torch.load(start / "knower.pt")["signs"], parts=args.parts)}
    with torch.no_grad():
        for k, some in told.items():
            got[k, "wanted"] = signs["wanted"].numbers(T.all([T.head + T.ask(q) for q in some], 32).float().to(dev)).flatten(1).cpu()
    del T
    A = Asker(argparse.Namespace(**{**vars(args), "wider": 0}), torch.load(start / "asker.pt"))
    with torch.no_grad():
        for k, some in told.items():
            got[k, "sought"] = signs["sought"].numbers(torch.stack([g["mind"] for g in A.looks([(q, []) for q in some])]).float().to(dev)).flatten(1).cpu()
    torch.save(got, f)
    return got


def ask(args, out):
    """The asker practises: in every turn of every chain the sentence, the pointing, whether it is done, and the place of the passage among all others; and, with --teach, both kinds of signs from the same look."""
    import torch
    import torch.nn.functional as F
    z, there, rng = torch.load(out / "chains.pt"), torch.load(out / "first.pt"), random.Random(args.seed)
    if args.few:
        z["practice"], z["watched"] = z["practice"][:args.few], z["watched"][:args.few]
    A, t0 = Asker(args, torch.load(Path(args.start) / "asker.pt") if args.start else None), time.time()
    if not args.quick or args.plain:
        A.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    T, enc, dev = there.float().to(A.dev), lambda t: A.tok(t, add_special_tokens=False)["input_ids"], A.dev
    turns = lambda chains: [{"q": c["q"], "long": len(c["turns"]), **t} for c in chains for t in [*c["turns"], {"known": c["known"], "ask": DONE, "text": -1, "words": [], "names": []}]]
    rest, watch, more = turns(z["practice"]), turns(z["watched"]), turns(torch.load(out / "further.pt")) if args.further else []
    made = turns(torch.load(out / "composed.pt")) if args.composed else []   # (chains.py)
    old, both, later = [k for k in A.x if k != "loud"], {}, {}
    if args.teach:
        got = goals(args, out, rest, watch)
        now = {k: [x for x in some if x["ask"] != DONE] for k, some in (("rest", rest), ("watch", watch))}
        for k, some in now.items():
            for x, w, s in zip(some, got[k, "wanted"], got[k, "sought"]):
                x["wanted"], x["sought"] = w, s
        some = rng.sample(now["rest"], min(len(now["rest"]), 6000))

    def begin():
        """The signs begin with a straight map from its state to these numbers, in closed form."""
        from newcomer import closed
        A.model.eval()
        with torch.no_grad():
            X = []
            for c in range(0, len(some), 32):
                front = [A.context(x["q"], x["known"])[1] for x in some[c:c + 32]]
                (h, deep), end = A.states(front, True), torch.tensor([len(f) - 1 for f in front], device=dev)
                m = F.layer_norm(h.float(), (A.size,))[torch.arange(len(front), device=dev), end]
                X.append(torch.cat([*(F.layer_norm(x[torch.arange(len(front), device=dev), end].float(), (A.size,)) for x in deep), m], 1).cpu())
                if c % 320 == 0 and dev.type == "mps":
                    torch.mps.empty_cache()
        for k in ("wanted", "sought"):
            mean, std, a, b = closed(torch.cat(X), torch.stack([x[k] for x in some]), 1000.0)
            for name, v in ((k, a), (f"{k} always", b)):   # (the optimizer knows these tables already)
                later[name].data.copy_(v.to(dev))
        A.x |= {**later, "usual": mean.to(dev), "wide": std.to(dev)}
        return {k: got["rest", k].std(0).to(dev) for k in ("wanted", "sought")}
    if args.teach:
        size = (len(DEPTHS) + 1) * A.size
        later = {n: torch.zeros(*s, device=dev).requires_grad_() for k in ("wanted", "sought") for n, s in ((k, (size, got["rest", k].shape[1])), (f"{k} always", (got["rest", k].shape[1],)))}
        if not args.signs_after:
            both = begin()
    if args.teach:   # what a question of a turn should bring to mind does not depend on what stands around it
        told = {x["ask"]: (x["wanted"], x["sought"]) for x in now["rest"]}
        for x in more + made:
            if x["ask"] in told:
                x["wanted"], x["sought"] = told[x["ask"]]
    if args.longer:   # most questions to practise on have two turns; those of three come twice, those of four four times
        rest += [x for x in rest for _ in range({3: 1, 4: 3}.get(x["long"], 0))]
        made += [x for x in made for _ in range({4: 2}.get(x["long"], 0))]
    rest += more + made
    opt = torch.optim.AdamW([{"params": list(A.learned.values()), "lr": args.lr}, {"params": [A.x[k] for k in old], "lr": 3 * args.lr}, {"params": [A.x["loud"]], "lr": 3e-3, "weight_decay": 0.0}]
                            + [{"params": list(later.values()), "lr": 2e-5}] * bool(later), weight_decay=0.01)
    steps = args.steps or args.rounds * len(rest) // args.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))

    losses = lambda part: A.losses(part, T, both)

    def look():
        A.model.eval()
        got, hit = A.looks([(x["q"], x["known"]) for x in watch]), []
        now = [i for i, x in enumerate(watch) if x["ask"] != DONE]
        ahead = [i for i in now if watch[i]["known"]] if args.plans else []
        plan = A.looks([(watch[i]["q"], [f"#{j}" for j in range(1, len(watch[i]["known"]) + 1)]) for i in ahead])
        with torch.no_grad():
            for c in range(0, len(now), 64):
                hit += ((torch.stack([got[i]["place"] for i in now[c:c + 64]]).to(dev) @ T.T).argmax(1).cpu() == torch.tensor([watch[i]["text"] for i in now[c:c + 64]])).tolist()
        right = {k: float(np.mean([set(plain(got[i][k])) == set(watch[i][k]) for i in now])) for k in ("names", "words")}
        if ahead:   # later turns, with the answers in sight and as they stand in a plan
            right |= {f"{k}, later turns{note}": float(np.mean([set(plain(g[k])) == set((planned(watch[i]) if note else watch[i])[k]) for i, g in zip(ahead, some)])) for k in ("names", "words") for note, some in (("", [got[i] for i in ahead]), (" in a plan", plan))}
        more = {}
        with torch.no_grad():   # how likely the right question is to it, per piece; and what its signs tell of those that it should make
            some = sorted(watch, key=lambda x: len(x["q"]) + sum(map(len, x["known"])) + len(x["ask"]))
            each = [{k: v.item() for k, v in losses(some[c:c + 16]).items()} for c in range(0, len(some), 16) if any(x["ask"] != DONE for x in some[c:c + 16])]
            more = {"loss of the sentence": float(np.mean([x["sentence"] for x in each])), **{f"tells of {k}": 1 - float(np.mean([x[k] for x in each])) for k in both}}
            if dev.type == "mps":
                torch.mps.empty_cache()
        return {**more, "done or not": float(np.mean([(g["done"] > 0.5) == (x["ask"] == DONE) for g, x in zip(got, watch)])), **{f"exactly the right {k}": v for k, v in right.items()}, f"the right passage first of {len(T):,}": float(np.mean(hit))}
    print(f"{len(rest)} turns to learn from, {steps} steps of {args.batch}; {len(watch)} watched", flush=True)
    mean, pile, log = {}, [], []
    at, begun = None, 0
    if args.resume_every:
        from goes_on import keep_all, kept_all, put_back
        at = kept_all(out / "resume.pt", vars(args))
    if args.start and not at:
        log.append({"step": 0, "loss": {}, "watched": look()})
        print("  before: " + ", ".join(f"{k} {v:.3f}" if k.startswith("loss") else f"{k} {v:.1%}" for k, v in log[0]["watched"].items()) + f"; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        t0 = time.time()
    left_out = 0
    if at:   # (it was interrupted: everything goes back to where it was)
        put_back(A.learned, at["learned"]), put_back({k: A.x[k] for k in (*old, "loud")}, at["x"])
        if at["both"]:   # (the signs had begun)
            put_back(later, at["x"])
            A.x |= {**later, **{k: at["x"][k].to(dev) for k in ("usual", "wide")}}
            both = {k: v.to(dev) for k, v in at["both"].items()}
        opt.load_state_dict(at["opt"]), sched.load_state_dict(at["sched"]), rng.setstate(at["rng"])
        mean, pile, log, left_out, begun = at["mean"], at["pile"], at["log"], at["left_out"], at["step"]
        print(f"  goes on after step {begun}", flush=True)

    def practise():
        """One step's reading and its way back. All that it makes lives only in here: when the memory does not suffice, nothing of it may stay."""
        nonlocal pile
        for _ in range(args.parts_of):
            if len(pile) < args.batch // args.parts_of:   # contexts of similar length together, in chance order
                pile = sorted(rng.sample(range(len(rest)), len(rest)), key=lambda i: (len(rest[i]["q"]) + sum(map(len, rest[i]["known"])) + len(rest[i]["ask"])) // 32)
                n = args.batch // args.parts_of
                pile = [i for c in rng.sample(range(0, len(pile) - n + 1, n), len(pile) // n) for i in pile[c:c + n]]
            n = args.batch // args.parts_of
            part, pile = [rest[i] for i in pile[:n]], pile[n:]
            part = [planned(x) if args.plans and x["known"] and rng.random() < args.plans else {**x, "known": x["known"] + [NOTHING] * rng.choice((1, 1, 2))} if x["ask"] != DONE and rng.random() < args.nothing else x for x in part]
            if all(x["ask"] == DONE for x in part):
                continue
            if args.plain:   # (there is no dropout in it; "train" means only that the steps are not kept but taken again on the way back)
                long = max(len(x["q"]) + sum(map(len, x["known"])) + len(x["ask"]) for x in part) / 4 + 16   # (about so many pieces)
                A.model.train(long * len(part) > args.plain)
            else:
                A.model.train()
            loss = losses(part)
            (sum(v * (args.point if k == "pointing" else 1.0) for k, v in loss.items()) / args.parts_of).backward()
            for k, v in loss.items():
                mean[k] = v.item() if k not in mean else 0.99 * mean[k] + 0.01 * v.item()
    for step in range(begun + 1, steps + 1):
        opt.zero_grad()
        if args.signs_after and step == args.signs_after + 1:
            both = begin()
            print(f"  the signs begin; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        short_of = False
        try:
            practise()
        except RuntimeError as e:
            if "out of memory" not in str(e) or left_out >= 40:
                raise
            short_of = True
        if short_of:   # this step is left out (only here, where the error and all that it holds is gone, can its memory be freed)
            left_out, A.now = left_out + 1, {}
            opt.zero_grad()
            gc.collect()
            if dev.type == "mps":
                torch.mps.empty_cache()
            print(f"step {step}: too little memory, left out" + (f"; {torch.mps.current_allocated_memory() / 2**30:.2f} GB still in use" if dev.type == "mps" else ""), flush=True)
            continue
        torch.nn.utils.clip_grad_norm_([*A.learned.values(), *(v for v in A.x.values() if v.requires_grad)], 1.0)
        opt.step()
        sched.step()
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % 50 == 0:
            print(f"step {step} of {steps}: " + ", ".join(f"{k} {v:.3f}" for k, v in mean.items()) + f"; {(time.time() - t0) / (step - begun):.2f} s per step" + (f"; {torch.mps.current_allocated_memory() / 2**30:.2f} GB in use, {torch.mps.driver_allocated_memory() / 2**30:.2f} with the rest" if dev.type == "mps" else ""), flush=True)
        if step % args.look == 0 or step == steps:
            told = look()
            log.append({"step": step, "loss": dict(mean), "watched": told})
            print(f"  after {step} steps: " + ", ".join(f"{k} {v:.3f}" if k.startswith("loss") else f"{k} {v:.1%}" for k, v in told.items()), flush=True)
            torch.save(A.kept(), out / "asker.pt")
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
        if args.resume_every and (step % args.resume_every == 0 or step == steps):
            keep_all(out / "resume.pt", vars(args), step=step, learned={k: v.detach().cpu() for k, v in A.learned.items()}, x={k: v.detach().cpu() for k, v in A.x.items()}, both={k: v.cpu() for k, v in both.items()}, opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.getstate(), mean=mean, pile=pile, log=log, left_out=left_out)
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
        self.dev = chip(args)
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
        z = lambda k: torch.stack([x[k] for x in some]).float().to(self.dev)
        return self.signs(None, z=z("sought")) if "sought" in some[0] else self.signs(z("mind"), drop)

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


def weigh(f, g, gold):
    """How much the search and the reading count, so that the right passages of the folders get the greatest shares."""
    import torch
    far, x, gold = torch.tensor(~np.isfinite(f)), torch.tensor(np.stack([np.nan_to_num(f, neginf=0), np.nan_to_num(g, neginf=0)])), torch.tensor(gold)
    w = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(torch.tensordot(w, x, 1).masked_fill(far, -torch.inf), gold) + 1e-3 * w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.tolist()


def converse(args, out):
    """Every way of asking has its own conversation about every question."""
    import torch
    from library import Counted
    from real import grade, norm
    from turns import worth
    z, kept = torch.load(out / "chains.pt"), torch.load(out / "places.pt")
    A, K = Asker(args, torch.load(out / "asker.pt")), Knower(args, torch.load(out / "knower.pt"))
    t0, res, weights, one = time.time(), {}, {}, "wanted" in A.x   # one: names and all signs come from one look
    words = lambda way, x: {SENTENCE: x.get("ask", ""), WORDS: x["words"], NAMES: x["names"], BARE: ""}[way]
    short = args.folder or args.speaks
    says, kind = (lambda jobs, most=20: K.answers(jobs, "", most)), "-at-once" * args.at_once + "-folder" * args.folder + "-speaks" * bool(args.speaks) + "-read" * args.read_all + f"-deep{args.deep}" * (args.deep != 3) + f"-{args.signs}" * (args.signs != "own") + "-with-words" * args.with_words
    trust = {}   # with --read-all: how much the search and the reading count
    if args.speaks:   # what is wanted goes along in sixteen signs more, and the knower answers with what it has learned from all kinds of questions (together.py)
        import reply
        from types import SimpleNamespace
        from together import Thinker
        run = Path(args.speaks)
        T = None if one else Thinker(A.dev, 16, torch.load(run / "thinker.pt"))
        B = Answerer(SimpleNamespace(who="S", ways=f"{reply.SIGNS};{reply.ASK}", into=args.felt_into, rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": [{"watched": False, "mind": torch.zeros(len(DEPTHS) * A.size)}]}, torch.load(run / "answerer.pt"))
        W = Answerer(SimpleNamespace(who="S", ways=reply.SHORT, into="", rank=16, cpu=args.cpu), {"texts": [], "library": [], "practice": []}, torch.load(Path(args.words) / "answerer.pt")) if args.words else None

        def says(jobs, most=20):
            """Everything goes to the one that has practised with all of these messages (or the pointed words to one of their own)."""
            out = [None] * len(jobs)
            for who, those in ((W or B, [i for i, (way, *_) in enumerate(jobs) if way == WORDS]), (B, [i for i, (way, *_) in enumerate(jobs) if way != WORDS])):
                asked = [({SENTENCE: reply.ASK, WORDS: reply.SHORT}.get(way, reply.SIGNS), {"name": "" if way == BARE else x["words" if args.with_words and way == NAMES else "names"], "q": x["ask"], "short": x["words"], ("numbers" if one else "mind"): x["wanted"]}, t) for way, x, t in (jobs[i] for i in those)]
                for i, a in zip(those, who.answers(asked, "test", most) if those else ()):
                    out[i] = a
            return out

    def look(front):
        """One look of the asker at every question and what is known so far; and what the one who has practised the sixteen signs has in mind there."""
        some = A.looks(front)
        if args.signs != "own" and some:   # the control: the signs of another question in the same turn, or the average of all, which says nothing
            far = len(some) // 2 if not args.at_once else len(some) // args.most // 2 * args.most
            theirs = [{k: g[k] for k in ("wanted", "sought")} for g in some[far:] + some[:far]] if args.signs == "others" else [{k: torch.stack([g[k] for g in some]).mean(0) for k in ("wanted", "sought")}] * len(some)
            some = [{**g, **t} for g, t in zip(some, theirs)]
        if args.speaks and not one:
            for g, m in zip(some, T.all([T.turn(*f) for f in front])):
                g["wanted"] = m
        return some
    signs = lambda way: (K.parts + 16 * bool(args.speaks)) * (way in (NAMES, BARE))
    sent = lambda way, x: len((x["words"] if args.with_words and way == NAMES else words(way, x)).encode()) + signs(way) + (len(x["names"].encode()) + 2) * (bool(args.speaks) and way == SENTENCE)   # (there the names stand in front of the sentence, too)

    def save(side=None, talks=()):
        """After every way: a run that breaks off loses nothing."""
        (out / f"results{kind}.json").write_text(json.dumps(res, indent=1))
        if side:
            (out / f"{side}-talks{kind}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in talks))
    if short:   # the weights as they were found with the whole library
        weights = {way: np.array(r["weights"]) for way, r in json.loads((out / "results.json").read_text())["watched"]["one turn"].items()}
    for side in ("test",) if short and not args.read_all else ("watched", "test"):
        chains = z[side][:args.few or None]
        texts = [z["texts"][t] for t in kept["at"]] if side == "watched" else z["library"][:0 if short else args.few or None] or z["library"]
        where = {t: i for i, t in enumerate(kept["at"])} if side == "watched" else {i: i for i in range(len(texts))}
        there, count, res[side] = kept[side].float(), Counted(texts), {}
        folder = [sorted({where[t] for x in c["turns"] for t in (x["text"], *x["wrong"]) if t in where}) for c in chains]   # the passages that belong to a question, some 20

        def searched(way, some, whose):
            """How well every passage fits: of the whole library, or of the folder that belongs to the question."""
            f = np.tensordot(weights[way], np.array(fits(way, some)), 1)
            if args.folder:
                for row, c in zip(f, whose):
                    row[np.setdiff1d(np.arange(len(texts)), folder[c])] = -np.inf
            return f

        def read(way, some, whose):
            """The knower has read every passage of the folder and takes the message in behind each: how much likelier it is that there is something to say to it than that there is nothing."""
            jobs, f = [(i, t) for i, c in enumerate(whose) for t in folder[c]], np.full((len(some), len(texts)), -np.inf)
            for (i, t), (_, silent, _) in zip(jobs, says([(way, some[i], texts[t]) for i, t in jobs], 1)):
                f[i, t] = np.log(max(1 - silent, 1e-6) / max(silent, 1e-6))
            return f

        def ranked(way, some, whose):
            """The best passages for every message (three, or --deep of them)."""
            f = searched(way, some, whose)
            if args.read_all:
                a, b = trust[way]
                inside, g = np.isfinite(f), read(way, some, whose)
                f[inside] = a * f[inside] + b * g[inside]
            best = np.argsort(-f, 1)[:, :args.deep]
            return np.where(np.isfinite(np.take_along_axis(f, best, 1)), best, -1)   # (-1: the folder has no more)

        def fits(way, some):
            """How well every passage fits every message: where it stands, and which words it shares."""
            return [(K.looks_for(way, some) @ there.T).numpy()] + ([] if way == BARE else [count([words(way, x) for x in some])])

        def replies(way, some, order):
            """The knower looks through its best passages until one of them has something to say: (which passage, what it says)."""
            got, left = [None] * len(some), list(range(len(some)))
            for n in range(order.shape[1]):
                left = [i for i in left if order[i, n] >= 0]
                if not left:
                    break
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
        turns, whose = ([], []) if args.at_once else ([(c["q"], t) for c in chains for t in c["turns"] if t["text"] in where], [i for i, c in enumerate(chains) for t in c["turns"] if t["text"] in where])   # (a plan has no turns)
        if side == "watched" and args.read_all:
            turns, whose = turns[:400], whose[:400]
        looks, wrote = look([(q, t["known"]) for q, t in turns]), A.writes([(q, t["known"]) for q, t in turns])
        some, gold = [{**g, "ask": w} for g, (w, _) in zip(looks, wrote)], np.array([where[t["text"]] for _, t in turns])
        if side == "watched" and args.read_all:   # how much the two count is learned from watched turns; there is nothing else to do with them
            for way in K.ways:
                f, g = searched(way, some, whose), read(way, some, whose)
                trust[way] = weigh(f, g, gold)
                first = lambda h: f"{np.mean(np.argmax(h, 1) == gold):.1%}"
                both = np.where(np.isfinite(f), trust[way][0] * np.nan_to_num(f, neginf=0) + trust[way][1] * np.nan_to_num(g, neginf=0), -np.inf)
                res[side].setdefault("the right passage first", {})[way] = {"search": first(f), "reading": first(g), "both": first(both), "weights": trust[way]}
                print(f"watched, {len(some)} turns, {way}: the right passage first by the search {first(f)}, by reading them all {first(g)}, by both {first(both)}; {(time.time() - t0) / 60:.1f} minutes", flush=True)
            continue
        for way in K.ways if turns else ():
            if way not in weights:   # (from the watched questions, also for the test)
                weights[way] = worth(np.array(fits(way, some)), gold)
            mine = beside(way, some, args.with_words)
            order = ranked(way, mine, whose)
            got, given = replies(way, mine, order), says([(way, x, texts[g]) for x, g in zip(mine, gold)])
            right = lambda said: [float(grade(a, [t["a"]])[0]) for a, (_, t) in zip(said, turns)]
            own, told = right([a for _, a in got]), right([a for a, *_ in given])
            r = res[side].setdefault("one turn", {})[way] = {"the right passage first": float(np.mean(order[:, 0] == gold)), "among three": float(np.mean((order[:, :3] == gold[:, None]).any(1))), "right answers": float(np.mean(own)),
                                                           "right answers from the right passage": float(np.mean(told)), "bytes": float(np.mean([sent(way, x) for x in mine])), "weights": list(weights[way]),
                                                           "each": {"the place of the right passage": [int(np.flatnonzero(o == g)[0]) if g in o else -1 for o, g in zip(order, gold)], "right": own, "right from the right passage": told}}
            print(f"{side}, one turn, {way}: " + ", ".join(f"{k} {v:.1%}" for k, v in r.items() if k not in ("bytes", "weights", "each")) + f", {r['bytes']:.0f} bytes; {(time.time() - t0) / 60:.1f} minutes", flush=True)
            save()
        # and the whole conversation
        talks = [{"q": c["q"], "gold": c["gold"], "turns": len(c["turns"]), "ways": {}} for c in chains]
        for way in K.ways:
            state, left = [{"known": [], "log": []} for _ in chains], list(range(len(chains)))
            if args.at_once:   # every turn that there could be, side by side
                front = [(c["q"], [f"#{j}" for j in range(1, n + 1)]) for c in chains for n in range(args.most)]
                plan = list(zip(look(front), A.writes(front) if way == SENTENCE else [("", 1)] * len(front)))
            for turn in range(args.most):
                front = [(chains[i]["q"], state[i]["known"]) for i in left]
                if args.at_once:   # what was planned for this turn, with the answers so far in it
                    looks = [{**g, **{k: filled(g[k], known) for k in ("names", "words")}} for i in left for g, known in [(plan[i * args.most + turn][0], state[i]["known"])]]
                    wrote = [(re.sub(r"#(\d)", lambda m: known[int(m[1]) - 1] if 0 < int(m[1]) <= len(known) else m[0], w), n) for i in left for (w, n), known in [(plan[i * args.most + turn][1], state[i]["known"])]]
                else:
                    looks, wrote = look(front), A.writes(front) if way == SENTENCE else [("", 1 + (bool(args.speaks) and way != WORDS and not one))] * len(front)
                go = [(i, {**g, "ask": w}, n) for i, g, (w, n) in zip(left, beside(way, looks, args.with_words), wrote) if not turn or not (norm(w) == DONE if way == SENTENCE else g["done"] > 0.5)]
                left = [i for i, *_ in go]
                if not left:
                    break
                some = [x for _, x, _ in go]
                order = ranked(way, some, [i for i, *_ in go])
                felt = B.signs.kinds(torch.stack([x["wanted"] for x in some]).float().to(B.dev).view(len(some), B.signs.parts, -1)).tolist() if one and args.speaks and way in (NAMES, BARE) else None   # (which signs these are, to look at)
                for r, ((i, x, n), (t, a)) in enumerate(zip(go, replies(way, some, order))):
                    state[i]["known"].append(a.strip(" .") or NOTHING)
                    state[i]["log"].append({"says": words(way, x), "bytes": sent(way, x), "steps": n, "passage": t, "answer": a, **({"signs": felt[r]} if felt else {}),
                                            **({"planned": words(way, {**beside(way, [plan[i * args.most + turn][0]], args.with_words)[0], "ask": plan[i * args.most + turn][1][0]})} if args.at_once else {})})
            for x, s in zip(talks, state):
                x["ways"][way] = {"answer": s["known"][-1], "right": bool(grade(s["known"][-1], x["gold"])[0]), "F1": grade(s["known"][-1], x["gold"])[1], "log": s["log"]}
            mine, long = [x["ways"][way] for x in talks], np.array([x["turns"] for x in talks])
            r = res[side].setdefault("conversations", {})[way] = {"right": float(np.mean([x["right"] for x in mine])), **{f"{n} turns": float(np.mean([x["right"] for x, m in zip(mine, long) if m == n])) for n in (2, 3, 4) if (long == n).any()}, "F1": float(np.mean([x["F1"] for x in mine])),
                                                                "as many turns as needed": float(np.mean([len(x["log"]) == m for x, m in zip(mine, long)])), "turns": float(np.mean([len(x["log"]) for x in mine])), "bytes there": float(np.mean([sum(y["bytes"] for y in x["log"]) for x in mine])),
                                                                "bytes back": float(np.mean([sum(len(y["answer"].encode()) for y in x["log"]) for x in mine])), "steps of the asker": float(np.mean([(max if args.at_once else sum)(y["steps"] for y in x["log"]) for x in mine]))}
            print(f"{side}, conversations, {way}: right {r['right']:.1%} (" + ", ".join(f"{n} turns {r[f'{n} turns']:.1%}" for n in (2, 3, 4) if f"{n} turns" in r) + f"), F1 {r['F1']:.1%}; {r['turns']:.1f} turns, as many as needed {r['as many turns as needed']:.1%}; "
                  f"{r['bytes there']:.0f} bytes there, {r['bytes back']:.0f} back, {r['steps of the asker']:.1f} steps of the asker; {(time.time() - t0) / 60:.1f} minutes", flush=True)
            save(side, talks)
        if SENTENCE in K.ways:   # and without a conversation: the whole question at once, in English
            some, long = [{"ask": c["q"], "names": "", "words": "", "wanted": None} for c in chains], np.array([len(c["turns"]) for c in chains])
            order = ranked(SENTENCE, some, range(len(some)))
            right = np.array([float(grade(a, c["gold"])[0]) for (_, a), c in zip(replies(SENTENCE, some, order), chains)])
            res[side]["the whole question, asked once"] = {"right": float(right.mean()), **{f"{n} turns": float(right[long == n].mean()) for n in (2, 3, 4) if (long == n).any()}, "each": right.tolist()}
            print(f"{side}, the whole question asked once: right {right.mean():.1%}", flush=True)
        save(side, talks)
    print("done", flush=True)


def reads(args, out):
    """The rival for a folder: Qwen, as it was downloaded, has all of its passages in view, in chance order, and the question, and answers in one go."""
    import torch
    from real import grade
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from vote import PROMPTS
    z, res = torch.load(out / "chains.pt"), {}
    chains = z["test"][:args.few or None]
    folders = [[z["library"][t] for t in random.Random(i).sample(f, len(f))] for i, f in enumerate(sorted({t for x in c["turns"] for t in (x["text"], *x["wrong"])}) for c in chains)]
    dev, name, t0 = chip(args), VOCABULARIES[args.who], time.time()
    tok, model = AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if args.cpu else torch.bfloat16).to(dev).eval()
    enc, said, long = lambda t: tok(t, add_special_tokens=False)["input_ids"], [None] * len(chains), np.array([len(c["turns"]) for c in chains])
    rows = [enc(PROMPTS["one"][0]) + enc("\n\n".join(f)) + enc(PROMPTS["three"][1].format(q=c["q"])) for f, c in zip(folders, chains)]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    with torch.no_grad():
        for c in range(0, len(order), 2):
            part = order[c:c + 2]
            w = max(len(rows[i]) for i in part)
            w += -w % 512   # (few sizes, and nothing kept: the card keeps memory for every one of them)
            ids, on = torch.tensor([[tok.eos_token_id] * (w - len(rows[i])) + rows[i] for i in part], device=dev), torch.tensor([[0] * (w - len(rows[i])) + [1] * len(rows[i]) for i in part], device=dev)
            at, seen, got = (on.cumsum(1) - 1).clamp(min=0), DynamicCache(), []
            for a in range(0, w, 256):   # in portions: the table of its attention would be too large for the card at once
                h = model.model(input_ids=ids[:, a:a + 256], attention_mask=on[:, :a + 256], position_ids=at[:, a:a + 256], past_key_values=seen, use_cache=True).last_hidden_state[:, -1:]
            for n in range(24):
                got.append(model.lm_head(h)[:, 0].argmax(-1))
                if (torch.stack(got, 1) == tok.eos_token_id).any(1).all():
                    break
                on = torch.cat([on, on[:, -1:]], 1)
                h = model.model(input_ids=got[-1][:, None], attention_mask=on, position_ids=at[:, -1:] + n + 1, past_key_values=seen, use_cache=True).last_hidden_state
            got = [g[:g.index(tok.eos_token_id)] if tok.eos_token_id in g else g for g in torch.stack(got, 1).tolist()]
            for i, g in zip(part, got):
                said[i] = tok.decode(g, skip_special_tokens=True).split("\n")[0].strip()
            if dev.type == "mps":
                torch.mps.empty_cache()
    right = np.array([float(grade(a, c["gold"])[0]) for a, c in zip(said, chains)])
    res["Qwen reads the whole folder"] = {"right": float(right.mean()), **{f"{n} turns": float(right[long == n].mean()) for n in (2, 3, 4) if (long == n).any()}, "pieces": float(np.mean([len(r) for r in rows])), "bytes": float(np.mean([len("\n\n".join(f).encode()) for f in folders])), "each": right.tolist(), "said": said}
    print(f"Qwen reads the whole folder ({res['Qwen reads the whole folder']['pieces']:.0f} pieces, {res['Qwen reads the whole folder']['bytes']:.0f} bytes): right {right.mean():.1%} (" + ", ".join(f"{n} turns {right[long == n].mean():.1%}" for n in (2, 3, 4) if (long == n).any()) + f"); {(time.time() - t0) / 60:.1f} minutes", flush=True)
    (out / "results-reads.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    for step in ("gather", "further", "ask", "think", "know", "keep", "converse", "reads"):
        p.add_argument(f"--{step}", action="store_true", help={"further": "alone: more chains for the asker; with --ask: it practises with them, too"}.get(step))
    p.add_argument("--alike", type=int, default=500, help="with --further: at most so many chains of the same two relations")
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
    p.add_argument("--resume-every", type=int, default=0, help="with --ask: save everything every so many steps, and go on from there after an interruption (goes_on.py)")
    p.add_argument("--batch", type=int, default=32, help="turns per step (--know: 16 is enough)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--near", type=float, default=0.1, help="how much it counts that the asker's numbers are near their signs")
    p.add_argument("--teacher", type=float, default=1.0, help="how much it counts that a passage stays near its first place")
    p.add_argument("--more", type=int, default=32, help="with --know: so many messages of every kind, and half as many passages, are held against all places in every step besides")
    p.add_argument("--astray", type=float, default=0.2, help="so often the passage is a wrong one, and the right answer is that there is nothing")
    p.add_argument("--most", type=int, default=5, help="so many turns at most")
    p.add_argument("--speaks", default="", help="with --converse: a run of together.py that has practised turns, too. Its Qwen says what is wanted in sixteen signs more, its SmolLM2 answers")
    p.add_argument("--felt-into", default="20,22,24", help="with --speaks: where those sixteen are felt")
    p.add_argument("--words", default="", help="with --speaks: a run of reply.py for the pointed words alone, if the one of --speaks has not practised with them")
    p.add_argument("--read-all", action="store_true", help="with --folder: the knower has read all passages of the folder, takes the message in behind each of them, and that counts together with the search")
    p.add_argument("--deep", type=int, default=3, help="with --converse: the knower looks through so many of its best passages until one has something to say")
    p.add_argument("--signs", default="own", choices=("own", "others", "none"), help="with --converse and an asker that says everything from one look: every message gets the signs of another question, or signs that say nothing")
    p.add_argument("--with-words", action="store_true", help="with --converse --speaks: beside the signs stand all the words that the asker points at, not only the names (in the first run with it, converse-3, only for the answer, not for the search)")
    p.add_argument("--at-once", action="store_true", help="with --converse: the asker says its whole plan in the beginning, and the knower goes through it by itself")
    p.add_argument("--folder", action="store_true", help="with --converse: the knower has only the passages that belong to a question, some 20")
    p.add_argument("--start", default="", help="with --ask: a run whose asker goes on practising")
    p.add_argument("--teach", default="", help="with --ask --start: a run of together.py; what its Qwen has in mind when it is told the next question, and the asker of --start, too, becomes the goal of both kinds of signs")
    p.add_argument("--wider", type=int, default=0, help="with --start: the addition gets so many numbers wide")
    p.add_argument("--point", type=float, default=1.0, help="with --ask: how much the pointing counts")
    p.add_argument("--nothing", type=float, default=0.0, help="with --ask: so often the last answer so far is nothing, and the same question is due once more")
    p.add_argument("--composed", action="store_true", help="with --ask: the longer questions of chains.py, too")
    p.add_argument("--longer", action="store_true", help="with --ask: questions of three turns come twice in every round, those of four turns four times")
    p.add_argument("--quick", action="store_true", help="with --ask: keep every step in memory instead of taking it twice")
    p.add_argument("--plain", type=int, default=0, help="with --ask: up to about so many pieces at once every step is kept in memory, with more it is taken twice")
    p.add_argument("--parts-of", type=int, default=2, help="with --ask: every step in so many parts")
    p.add_argument("--who", default="Q", choices=("Q", "R", "U"), help="with --ask, from nothing: the asker, Qwen2.5-0.5B, or its sisters three and fourteen times as big; with --reads: the one that reads")
    p.add_argument("--signs-after", type=int, default=0, help="with --ask --teach: the signs begin after so many steps")
    p.add_argument("--plans", type=float, default=0.0, help="with --ask: so often a later turn, or the last look, comes as it would stand in a plan")
    p.add_argument("--seed", type=int, default=0, help="with --ask: the order of the turns")
    p.add_argument("--look", type=int, default=300)
    p.add_argument("--few", type=int, default=0, help="only so many of everything, for a trial")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("gather", "further", "ask", "think", "know", "keep", "converse", "reads"):
        if getattr(args, step) and not (step == "further" and args.ask):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
