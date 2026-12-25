"""Searching a whole library with one thought: what Qwen's attention heads search with at the end of a question, held against the memories of all passages at once.

In library.py the reader goes through every passage with every question (20 minutes for 60 questions and 715 passages). But each of its attention heads already searches with a
vector of 64 numbers, and every place of a memory has a key for it. So here the reader takes in the question once, with no text in front of it, and the vectors of a few heads are
its request. Whoever holds the memories multiplies them with all keys at once; no reader has to look at any passage. A passage counts as much as the attention it would get if the
whole library stood in front of the reader.

    python3 -I seek.py --out runs/seek --choose     # which heads find the right one of 500 paragraphs (SQuAD's training half), and how to add them up
    python3 -I seek.py --out runs/seek --squad      # 175 paragraphs of the other half, against word search and two search models
    python3 -I seek.py --out runs/seek --papers     # the ten papers in full: 60 questions, 715 passages

That does not work: attention compares the places of one text, not texts. So the second way is learned, with both models as they are (--learn): one matrix turns Qwen's states at the
end of the question into a request (as many numbers as before), another one gives every place of a memory its key; a passage counts as much as its best matching places. It
practises on people's questions about SQuAD paragraphs (the right one among others, also of the same article) and on Qwen's own questions about study abstracts.

    python3 -I seek.py --out runs/seek-learned --learn
    python3 -I seek.py --out runs/seek-learned --squad --papers

The third way (--want) takes the request that fetches an answer's places from a memory (want.py --alone --among 8) and holds it against every place of the whole library: the passage with
the best place is the one, and the place is known, too.

    python3 -I seek.py --out runs/seek-want --want runs/want-library/want.pt --squad --papers
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from own import angles, layers, turned
from real import load, pieces

END, GAP = 1000, 20   # the question's last piece stands at this position, a passage ends this many pieces before it (only the distance between the two counts)
DEPTHS, WIDE = (10, 14, 18, 22), 256   # what the learned search reads: the reader's states before these layers, and so many of a memory's strongest components


def at_the_end(R, asks, head, take):
    """What take(layer, states) makes of the reader's states at the last piece of each question, layer by layer. In front of it stands only the reader's own beginning."""
    import torch
    model, before = R.model.model, R.bos + R.ids(head)
    ids = [before + a for a in asks]
    w = max(map(len, ids))
    w += -w % 16
    rows, end, got = torch.arange(len(ids), device=R.device), torch.tensor([len(x) - 1 for x in ids], device=R.device), []

    def look(l, x):
        y = take(l, x[rows, end])
        if y is not None:
            got.append(y)
    cos, sin = angles(model.rotary_emb.inv_freq.float(), torch.arange(w, device=R.device)[None])
    layers(model, model.embed_tokens(torch.tensor([x + [R.eos] * (w - len(x)) for x in ids], device=R.device)), cos, sin, look=look)
    return got


def thoughts(R, asks, head):
    """What every head searches with there [questions, layers, heads, size]."""
    import torch
    model = R.model.model

    def take(l, x):
        if l < len(model.layers):
            a = model.layers[l].self_attn
            return a.q_proj(model.layers[l].input_layernorm(x)).view(len(x), -1, a.head_dim)
    cos, sin = angles(model.rotary_emb.inv_freq.float(), torch.tensor([END], device=R.device))
    return turned(torch.stack(at_the_end(R, asks, head, take), 1), cos[0], sin[0])


def minds(R, asks, head):
    """The reader's states there, at DEPTHS [questions, depths * size]: what a learned request is made of."""
    import torch
    import torch.nn.functional as F
    return torch.cat(at_the_end(R, asks, head, lambda l, x: F.layer_norm(x.float(), (x.shape[-1],)) if l in DEPTHS else None), 1)


class Library:
    """The keys of all passages' memories, side by side."""

    def __init__(self, m, texts):
        """m: a memory.Memories (the sender's reading as the reader's keys and values)."""
        import torch
        R, keys, owner, at = m.R, [], [], []
        for j, text in enumerate(texts):
            k = torch.stack([a for a, _ in m.translate(m.states(text))], 1)   # [places, layers, groups * size]
            keys.append(k.view(len(k), k.shape[1], -1, 64))
            owner += [j] * len(k)
            at += range(END - GAP - len(k), END - GAP)
        self.n, self.owner, self.R = len(texts), torch.tensor(owner, device=R.device), R
        cos, sin = angles(R.model.model.rotary_emb.inv_freq.float(), torch.tensor([at], device=R.device))
        self.keys = turned(torch.cat(keys), cos[0, 0][:, None, None], sin[0, 0][:, None, None]).half()   # [all places, layers, groups, size]
        self.per = R.model.model.layers[0].self_attn.num_key_value_groups

    def attention(self, q, heads):
        """log of the attention every passage would get from each head [questions, heads, passages], and its strongest single place. q: thoughts of some questions; heads: [(layer, head)]."""
        import torch
        out, top = [], []
        for l, h in heads:
            s = (q[:, l, h].float() @ self.keys[:, l, h // self.per].float().T) / 8
            high = s.max(1, keepdim=True).values
            mass = torch.zeros(len(q), self.n, device=s.device).index_add_(1, self.owner, (s - high).exp())
            out.append((mass / mass.sum(1, keepdim=True)).clamp(min=1e-12).log())
            top.append(torch.full((len(q), self.n), -1e9, device=s.device).scatter_reduce_(1, self.owner.expand(len(q), -1), s, "amax"))
        return torch.stack(out, 1), torch.stack(top, 1)


RULES = {   # from [questions, heads, passages] to one score per passage
    "attention, averaged": lambda mass, top: mass.exp().mean(1),
    "log attention, averaged": lambda mass, top: mass.mean(1),
    "strongest place, averaged": lambda mass, top: ((top - top.mean(2, keepdim=True)) / top.std(2, keepdim=True)).mean(1)}


class Seeker:
    """The learned search: heads * 64 numbers per question, a key of the same size for every place."""

    def __init__(self, device, heads=5, size=0, path=None):
        import torch
        if path:
            z = torch.load(path)
            self.heads, self.q, self.k, self.warm = z["heads"], *(z[n].to(device) for n in ("q", "k", "warm"))
        else:
            g = torch.Generator().manual_seed(0)
            self.heads = heads
            self.q, self.k = ((torch.randn(n, heads * 64, generator=g) / math.sqrt(n)).to(device).requires_grad_() for n in (size, WIDE))
            self.warm = torch.tensor([1.0, 0.0], device=device, requires_grad=True)   # how sharply places are told apart, and how much a passage's length is taken off

    def score(self, q, k, there):
        """q: minds [questions, size]; k: the memories' components [passages, places, WIDE]; there: [passages, places]. Returns [questions, passages]."""
        import torch
        a, b = (q @ self.q).view(len(q), self.heads, 64), (k @ self.k).view(*k.shape[:2], self.heads, 64)
        s = torch.einsum("qhd,pnhd->qhpn", a, b) / 8 * self.warm[0].exp()
        return (s.masked_fill(~there, -1e4).logsumexp(-1) - self.warm[1] * there.sum(1).float().log()).mean(1)


def ranks(score, gold):
    """At which place the first right passage comes, per question (0: first)."""
    order = np.argsort(-score, axis=1, kind="stable")
    return np.array([min(np.flatnonzero(order[i] == g)[0] for g in gs) for i, gs in enumerate(gold)])


def rates(r):
    return {"first": float(np.mean(r < 1)), "among 3": float(np.mean(r < 3)), "among 10": float(np.mean(r < 10)), "among 30": float(np.mean(r < 30))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--choose", action="store_true")
    p.add_argument("--learn", action="store_true")
    p.add_argument("--squad", action="store_true")
    p.add_argument("--papers", action="store_true")
    p.add_argument("--want", default="", help="a request that fetches places (want.py --alone)")
    p.add_argument("--articles", type=int, default=100)
    p.add_argument("--per", type=int, default=5, help="paragraphs per article")
    p.add_argument("--texts", type=int, default=6000, help="with --learn: so many SQuAD paragraphs, and half as many abstracts")
    p.add_argument("--heads", type=int, default=5)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    if args.cpu:
        import run
        run.pick_device = lambda: torch.device("cpu")
    from protocol import Line
    from sound import Code
    from vote import PROMPTS, Reader, memories, patch
    patch()
    torch.set_grad_enabled(False)
    out, key = Path(args.out), args.memory.split(":")[1]
    out.mkdir(parents=True, exist_ok=True)
    reader = Reader(key, torch.float32, "three")
    m, = memories(args.memory, {key: reader}).values()
    R, head, code = reader.R, PROMPTS["one"][0], Code(m, [], Path(f"runs/sound-code-{key}.pt"))
    line, loud = Line(code, WIDE), code.power[:WIDE] ** 0.25
    ask = lambda q: R.ids(reader.ask.format(q=q))
    components = lambda text: (line.send(code.flat(m.translate(m.states(text))), WIDE) / loud).half().cpu()   # each about equally strong

    def side_by_side(xs):
        """Memories of different lengths as one block, and which places are there."""
        n = max(map(len, xs))
        return torch.stack([torch.cat([x, x.new_zeros(n - len(x), x.shape[1])]) for x in xs]).to(R.device).float(), torch.tensor([[i < len(x) for i in range(n)] for x in xs], device=R.device)

    def shelf(split, seed):
        """Some paragraphs of some articles, and two questions about each."""
        rng, arts = random.Random(seed), {t: ps for t, ps in load(split, 2, 1000).items()}
        texts, qs = [], []
        for t in rng.sample(sorted(arts), min(args.articles, len(arts))):
            for e in rng.sample(arts[t], min(args.per, len(arts[t]))):
                qs += [{"q": q, "gold": [len(texts)], "title": t} for _, q, _ in rng.sample(e["qs"], 2)]
                texts.append(e["text"])
        return texts, qs

    def seek(texts, qs, heads):
        """[questions, heads, passages] twice (see Library.attention)."""
        lib = Library(m, texts)
        got = [[x.cpu() for x in lib.attention(thoughts(R, [ask(x["q"]) for x in qs[c:c + 50]], head), heads)] for c in range(0, len(qs), 50)]
        return [torch.cat(x) for x in zip(*got)]

    def learned(seeker, kept, qs, chunk=64):
        """The learned search's scores [questions, passages]; kept: the passages' components."""
        q = torch.cat([minds(R, [ask(x["q"]) for x in qs[c:c + 50]], head) for c in range(0, len(qs), 50)])
        return torch.cat([seeker.score(q, *side_by_side(kept[c:c + chunk])).cpu() for c in range(0, len(kept), chunk)], 1).numpy()

    if args.choose:
        texts, qs = shelf("train", 21)
        every = [(l, h) for l in range(len(R.model.model.layers)) for h in range(R.model.config.num_attention_heads)]
        mass, top = seek(texts, qs, every)
        gold, titles = [x["gold"] for x in qs], sorted({x["title"] for x in qs})
        half = np.array([x["title"] in set(titles[::2]) for x in qs])
        one = [ranks(mass[:, i].numpy(), gold) for i in range(len(every))]
        order = np.argsort(-np.array([np.mean(1 / (1 + r[half])) for r in one]))
        print(f"{len(texts)} paragraphs, {len(qs)} questions; single heads that find the right one best: " + ", ".join(f"{every[i][0]}.{every[i][1]} {np.mean(one[i][~half] < 1):.0%}" for i in order[:12]), flush=True)
        table = {}
        for k in (1, 3, 5, 10, 20, 40):
            for rule, f in RULES.items():
                r = ranks(f(mass[:, order[:k]], top[:, order[:k]]).numpy(), gold)
                table[(k, rule)] = np.mean(1 / (1 + r[half]))
                print(f"  the best {k}, {rule}: {', '.join(f'{a} {b:.1%}' for a, b in rates(r[~half]).items())}", flush=True)
        k, rule = max(table, key=table.get)
        (out / "heads.json").write_text(json.dumps({"heads": [every[i] for i in order[:k]], "rule": rule}))
        print(f"taken (best on the other half of the articles): {k} heads, {rule}", flush=True)
        return

    if args.learn:
        (out / "config.json").write_text(json.dumps(vars(args), indent=1))
        rng, arts, piles, t0 = random.Random(31), load("train", 1, 1000), {"squad": [], "abstracts": []}, time.time()
        names = rng.sample(sorted(arts), len(arts))
        held, names = names[:25], names[25:]
        while names and sum(map(len, piles["squad"])) < args.texts:   # groups of paragraphs of one article
            ps = arts[names.pop()]
            piles["squad"].append([{"text": e["text"], "qs": [q for _, q, _ in e["qs"][:3]]} for e in rng.sample(ps, min(16, len(ps)))])
        got = [{"text": e["text"], "qs": [r["q"] for r in e["rows"] if r["kind"] == "own"]} for f in ("c0", "c1") for e in torch.load(f"runs/asks/abstracts-{f}.pt")["items"]]
        piles["abstracts"] = [[e for e in got[i:i + 4] if e["qs"]] for i in range(0, min(len(got), args.texts // 2), 4)]   # asks.py goes through them in fours on a similar topic
        watch = [{"text": e["text"], "q": q, "title": t} for t in held for e in rng.sample(arts[t], min(12, len(arts[t]))) for _, q, _ in e["qs"][:2]]
        texts = list(dict.fromkeys(x["text"] for x in watch))
        kept, qs = [components(t) for t in texts], [{"q": x["q"], "gold": [texts.index(x["text"])]} for x in watch]
        for kind, groups in piles.items():
            for n, group in enumerate(groups):
                for e in group:
                    e["k"] = components(e["text"])
                if n % 20 == 0 and R.device.type == "mps":
                    torch.mps.empty_cache()
            flat = [(e, q) for g in groups for e in g for q in e["qs"]]
            for c in range(0, len(flat), 64):
                for (e, _), x in zip(flat[c:c + 64], minds(R, [ask(q) for _, q in flat[c:c + 64]], head).half().cpu()):
                    e.setdefault("m", []).append(x)
            print(f"{kind}: {sum(map(len, groups))} texts in {len(groups)} groups, {len(flat)} questions, {(time.time() - t0) / 60:.1f} minutes", flush=True)
        seeker = Seeker(R.device, args.heads, len(piles["squad"][0][0]["m"][0]))
        opt = torch.optim.AdamW([{"params": [seeker.q, seeker.k], "weight_decay": 0.01}, {"params": [seeker.warm], "weight_decay": 0.0}], lr=args.lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
        t0, mean, gold = time.time(), None, [x["gold"] for x in qs]
        for step in range(1, args.steps + 1):
            batch = [e for kind, n in (("squad", 8), ("abstracts", 8)) for g in rng.sample(piles[kind], n) for e in rng.sample(g, min(4, len(g)))]
            with torch.enable_grad():
                q = torch.stack([rng.choice(e["m"]) for e in batch]).to(R.device).float()
                s = seeker.score(torch.nn.functional.dropout(q, 0.1), *side_by_side([e["k"] for e in batch]))
                loss = torch.nn.functional.cross_entropy(s, torch.arange(len(batch), device=R.device))
                opt.zero_grad()
                loss.backward()
            opt.step()
            sched.step()
            mean = loss.detach() if mean is None else 0.98 * mean + 0.02 * loss.detach()
            if step % 1000 == 0 or step == 200:
                r = rates(ranks(learned(seeker, kept, qs), gold))
                print(f"step {step}: loss {mean.item():.3f}; {len(kept)} paragraphs of {len(held)} other articles: " + ", ".join(f"{a} {b:.1%}" for a, b in r.items()) + f"; {(time.time() - t0) / step * 1000:.0f} ms per step", flush=True)
        torch.save({"heads": seeker.heads, **{n: getattr(seeker, n).detach().cpu() for n in ("q", "k", "warm")}}, out / "seeker.pt")
        print("done", flush=True)
        return

    from library import SEARCH, bm25, close
    for name in [x for x in ("squad", "papers") if getattr(args, x)]:
        if name == "papers":
            folder = Path("data/papers")
            sources, questions = (json.load(open(folder / f"{x}.json")) for x in ("sources", "questions"))
            texts, at = [], {}
            for s in sources:
                for j, t in enumerate(s["parts"]):
                    at[(s["n"], j)] = len(texts)
                    texts.append(f"{s['title']}{' (' + t['section'] + ')' if 'section' in t else ''}: {t['text']}")   # as in library.py
            qs = [{"q": q["q"], "gold": [at[(q["sources"][0], j)] for j in q["passages"]]} for q in questions]
        else:
            texts, qs = shelf("dev", 22)
        gold, asks, res = [x["gold"] for x in qs], [x["q"] for x in qs], {"passages": len(texts), "questions": len(qs)}
        if args.want:
            from want import Want, spelled
            kept, want = [components(t) for t in texts], Want(R.device, args.want)
            if want.spells:
                kept = [spelled(k, pieces(m.S.tok, t)[0]) for k, t in zip(kept, texts)]
            t0 = time.perf_counter()
            score = want.search(R, [ask(x["q"]) for x in qs], kept)
            res["ms per question"] = round(1000 * (time.perf_counter() - t0) / len(qs), 1)
        elif (out / "seeker.pt").exists():
            kept, seeker = [components(t) for t in texts], Seeker(R.device, path=out / "seeker.pt")
            t0 = time.perf_counter()
            score = learned(seeker, kept, qs)
            res["ms per question"] = round(1000 * (time.perf_counter() - t0) / len(qs), 1)
        else:
            about = json.loads((out / "heads.json").read_text())
            score = RULES[about["rule"]](*seek(texts, qs, [tuple(x) for x in about["heads"]])).numpy()
        word, z = bm25(asks, texts), lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
        res["a thought"], res["word search (BM25)"] = rates(ranks(score, gold)), rates(ranks(word, gold))
        for w in ("MiniLM", "bge", "ColBERT", "ColBERT small"):
            res[f"a search model ({w})"] = rates(ranks(close(w, asks, texts, "cpu")[0], gold))
        res["a thought and word search together"] = rates(ranks(z(score) + z(word), gold))
        np.savez_compressed(out / f"scores-{name}.npz", thought=score, words=word)
        (out / f"results-{name}.json").write_text(json.dumps(res, indent=1))
        print(name, flush=True)
        for a, b in res.items():
            print(f"  {a}: " + (", ".join(f"{x} {y:.1%}" for x, y in b.items()) if isinstance(b, dict) else str(b)), flush=True)


if __name__ == "__main__":
    main()
