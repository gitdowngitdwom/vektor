"""One model at both ends, and no words in between: does that work, and what does it change?

hand: two copies of the same model, A and B. A reads a paragraph; B gets A's raw keys and values for it, nothing trained and nothing
translated, and answers questions it has no other source for. Each of the two also with a beginning of its own: A read behind another
instruction than the one B stands behind, and the keys are only turned to their new places.

think: a model touches words twice, at the bottom (word to vector) and at the top (vector to word). Between two steps of a thought the top
picks a word and the bottom turns it back into a vector. Here that detour is cut out: the last vector goes straight back in as the next
input. The questions need two steps ("In which city does the pilot live?", two.py --data people); the examples in front show a line of facts
before each answer. What stands in place of that line:
  nothing         straight on to the answer
  words           Qwen writes the line as usual
  raw k           k steps, each fed with the last vector itself, only scaled to the length of a word's vector
  fitted k        the same through one matrix, fitted to imitate the detour (ridge, from the last vector to the mean word vector below)
  blend           the detour without the choice: the average of all words' vectors, weighted by how likely each is; until its likeliest word
                  ends the line. It still uses the language layer, but never settles on a word.
  dots k          k times the same meaningless piece: what more steps alone are worth
  one go          the examples without lines of facts, as in two.py

    python3 gpu_lock.py -- python3 -I -u wordless.py --out runs/wordless
"""
import argparse, json, random, sys, time
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import DEMO, grade, load, norm, spread
from run import POST, PRE
from two import judge, layout, questions

OTHER = "You are a careful reader. Remember what this message says, others will ask you about it.\n\n"   # A's own beginning


def interval(d, rng, groups=None):
    """Mean of d in points, 95% interval from resampling (whole groups, if given)."""
    d = np.asarray(d, float)
    if groups is None:
        m = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    else:
        names = sorted(set(groups))
        of = {g: k for k, g in enumerate(names)}
        s, n = np.zeros(len(names)), np.zeros(len(names))
        for v, g in zip(d, groups):
            s[of[g]] += v
            n[of[g]] += 1
        pick = rng.integers(0, len(names), (5000, len(names)))
        m = s[pick].sum(1) / n[pick].sum(1)
    return [round(100 * float(v), 1) for v in (d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5))]


def cache_of(kv):
    from transformers import DynamicCache
    cache = DynamicCache()
    for l, (k, v) in enumerate(kv):
        cache.update(k, v, l)
    return cache


@torch.no_grad()
def read(M, before, text):
    """M reads text behind before: [(keys, values)] per layer for the text's pieces only. Hidden pieces in front keep the sizes few."""
    ids = before + text
    gap = -len(ids) % 64
    at = torch.arange(gap + len(ids), device=M.device)[None]
    out = M.model.model(input_ids=torch.tensor([[M.eos] * gap + ids], device=M.device), attention_mask=(at >= gap).long(),
                        position_ids=(at - gap).clamp(min=0), use_cache=True).past_key_values
    return [(l.keys[:, :, gap + len(before):], l.values[:, :, gap + len(before):]) for l in out.layers]


@torch.no_grad()
def turn(M, kv, by):
    """The same keys, `by` places further on."""
    cos, sin = M.model.model.rotary_emb(kv[0][0], torch.tensor([[by]], device=M.device))
    half = lambda k: torch.cat((-k[..., k.shape[-1] // 2:], k[..., :k.shape[-1] // 2]), -1)
    return [(k * cos + half(k) * sin, v) for k, v in kv]


@torch.no_grad()
def behind(head, text):
    """A cache with these two pieces of memory, one after the other: (cache, hidden places in front, real ones)."""
    H, T = head[0][0].shape[2], text[0][0].shape[2]
    gap, kv = -(H + T) % 64, []
    for (hk, hv), (tk, tv) in zip(head, text):
        both = []
        for h, t in ((hk, tk), (hv, tv)):
            x = h.new_zeros(*h.shape[:2], gap + H + T, h.shape[3])
            x[:, :, gap:gap + H], x[:, :, gap + H:] = h, t.to(h.device, h.dtype)
            both.append(x)
        kv.append(tuple(both))
    return cache_of(kv), gap, H + T


@torch.no_grad()
def answers(M, cache, gap, P, asked, most=16):
    """Greedy answers to several questions behind one memory, and the probabilities of the first piece (as in real.py's ask)."""
    q = [M.ids(POST.format(q=x)) for x in asked]
    w, n = max(map(len, q)), len(q)
    w += -w % 8
    cache.batch_repeat_interleave(n)
    cur = torch.tensor([[M.eos] * (w - len(x)) + x for x in q], device=M.device)
    mask = torch.tensor([[0] * gap + [1] * P + [0] * (w - len(x)) + [1] * len(x) for x in q], device=M.device)
    pos = torch.tensor([[P] * (w - len(x)) + list(range(P, P + len(x))) for x in q], device=M.device)
    said, live, first = [[] for _ in q], [True] * n, None
    for _ in range(most):
        logits = M.model(input_ids=cur, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
        first = logits.float().softmax(-1) if first is None else first
        nxt = logits.argmax(-1).tolist()
        for i, tok in enumerate(nxt):
            if live[i]:
                live[i] = tok != M.eos and "\n" not in M.tok.decode([tok])
                if live[i]:
                    said[i].append(tok)
        if not any(live):
            break
        cur = torch.tensor(nxt, device=M.device)[:, None]
        mask = torch.cat([mask, mask.new_ones(n, 1)], 1)
        pos = pos[:, -1:] + 1
    return [M.tok.decode(s).strip() for s in said], first


def hand(args, A, B, out):
    sync = torch.mps.synchronize if B.device.type == "mps" else (lambda: None)
    test = spread(load("dev", 3, 1000), args.test, 5, random.Random(6))   # real.py's questions
    heads = {"same beginning": A.bos + A.ids(DEMO + PRE), "own beginning": A.bos + A.ids(OTHER + PRE)}
    before = B.bos + B.ids(DEMO + PRE)
    mine = read(B, [], before)   # all that B ever reads itself, apart from the questions
    rows, took, gaps, t0 = [], defaultdict(list), defaultdict(float), time.time()
    for n, e in enumerate(test):
        text, asked = A.ids(" " + e["text"]), [q for _, q, _ in e["qs"]]
        sync(); t = time.perf_counter()
        got = {"text": behind(mine, read(B, before, text))}
        sync(); took["B reads the text"].append(time.perf_counter() - t)
        for name, head in heads.items():
            sync(); t = time.perf_counter()
            kv = read(A, head, text)
            sync(); took["A reads the text"].append(time.perf_counter() - t); t = time.perf_counter()
            got[name] = behind(mine, turn(B, kv, len(before) - len(head)) if len(head) != len(before) else kv)
            sync(); took["handing over"].append(time.perf_counter() - t)
        got["nothing"] = behind(mine, read(B, before, B.ids(" No text is available.")))
        first = None
        for name, (cache, gap, P) in got.items():
            said, p = answers(B, cache, gap, P, asked)
            first = p if first is None else first
            gaps[name] = max(gaps[name], (p - first).abs().max().item())
            for (qid, q, gold), s in zip(e["qs"], said):
                right, f1, em = grade(s, gold)
                rows.append({"part": "hand", "route": name, "id": qid, "title": e["title"], "q": q, "said": s, "right": bool(right), "f1": f1})
        if n % 24 == 23:
            print(f"{n + 1} paragraphs, {time.time() - t0:.0f} s", flush=True)
    res, by = {}, defaultdict(dict)
    for r in rows:
        by[r["route"]][r["id"]] = r
    rng, ids = np.random.default_rng(0), list(by["text"])
    for name in by:
        res[name] = {"right": interval([by[name][i]["right"] for i in ids], rng, [by[name][i]["title"] for i in ids]),
                     "same answer as from the text": sum(by[name][i]["said"] == by["text"][i]["said"] for i in ids), "of": len(ids),
                     "minus text": interval([by[name][i]["right"] - by["text"][i]["right"] for i in ids], rng, [by[name][i]["title"] for i in ids]),
                     "largest difference of a first piece's probability": gaps[name]}
        print(f"  {name}: {res[name]}", flush=True)
    res["ms"] = {k: round(1000 * float(np.median(v)), 1) for k, v in took.items()}
    print(f"  milliseconds, median: {res['ms']}", flush=True)
    return res, rows


@torch.no_grad()
def fit(M, texts, weight=1e-2):
    """One matrix (and offset) from the last vector to what the detour through the words would feed in on average; the length of the
    vectors of the words in these texts; R2 on every tenth text."""
    E, X, Y, held, size = M.emb.weight.float(), [], [], [], []
    for k, t in enumerate(texts):
        ids = M.ids(" " + t)[:256]
        ids = ids[:len(ids) - len(ids) % 32]
        if not ids:
            continue
        h = M.model.model(input_ids=torch.tensor([ids], device=M.device)).last_hidden_state[0].float()
        y = torch.cat([(p @ E.T).softmax(-1) @ E for p in h.split(64)])
        X.append(h.cpu().double()), Y.append(y.cpu().double()), held.append(torch.full((len(ids),), k % 10 == 9))
        size.append(E[torch.tensor(ids, device=M.device)].norm(dim=-1).cpu())
    X, Y, held = torch.cat(X), torch.cat(Y), torch.cat(held)
    x, y = X[~held], Y[~held]
    mx, my = x.mean(0), y.mean(0)
    C = (x - mx).T @ (x - mx)
    W = torch.linalg.solve(C + weight * C.diagonal().mean() * torch.eye(len(C), dtype=C.dtype), (x - mx).T @ (y - my))
    left = ((X[held] - mx) @ W + my - Y[held]).pow(2).sum() / (Y[held] - Y[held].mean(0)).pow(2).sum()
    to = lambda v: v.float().to(M.device)
    # is the last vector anything like the vector of the word it is about to say? (cosines; "another word": that of a word said elsewhere)
    h = X[held].float()
    said = torch.cat([E[(p.to(M.device) @ E.T).argmax(-1)].cpu() for p in h.split(64)])
    cos = lambda a: torch.nn.functional.cosine_similarity(a, said, dim=-1).mean().item()
    like = {"last vector": cos(h), "through the matrix": cos(((X[held] - mx) @ W + my).float()), "blend": cos(Y[held].float()),
            "another word": cos(said[torch.randperm(len(said), generator=torch.Generator().manual_seed(0))])}
    return to(W), to(my - mx @ W), torch.cat(size).mean().item(), 1 - left.item(), {**{k: round(v, 3) for k, v in like.items()}, "length of the last vector": round(h.norm(dim=-1).mean().item(), 2)}


def think(args, M, out):
    items = questions(Namespace(data="people", n=args.n, split="test", steps=2, seed=args.seed, kinds="comparison,bridge"))   # those of runs/people-two-final
    E = M.emb.weight.float()
    texts = [e["text"] for e in spread(load("train", 1, 1000), args.fit, 1, random.Random(1))]
    W, b, size, r2, like = fit(M, texts)
    print(f"the matrix in place of the language layer: R2 {r2:.3f} on held-out texts; a word's vector is {size:.2f} long; likeness to the vector of the "
          f"word about to be said: {like}", flush=True)
    ends = torch.tensor(["\n" in s for s in M.tok.batch_decode([[i] for i in range(len(M.tok))])] + [True] * (E.shape[0] - len(M.tok)), device=M.device)
    ends[M.eos] = True
    stop, line = M.ids(".\n"), M.ids("Answer:")
    assert len(stop) == 1, stop
    dots = E[M.ids(" ...")[0]]
    word = lambda h: (h.float() @ E.T).argmax(-1)
    ways = {"words": lambda h: E[word(h)], "raw": lambda h: h * size / h.norm(dim=-1, keepdim=True), "fitted": lambda h: h @ W + b,
            "blend": lambda h: (h @ E.T).softmax(-1) @ E, "dots": lambda h: dots.expand(len(h), -1)}
    plan = [("nothing", "words", 0, False), ("words", "words", 40, True), ("blend", "blend", 40, True), ("fitted, to the end of the line", "fitted", 40, True)]
    plan += [(f"{w} {k}", w, k, False) for w in ("raw", "fitted", "dots") for k in (1, 2, 4, 8, 16)]
    prompt = {}
    for facts in (False, True):
        head, ask, _ = layout("chat", facts)
        prompt[facts] = [M.ids(head) + M.ids(" " + "\n".join(e["texts"])) + M.ids(ask.format(q=e["q"])) for e in items]
    wide = max(len(p) for ps in prompt.values() for p in ps)
    wide += -wide % 64
    rows, took, t0 = [], defaultdict(float), time.time()
    sync = torch.mps.synchronize if M.device.type == "mps" else (lambda: None)

    @torch.no_grad()
    def step(cache, mask, pos, x):
        """One more input for every row: x [rows, pieces, size]; all pieces count."""
        n = x.shape[1]
        mask = torch.cat([mask, mask.new_ones(len(x), n)], 1)
        at = pos[:, None] + torch.arange(1, n + 1, device=M.device)
        h = M.model.model(inputs_embeds=x.to(M.dtype), attention_mask=mask, position_ids=at, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
        return mask, at[:, -1], h.float()

    @torch.no_grad()
    def start(ps):
        ids = torch.tensor([[M.eos] * (wide - len(p)) + p for p in ps], device=M.device)
        mask = torch.tensor([[0] * (wide - len(p)) + [1] * len(p) for p in ps], device=M.device)
        got = M.model.model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp(min=0), use_cache=True)
        return [(l.keys, l.values) for l in got.past_key_values.layers], mask, mask.sum(1) - 1, got.last_hidden_state[:, -1].float()

    @torch.no_grad()
    def write(cache, mask, pos, h, most=12):
        said, live = [[] for _ in h], [True] * len(h)
        for _ in range(most):
            w = word(h)
            for i, t in enumerate(w.tolist()):
                live[i] = live[i] and not ends[t].item()
                if live[i]:
                    said[i].append(t)
            if not any(live):
                break
            mask, pos, h = step(cache, mask, pos, E[w][:, None])
        return [M.tok.decode(s).strip() for s in said]

    def note(route, part, said, **more):
        for k, (i, s) in enumerate(zip(part, said)):
            e = items[i]
            right = judge(s, e["a"])[0] and not any(f" {norm(o)} " in f" {norm(s)} " for o in e["other"])
            rows.append({"part": "think", "route": route, "id": e["id"], "q": e["q"], "gold": e["a"], "said": s, "right": right, **{a: v[k] for a, v in more.items()}})

    plain = []   # the lines of facts of the first questions as transformers itself writes them: the loop below must write the same
    for p in prompt[True][:8]:
        new = M.model.generate(torch.tensor([p], device=M.device), attention_mask=torch.ones(1, len(p), dtype=torch.long, device=M.device), max_new_tokens=40,
                               do_sample=False, repetition_penalty=1.0, pad_token_id=M.eos)[0, len(p):].tolist()
        plain.append(M.tok.decode(new[:next((k for k, t in enumerate(new) if ends[t]), len(new))]))

    for b0 in range(0, len(items), args.batch):
        part = range(b0, min(b0 + args.batch, len(items)))
        kv, mask, pos, h = start([prompt[False][i] for i in part])
        note("one go", part, write(cache_of(kv), mask, pos, h))
        kv, mask0, pos0, h0 = start([prompt[True][i] for i in part])
        for route, way, k, until in plan:
            sync(); t = time.perf_counter()
            cache, mask, pos, h = cache_of(kv), mask0, pos0, h0
            live, seen = torch.ones(len(h), dtype=torch.bool, device=M.device), [[] for _ in h]
            for _ in range(k):
                w = word(h)
                if until:
                    live = live & ~ends[w]
                    if not live.any():
                        break
                for i, (t_, l) in enumerate(zip(w.tolist(), live.tolist())):
                    if l:
                        seen[i].append(t_)
                was = pos, h
                mask, pos, h = step(cache, mask, pos, ways[way](h)[:, None])
                mask[:, -1] = live.long()   # a row that is through no longer moves
                pos, h = torch.where(live, pos, was[0]), torch.where(live[:, None], h, was[1])
            mask, pos, h = step(cache, mask, pos, E[torch.tensor(stop + line, device=M.device)].expand(len(h), -1, -1))
            note(route, part, write(cache, mask, pos, h), steps=[len(s) for s in seen], thought=[M.tok.decode(s) for s in seen])
            sync(); took[route] += time.perf_counter() - t
        del cache, kv
        if b0 == 0:
            mine = [r["thought"] for r in rows if r["route"] == "words"][:8]
            print(f"lines of facts as transformers writes them: {sum(a == z for a, z in zip(mine, plain))} of {len(plain)} the same; e.g. {plain[0]!r}", flush=True)
        print(f"{part[-1] + 1} questions, {time.time() - t0:.0f} s", flush=True)
    res, by = {"R2 of the matrix": r2, "length of a word's vector": size, "likeness to the vector of the word about to be said": like}, defaultdict(dict)
    for r in rows:
        by[r["route"]][r["id"]] = r
    rng, ids = np.random.default_rng(0), [e["id"] for e in items]
    for route in by:
        d = [by[route][i]["right"] for i in ids]
        res[route] = {"right": interval(d, rng), "minus nothing": interval([by[route][i]["right"] - by["nothing"][i]["right"] for i in ids], rng),
                      "minus one go": interval([by[route][i]["right"] - by["one go"][i]["right"] for i in ids], rng),
                      "steps": round(float(np.mean([by[route][i].get("steps", 0) for i in ids])), 1), "ms per question": round(1000 * took[route] / len(ids), 1)}
        print(f"  {route}: {res[route]}", flush=True)
    return res, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Q")
    p.add_argument("--parts", default="hand,think")
    p.add_argument("--test", type=int, default=96, help="hand: paragraphs (up to five questions each)")
    p.add_argument("--n", type=int, default=400, help="think: questions")
    p.add_argument("--fit", type=int, default=400, help="think: texts to fit the matrix on")
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    from hub import Party
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    B, res, rows = Party(args.model, 0.5, torch.float32), {}, []
    for part in args.parts.split(","):
        if part == "hand":
            A = Party(args.model, 0.5, torch.float32)   # a second copy of its own, so that nothing can leak
            assert A.model is not B.model
            res[part], got = hand(args, A, B, out)
            del A
        else:
            res[part], got = think(args, B, out)
        rows += got
        (out / "results.json").write_text(json.dumps(res, indent=1))
        (out / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("done", flush=True)


if __name__ == "__main__":
    main()
