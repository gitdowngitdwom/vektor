"""Can a frozen model learn to think without words? One matrix between its last vector and its next input (wordless.py's cut), trained.

Everything in the model stays as it is. In front of the answer stand k silent steps: the model's last vector goes through the matrix and comes
back in as its next input. The matrix starts as wordless.py's fitted one (an imitation of the detour through the words) and learns from
nothing but the answers to made-up two-step questions ("Which country does the person who plays the cello come from?"; drills.py's names
and facts). Scored on two.py's people: other names, only jobs and cities, which the training never mentions.

The rival (--what steps): k learned vectors in the same places, the same for every question. Whatever they gain comes from training and from
more room, not from a thought that is handed on; the matrix has to beat them.

    python3 gpu_lock.py -- python3 -I -u teach.py --out runs/teach-matrix --what matrix --k 4
    python3 gpu_lock.py -- python3 -I -u teach.py --out runs/teach-steps --what steps --k 4
"""
import argparse, json, random, sys, time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drills import FIRST, PEOPLE
from real import load, norm, spread
from two import judge, layout, questions
from wordless import cache_of, fit, interval

TITLES = "Club list|Register|Notebook|Card index|Guest book|Class list|Diary|Index".split("|")


def chain(rng):
    """Two texts about the same people, one kind of fact each, every list in an order of its own; a question that needs both."""
    (sa, _, _, va), (sb, qb, _, vb) = rng.sample(PEOPLE, 2)
    who, n = None, rng.randint(2, 5)
    who = rng.sample(FIRST, n)
    def values(value):
        vs = []
        while len(vs) < n:
            v = value(rng)
            if v not in vs:
                vs.append(v)
        return vs
    a, b, k = values(va), values(vb), rng.randrange(n)
    texts = [" ".join(rng.choice(says).format(n=who[i], v=vs[i]) for i in rng.sample(range(n), n)) for says, vs in ((sa, a), (sb, b))]
    says = sa[0].format(n="@", v=a[k]).rstrip(".")   # "@ plays the cello", "@'s favourite dish is noodles"
    person = "the person whose " + says[len("@'s "):] if says.startswith("@'s ") else "the person who " + says[len("@ "):]
    texts = [f"{t}: {x[0].upper() + x[1:]}" for t, x in zip(rng.sample(TITLES, 2), texts)]
    rng.shuffle(texts)
    return {"texts": texts, "q": qb.format(n=person), "a": b[k], "other": [v for v in b if v != b[k]]}


class Silent:
    """A model with k silent steps between a question and its answer."""

    def __init__(self, M, k, what, texts):
        self.M, self.k, self.what = M, k, what
        self.E = M.emb.weight.float()
        self.W, self.b, self.size, _, _ = fit(M, texts)
        self.unit = self.size / M.dim ** 0.5
        shape = (M.dim, M.dim) if what == "matrix" else (k, M.dim)
        self.D = torch.zeros(shape, device=M.device, requires_grad=True)
        self.dots = self.E[M.ids(" ...")[0]]
        head, ask, _ = layout("chat", True)
        self.ask, self.tail = ask, M.ids(".\n") + M.ids("Answer:")
        ids = M.ids(head)
        with torch.no_grad():   # the examples in front, read once
            got = M.model.model(input_ids=torch.tensor([ids], device=M.device), use_cache=True).past_key_values
        self.head, self.H = [(l.keys, l.values) for l in got.layers], len(ids)

    def way(self, h, t):
        if self.what == "steps":
            return self.dots + self.unit * self.D[t].expand(len(h), -1)
        return h @ self.W + self.b + self.unit * (h * (self.M.dim ** 0.5 / h.norm(dim=-1, keepdim=True)) @ self.D)

    def step(self, x):
        n = x.shape[1]
        self.mask = torch.cat([self.mask, self.mask.new_ones(len(x), n)], 1)
        at = self.pos[:, None] + torch.arange(1, n + 1, device=self.M.device)
        self.pos = at[:, -1]
        return self.M.model.model(inputs_embeds=x.to(self.M.dtype), attention_mask=self.mask, position_ids=at, past_key_values=self.cache,
                                  use_cache=True).last_hidden_state.float()

    def ponder(self, items, k=None):
        """Up to the last silent step; what comes next goes through step()."""
        M, part = self.M, [self.M.ids(" " + "\n".join(e["texts"])) + self.M.ids(self.ask.format(q=e["q"])) for e in items]
        w = max(map(len, part))
        w += -w % 32
        with torch.no_grad():
            self.cache = cache_of([(k_.expand(len(part), -1, -1, -1), v.expand(len(part), -1, -1, -1)) for k_, v in self.head])
            self.mask = torch.tensor([[1] * self.H + [0] * (w - len(p)) + [1] * len(p) for p in part], device=M.device)
            at = torch.tensor([[self.H] * (w - len(p)) + list(range(self.H, self.H + len(p))) for p in part], device=M.device)
            h = M.model.model(input_ids=torch.tensor([[M.eos] * (w - len(p)) + p for p in part], device=M.device), attention_mask=self.mask,
                              position_ids=at, past_key_values=self.cache, use_cache=True).last_hidden_state[:, -1].float()
            self.pos = at[:, -1]
        self.path = [h]
        for t in range(self.k if k is None else k):
            h = self.step(self.way(h, t)[:, None])[:, -1]
            self.path.append(h)

    def loss(self, items):
        self.ponder(items)
        gold = [self.M.ids(" " + e["a"]) + [self.M.eos] for e in items]
        w = max(map(len, gold))
        w += -w % 4
        ids = torch.tensor([self.tail + g + [self.M.eos] * (w - len(g)) for g in gold], device=self.M.device)
        h = self.step(self.E[ids[:, :-1]])[:, len(self.tail) - 1:]
        want = torch.tensor([g + [-100] * (w - len(g)) for g in gold], device=self.M.device)
        keep = want.ne(-100)
        return F.cross_entropy(h[keep] @ self.E.T, want[keep])

    @torch.no_grad()
    def answers(self, items, most=10, k=None):
        self.ponder(items, k)
        h = self.step(self.E[torch.tensor(self.tail, device=self.M.device)].expand(len(items), -1, -1))[:, -1]
        said, live = [[] for _ in items], [True] * len(items)
        for _ in range(most):
            w = (h @ self.E.T).argmax(-1)
            for i, t in enumerate(w.tolist()):
                live[i] = live[i] and t != self.M.eos and "\n" not in self.M.tok.decode([t])
                if live[i]:
                    said[i].append(t)
            if not any(live):
                break
            h = self.step(self.E[w][:, None])[:, -1]
        words = [(p @ self.E.T).argmax(-1).tolist() for p in self.path]
        return [self.M.tok.decode(s).strip() for s in said], [[self.M.tok.decode([w[i]]) for w in words] for i in range(len(items))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Q")
    p.add_argument("--what", default="matrix", choices=["matrix", "steps"])
    p.add_argument("--k", type=int, default=4, help="silent steps")
    p.add_argument("--steps", type=int, default=600, help="training steps")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n", type=int, default=400, help="test questions (two.py's people)")
    p.add_argument("--fit", type=int, default=400)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    from hub import Party
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    M = Party(args.model, 0.5, torch.float32)
    S = Silent(M, args.k, args.what, [e["text"] for e in spread(load("train", 1, 1000), args.fit, 1, random.Random(1))])
    rng, wrng = random.Random(args.seed), random.Random(args.seed + 1000)
    watch = [chain(wrng) for _ in range(64)]
    test = questions(Namespace(data="people", n=args.n, split="test", steps=2, seed=1, kinds="comparison,bridge"))
    opt = torch.optim.AdamW([S.D], lr=args.lr, weight_decay=0.0)
    log, t0 = open(out / "log.jsonl", "w"), time.time()

    def right(said, e):
        return judge(said, e["a"])[0] and not any(f" {norm(o)} " in f" {norm(said)} " for o in e["other"])

    def score(items):
        got = [x for i in range(0, len(items), 40) for x in zip(*S.answers(items[i:i + 40]))]
        return [{"q": e["q"], "gold": e["a"], "said": s, "thought": t, "right": bool(right(s, e))} for e, (s, t) in zip(items, got)]

    def look(step):
        with torch.no_grad():
            loss = float(np.mean([S.loss(watch[i:i + 16]).item() for i in range(0, len(watch), 16)]))
        acc = float(np.mean([r["right"] for r in score(watch)]))
        return {"held-out loss": round(loss, 4), "held-out right": round(acc, 4)}

    before = score(test)
    print(f"{args.what}, {args.k} silent steps. Before training: test {np.mean([r['right'] for r in before]):.3f}, {look(0)}", flush=True)
    seen = []
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:   # up over 20 steps, down to a tenth at the end
            g["lr"] = args.lr * min(1, step / 20) * (0.1 + 0.9 * (1 - step / args.steps))
        loss = S.loss([chain(rng) for _ in range(args.batch)])
        opt.zero_grad()
        loss.backward()
        size = torch.nn.utils.clip_grad_norm_([S.D], 1.0).item()
        opt.step()
        seen.append(loss.item())
        if step % 25 == 0:
            row = {"step": step, "loss": round(float(np.mean(seen[-25:])), 4), "gradient norm": round(size, 3), "s_per_step": round((time.time() - t0) / step, 3)}
            if step % args.eval_every == 0:
                row |= look(step)
                torch.save({"D": S.D.detach().cpu(), "W": S.W.cpu(), "b": S.b.cpu(), "size": S.size, "config": vars(args)}, out / "trained.pt")
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(" ".join(f"{a} {b}" for a, b in row.items()), flush=True)
        if step % 50 == 0 and M.device.type == "mps":
            torch.mps.empty_cache()
    after, r = score(test), np.random.default_rng(0)
    res = {"before": interval([x["right"] for x in before], r), "after": interval([x["right"] for x in after], r),
           "after minus before": interval([a["right"] - b["right"] for a, b in zip(after, before)], r), "held out": look(args.steps),
           "by kind": {k: round(float(np.mean([x["right"] for x in after if x["q"].startswith(w)])), 3) for k, w in (("job to city", "In which"), ("city to job", "What is"))}}
    print(json.dumps(res, indent=1), flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "answers.jsonl").write_text("".join(json.dumps(x) + "\n" for x in after))
    print("done", flush=True)


if __name__ == "__main__":
    main()
