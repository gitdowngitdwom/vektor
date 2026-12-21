"""One vector, several minds: can one point carry a card's facts to two models at once, and to a third
that never shaped it?

    python3 gpu_lock.py -- python3 -I -u minds.py --out runs/minds-a --configs Q,S,QS --cards 8 --steps 500 --lr 0.3

cram.py found that one vector in Qwen's input space carries a whole card's eight facts to Qwen (cram-b:
64 of 64 answers), in a code Qwen cannot say aloud. Is that code Qwen's private dialect, or can two
models share it, and does a point shaped by two models mean anything to a third?

Every card gets K vectors in Qwen's input space. SmolLM2 and LFM2 see them through fixed linear maps
from Qwen's embedding space into theirs: ridge regression with a bias, fitted once on the tokens both
vocabularies have (the same string, letters only); nothing is trained but the vectors. A configuration
names the models whose answers shape the vectors: Q, S, L or several (their losses added), with one of
cram.py's objectives (--objective qa, many or state). Every model then answers every question from every configuration's vectors:
  original  the card's eight questions, the ones the vectors were written for
  reworded  two rewordings of each (probe_cram.REWORDED), never used in writing
Per model also: the card as text (one-shot, as everywhere here); "mapped text", the same prompt as
Qwen's token embeddings put through the map (is the map any good?); and the next card's vectors
(control). Writes config.json, maps.json (fit quality), log.jsonl, msgs.pt, answers.jsonl, results.json.
--eval-only answers again from the msgs.pt in --out.
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

from run import DEMO, POST, PRE
from hub import Party
from cram import WORDINGS, ce_and_states, run_device_is_mps, state_gap, teacher_states
from probe_cram import correct, questions
from open_hub import OLD, eval_set, vocab


def letters_table(tok):
    """{string: id} for the tokens that decode to letters only (with or without a leading space)."""
    out = {}
    for i, s in enumerate(tok.batch_decode([[i] for i in range(len(tok))])):
        if re.fullmatch(r" ?[A-Za-z]{2,}", s) and s not in out:
            out[s] = i
    return out


def fit_map(x, y, ridge, seed=0, hold=0.05):
    """Ridge regression with a bias from x [n, a] to y [n, b]: W [a + 1, b], fitted on all tokens, and
    how well a fit without a held-out 5% predicts those."""
    def solve(xs, ys):
        x1 = torch.cat([xs, torch.ones(len(xs), 1)], 1)
        a = x1.T @ x1
        reg = torch.eye(len(a))
        reg[-1, -1] = 0                      # the bias is not shrunk
        return torch.linalg.solve(a + ridge * a.diagonal()[:-1].mean() * reg, x1.T @ ys)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    te, tr = perm[:int(len(x) * hold)], perm[int(len(x) * hold):]
    w = solve(x[tr], y[tr])
    pred = x[te] @ w[:-1] + w[-1]
    sims = F.normalize(pred, dim=-1) @ F.normalize(y[te], dim=-1).T
    fit = {"tokens": len(x), "held-out cosine": round(F.cosine_similarity(pred, y[te], dim=-1).mean().item(), 3),
           "held-out nearest right": round((sims.argmax(1) == torch.arange(len(te))).float().mean().item(), 3),
           "norm ratio": round((pred.norm(dim=-1).mean() / y[te].norm(dim=-1).mean()).item(), 3)}
    return solve(x, y), fit


def fit_maps(minds, ridge):
    """Qwen's input space -> each other model's: {key: W on the device}, {key: fit numbers}."""
    Q = minds["Q"]
    q_table, q_emb = letters_table(Q.tok), Q.emb.weight.detach().float().cpu()
    maps, fits = {}, {}
    for key, R in minds.items():
        if key == "Q":
            continue
        table = letters_table(R.tok)
        shared = sorted(set(q_table) & set(table))
        x = q_emb[[q_table[s] for s in shared]]
        y = R.emb.weight.detach().float().cpu()[[table[s] for s in shared]]
        w, fits[key] = fit_map(x, y, ridge)
        maps[key] = w.to(Q.device)
        print(f"map Q -> {key}: {json.dumps(fits[key])}", flush=True)
    return maps, fits


def to_space(maps, key, msg):
    """Vectors in Qwen's input space [..., 896] (float32) -> model key's input space."""
    if key == "Q":
        return msg
    w = maps[key]
    return msg @ w[:-1] + w[-1]


def write(minds, maps, exs, configs, k, steps, lr, seed, log, objective="qa", state_weight=1.0):
    """Optimize every configuration's vectors at once; returns {config: [n, k, 896] float32 vectors}.
    objective (cram.py's): qa, each fact asked as on the card; many, in one of cram.WORDINGS' six wordings
    at random; state, many and each shaping model's states matched to its states reading the card."""
    Q = minds["Q"]
    n, dim = len(exs), Q.dim
    scale = Q.emb.weight.float().std().item()
    gen = torch.Generator().manual_seed(seed)
    params = {c: torch.randn(n, k, dim, generator=gen).to(Q.device).requires_grad_(True) for c in configs}
    opt = torch.optim.Adam(list(params.values()), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))) * 0.9 + 0.1)
    facts = [(i, nm, kind, v) for i, ex in enumerate(exs) for nm, fs in ex.facts.items() for kind, v in fs.items()]
    per = {}
    for key in sorted({m for c in configs for m in c}):
        R = minds[key]
        worded = {(f, j): (R.ids(POST.format(q=WORDINGS[kind][j].format(n=nm))) + R.ids(" " + v) + [R.eos],
                           R.ids(" " + v) + [R.eos])
                  for f, (i, nm, kind, v) in enumerate(facts) for j in range(len(WORDINGS[kind]))}
        layers = list(range(1, R.model.config.num_hidden_layers + 1))
        teacher = teacher_states(R, exs, facts, worded, layers) if objective == "state" else {}
        per[key] = (R.embed(R.pre_ids), worded, layers, teacher)
        R.model.train()   # no dropout in these models: train() only turns on checkpointing
        R.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rng = random.Random(seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        parts = {}
        # WORDINGS[kind][0] is the card's own question
        pick = [(f, 0 if objective == "qa" else rng.randrange(len(WORDINGS[facts[f][2]]))) for f in range(len(facts))]
        for c in configs:
            msg = params[c] * scale
            for key in c:
                R, (pre, worded, layers, teacher) = minds[key], per[key]
                m = to_space(maps, key, msg)
                ctx = [torch.cat([pre, m[facts[f][0]].to(R.dtype)]) for f, _ in pick]
                ce, states = ce_and_states(R, ctx, [worded[q][0] for q in pick], [worded[q][1] for q in pick],
                                           layers if objective == "state" else None)
                parts[(c, key)] = ce.mean()
                if objective == "state":
                    parts[(c, key + " state")] = state_weight * state_gap(states, [teacher[q] for q in pick])
        loss = sum(parts.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 25 == 0 or step == 1 or step == steps:
            row = {"step": step, "s_per_step": round((time.time() - t0) / step, 3),
                   **{f"{c} {key}": round(v.item(), 4) for (c, key), v in parts.items()}}
            if run_device_is_mps(Q):
                row["gpu_gib"] = round(torch.mps.driver_allocated_memory() / 2**30, 2)
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
    for key in per:
        minds[key].model.gradient_checkpointing_disable()
        minds[key].model.eval()
    return {c: (p * scale).detach() for c, p in params.items()}


def asked(ex):
    return [item for item in questions(ex) if item[0] in ("original", "reworded")]


@torch.no_grad()
def evaluate(minds, maps, exs, msgs, rows):
    Q = minds["Q"]
    n = len(exs)
    res = {}
    for key, R in minds.items():
        tally = {}

        def ask(source, i, item, said):
            kind, q, right, wrong, fact = item
            ok = correct(said, q, right, wrong)
            tally.setdefault(source, {}).setdefault(kind, []).append(ok)
            rows.write(json.dumps({"model": key, "from": source, "card": i, "kind": kind, "fact": fact,
                                   "question": q, "answer": right, "said": said, "ok": ok}) + "\n")

        start = R.embed(R.bos) if R.bos else None
        for i, ex in enumerate(exs):
            for item in asked(ex):
                ask("text", i, item, R.answer_from_text(ex.card, item[1]))
                if key != "Q":
                    seen = to_space(maps, key, Q.embed(Q.ids(DEMO + PRE + " " + ex.card + POST.format(q=item[1]))).float())
                    seen = seen.to(R.dtype)
                    ask("mapped text", i, item, R.greedy(seen if start is None else torch.cat([start, seen])))
        for c, vecs in msgs.items():
            m = to_space(maps, key, vecs.to(Q.device).float())
            for i, ex in enumerate(exs):
                for item in asked(ex):
                    ask(c, i, item, R.greedy(R.prompt(m[i], item[1])))
                    ask(c + " control", i, item, R.greedy(R.prompt(m[(i + 1) % n], item[1])))
            tally.setdefault(c, {})["norm vs embeddings"] = [m.norm(dim=-1).mean().item() / R.embed_norm]
        res[key] = {src: {kind: round(sum(v) / len(v), 4) for kind, v in kinds.items()} for src, kinds in tally.items()}
        print(key, json.dumps(res[key]), flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", default="Q,S,QS", help="comma-separated; each names the models whose answers shape it")
    p.add_argument("--models", default="Q,S,L", help="the models that answer (Q is the space; it must be first)")
    p.add_argument("--k", type=int, default=1, help="vectors per card")
    p.add_argument("--cards", type=int, default=8, help="the first cards of the standard held-out set")
    p.add_argument("--people", type=int, default=2)
    p.add_argument("--words", default="test", choices=["test", "train", "old"])
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.3)
    p.add_argument("--objective", default="qa", choices=["qa", "many", "state"], help="as in cram.py")
    p.add_argument("--state-weight", type=float, default=1.0)
    p.add_argument("--ridge", type=float, default=1e-3, help="relative to the mean diagonal of x'x")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--eval-only", action="store_true", help="answer again from --out's msgs.pt")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    keys = args.models.split(",")
    configs = args.configs.split(",")
    assert keys[0] == "Q" and all(m in keys for c in configs for m in c), (keys, configs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    if args.words == "old":
        exs = eval_set(OLD, 300, args.people, 10_000, kinds=("city", "color", "number"))[:args.cards]
    else:
        exs = eval_set(vocab()[args.words], 300, args.people, 10_000)[:args.cards]
    minds = {key: Party(key, 0.5, getattr(torch, args.dtype)) for key in keys}
    print(f"{len(exs)} cards, {args.people} people, {args.words} words; configs {configs}, K={args.k}; "
          f"models {keys}", flush=True)
    maps, fits = fit_maps(minds, args.ridge)
    (out / "maps.json").write_text(json.dumps(fits, indent=1))

    if args.eval_only:
        msgs = torch.load(out / "msgs.pt")
    else:
        with open(out / "log.jsonl", "w") as log:
            msgs = write(minds, maps, exs, configs, args.k, args.steps, args.lr, args.seed, log,
                         args.objective, args.state_weight)
        torch.save({c: v.cpu() for c, v in msgs.items()}, out / "msgs.pt")
    with open(out / "answers.jsonl", "w") as rows:
        results = evaluate(minds, maps, exs, msgs, rows)
    (out / "results.json").write_text(json.dumps({"written for": {c: list(c) for c in msgs}, **results}, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
