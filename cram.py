"""Cram: how much of a fact card can a few vectors carry into Qwen?

The spelled protocol (open_hub o6, o9) sends a 2-person card as 50 vectors; the same card as text is 72
Qwen tokens. Kuratov et al. (ACL 2025, "Cramming 1568 tokens into a single vector") found that a frozen
model can repeat long texts from one input vector, if that vector is found by gradient descent through
the model itself. Here the writer is not a network: for each card, K vectors in Qwen's input space are
optimized (Adam, Qwen frozen) so that Qwen, reading "Message: <K vectors>", does what the objective says:

  recon  "Question: Repeat the message.\nAnswer:" -> the card, word for word
  qa     each of the card's questions (every person, every kind) -> its answer
  both   both losses, added
  many   every fact once a step, each time asked in one of WORDINGS' six wordings at random -> its answer
  state  many, plus: Qwen's states at every question and answer position, in every layer, should be the
         states it has there when it reads the card itself ("Message: <card>"); the gap is measured
         position by position as |s - t|^2 / |t|^2 (--state-weight)

cram-b showed why many and state exist: one vector written for the card's eight questions answers
those exactly (100%) and the same questions reworded hardly at all (9%), so every configuration is
also asked open_hub.REWORDED's two other wordings of each question, which no objective writes for.

Then, for every card and every one of its questions:
  vectors   Qwen answers from "Message: <K vectors>\nQuestion: q\nAnswer:" (run.py's receiver context)
  unpacked  Qwen repeats the card from the vectors, then answers from that text (run.py's text condition)
  text      Qwen answers from the card itself (run.py's text condition, with its one-shot example)
  control   the next card's vectors
and the repeat itself: whole cards word for word, and facts whose sentence survives.

For recon the questions are new to the vectors, which were written only to be repeated: 'vectors' asks
whether Qwen can read them or only recite them. For qa the questions are the ones written in: that is
capacity, not reading.

    python3 gpu_lock.py -- python3 -I -u cram.py --configs recon:1,recon:4,qa:1,both:1 --out runs/cram-a

Every configuration has its own vectors; all are written in the same steps (one batch of repeats, one
of questions). Adam's steps are per number, so a vector's step does not depend on the other cards or
configurations in the batch.
"""
import argparse, json, math, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

import run
from run import POST, Receiver, is_correct
from cards import RECON_QUESTION
from hub import MODELS
from open_hub import OLD, REWORDED, TEMPLATES, eval_set, vocab

# The wordings many and state write for (the first is the card's own question). REWORDED's are kept
# out, and so is any wording that shares one of theirs' frames ("Name ...", "... is lucky for ...").
WORDINGS = {
    "city": ["Where does {n} live?", "In which city does {n} live?", "What city does {n} live in?",
             "{n} lives in which city?", "In what place does {n} live?", "Where does {n} reside?"],
    "color": ["Which color does {n} like?", "What color does {n} like?", "{n} likes which color?",
              "Which color is liked by {n}?", "Which color does {n} prefer?", "What color appeals to {n}?"],
    "number": ["What is {n}'s lucky number?", "Which number is {n}'s lucky number?", "{n}'s lucky number is what?",
               "What lucky number does {n} have?", "Which lucky number belongs to {n}?",
               "What number does {n} consider lucky?"],
    "word": ["What is {n}'s lucky word?", "Which word is {n}'s lucky word?", "{n}'s lucky word is what?",
             "What lucky word does {n} have?", "Which lucky word belongs to {n}?", "What word does {n} consider lucky?"],
}


def card_questions(ex):
    """Every question the card answers: each person, each kind, in the card's own order of people."""
    return [(TEMPLATES[k][1].format(n=n), v, k, n) for n, fs in ex.facts.items() for k, v in fs.items()]


def per_example_ce(R, contexts, suffixes, answers, chunk=64):
    """run.Receiver.answer_ce, without the final mean: one cross-entropy per example (mean over its answer)."""
    return ce_and_states(R, contexts, suffixes, answers, chunk=chunk)[0]


def state_gap(student, teacher):
    """Mean over layers and positions of |s - t|^2 / |t|^2; each a list of [layers, positions, dim]."""
    s = torch.cat([x.float() for x in student], 1)
    t = torch.cat([x.float() for x in teacher], 1)
    return (((s - t) ** 2).sum(-1) / (t ** 2).sum(-1).clamp_min(1e-6)).mean()


@torch.no_grad()
def teacher_states(R, exs, facts, worded, layers, batch=32):
    """{(fact, wording): Qwen's states at that question's suffix positions when it reads the card itself}."""
    keys, out = list(worded), {}
    for b in range(0, len(keys), batch):
        part = keys[b:b + batch]
        ctx = [R.embed(R.pre_ids + R.ids(" " + exs[facts[f][0]].card)) for f, _ in part]
        _, states = ce_and_states(R, ctx, [worded[p][0] for p in part], [worded[p][1] for p in part], layers)
        out.update(zip(part, states))
    return out


def ce_and_states(R, contexts, suffixes, answers, layers=None, chunk=64):
    """One cross-entropy per example (mean over its answer) and, given layers, each example's states at its
    suffix positions ([len(layers), len(suffix), dim]; layer i is the residual stream after block i)."""
    seqs = [torch.cat([c, R.embed(s)]) for c, s in zip(contexts, suffixes)]
    embeds = pad_sequence(seqs, batch_first=True)
    attn = pad_sequence([torch.ones(len(s), dtype=torch.long) for s in seqs], batch_first=True)
    out = R.model.model(inputs_embeds=embeds, attention_mask=attn.to(R.device), use_cache=False,
                        output_hidden_states=layers is not None)
    hidden = out.last_hidden_state
    lens = [len(a) for a in answers]
    rows = torch.cat([torch.full((m,), i, dtype=torch.long) for i, m in enumerate(lens)])
    cols = torch.cat([torch.arange(len(c) - 1 + len(s) - m, len(c) - 1 + len(s))
                      for c, s, m in zip(contexts, suffixes, lens)])
    gold = torch.tensor([t for a in answers for t in a])
    h, gold = hidden[rows.to(R.device), cols.to(R.device)], gold.to(R.device)
    head = lambda x, y: F.cross_entropy(R.model.lm_head(x).float(), y, reduction="none")
    per_row = torch.cat([torch.utils.checkpoint.checkpoint(head, h[i:i + chunk], gold[i:i + chunk], use_reentrant=False)
                         for i in range(0, len(h), chunk)])
    ce = torch.stack([r.mean() for r in per_row.split(lens)])
    if layers is None:
        return ce, None
    return ce, [torch.stack([out.hidden_states[l][b, len(c):len(c) + len(s)] for l in layers])
                for b, (c, s) in enumerate(zip(contexts, suffixes))]


def write(R, exs, configs, steps, lr, seed, log, state_weight=1.0):
    """Optimize every configuration's vectors at once; returns {config: [n, k, dim] float32 vectors}."""
    n, dim = len(exs), R.dim
    scale = R.emb.weight.float().std().item()  # one number of a word embedding, typically
    gen = torch.Generator().manual_seed(seed)
    params = {c: torch.randn(n, c[1], dim, generator=gen).to(R.device).requires_grad_(True) for c in configs}
    opt = torch.optim.Adam(list(params.values()), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))) * 0.9 + 0.1)
    pre = R.embed(R.pre_ids)
    rec_suffix = [R.ids(POST.format(q=RECON_QUESTION)) + R.ids(" " + ex.card) + [R.eos] for ex in exs]
    rec_answer = [R.ids(" " + ex.card) + [R.eos] for ex in exs]
    qa = [(i, q, a) for i, ex in enumerate(exs) for q, a, _, _ in card_questions(ex)]
    qa_suffix = [R.ids(POST.format(q=q)) + R.ids(" " + a) + [R.eos] for _, q, a in qa]
    qa_answer = [R.ids(" " + a) + [R.eos] for _, q, a in qa]
    # many and state: every fact once a step, in one of its kind's WORDINGS at random
    facts = [(i, nm, k, v) for i, ex in enumerate(exs) for nm, fs in ex.facts.items() for k, v in fs.items()]
    worded = {(f, j): (R.ids(POST.format(q=WORDINGS[k][j].format(n=nm))) + R.ids(" " + v) + [R.eos],
                       R.ids(" " + v) + [R.eos])
              for f, (i, nm, k, v) in enumerate(facts) for j in range(len(WORDINGS[k]))}
    layers = list(range(1, R.model.config.num_hidden_layers + 1))
    teacher = teacher_states(R, exs, facts, worded, layers) if any(c[0] == "state" for c in configs) else {}
    rng = random.Random(seed)
    R.model.train()  # Qwen2 has no dropout (attention_dropout 0.0): train() only turns on checkpointing
    R.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    t0 = time.time()
    for step in range(1, steps + 1):
        msgs = {c: p * scale for c, p in params.items()}
        ctx, suf, ans, owner = [], [], [], []
        for c in configs:
            if c[0] in ("recon", "both"):
                ctx += [torch.cat([pre, m.to(R.dtype)]) for m in msgs[c]]
                suf += rec_suffix
                ans += rec_answer
                owner += [(c, "recon")] * n
        parts = {}
        if ctx:
            ce = per_example_ce(R, ctx, suf, ans)
            for key in dict.fromkeys(owner):
                parts[key] = ce[torch.tensor([o == key for o in owner], device=ce.device)].mean()
        ctx, suf, ans, owner = [], [], [], []
        for c in configs:
            if c[0] in ("qa", "both"):
                ctx += [torch.cat([pre, msgs[c][i].to(R.dtype)]) for i, _, _ in qa]
                suf += qa_suffix
                ans += qa_answer
                owner += [(c, "qa")] * len(qa)
        if ctx:
            ce = per_example_ce(R, ctx, suf, ans)
            for key in dict.fromkeys(owner):
                parts[key] = ce[torch.tensor([o == key for o in owner], device=ce.device)].mean()
        for c in configs:
            if c[0] in ("many", "state"):
                pick = [(f, rng.randrange(len(WORDINGS[facts[f][2]]))) for f in range(len(facts))]
                ctx = [torch.cat([pre, msgs[c][facts[f][0]].to(R.dtype)]) for f, _ in pick]
                ce, states = ce_and_states(R, ctx, [worded[p][0] for p in pick], [worded[p][1] for p in pick],
                                           layers if c[0] == "state" else None)
                parts[(c, "qa")] = ce.mean()
                if c[0] == "state":
                    parts[(c, "state")] = state_weight * state_gap(states, [teacher[p] for p in pick])
        loss = sum(parts.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 25 == 0 or step == 1 or step == steps:
            row = {"step": step, "s_per_step": round((time.time() - t0) / step, 3),
                   **{f"{c[0]}:{c[1]} {part}": round(v.item(), 4) for (c, part), v in parts.items()}}
            if run_device_is_mps(R):
                row["gpu_gib"] = round(torch.mps.driver_allocated_memory() / 2**30, 2)
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
    R.model.gradient_checkpointing_disable()
    R.model.eval()
    return {c: (p * scale).detach() for c, p in params.items()}


def run_device_is_mps(R):
    return R.device.type == "mps"


def facts_kept(ex, text):
    return [TEMPLATES[k][0].format(n=n, v=v) in text for n, fs in ex.facts.items() for k, v in fs.items()]


@torch.no_grad()
def evaluate(R, exs, msgs, text_cache, rows_out):
    n = len(exs)
    out = {}
    for c, vecs in msgs.items():
        tally = {"vectors": [], "unpacked": [], "text": [], "control": []}
        reworded = {"vectors": [], "text": [], "control": []}   # REWORDED: wordings no objective writes for
        by_kind = {}
        exact, kept, repeats = [], [], []
        for i, ex in enumerate(exs):
            m, other = vecs[i].to(R.dtype), vecs[(i + 1) % n].to(R.dtype)
            repeat = R.greedy(R.prompt(m, RECON_QUESTION), max_new=len(R.ids(" " + ex.card)) + 8)
            exact.append(repeat == ex.card.strip())
            kept += facts_kept(ex, repeat)
            repeats.append(repeat)
            for q, a, kind, name in card_questions(ex):
                if (i, q) not in text_cache:
                    text_cache[(i, q)] = R.answer_from_text(ex.card, q)
                gens = {"vectors": R.greedy(R.prompt(m, q)), "unpacked": R.answer_from_text(repeat, q),
                        "text": text_cache[(i, q)], "control": R.greedy(R.prompt(other, q))}
                ok = {k: is_correct(g, a, q) for k, g in gens.items()}
                for k in tally:
                    tally[k].append(ok[k])
                by_kind.setdefault(kind, []).append(ok["vectors"])
                rows_out.write(json.dumps({"config": f"{c[0]}:{c[1]}", "card": i, "question": q, "answer": a,
                                           **{k: [g, ok[k]] for k, g in gens.items()}}) + "\n")
                for wording in REWORDED[kind]:
                    rq = wording.format(n=name)
                    if (i, rq) not in text_cache:
                        text_cache[(i, rq)] = R.answer_from_text(ex.card, rq)
                    gens = {"vectors": R.greedy(R.prompt(m, rq)), "text": text_cache[(i, rq)],
                            "control": R.greedy(R.prompt(other, rq))}
                    ok = {k: is_correct(g, a, rq) for k, g in gens.items()}
                    for k in reworded:
                        reworded[k].append(ok[k])
                    rows_out.write(json.dumps({"config": f"{c[0]}:{c[1]}", "card": i, "question": rq, "answer": a,
                                               "reworded": True, **{k: [g, ok[k]] for k, g in gens.items()}}) + "\n")
        tokens = sum(len(R.ids(" " + ex.card)) for ex in exs) / n
        norms = vecs.norm(dim=-1)
        out[f"{c[0]}:{c[1]}"] = {
            "objective": c[0], "vectors per card": c[1], "Qwen tokens per card as text": round(tokens, 2),
            "text tokens per vector": round(tokens / c[1], 1),
            **{f"answers from {k}": round(sum(v) / len(v), 4) for k, v in tally.items()},
            **{f"answers from {k}, reworded": round(sum(v) / len(v), 4) for k, v in reworded.items()},
            **{f"answers from vectors, {k}": round(sum(v) / len(v), 4) for k, v in sorted(by_kind.items())},
            "repeat word for word": round(sum(exact) / n, 4),
            "facts kept in the repeat": round(sum(kept) / len(kept), 4),
            "vector norm / mean embedding norm": round(norms.mean().item() / R.embed_norm, 2),
            "example repeats": [[ex.card, r] for ex, r in list(zip(exs, repeats))[:3]],
        }
        print(json.dumps({k: v for k, v in out[f"{c[0]}:{c[1]}"].items() if k != "example repeats"}), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", default="recon:1,recon:4,qa:1,both:1", help="objective:vectors, comma-separated")
    p.add_argument("--cards", type=int, default=16, help="the first cards of the standard held-out set")
    p.add_argument("--people", type=int, default=2)
    p.add_argument("--words", default="test", choices=["test", "train", "old"], help="held-out, training or old words")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--state-weight", type=float, default=1.0, help="state: weight of the state gap")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--receiver", default="Q")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    configs = []
    for item in args.configs.split(","):
        obj, k = item.split(":")
        assert obj in ("recon", "qa", "both", "many", "state"), obj
        configs.append((obj, int(k)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))

    if args.words == "old":
        exs = eval_set(OLD, 300, args.people, 10_000, kinds=("city", "color", "number"))[:args.cards]
    else:
        exs = eval_set(vocab()[args.words], 300, args.people, 10_000)[:args.cards]
    device = run.pick_device()
    R = Receiver(MODELS[args.receiver], getattr(torch, args.dtype), device)
    print(f"{len(exs)} cards, {args.people} people, {args.words} words; configs {configs}; "
          f"embedding std {R.emb.weight.float().std().item():.4f}, mean norm {R.embed_norm:.3f}", flush=True)

    with open(out / "log.jsonl", "w") as log:
        msgs = write(R, exs, configs, args.steps, args.lr, args.seed, log, args.state_weight)
    torch.save({f"{c[0]}:{c[1]}": v.cpu() for c, v in msgs.items()}, out / "msgs.pt")
    with open(out / "answers.jsonl", "w") as rows:
        results = evaluate(R, exs, msgs, {}, rows)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
