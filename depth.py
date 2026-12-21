"""Depth: write the message straight into SmolLM2's residual stream at layer L.

So far the receiver always took the message as input embeddings (layer 0), as if the vectors were
unusual words it first has to parse. Here the translated vectors are written into SmolLM2's residual
stream at a middle layer L, at the 8 message positions.

Channel. Qwen reads the card; its layer-16 states at the 8 last pieces (hub.Party.read_cards) go
through hub.Writer (896 -> 512) and a reader to SmolLM2's width (hub.Reader, 512 -> 960). The reader
scales every vector to the typical norm of SmolLM2's own layer-L states at those words when it reads
a card as text (at L = 0: the mean norm of its word embeddings, as in every earlier channel). Both maps
start from scratch for every L, with the same seed, the same training cards and the same budget.

Receiver. run.Receiver's prompt, "Message:" + 8 slots + "\\nQuestion: q\\nAnswer:". At the input the 8
slots hold the embedding of " _" (one token: a blank, as in a form; no content, not a delimiter). A
forward pre-hook on decoder layer L replaces the hidden states at the 8 slots with the reader's output
(--mode add: adds it to them). hidden_states[L] in Hugging Face's numbering is the input of decoder
layer L, so L = 0 is the existing method: the vectors as input embeddings. In generation the hook is
active for the prompt pass; the answer tokens after it read the cached keys and values like any token.

Alignment at depth (warm-up only, by default). The first --warm steps train only 1 - cosine between
each vector and SmolLM2's own layer-L state at the same word (its last piece of the name or value)
when it reads the card as text ("Facts: " + card, as the hub's writers read). At L = 0 that state is
the embedding of SmolLM2's own piece; in add mode the target is the difference from the blank's
layer-L state at that slot. After the warm-up: the task alone (answer cross-entropy; 25% of
questions are "Repeat the message"); --aux keeps the alignment term at that weight.

    python3 gpu_lock.py --timeout 7200 -- python3 -u depth.py pilot --out runs/depth-pilot
    python3 gpu_lock.py --timeout 7200 -- python3 -u depth.py train --layers 0 4 --out-prefix runs/depth

pilot: checks (L = 0 with v15a's maps reproduces run.Receiver exactly; the hook replaces exactly the
slots; cached generation equals generation without a cache), layer statistics, an oracle (SmolLM2's
own text states at the 8 words, written at layer L, no training) and a short training run at 2 layers.
train: the full run for each layer; folders <out-prefix>-L<L>[-add][tag].
"""
import argparse, contextlib, json, math, random, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import hub
from cards import CHANCE, PREFIX, RECON_QUESTION, make_example, message_tokens
from hub import Party, Reader, Writer, load_v15a
from run import POST, is_correct, word_overlap

PLACEHOLDER = " _"
N_SLOTS = 8
LAYERS = [0, 4, 8, 12, 16, 20]
EVAL_SEED = 10_000           # run.evaluate's and hub.evaluate's held-out cards
STATS_SEED = 10_001          # cards for norms and statistics (not the held-out ones, not training)


def sync():
    if hub.device.type == "mps":
        torch.mps.synchronize()


def free():
    if hub.device.type == "mps":
        torch.mps.empty_cache()


class DeepReceiver:
    """SmolLM2 answering from a message written into its residual stream at decoder layer `layer`."""

    def __init__(self, party, layer, mode="replace"):
        ids = party.ids(PLACEHOLDER)
        assert len(ids) == 1, f"placeholder {PLACEHOLDER!r} is {len(ids)} tokens"
        self.p, self.layer, self.mode = party, layer, mode
        self.start = len(party.pre_ids)       # the slots follow "Message:"
        with torch.no_grad():
            self.ctx = torch.cat([party.embed(party.pre_ids), party.embed(ids * N_SLOTS)])   # [2 + 8, dim]

    @contextlib.contextmanager
    def inject(self, vecs):
        """While active, the input of decoder layer L at the 8 slots is replaced by vecs [batch, 8, dim]
        (add mode: vecs is added to it). Yields a list that gets one entry per call of the hook."""
        start, n = self.start, vecs.shape[1]
        calls = []

        def hook(module, args):
            h = args[0]
            if h.shape[1] < start + n or h.shape[0] != vecs.shape[0]:
                raise RuntimeError(f"layer {self.layer}: input {tuple(h.shape)} has no slots for {tuple(vecs.shape)}"
                                   " (the injection is for the prompt pass only)")
            v = vecs.to(h.dtype)
            mid = v if self.mode == "replace" else h[:, start:start + n] + v
            calls.append(tuple(h.shape))
            return (torch.cat([h[:, :start], mid, h[:, start + n:]], 1),) + tuple(args[1:])

        handle = self.p.model.model.layers[self.layer].register_forward_pre_hook(hook)
        try:
            yield calls
        finally:
            handle.remove()

    def loss(self, exs, msgs):
        """run.Receiver.loss without distillation: answer cross-entropy averaged per example."""
        p = self.p
        answers = [p.ids(" " + ex.answer) + [p.eos] for ex in exs]
        suffixes = [p.ids(POST.format(q=ex.question)) + a for ex, a in zip(exs, answers)]
        with self.inject(msgs) as calls:
            logits = p.suffix_logits([self.ctx] * len(exs), suffixes)
        assert len(calls) == 1, calls
        return torch.stack([F.cross_entropy(lg[-len(a):], torch.tensor(a, device=p.device))
                            for lg, a in zip(logits, answers)]).mean()

    @torch.no_grad()
    def prompt(self, question):
        return torch.cat([self.ctx, self.p.embed(self.p.ids(POST.format(q=question)))])[None]

    @torch.no_grad()
    def generate(self, msg, question, max_new=8, cache=True, trace=None):
        """run.Receiver.greedy with the message injected in the prompt pass. cache=False (a check only)
        runs the whole sequence again for every new token, with the injection every time. trace: a list
        that gets each step's next-token logits (float32, on the CPU)."""
        p = self.p
        embeds = self.prompt(question)
        with self.inject(msg[None]) as calls:
            out = p.model(inputs_embeds=embeds, use_cache=cache)
        assert len(calls) == 1, calls
        ids = []
        for _ in range(max_new):
            if trace is not None:
                trace.append(out.logits[0, -1].float().cpu())
            nxt = int(out.logits[0, -1].argmax())
            if nxt == p.eos or "\n" in p.tok.decode([nxt]):
                break
            ids.append(nxt)
            if cache:
                out = p.model(input_ids=torch.tensor([[nxt]], device=p.device),
                              past_key_values=out.past_key_values, use_cache=True)
            else:
                embeds = torch.cat([embeds, p.embed([nxt])[None]], 1)
                with self.inject(msg[None]):
                    out = p.model(inputs_embeds=embeds, use_cache=False)
        return p.tok.decode(ids).strip()


@torch.no_grad()
def text_states(party, cards, layers):
    """The party reading PREFIX + card as text: hidden_states[L] (the input of decoder layer L) at the
    last piece of each name and each value (cards.message_tokens 'last-pieces'), for each L in layers,
    as {L: [batch, 8, dim]} in float32; and the token ids there."""
    enc = party.tok([PREFIX + c for c in cards], return_tensors="pt", padding=True,
                    add_special_tokens=False).to(party.device)
    hs = party.model.model(**enc, output_hidden_states=True).hidden_states
    assert max(layers) < len(hs) - 1, "the last entry is after the final norm"
    pos = [message_tokens(party.tok, c, "last-pieces") for c in cards]
    lens = enc.attention_mask.sum(1).tolist()
    assert all(max(p) < n for p, n in zip(pos, lens))
    idx = torch.tensor(pos, device=party.device)
    rows = torch.arange(len(cards), device=party.device)[:, None]
    return {L: hs[L][rows, idx].float() for L in layers}, enc.input_ids[rows, idx]


@torch.no_grad()
def blank_states(rec, layers):
    """The blanks' own states at the slots when nothing is written: {L: [8, dim]}. Causal attention:
    they do not depend on the question after them."""
    hs = rec.p.model.model(inputs_embeds=rec.ctx[None], output_hidden_states=True).hidden_states
    return {L: hs[L][0, rec.start:rec.start + N_SLOTS].float() for L in layers}


@torch.no_grad()
def layer_stats(S, layers, n_cards=64):
    """Norms and shape of SmolLM2's layer-L states at the 8 words when it reads cards as text."""
    rng = random.Random(STATS_SEED)
    cards = [make_example(rng, 2).card for _ in range(n_cards)]
    acc = {L: [] for L in layers}
    for i in range(0, n_cards, 16):
        st, _ = text_states(S, cards[i:i + 16], layers)
        for L in layers:
            acc[L].append(st[L])
    blank = blank_states(DeepReceiver(S, 0), layers)
    stats = {}
    for L in layers:
        x = torch.cat(acc[L])                                    # [n, 8, dim]
        flat = x.reshape(-1, x.shape[-1])
        mu, norms = flat.mean(0), flat.norm(dim=-1)
        stats[L] = dict(
            text_norm=norms.mean().item(), text_norm_sd=norms.std().item(),
            text_norm_by_slot=[round(v, 2) for v in x.norm(dim=-1).mean(0).tolist()],
            mean_share=(mu.norm() / norms.mean()).item(),         # |average state| / average |state|
            cos_to_mean=F.cosine_similarity(flat, mu[None], dim=-1).mean().item(),
            largest_dim_of_mean=(mu.abs().max() / mu.norm()).item(),
            max_abs_value=flat.abs().max().item(),
            blank_norm=blank[L].norm(dim=-1).mean().item(),
            blank_cos_to_mean=F.cosine_similarity(blank[L], mu[None], dim=-1).mean().item(),
            delta_norm=(x - blank[L][None]).norm(dim=-1).mean().item())   # |text state - blank state|
    stats["embed_norm"] = S.embed_norm
    return stats


class Channel(nn.Module):
    """hub.Writer (Qwen 896 -> 512 hub code) then hub.Reader (512 -> SmolLM2's 960, fixed norm)."""

    def __init__(self, src_dim, tgt_dim, tgt_norm):
        super().__init__()
        self.writer = Writer(src_dim)
        self.reader = Reader(tgt_dim, tgt_norm)

    def forward(self, h):
        return self.reader(self.writer(h))


def targets(S, rec, cards, blank):
    """What the warm-up points each vector at: SmolLM2's own layer-L state at the same word (add mode:
    minus the blank's state there). Also SmolLM2's own token ids at those words."""
    st, ids = text_states(S, cards, [rec.layer])
    t = st[rec.layer]
    return (t - blank[None] if rec.mode == "add" else t), ids


def rate(rows, cond):
    return sum(is_correct(r[cond], r["answer"], r["question"]) for r in rows) / max(len(rows), 1)


@torch.no_grad()
def evaluate(Q, S, rec, chan, n, blank, mean_control=False, recon_n=0):
    """The held-out questions (run.evaluate's cards): accuracy with the message, with another card's
    message ('wrong') and, if asked, with the average message ('mean'); by kind; how close the vectors
    are to SmolLM2's own states at the same words."""
    chan.eval()
    rng = random.Random(EVAL_SEED)
    exs = [make_example(rng, 2) for _ in range(n)]
    msgs, tgts, tids = [], [], []
    for i in range(0, n, 16):
        cards = [e.card for e in exs[i:i + 16]]
        msgs.append(chan(Q.read_cards(cards)[0]))
        t, ids = targets(S, rec, cards, blank)
        tgts.append(t); tids.append(ids)
    msgs, tgts, tids = torch.cat(msgs), torch.cat(tgts), torch.cat(tids)
    metrics = {}
    mu = tgts.reshape(-1, tgts.shape[-1]).mean(0)
    metrics["cos_to_own_state"] = F.cosine_similarity(msgs, tgts, dim=-1).mean().item()
    metrics["centered_cos_to_own_state"] = F.cosine_similarity(msgs - mu, tgts - mu, dim=-1).mean().item()
    if rec.layer == 0 and rec.mode == "replace":
        near = (F.normalize(msgs, dim=-1) @ S.unit_emb.T).argmax(-1)
        metrics["nearest_word_is_own_piece"] = (near == tids).float().mean().item()
    rows = []
    for i, ex in enumerate(exs):
        rows.append(dict(card=ex.card, question=ex.question, answer=ex.answer, kind=ex.kind,
                         vektor=rec.generate(msgs[i], ex.question),
                         wrong=rec.generate(msgs[(i + 1) % n], ex.question)))
    conds = ["vektor", "wrong"]
    if mean_control:
        avg = msgs.mean(0)       # as hub.evaluate: the plain average, not rescaled
        for r, ex in zip(rows, exs):
            r["mean"] = rec.generate(avg, ex.question)
        conds.append("mean")
    for c in conds:
        metrics[c] = rate(rows, c)
    for kind in CHANCE:
        metrics[f"vektor_{kind}"] = rate([r for r in rows if r["kind"] == kind], "vektor")
    recon = []
    for ex, m in list(zip(exs, msgs))[:recon_n]:
        out = rec.generate(m, RECON_QUESTION, max_new=80)
        recon.append(dict(card=ex.card, reconstruction=out, overlap=word_overlap(out, ex.card)))
    if recon:
        metrics["recon_word_overlap"] = sum(r["overlap"] for r in recon) / len(recon)
    chan.train()
    free()
    return metrics, rows, recon


def first_reach(history, key, level):
    for h in history:
        if h[key] >= level:
            return h["step"], h["minutes"]
    return None, None


def train_one(Q, S, layer, args, out, stats=None):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(vars(args), layer=layer), indent=2))
    log = open(out / "log.jsonl", "a")
    rec = DeepReceiver(S, layer, args.mode)
    stats = stats or layer_stats(S, [layer])
    st = stats[layer]
    blank = blank_states(rec, [layer])[layer]
    if args.mode == "add":
        tgt_norm = st["delta_norm"]
    else:
        tgt_norm = S.embed_norm if layer == 0 else st["text_norm"]
    torch.manual_seed(args.seed)
    chan = Channel(Q.dim, S.dim, tgt_norm).to(hub.device)
    print(f"=== layer {layer} ({args.mode}): vectors scaled to {tgt_norm:.2f} (SmolLM2's layer-{layer} states at "
          f"the 8 words: {st['text_norm']:.2f} +- {st['text_norm_sd']:.2f}; blank there {st['blank_norm']:.2f}); "
          f"{args.warm} warm-up steps + {args.steps - args.warm} task steps; aux {args.aux}; out {out}", flush=True)
    opt = torch.optim.AdamW(chan.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.lr_warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(total, 1))))))
    rng = random.Random(args.seed)
    running, history, skipped, firsts, warm_hist, ce_hist = {}, [], 0, {}, [], []
    clock = dict(warm=0.0, task=0.0, n_warm=0, n_task=0)
    t_train = 0.0   # wall time spent training (evaluations excluded)
    for step in range(1, total + 1):
        t0 = time.time()
        warm = step <= args.warm
        exs = [make_example(rng, 2, 0.0 if warm else args.recon_frac) for _ in range(args.batch)]
        cards = [e.card for e in exs]
        h, _ = Q.read_cards(cards)
        msg = chan(h)
        parts, loss = {}, 0.0
        if warm or args.aux > 0:
            tgt, _ = targets(S, rec, cards, blank)
            al = (1 - F.cosine_similarity(msg, tgt, dim=-1)).mean()
            parts["align"] = al.item()
            loss = al if warm else args.aux * al
        if not warm:
            ce = rec.loss(exs, msg)
            parts["ce"] = ce.item()
            loss = loss + ce
        ok = math.isfinite(loss.item())
        if ok:
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(chan.parameters(), 1.0)
            ok = math.isfinite(norm.item())
        if not ok:
            skipped += 1
            opt.zero_grad(set_to_none=True); sched.step()
            print(f"step {step}: skipped (non-finite loss or gradient; {skipped} so far)", flush=True)
            continue
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        sync()
        dt = time.time() - t0
        t_train += dt
        phase = "warm" if warm else "task"
        clock[phase] += dt; clock["n_" + phase] += 1
        for k, v in parts.items():
            running[k] = v if k not in running else 0.95 * running[k] + 0.05 * v
        if warm:
            warm_hist.append(parts["align"])
        else:
            ce_hist.append(parts["ce"])
        if step % 25 == 0 or step == 1 or step == args.warm + 1:
            print(f"step {step:5d}  " + "  ".join(f"{k} {v:.3f}" for k, v in running.items()) +
                  f"  {dt:.2f}s/step  ({phase})", flush=True)
            log.write(json.dumps(dict(step=step, phase=phase, **running, lr=sched.get_last_lr()[0], sec=dt)) + "\n")
            log.flush()
        if step == args.warm:
            running = {}
        if step % args.eval_every == 0 and step < total:
            m, _, _ = evaluate(Q, S, rec, chan, args.eval_small, blank)
            m.update(step=step, minutes=t_train / 60)
            history.append(m)
            print(f"  eval@{step} (64 cards): " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()
                                                          if isinstance(v, float)), flush=True)
            log.write(json.dumps(dict(step=step, eval=m)) + "\n"); log.flush()
    torch.save(dict(state=chan.state_dict(), tgt_norm=tgt_norm, layer=layer, mode=args.mode, args=vars(args)),
               out / "depth.pt")
    print("final evaluation ...", flush=True)
    metrics, rows, recon = evaluate(Q, S, rec, chan, args.eval_n, blank, mean_control=True, recon_n=8)
    small = dict(step=total, minutes=t_train / 60, vektor=rate(rows[:args.eval_small], "vektor"),
                 wrong=rate(rows[:args.eval_small], "wrong"))
    history.append(small)
    for level in (0.5, 0.8):
        s, mins = first_reach(history, "vektor", level)
        metrics[f"steps_to_{int(level * 100)}"] = s
        metrics[f"minutes_to_{int(level * 100)}"] = mins
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    firsts.update(align_first=mean(warm_hist[:10]), align_end_of_warmup=mean(warm_hist[-10:]),
                  ce_first=mean(ce_hist[:20]), ce_end=mean(ce_hist[-20:]))   # window means
    metrics.update(firsts)
    metrics.update(layer=layer, mode=args.mode, tgt_norm=tgt_norm, chance=sum(CHANCE.values()) / len(CHANCE),
                   sec_per_task_step=clock["task"] / max(clock["n_task"], 1),
                   sec_per_warm_step=clock["warm"] / max(clock["n_warm"], 1),
                   train_minutes=t_train / 60, skipped_steps=skipped,
                   curve=[dict(step=h["step"], vektor=h["vektor"], wrong=h["wrong"]) for h in history],
                   layer_stats=st)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "answers.json").write_text(json.dumps(dict(qa=rows, recon=recon), indent=1, ensure_ascii=False))
    log.write(json.dumps(dict(final=metrics)) + "\n"); log.close()
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("curve", "layer_stats")}, indent=1), flush=True)
    print("curve: " + "  ".join(f"{h['step']}:{h['vektor']:.2f}" for h in history), flush=True)
    del chan, opt
    free()
    return metrics


@torch.no_grad()
def pilot_checks(Q, S, args, report):
    dev = hub.device
    rng = random.Random(EVAL_SEED)
    exs = [make_example(rng, 2) for _ in range(args.check_n)]
    cards = [e.card for e in exs]
    rec0 = DeepReceiver(S, 0)
    # A. L = 0 is the usual pipeline: v15a's maps (Qwen's writer + SmolLM2's reader), answers through
    #    run.Receiver (inputs_embeds) and through the hook at layer 0 over the blanks.
    if args.v15a:
        writers, readers = {"Q": Writer(Q.dim).to(dev)}, {"S": Reader(S.dim, S.embed_norm).to(dev)}
        load_v15a(writers, readers, args.v15a)
        msgs = readers["S"](writers["Q"](Q.read_cards(cards)[0]))
        old = [S.answer_from_message(m, e.question) for m, e in zip(msgs, exs)]
        new = [rec0.generate(m, e.question) for m, e in zip(msgs, exs)]
        loss_old, _ = S.loss(exs[:8], list(msgs[:8]))
        loss_new = rec0.loss(exs[:8], msgs[:8])
        lg_old = S.model(inputs_embeds=S.prompt(msgs[0], exs[0].question)[None]).logits.float()
        with rec0.inject(msgs[:1]):
            lg_new = S.model(inputs_embeds=rec0.prompt(exs[0].question)).logits.float()
        report["L0_reproduces_v15a"] = dict(
            n=len(exs), same_answers=sum(a == b for a, b in zip(old, new)),
            accuracy_run_receiver=sum(is_correct(a, e.answer, e.question) for a, e in zip(old, exs)) / len(exs),
            accuracy_hook_layer0=sum(is_correct(a, e.answer, e.question) for a, e in zip(new, exs)) / len(exs),
            loss_run_receiver=loss_old.item(), loss_hook_layer0=loss_new.item(),
            max_abs_logit_diff=(lg_old - lg_new).abs().max().item(),
            examples=[dict(q=e.question, gold=e.answer, run_receiver=a, hook=b) for e, a, b in list(zip(exs, old, new))[:6]])
        print("A. L=0 reproduces v15a:", json.dumps({k: v for k, v in report["L0_reproduces_v15a"].items()
                                                     if k != "examples"}), flush=True)
    # B. The hook replaces exactly the slots: writing back the states layer L gets there in the same
    #    prompt (captured in a pass without injection) changes nothing, adding zero changes nothing,
    #    writing something else changes the output, but never before the slots.
    hook = {}
    for L in args.check_layers:
        rec, reca = DeepReceiver(S, L), DeepReceiver(S, L, "add")
        emb = rec.prompt(exs[0].question)
        got = {}
        handle = S.model.model.layers[L].register_forward_pre_hook(
            lambda module, a: got.__setitem__("h", a[0][:, rec.start:rec.start + N_SLOTS].clone()))
        base = S.model(inputs_embeds=emb).logits.float()
        handle.remove()
        own = got["h"]                                           # [1, 8, dim], the model's dtype
        with rec.inject(own):
            same = S.model(inputs_embeds=emb).logits.float()
        with reca.inject(torch.zeros_like(own)):
            zero = S.model(inputs_embeds=emb).logits.float()
        other = F.normalize(torch.randn_like(own.float()), dim=-1) * own.float().norm(dim=-1, keepdim=True)
        with rec.inject(other):
            diff = S.model(inputs_embeds=emb).logits.float()
        hook[L] = dict(replace_with_own_states=(same - base).abs().max().item(),
                       add_zero=(zero - base).abs().max().item(),
                       replace_with_random=(diff - base).abs().max().item(),
                       slots_before_unchanged_positions=(diff[:, :rec.start] - base[:, :rec.start]).abs().max().item())
    report["hook_check"] = hook
    print("B. hook check (max |logit diff|):", json.dumps(hook), flush=True)
    # C. Generation: with the KV cache (injection in the prompt pass only) = without a cache (the whole
    #    sequence again with the injection for every new token). Messages: SmolLM2's own text states.
    #    In bfloat16 the two paths run different kernel shapes, so near-tied tokens can flip; the same
    #    comparison runs on a float32 copy of SmolLM2, and for each bfloat16 mismatch we report where the
    #    paths part and the top-2 logit margin there (the 1st step's logits are the same pass in both).
    def parting(ta, tb):
        for i, (x, y) in enumerate(zip(ta, tb)):
            if x.argmax() != y.argmax():
                top = x.topk(2).values
                return dict(step=i, margin=round((top[0] - top[1]).item(), 4), diff=round((x - y).abs().max().item(), 4))
        return None

    S32 = Party("S", 0.67, torch.float32)
    gen = {}
    for L in args.check_layers:
        st, _ = text_states(S, cards, [L])
        gen[L] = {}
        for name, party in (("bf16", S), ("fp32", S32)):
            rec = DeepReceiver(party, L)
            same, parts, diffs = 0, [], []
            for m, e in zip(st[L], exs):
                ta, tb = [], []
                a = rec.generate(m, e.question, trace=ta)
                b = rec.generate(m, e.question, cache=False, trace=tb)
                same += a == b
                k = min(len(ta), len(tb))
                diffs.append(max((x - y).abs().max().item() for x, y in zip(ta[:k], tb[:k])))
                if a != b:
                    parts.append(dict(cached=a, uncached=b, **(parting(ta, tb) or {})))
            gen[L][name] = dict(same=same, n=len(exs), max_logit_diff=max(diffs), mismatches=parts)
    del S32
    report["cache_check"] = gen
    print("C. cached vs uncached generation:", json.dumps({L: {k: (v["same"], v["n"], round(v["max_logit_diff"], 4))
                                                              for k, v in g.items()} for L, g in gen.items()}), flush=True)
    for L, g in gen.items():
        for mm in g["bf16"]["mismatches"]:
            print(f"   L={L} bf16 mismatch: {mm}", flush=True)
    free()
    a = report.get("L0_reproduces_v15a")
    failed = []
    if a and (a["same_answers"] < a["n"] or abs(a["loss_run_receiver"] - a["loss_hook_layer0"]) > 1e-3):
        failed.append("A: layer 0 does not reproduce run.Receiver")
    if not all(h["replace_with_own_states"] <= 1e-3 and h["add_zero"] <= 1e-3 and h["replace_with_random"] > 0
               and h["slots_before_unchanged_positions"] <= 1e-3 for h in hook.values()):
        failed.append("B: the hook changes more or less than the slots")
    if not all(g["fp32"]["same"] >= g["fp32"]["n"] - 1 for g in gen.values()):
        failed.append("C: cached generation differs from uncached in float32")
    return failed


@torch.no_grad()
def oracle(Q, S, args, stats, report):
    """No training: SmolLM2's own layer-L states at the 8 words (reading the card as text), written into
    the slots at layer L. How much of the card do they carry in a form SmolLM2 reads from layer L on?"""
    rng = random.Random(EVAL_SEED)
    exs = [make_example(rng, 2) for _ in range(args.oracle_n)]
    res = {}
    for L in args.layers:
        rec = DeepReceiver(S, L)
        own = torch.cat([text_states(S, [e.card for e in exs[i:i + 16]], [L])[0][L]
                         for i in range(0, len(exs), 16)])
        norm = S.embed_norm if L == 0 else stats[L]["text_norm"]
        scaled = F.normalize(own, dim=-1) * norm
        rows = []
        for i, ex in enumerate(exs):
            rows.append(dict(answer=ex.answer, question=ex.question, kind=ex.kind,
                             own=rec.generate(own[i], ex.question),
                             scaled=rec.generate(scaled[i], ex.question),
                             wrong=rec.generate(own[(i + 1) % len(exs)], ex.question)))
        res[L] = {c: rate(rows, c) for c in ("own", "scaled", "wrong")}
        res[L].update({f"own_{k}": rate([r for r in rows if r["kind"] == k], "own") for k in CHANCE})
        res[L]["samples"] = [(r["question"], r["answer"], r["own"]) for r in rows[:5]]
        print(f"oracle L={L}: " + "  ".join(f"{k}={v:.3f}" for k, v in res[L].items() if k != "samples"), flush=True)
        free()
    report["oracle"] = res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["pilot", "train"])
    p.add_argument("--layers", type=int, nargs="*", default=None,
                   help="train: the layers to run one after another; pilot: the layers for statistics and the oracle")
    p.add_argument("--mode", default="replace", choices=["replace", "add"])
    p.add_argument("--steps", type=int, default=None, help="all steps, warm-up included (train 1500, pilot 300)")
    p.add_argument("--warm", type=int, default=None, help="alignment-only steps at the start (train 250, pilot 100)")
    p.add_argument("--aux", type=float, default=0.0, help="alignment weight during task training (0 = warm-up only)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-warmup", type=int, default=100)
    p.add_argument("--recon-frac", type=float, default=0.25)
    p.add_argument("--eval-every", type=int, default=None, help="train 250, pilot 100")
    p.add_argument("--eval-small", type=int, default=64)
    p.add_argument("--eval-n", type=int, default=300)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--out", default="runs/depth-pilot", help="pilot: output folder")
    p.add_argument("--out-prefix", default="runs/depth", help="train: folders <prefix>-L<layer>[-add]<tag>")
    p.add_argument("--tag", default="")
    p.add_argument("--pilot-layers", type=int, nargs="*", default=[8])
    p.add_argument("--check-layers", type=int, nargs="*", default=[0, 12, 20])
    p.add_argument("--check-n", type=int, default=16)
    p.add_argument("--oracle-n", type=int, default=64)
    p.add_argument("--v15a", default="runs/v15a-last-pieces/translator.pt")
    args = p.parse_args()
    pilot = args.command == "pilot"
    args.layers = args.layers if args.layers is not None else LAYERS
    args.steps = args.steps if args.steps is not None else (300 if pilot else 1500)
    args.warm = args.warm if args.warm is not None else (100 if pilot else 250)
    args.eval_every = args.eval_every if args.eval_every is not None else (100 if pilot else 250)

    t0 = time.time()
    Q = Party("Q", 0.67, torch.bfloat16)          # Qwen writes from layer 16 of 24
    S = Party("S", 0.67, torch.bfloat16)          # SmolLM2 receives (its .layer is not used here)
    print(f"device={hub.device}; Qwen layer {Q.layer}; SmolLM2 has {S.model.config.num_hidden_layers} layers, "
          f"width {S.dim}; placeholder {PLACEHOLDER!r} = id {S.ids(PLACEHOLDER)}; loaded in {time.time() - t0:.0f}s",
          flush=True)
    if pilot:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(vars(args), indent=2))
        report = {}
        failed = pilot_checks(Q, S, args, report)
        report["failed_checks"] = failed
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
        if failed:
            print("CHECKS FAILED: " + "; ".join(failed), flush=True)
            sys.exit(2)
        stats = layer_stats(S, sorted(set(args.layers) | set(args.pilot_layers)))
        report["layer_stats"] = stats
        print("layer stats:", flush=True)
        for L in sorted(k for k in stats if isinstance(k, int)):
            print(f"  L={L}: " + "  ".join(f"{k}={v if isinstance(v, list) else round(v, 3)}"
                                          for k, v in stats[L].items()), flush=True)
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
        oracle(Q, S, args, stats, report)
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
        report["training"] = {}
        for L in args.pilot_layers:
            pa = argparse.Namespace(**vars(args))
            pa.eval_n = args.eval_small
            m = train_one(Q, S, L, pa, out / f"L{L}", stats)
            report["training"][L] = {k: v for k, v in m.items() if k != "layer_stats"}
            (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
            learned = (m.get("align_end_of_warmup") is not None and m["align_end_of_warmup"] < 0.9 * m["align_first"]
                       and m["ce_end"] < 0.9 * m["ce_first"])
            if not learned:
                print(f"PILOT DID NOT LEARN at layer {L}: align {m.get('align_first')} -> {m.get('align_end_of_warmup')}, "
                      f"ce {m.get('ce_first')} -> {m.get('ce_end')}", flush=True)
                sys.exit(3)
    else:
        for L in args.layers:
            name = f"{args.out_prefix}-L{L}" + ("-add" if args.mode == "add" else "") + args.tag
            train_one(Q, S, L, args, Path(name))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
