"""Pack: frozen Qwen packs a card into K of its own memory positions, then answers from those alone.

Every channel so far sends vectors into the bottom of the receiver, where word embeddings go, and the
receiver has to make sense of them through all its layers. Here the message is the model's own
working memory. K learned vectors (the same for every card) follow the card; frozen Qwen reads the
card and, at those K positions, keeps what its attention gathers there, in every layer, as keys and
values. Each question then sees only those K positions and the fixed prefix (the one-shot example and
"Message:"): an attention mask hides the card's own positions from it. Only the K vectors learn
(K x 896 numbers): they learn where Qwen should look, and Qwen does the rest. A card of about 72
tokens becomes K positions of Qwen's cache. zip.py's writer had to learn reading from nothing and sent
one message for every card; this writer is Qwen itself, and a slot that attends to the card cannot
help carrying it.

Conditions, on held-out-word cards (open_hub.eval_set's test words, 2 people), every question in its
own wording and in open_hub.REWORDED's two (never trained on):
  text    the questions see the whole card: the card read as text, in this same layout
  blind   the questions see only the prefix: guessing with no card
  tail    the questions see the card's last K positions only (nothing learned)
  start   K slots at their starting vectors (the embeddings of a plain phrase), before training
  pack    the K slots after training
Training: training-word cards, every question in one of cram.WORDINGS' six wordings (none of them
REWORDED's), answer cross-entropy only.

One forward pass holds a whole card: prefix, card, slots, then one block per question. Every block
starts at the position right after the slots (the blocks share positions) and sees the prefix, the
slots and itself; a custom 4-D attention mask does it (transformers passes a 4-D mask through as it
is). Qwen and SmolLM2 only: LFM2's convolution layers would carry the card past the mask.

--lora R gives the packer its own low-rank adapters (rank R, in every projection of every layer) at the
card's and the slots' positions only: the packer becomes a trained Qwen, the reader stays frozen Qwen,
which reads the packet through its own attention (as 500xCompressor does, but with the reader frozen
and the answers alone as the signal). lora-k{K}.pt holds them.

--eval-only reads the saved slots in other arrangements (mixed): the card cut in two, one card a person,
each packed on its own as two agents would, and the questions reading both packets (or only the asked
person's); and a packet packed again (relay). Other apps' share of the GPU leaves this process about
3.8 GB on this Mac: --micro 4.

    python3 gpu_lock.py -- python3 -I -u pack.py --out runs/pack-smoke --ks 2 --steps 3 --eval-cards 4
    python3 gpu_lock.py -- python3 -I -u pack.py --out runs/pack-a --ks 8,1,32 --steps 600 --micro 4
    python3 gpu_lock.py -- python3 -I -u pack.py --out runs/pack-a --ks 8,1,32 --eval-only
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from run import POST, is_correct
from hub import Party
from open_hub import REWORDED, eval_set, make_ex, vocab
from cram import WORDINGS, card_questions
from probe_cram import REVERSE   # "Who lives in {v}?": the value given, the person asked

START = "\nIn short: who lives where, which color, lucky number and lucky word, for each person."
BUCKET = 32   # rows are padded to a multiple of this length
LORA = {"on": False, "gate": None, "mods": {}}   # the packer's adapters; gate [B, L]: the packer's positions


def add_lora(R, r):
    """Rank-r adapters on every projection of every layer, active where LORA["gate"] is set."""
    def hook(mod, inp, out):
        g = LORA["gate"]
        if not LORA["on"] or g is None:
            return out
        A, B = LORA["mods"][mod.lora_name]
        x = inp[0]
        return out + F.linear(F.linear(x, A.to(x.dtype)), B.to(x.dtype)) * (2.0 * g[..., None].to(x.dtype))
    LORA["model"], LORA["mods"] = R.model, {}
    for i, layer in enumerate(R.model.model.layers):
        for part, names in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                            ("mlp", ("gate_proj", "up_proj", "down_proj"))):
            for n in names:
                lin = getattr(getattr(layer, part), n)
                lin.lora_name = f"{i}.{n}"
                A = torch.nn.Parameter(torch.randn(r, lin.in_features, device=R.device) / lin.in_features ** 0.5)
                B = torch.nn.Parameter(torch.zeros(lin.out_features, r, device=R.device))
                LORA["mods"][lin.lora_name] = (A, B)
                lin.register_forward_hook(hook)
    return [w for ab in LORA["mods"].values() for w in ab]


def batch(R, rows, slots, see):
    """rows: (card, [block ids]). slots: [k, d] or None. see: "card", "none" or t (the card's last t positions).
    Returns input embeddings [B, L, d], an additive mask [B, 1, L, L], position ids [B, L], block starts."""
    pre = R.demo_pre_ids
    k = 0 if slots is None else slots.shape[0]
    embs, segs, poss, viss, starts = [], [], [], [], []
    for card, blocks in rows:
        c = R.ids(" " + card)
        e, seg = [R.embed(pre + c)], [0] * len(pre) + [1] * len(c)
        if see == "card":
            vis = [False] * len(pre) + [True] * len(c)
        elif isinstance(see, int):
            vis = [False] * len(pre) + [i >= len(c) - see for i in range(len(c))]
        else:
            vis = [False] * (len(pre) + len(c))
        if k:
            e.append(slots.to(R.dtype))
            seg += [2] * k
            vis += [False] * k
        pos, base, st = list(range(len(seg))), len(seg), []
        for j, b in enumerate(blocks):
            st.append(len(seg))
            e.append(R.embed(b))
            seg += [3 + j] * len(b)
            pos += list(range(base, base + len(b)))
            vis += [False] * len(b)
        embs.append(torch.cat(e))
        segs.append(torch.tensor(seg))
        poss.append(torch.tensor(pos))
        viss.append(torch.tensor(vis))
        starts.append(st)
    emb = pad_sequence(embs, batch_first=True)
    seg = pad_sequence(segs, batch_first=True, padding_value=-1)
    pos = pad_sequence(poss, batch_first=True)
    vis = pad_sequence(viss, batch_first=True)
    extra = -emb.shape[1] % BUCKET   # few distinct lengths: the GPU's caches stay small
    if extra:
        b = emb.shape[0]
        emb = torch.cat([emb, emb.new_zeros(b, extra, emb.shape[2])], 1)
        seg = torch.cat([seg, seg.new_full((b, extra), -1)], 1)
        pos = torch.cat([pos, pos.new_zeros(b, extra)], 1)
        vis = torch.cat([vis, vis.new_zeros(b, extra)], 1)
    i = torch.arange(seg.shape[1])
    causal = (i[None, :] <= i[:, None])[None]
    sq, sk = seg[:, :, None], seg[:, None, :]
    allowed = causal & ((sk == 0)                                         # the prefix: everyone
                        | ((sq == 1) & (sk == 1))                         # the card reads itself
                        | ((sq == 2) & ((sk == 1) | (sk == 2)))           # the slots read the card and each other
                        | ((sq >= 3) & ((sk == 2) | (sk == sq) | ((sk == 1) & vis[:, None, :]))))  # a block: slots, itself
    mask = torch.zeros(allowed.shape, dtype=R.dtype).masked_fill(~allowed, torch.finfo(R.dtype).min)
    LORA["gate"] = ((seg == 1) | (seg == 2)).to(R.device) if k else None   # the packer: the card and the slots
    return emb, mask[:, None].to(R.device), pos.to(R.device), starts


def hidden(R, emb, mask, pos):
    return R.model.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state


def answer_loss(R, rows, slots, see):
    """rows: (card, [(question ids, answer ids)]) -> mean over questions of the answer's mean cross-entropy."""
    emb, mask, pos, starts = batch(R, [(c, [q + a for q, a in bl]) for c, bl in rows], slots, see)
    h = hidden(R, emb, mask, pos)
    rb, rt, tgt, which, n = [], [], [], [], 0
    for b, (_, bl) in enumerate(rows):
        for j, (q, a) in enumerate(bl):
            s = starts[b][j] + len(q) - 1
            rb += [b] * len(a)
            rt += list(range(s, s + len(a)))
            tgt += a
            which += [n] * len(a)
            n += 1
    ce = F.cross_entropy(R.model.lm_head(h[rb, rt]).float(), torch.tensor(tgt, device=R.device), reduction="none")
    which = torch.tensor(which, device=R.device)
    return (torch.zeros(n, device=R.device).index_add_(0, which, ce) / torch.bincount(which, minlength=n)).mean()


def standard(R, slots, see):
    """The trained layout (batch) for score's rows, whose keys are (card example, people asked)."""
    return lambda rows: batch(R, [(key[0].card, blocks) for key, blocks in rows], slots, see)


@torch.no_grad()
def answers(R, items, build, max_new=8, chunk=16):
    """items: (key, [questions]); build([(key, [block ids])]) -> batch tensors.
    Returns per item the greedy answer to each question (run.Receiver.greedy's stops)."""
    out = []
    for i in range(0, len(items), chunk):
        part = items[i:i + chunk]
        qids = [[R.ids(POST.format(q=q)) for q in qs] for _, qs in part]
        gen = [[[] for _ in qs] for _, qs in part]
        done = [[False] * len(qs) for _, qs in part]
        for t in range(max_new):
            rows = [(key, [q + g + [R.eos] * (max_new - len(g)) for q, g in zip(qq, gg)])
                    for (key, _), qq, gg in zip(part, qids, gen)]
            emb, mask, pos, starts = build(rows)
            h = hidden(R, emb, mask, pos)
            todo = [(b, j) for b in range(len(part)) for j in range(len(qids[b])) if not done[b][j]]
            if not todo:
                break
            nxt = R.model.lm_head(h[[b for b, _ in todo], [starts[b][j] + len(qids[b][j]) - 1 + t for b, j in todo]])
            for (b, j), tok in zip(todo, nxt.argmax(-1).tolist()):
                if tok == R.eos or "\n" in R.tok.decode([tok]):
                    done[b][j] = True
                else:
                    gen[b][j].append(tok)
                    done[b][j] = len(gen[b][j]) >= max_new
        out += [[R.tok.decode(g).strip() for g in gg] for gg in gen]
    return out


def score(R, exs, build, cond, k, sink, per_row=8, reverse=False):
    """Every card's questions, in their own wording and REWORDED's two: accuracy on each (and, with reverse,
    on REVERSE's question for each fact, whose answer is the person: a third accuracy).
    A card's 24 questions go in rows of per_row (each row repeats the prefix, the card and the slots);
    a row's key is (the card's example, the index of the person each question asks about)."""
    items, meta = [], []
    for ex in exs:
        people = list(ex.facts)
        qs, m, who = [], [], []
        for q, a, kind, name in card_questions(ex):
            asks = [(q, "original")] + [(w.format(n=name), "reworded") for w in REWORDED[kind]]
            if reverse:
                asks.append((REVERSE[kind].format(v=a), "reverse"))
            for text, group in asks:
                qs.append(text)
                m.append((text, name if group == "reverse" else a, group))
                who.append(people.index(name))
        for g in range(0, len(qs), per_row):
            items.append(((ex, who[g:g + per_row]), qs[g:g + per_row]))
            meta.append((ex, m[g:g + per_row]))
    said = answers(R, items, build)
    free(R)
    tally = {"original": [], "reworded": [], "reverse": []}
    for (ex, m), s in zip(meta, said):
        for (q, a, group), out in zip(m, s):
            right = is_correct(out, a, q)
            tally[group].append(right)
            sink.write(json.dumps({"k": k, "condition": cond, "card": ex.card, "question": q, "answer": a, "said": out,
                                   "right": right, "reworded": group == "reworded", "reverse": group == "reverse"}) + "\n")
    acc = tuple(sum(t) / len(t) for t in tally.values() if t)
    return acc


def free(R):
    if R.device.type == "mps":
        torch.mps.empty_cache()


def person_cards(ex):
    """The card cut in two: each person's sentences, in the card's order, as a card of its own."""
    sents = re.split(r"(?<=\.)\s+", ex.card.strip())
    return [" ".join(s for s in sents if s.startswith((n + " ", n + "'"))) for n in ex.facts]


def rows_batch(R, rows, packer=False):
    """rows: (segments, blocks). A segment: (input vectors [n, d], the segments it sees, its first position);
    a block: (ids, the segments it sees, its first position). Each sees itself causally and segment 0, the
    prefix. packer: the segments after the prefix are the packer's (its adapters act there). Returns what
    batch returns."""
    embs, segs, poss, links, starts = [], [], [], [], []
    for segments, blocks in rows:
        e, seg, pos, see, st = [], [], [], [], []
        for i, (x, s, p0) in enumerate(segments):
            e.append(x.to(R.dtype))
            seg += [i] * len(x)
            pos += range(p0, p0 + len(x))
            see.append((set(s) | {0}) - {i})   # its own tokens: causally, below
        for ids, s, p0 in blocks:
            st.append(len(seg))
            e.append(R.embed(ids))
            seg += [len(see)] * len(ids)
            pos += range(p0, p0 + len(ids))
            see.append((set(s) | {0}) - {len(see)})
        m = torch.zeros(len(see), len(see), dtype=torch.bool)
        for a, s in enumerate(see):
            m[a, sorted(s)] = True
        embs.append(torch.cat(e))
        segs.append(torch.tensor(seg))
        poss.append(torch.tensor(pos))
        links.append(m)
        starts.append(st)
    emb = pad_sequence(embs, batch_first=True)
    extra = -emb.shape[1] % BUCKET
    if extra:
        emb = torch.cat([emb, emb.new_zeros(emb.shape[0], extra, emb.shape[2])], 1)
    L = emb.shape[1]
    i = torch.arange(L)
    allowed = torch.zeros(len(rows), L, L, dtype=torch.bool)
    gate = torch.zeros(len(rows), L, dtype=torch.bool)
    for b, (sg, m) in enumerate(zip(segs, links)):
        gate[b, :len(sg)] = packer & (sg >= 1) & (sg < len(rows[b][0]))
        n = len(sg)
        allowed[b, :n, :n] = ((sg[:, None] == sg[None, :]) & (i[:n, None] >= i[None, :n])) | m[sg][:, sg]
        allowed[b, n:, 0] = True
    mask = torch.zeros(allowed.shape, dtype=R.dtype).masked_fill(~allowed, torch.finfo(R.dtype).min)
    pos = pad_sequence(poss, batch_first=True)
    pos = torch.cat([pos, pos.new_zeros(pos.shape[0], L - pos.shape[1])], 1)
    LORA["gate"] = gate.to(R.device) if packer else None
    return emb, mask[:, None].to(R.device), pos.to(R.device), starts


def mixed(R, slots, mode):
    """score's rows in other arrangements (keys: the card's example, the person each block asks about):
      pack        the trained layout, built here again (a check of this builder)
      split text  each person's sentences read as a card of its own, both from the same position; blocks see both
      split pack  each person's card packed into its own K slots; the blocks see both packets
      split own   the same, but a block sees only the packet of the person it asks about
      relay       the card packed into K slots, then those packed again into K new slots that see only them;
                  the blocks see only the second packet"""
    pre = R.demo_pre_ids
    P, k = len(pre), (0 if slots is None else slots.shape[0])

    def row(key, blocks):
        ex, who = key
        segs = [(R.embed(pre), set(), 0)]
        if mode in ("pack", "relay"):
            c = R.ids(" " + ex.card)
            segs += [(R.embed(c), set(), P), (slots, {1}, P + len(c))]
            if mode == "relay":
                segs.append((slots, {2}, P + len(c) + k))
            return segs, [(b, {len(segs) - 1}, segs[-1][2] + k) for b in blocks]
        cards = [R.ids(" " + c) for c in person_cards(ex)]
        packets = []
        for c in cards:
            segs.append((R.embed(c), set(), P))
            if mode != "split text":
                segs.append((slots, {len(segs) - 1}, P + len(c)))
            packets.append(len(segs) - 1)
        base = P + max(len(c) for c in cards) + k
        if mode == "split own":
            return segs, [(b, {packets[w]}, base) for b, w in zip(blocks, who)]
        return segs, [(b, set(packets), base) for b in blocks]

    return lambda rows: rows_batch(R, [row(key, blocks) for key, blocks in rows], packer=mode != "split text")


def mix(R, test, ks, out, reverse=False):
    """--eval-only: the trained slots read in other arrangements -> results-mix.json, answers-mix.jsonl."""
    sink, metrics = open(out / "answers-mix.jsonl", "w"), {"cards": len(test)}

    def put(name, acc):
        for part, x in zip(("original", "reworded", "reverse"), acc):
            metrics[f"{name}, {part}"] = x
        print(f"  {name}: " + ", ".join(f"{part} {x:.3f}" for part, x in zip(("original", "reworded", "reverse"), acc)), flush=True)
        (out / "results-mix.json").write_text(json.dumps(metrics, indent=1))

    put("split text", score(R, test, mixed(R, None, "split text"), "split text", 0, sink, reverse=reverse))
    for k in ks:
        slots = torch.load(out / f"slots-k{k}.pt").to(R.device)
        LORA["on"] = (out / f"lora-k{k}.pt").exists()
        if LORA["on"]:
            saved = torch.load(out / f"lora-k{k}.pt")
            if LORA.get("model") is not R.model:
                add_lora(R, next(iter(saved.values()))[0].shape[0])
            for name, (A, B) in saved.items():
                LORA["mods"][name][0].data.copy_(A)
                LORA["mods"][name][1].data.copy_(B)
        for mode in ("pack", "split pack", "split own", "relay"):
            put(f"{mode} {k}", score(R, test, mixed(R, slots, mode), f"{mode} {k}", k, sink, reverse=reverse))
    metrics["done"] = True
    (out / "results-mix.json").write_text(json.dumps(metrics, indent=1))


@torch.no_grad()
def check_layout(R, ex):
    """The text condition with one question must be plain causal reading of the same tokens."""
    q, a = card_questions(ex)[0][:2]
    block = R.ids(POST.format(q=q)) + R.ids(" " + a)
    emb, mask, pos, _ = batch(R, [(ex.card, [block])], None, "card")
    n = len(R.demo_pre_ids) + len(R.ids(" " + ex.card)) + len(block)
    h = hidden(R, emb, mask, pos)[:, :n]
    ref = R.model.model(inputs_embeds=emb[:, :n], use_cache=False).last_hidden_state
    return (h - ref).abs().max().item() / ref.abs().max().item()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Q", choices=["Q", "S"])
    p.add_argument("--ks", default="8,1", help="numbers of slots, one training each")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=16, help="cards a step, every question of each")
    p.add_argument("--micro", type=int, default=4, help="cards a forward pass (gradients add up over a step)")
    p.add_argument("--lr", type=float, default=0.05, help="Adam, on slots measured in embedding standard deviations")
    p.add_argument("--eval-cards", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--lora", type=int, default=0, help="rank of the packer's adapters (0: none, the slots alone learn)")
    p.add_argument("--lora-lr", type=float, default=5e-4)
    p.add_argument("--init", help="a pack run whose slots-k{K}.pt (and lora-k{K}.pt) to start from")
    p.add_argument("--reverse", action="store_true",
                   help="train on REVERSE's questions too (the value given, the person asked) and score them")
    p.add_argument("--reverse-per-card", type=int, default=4, help="with --reverse: reverse questions a card a step")
    p.add_argument("--no-baselines", action="store_true", help="skip text and blind (another job has them)")
    p.add_argument("--eval-only", action="store_true",
                   help="no training: read the saved slots-k{K}.pt of --ks in other arrangements (see mixed)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    vals = vocab()
    test = eval_set(vals["test"], 300, 2, 10_000)[:args.eval_cards]
    watch = test[:16]
    R = Party(args.model, 0.5, getattr(torch, args.dtype))
    std = R.emb.weight.float().std().item()
    print("layout check (text condition against plain reading, relative):", f"{check_layout(R, test[0]):.2e}", flush=True)
    if args.eval_only:
        mix(R, test, [int(x) for x in args.ks.split(",")], out, reverse=args.reverse)
        print("done", flush=True)
        return

    ks = [int(x) for x in args.ks.split(",")]
    log, sink = open(out / "log.jsonl", "a"), open(out / f"answers-k{'-'.join(map(str, ks))}.jsonl", "w")
    old = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}
    metrics = {**old, "done": False, "model": args.model, "cards": len(test),
               "tokens per card as text": sum(len(R.ids(" " + e.card)) for e in test) / len(test)}

    def put(name, acc):
        for part, x in zip(("original", "reworded", "reverse"), acc):
            metrics[f"{name}, {part}"] = x
        print(f"  {name}: " + ", ".join(f"{part} {x:.3f}" for part, x in zip(("original", "reworded", "reverse"), acc)), flush=True)
        (out / "results.json").write_text(json.dumps(metrics, indent=1))

    def watch_loss(slots):
        rows = [(e.card, [(R.ids(POST.format(q=q)), R.ids(" " + a) + [R.eos]) for q, a, _, _ in card_questions(e)])
                for e in watch]
        rew = [(e.card, [(R.ids(POST.format(q=w.format(n=n))), R.ids(" " + a) + [R.eos])
                         for _, a, kind, n in card_questions(e) for w in REWORDED[kind]]) for e in watch]
        with torch.no_grad():
            mean = lambda rs: sum(answer_loss(R, rs[m:m + 4], slots, "none").item() * len(rs[m:m + 4])
                                  for m in range(0, len(rs), 4)) / len(rs)
            got = mean(rows), mean(rew)
        free(R)
        return got

    rng = random.Random(args.seed + 1)
    for k in ks:   # training first: evaluations at many lengths swell the GPU's caches
        start = R.ids(START)
        start = (start * (k // len(start) + 1))[:k]
        u = torch.nn.Parameter(R.embed(start).detach().float() / std)
        u0 = u.detach().clone()
        free(R)
        groups = [{"params": [u], "lr": args.lr}]
        if args.lora:
            adapters = (add_lora(R, args.lora) if LORA.get("model") is not R.model
                        else [w for ab in LORA["mods"].values() for w in ab])
            for A, B in LORA["mods"].values():
                A.data.copy_(torch.randn_like(A) / A.shape[1] ** 0.5)
                B.data.zero_()
            groups.append({"params": adapters, "lr": args.lora_lr})
            metrics["adapter numbers"] = sum(w.numel() for w in adapters)
        if args.init:   # go on from a run's packer
            u.data.copy_(torch.load(Path(args.init) / f"slots-k{k}.pt").float().to(u.device) / std)
            if args.lora:
                for name, (A, B) in torch.load(Path(args.init) / f"lora-k{k}.pt").items():
                    LORA["mods"][name][0].data.copy_(A)
                    LORA["mods"][name][1].data.copy_(B)
        LORA["on"] = bool(args.lora)
        opt = torch.optim.Adam(groups)
        warm = min(20, args.steps)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))))
        t0, seen = time.time(), []
        for step in range(1, args.steps + 1):
            rows = []
            for _ in range(args.batch):
                ex = make_ex(rng, vals["train"], 2, 0.0)
                blocks = [(R.ids(POST.format(q=rng.choice(WORDINGS[kind]).format(n=n))), R.ids(" " + a) + [R.eos])
                          for _, a, kind, n in card_questions(ex)]
                if args.reverse:   # a few of the card's facts asked the other way round
                    blocks += rng.sample([(R.ids(POST.format(q=REVERSE[kind].format(v=a))), R.ids(" " + n) + [R.eos])
                                          for _, a, kind, n in card_questions(ex)], args.reverse_per_card)
                rows.append((ex.card, blocks))
            opt.zero_grad()
            total = 0.0
            for m in range(0, len(rows), args.micro):
                part = rows[m:m + args.micro]
                loss = answer_loss(R, part, u * std, "none") * len(part) / len(rows)
                loss.backward()
                total += loss.item()
            opt.step()
            sched.step()
            seen.append(total)
            if step % 25 == 0 or step == args.steps:
                row = {"step": step, f"answer loss, {k} slots": sum(seen) / len(seen), "s_per_step": (time.time() - t0) / step,
                       f"slot norm / embedding norm, {k} slots": (u.detach() * std).norm(dim=-1).mean().item() / R.embed_norm}
                if step % args.eval_every == 0 or step == args.steps:
                    row[f"held-out answer loss, {k} slots"], row[f"held-out answer loss reworded, {k} slots"] = watch_loss(u * std)
                print(" ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items()), flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()
                seen = []
                free(R)
        torch.save(u.detach().cpu() * std, out / f"slots-k{k}.pt")
        if args.lora:
            torch.save({n: (A.detach().cpu(), B.detach().cpu()) for n, (A, B) in LORA["mods"].items()}, out / f"lora-k{k}.pt")
        metrics[f"train minutes {k}"] = (time.time() - t0) / 60
        free(R)
        with torch.no_grad():
            put(f"pack {k}", score(R, test, standard(R, u * std, "none"), f"pack {k}", k, sink, reverse=args.reverse))
            LORA["on"] = False   # the baselines: frozen Qwen
            put(f"start {k}", score(R, test, standard(R, u0 * std, "none"), f"start {k}", k, sink))
            put(f"tail {k}", score(R, test, standard(R, None, k), f"tail {k}", k, sink))
    if not args.no_baselines:
        put("text", score(R, test, standard(R, None, "card"), "text", 0, sink))
        put("blind", score(R, test, standard(R, None, "none"), "blind", 0, sink))
    metrics["done"] = True
    (out / "results.json").write_text(json.dumps(metrics, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
