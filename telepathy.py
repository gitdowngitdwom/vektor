"""Telepathy: the message goes into the receiver's weights, not into its context.

v15a (runs/v15a-last-pieces) turns Qwen's reading of a fact card into 8 vectors that SmolLM2 reads in
its context, "Message: <8 vectors>\\nQuestion: <q>\\nAnswer:", and answers 96.0% of the 300 held-out
questions. Here SmolLM2's context holds only "Question: <q>\\nAnswer:": no message vectors, no card.
The same 8 vectors go to a synapse writer, which turns them into new key-value memories in SmolLM2's
feed-forward layers (Geva et al. 2021: feed-forward layers are key-value memories). For each chosen
layer l, the MLP's down-projection W_l (960 x 2560) becomes

    W_l + dW_l,   dW_l = sum_j v_lj k_lj^T,   j = 1..8   (rank <= 8)

with each key k_lj in the MLP's 2560-d hidden space and each value v_lj in the 960-d residual stream:
wherever the MLP's hidden activation x lines up with a key, (x . k_lj) times the value is added to the
residual stream. The writer never sees the question, so one update has to hold all six facts.
Only the writer learns; Qwen, the v15a translator and SmolLM2 stay frozen (--train-translator lets
the translator's two Linear layers learn too, and then the message is no longer v15a's).

The update is applied by a forward hook on each chosen down_proj that adds sum_j (x . k_lj) v_lj,
computed in float32, to what the layer computed with W_l: together exactly x (W_l + dW_l)^T, one dW
per example in the batch. The final evaluation checks this against a float32 copy of SmolLM2 whose
weight matrices were actually changed.

    python3 gpu_lock.py -- python3 -u telepathy.py --steps 5 --eval-n 16 --persist-n 4 --out runs/telepathy-smoke
    python3 gpu_lock.py -- python3 -u telepathy.py --steps 600 --out runs/telepathy-a
    python3 gpu_lock.py -- python3 -u telepathy.py --steps 1200 --distill 5 --out runs/telepathy-b

Trained on the answer alone (runs/telepathy-a), the writer learns only to make the receiver answer in
the right format, the same for every card. --distill adds a state loss: the receiver's residual stream
with the written weights should come close to its residual stream when it reads the same 8 vectors in
its context (v15a's prompt), at the positions from the asked name on. The teacher pass only shapes
training; every evaluation gives the receiver the question alone.
"""

import argparse
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from cards import ATTRIBUTES, CHANCE, FACT, REL, make_example
from run import POST, PRE, Receiver, Sender, answer_words, arrange, is_correct, keep_positions, load_frozen, pick_device
from translator import TokenTranslator

PROMPT = "Question: {q}\nAnswer:"
SLOTS = 8  # v15a's message for a two-person card: each name's last piece (alphabetical), then each value's


class Norm(nn.Module):
    """LayerNorm as plain tensor ops. On this Mac's GPU, nn.LayerNorm's learnable weights can get garbage
    gradients (a stale buffer from the previous backward), so the writer never uses nn.LayerNorm."""

    def __init__(self, dim, affine=True):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim)) if affine else None
        self.beta = nn.Parameter(torch.zeros(dim)) if affine else None

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
        return x if self.gamma is None else x * self.gamma + self.beta


class Block(nn.Module):
    """Pre-norm self-attention plus MLP over the message's 8 vectors: a value can pick up its owner's name."""

    def __init__(self, width, heads):
        super().__init__()
        self.norm_attn, self.norm_mlp = Norm(width), Norm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        h = self.norm_attn(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))


class SynapseWriter(nn.Module):
    """From a card's 8 message vectors to 8 key-value memories in each chosen layer of the receiver."""

    def __init__(self, msg_dim, inter_dim, hidden_dim, n_layers, width=512, depth=2, heads=8, slots=SLOTS):
        super().__init__()
        self.config = dict(msg_dim=msg_dim, inter_dim=inter_dim, hidden_dim=hidden_dim, n_layers=n_layers,
                           width=width, depth=depth, heads=heads, slots=slots)
        self.inp = nn.Sequential(Norm(msg_dim, affine=False), nn.Linear(msg_dim, width))
        self.pos = nn.Parameter(torch.randn(slots, width) * 0.02)  # which slot: a name or a value, in message order
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = Norm(width)
        self.keys = nn.ModuleList(nn.Linear(width, inter_dim) for _ in range(n_layers))
        self.values = nn.ModuleList(nn.Linear(width, hidden_dim) for _ in range(n_layers))
        for v in self.values:  # dW = 0 at the start: training begins from the unchanged receiver, as LoRA does
            nn.init.zeros_(v.weight)
            nn.init.zeros_(v.bias)
        self.gates = nn.Parameter(torch.ones(n_layers))

    def forward(self, msgs):
        """msgs [batch, 8, msg_dim] -> per layer (keys [batch, 8, inter_dim], unit length; values [batch, 8, hidden_dim])."""
        h = self.inp(msgs) + self.pos
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return [(F.normalize(k(h), dim=-1), g * v(h)) for k, v, g in zip(self.keys, self.values, self.gates)]


class Synapses:
    """Runs the chosen layers' MLP down-projection with weights W + dW, dW = sum_j v_j k_j^T, one dW per example.

    The hook adds sum_j (x . k_j) v_j, in float32, to x W^T, which the layer already computed: together
    x (W + dW)^T. With mem = None the receiver runs unchanged. trace, if a dict, collects (coefficients,
    added vectors) per layer for the last forward.
    """

    def __init__(self, model, layers):
        self.mem, self.trace = None, None
        self.handles = [model.model.layers[l].mlp.down_proj.register_forward_hook(self._hook(i))
                        for i, l in enumerate(layers)]

    def _hook(self, i):
        def add(module, inputs, out):
            if self.mem is None:
                return None
            keys, values = self.mem[i]
            coef = torch.einsum("btk,brk->btr", inputs[0].float(), keys)  # how well x matches each key
            delta = torch.einsum("btr,brd->btd", coef, values)
            if self.trace is not None:
                self.trace[i] = (coef.detach(), delta.detach())
            return out + delta.to(out.dtype)
        return add

    def remove(self):
        for h in self.handles:
            h.remove()


def messages(sender, translator, cards, keep):
    """v15a's message for each card, [batch, 8, 960]: exactly what SmolLM2 gets in context in v15a."""
    h, m, _ = sender.encode(cards)
    msg, mask = translator(h, keep_positions(m, cards, keep, sender.tok))
    return torch.stack(arrange(msg, mask, m, cards, keep, sender.tok)).float()


@torch.no_grad()
def all_messages(sender, translator, cards, keep, bs=16):
    return torch.cat([messages(sender, translator, cards[i:i + bs], keep) for i in range(0, len(cards), bs)])


@torch.no_grad()
def write(writer, msgs, bs=64):
    """Each card's memories, written once: per layer (keys [n, 8, 2560], values [n, 8, 960])."""
    parts = [writer(msgs[i:i + bs]) for i in range(0, len(msgs), bs)]
    return [(torch.cat([p[l][0] for p in parts]), torch.cat([p[l][1] for p in parts])) for l in range(len(parts[0]))]


def pick(mems, idx):
    idx = torch.as_tensor(list(idx), dtype=torch.long, device=mems[0][0].device)
    return [(k[idx], v[idx]) for k, v in mems]


def name_start(tok, ex):
    """The first piece of the asked name in the question-only prompt."""
    prompt = PROMPT.format(q=ex.question)
    a = re.search(rf"\b{asked(ex.card, ex.question)}\b", prompt).start()
    offsets = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return next(t for t, (s, e) in enumerate(offsets) if e > a)


def train_loss(receiver, syn, mem, exs, msgs, distill=0.0, match_layers=()):
    """The training loss and its parts, averaged per example.

    ce:    cross-entropy on " <answer>" + end-of-text after the question alone (as Receiver.loss).
    state: if distill > 0, how far the receiver's residual stream with the written weights is from the
           same receiver's residual stream when it reads the same 8 vectors in its context instead (v15a's
           prompt: "Message:" + vectors + "\\n" + the same question and answer, no written weights):
           squared distance over the teacher's squared norm, at every position from the asked name's
           first piece to the answer's last piece, at the input of each of match_layers. A training
           signal only: evaluation gives the receiver the question alone.
    """
    dev = receiver.device
    prompts = [receiver.ids(PROMPT.format(q=ex.question)) for ex in exs]
    answers = [receiver.ids(" " + ex.answer) + [receiver.eos] for ex in exs]
    seqs = [receiver.embed(p + a) for p, a in zip(prompts, answers)]
    attn = pad_sequence([torch.ones(len(s), dtype=torch.long) for s in seqs], batch_first=True).to(dev)
    syn.mem = mem
    try:
        out = receiver.model.model(inputs_embeds=pad_sequence(seqs, batch_first=True), attention_mask=attn,
                                   output_hidden_states=distill > 0)
    finally:
        syn.mem = None
    # The logits at position i predict token i + 1: the answer's pieces from the prompt's last position on.
    rows = torch.cat([torch.full((len(a),), b, dtype=torch.long) for b, a in enumerate(answers)]).to(dev)
    cols = torch.cat([torch.arange(len(p) - 1, len(p) - 1 + len(a)) for p, a in zip(prompts, answers)]).to(dev)
    logits = receiver.model.lm_head(out.last_hidden_state[rows, cols]).float().split([len(a) for a in answers])
    ce = torch.stack([F.cross_entropy(lg, torch.tensor(a, device=dev)) for lg, a in zip(logits, answers)]).mean()
    parts = {"ce": ce.item()}
    if distill <= 0:
        return ce, parts
    offset = len(receiver.pre_ids) + SLOTS + 1  # teacher: "Message:" + 8 vectors + "\n" + the student's sequence
    newline = receiver.ids("\n")
    with torch.no_grad():
        tseqs = [torch.cat([receiver.embed(receiver.pre_ids), m.to(receiver.dtype), receiver.embed(newline + p + a)])
                 for m, p, a in zip(msgs, prompts, answers)]
        tattn = pad_sequence([torch.ones(len(s), dtype=torch.long) for s in tseqs], batch_first=True).to(dev)
        teacher = receiver.model.model(inputs_embeds=pad_sequence(tseqs, batch_first=True), attention_mask=tattn,
                                       output_hidden_states=True).hidden_states
    terms = []
    for b, (ex, p, a) in enumerate(zip(exs, prompts, answers)):
        pos = torch.arange(name_start(receiver.tok, ex), len(p) + len(a) - 1, device=dev)  # not the end-of-text input
        for L in match_layers:
            s, t = out.hidden_states[L][b, pos].float(), teacher[L][b, pos + offset].float()
            terms.append((((s - t) ** 2).sum(-1) / (t ** 2).sum(-1)).mean())
    state = torch.stack(terms).mean()
    parts["state"] = state.item()
    return ce + distill * state, parts


@torch.no_grad()
def generate(receiver, syn, prompts, mem_for, max_new=8, bs=64):
    """Greedy answers as Receiver.greedy gives them, in batches of equally long prompts (no padding).

    prompts: [T, 960] embeddings; mem_for(indices) gives those prompts' memories, or None for none.
    """
    out = [""] * len(prompts)
    groups = defaultdict(list)
    for i, p in enumerate(prompts):
        groups[p.shape[0]].append(i)
    tok, dev = receiver.tok, receiver.device
    for members in groups.values():
        for s in range(0, len(members), bs):
            idx = members[s:s + bs]
            syn.mem = mem_for(idx)
            try:
                res = receiver.model(inputs_embeds=torch.stack([prompts[i] for i in idx]), use_cache=True,
                                     logits_to_keep=1)
                gen, done = [[] for _ in idx], [False] * len(idx)
                for _ in range(max_new):
                    nxt = res.logits[:, -1].argmax(-1).tolist()
                    for j, t in enumerate(nxt):
                        if not done[j]:
                            if t == receiver.eos or "\n" in tok.decode([t]):
                                done[j] = True
                            else:
                                gen[j].append(t)
                    if all(done):
                        break
                    res = receiver.model(input_ids=torch.tensor(nxt, device=dev)[:, None],
                                         past_key_values=res.past_key_values, use_cache=True, logits_to_keep=1)
            finally:
                syn.mem = None
            for j, i in enumerate(idx):
                out[i] = tok.decode(gen[j]).strip()
    return out


def people(card):
    """The card's names in order of first mention."""
    return list(dict.fromkeys(m.group("name") for m in FACT.finditer(card)))


def facts_of(card):
    """name -> kind -> value"""
    out = {}
    for m in FACT.finditer(card):
        out.setdefault(m.group("name"), {})[REL[m.group("rel")]] = m.group("value")
    return out


def asked(card, question):
    words = question.replace("'s", " ").replace("?", " ").split()
    return next(n for n in people(card) if n in words)


def outcome(generated, card, question, kind):
    """right; the other person's value of the asked kind; nothing; or something else."""
    f, name = facts_of(card), asked(card, question)
    if is_correct(generated, f[name][kind], question):
        return "right"
    words = set(answer_words(generated, question))
    if any(f[n][kind].lower() in words for n in f if n != name):
        return "other person"
    return "empty" if not generated else "something else"


def from_card(generated, card, question, kind):
    """Whether the answer is a value of the asked kind from this card (anyone's)."""
    words = set(answer_words(generated, question))
    return any(v[kind].lower() in words for v in facts_of(card).values())


@torch.no_grad()
def fire_map(receiver, syn, mems, exs):
    """Where the memories write, teacher-forced on the right answer.

    by_position: mean |added vector| per layer at each kind of position.
    by_memory: how strongly each kind of memory fires, |x . k_j| |v_j| summed over layers, at the asked
    name's last piece and at the prompt's last position (where the answer's first piece is predicted).
    Slots 0-1 are the two names (alphabetical), slots 2-7 the facts in card order, as in the message.
    """
    tok, n_layers = receiver.tok, len(mems)
    cats = ["first token", "asked name", "rest of question", "\\nAnswer:", "answer"]
    groups = ["asked person: asked kind", "asked person: other kinds", "other person: asked kind",
              "other person: other kinds", "asked person's name", "other person's name"]
    sums, counts = torch.zeros(n_layers, len(cats)), torch.zeros(len(cats))
    at = {w: torch.zeros(len(groups)) for w in ("asked name", "last prompt position")}
    gcount = torch.zeros(len(groups))
    for i, ex in enumerate(exs):
        prompt = PROMPT.format(q=ex.question)
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        name = asked(ex.card, ex.question)
        a = re.search(rf"\b{name}\b", prompt).start()
        b = a + len(name)
        ans = receiver.ids(" " + ex.answer)
        cat = [0 if t == 0 else 3 if t >= len(ids) - 3 else 1 if s < b and e > a else 2 for t, (s, e) in enumerate(offs)]
        cat += [4] * len(ans)
        syn.mem, syn.trace = pick(mems, [i]), {}
        try:
            receiver.model.model(input_ids=torch.tensor([ids + ans], device=receiver.device))
            trace = syn.trace
        finally:
            syn.mem, syn.trace = None, None
        cat_t = torch.tensor(cat)
        for c in range(len(cats)):
            counts[c] += (cat_t == c).sum()
        facts = list(FACT.finditer(ex.card))
        names = sorted(people(ex.card))
        slot_group = [4 if names[j] == name else 5 for j in range(2)]
        for m in facts:
            own, same = m.group("name") == name, REL[m.group("rel")] == ex.kind
            slot_group.append({(True, True): 0, (True, False): 1, (False, True): 2, (False, False): 3}[(own, same)])
        for g in slot_group:
            gcount[g] += 1
        name_last = max(t for t, c in enumerate(cat) if c == 1)
        for l in range(n_layers):
            coef, delta = trace[l]
            norms = delta[0].norm(dim=-1).cpu()
            for c in range(len(cats)):
                sums[l, c] += norms[cat_t == c].sum()
            contrib = (coef[0].abs() * mems[l][1][i].norm(dim=-1)).cpu()  # [positions, 8]
            for j, g in enumerate(slot_group):
                at["asked name"][g] += contrib[name_last, j]
                at["last prompt position"][g] += contrib[len(ids) - 1, j]
    by_position = (sums / counts.clamp(min=1)).tolist()
    return dict(categories=cats, by_position=[[round(x, 2) for x in row] for row in by_position],
                memory_groups=groups,
                by_memory={w: [round(x, 2) for x in (v / gcount.clamp(min=1)).tolist()] for w, v in at.items()})


def greedy_plain(model, ids, tok, eos, max_new=8):
    """Receiver.greedy without a cache, for the float32 check model."""
    ids, new = list(ids), []
    for _ in range(max_new):
        nxt = int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax())
        if nxt == eos or "\n" in tok.decode([nxt]):
            break
        new.append(nxt)
        ids.append(nxt)
    return tok.decode(new).strip()


@torch.no_grad()
def verify(receiver, receiver_name, mems, exs, layers, k=3):
    """The hooks against a receiver whose down-projection matrices were actually changed to W + dW.

    In float32 on the CPU, with a separate copy of SmolLM2: logits and greedy answers to the question
    alone, (a) with the hooks, (b) with each chosen layer's weight matrix replaced by W + dW and no hooks.
    """
    tok, m32 = load_frozen(receiver_name, torch.float32, torch.device("cpu"))
    syn32 = Synapses(m32, layers)
    out = []
    for i in range(k):
        mem = [(a[i:i + 1].float().cpu(), b[i:i + 1].float().cpu()) for a, b in mems]
        ids = receiver.ids(PROMPT.format(q=exs[i].question))
        x = torch.tensor([ids])
        base = m32(input_ids=x).logits[0]
        syn32.mem = mem
        hooked = m32(input_ids=x).logits[0]
        hooked_answer = greedy_plain(m32, ids, tok, receiver.eos)
        syn32.mem = None
        originals, ranks, rel = [], [], []
        for l, (key, val) in zip(layers, mem):
            w = m32.model.layers[l].mlp.down_proj.weight
            dw = val[0].T @ key[0]  # [960, 2560] = sum_j v_j k_j^T
            # rank from float64 factors: float32 rounding in dw itself would count as rank
            ranks.append(int(torch.linalg.matrix_rank(val[0].double().T @ key[0].double())))
            rel.append(round((dw.norm() / w.norm()).item(), 5))
            originals.append(w.detach().clone())
            w += dw
        patched = m32(input_ids=x).logits[0]
        patched_answer = greedy_plain(m32, ids, tok, receiver.eos)
        for l, w0 in zip(layers, originals):
            m32.model.layers[l].mlp.down_proj.weight.copy_(w0)
        out.append(dict(question=exs[i].question, answer=exs[i].answer,
                        max_abs_logit_diff_hook_vs_patched=(hooked - patched).abs().max().item(),
                        max_abs_logit=patched.abs().max().item(),
                        max_abs_logit_change_from_base=(hooked - base).abs().max().item(),
                        dW_rank_per_layer=ranks, dW_over_W_frobenius_per_layer=rel,
                        answer_hooked_fp32=hooked_answer, answer_patched_fp32=patched_answer))
    syn32.remove()
    del m32
    return out


@torch.no_grad()
def evaluate(sender, receiver, translator, writer, syn, keep, n, persist_n=0, full=False, layers=None, receiver_name=None):
    writer.eval()
    rng = random.Random(10_000)  # run.py's held-out cards: the same 300 questions v15a answered 96.0% of
    exs = [make_example(rng, 2) for _ in range(n)]
    msgs = all_messages(sender, translator, [e.card for e in exs], keep)
    mems = write(writer, msgs)  # each card's weights, written once
    prompts = [receiver.embed(receiver.ids(PROMPT.format(q=e.question))) for e in exs]
    conds = {"telepathy": lambda idx: pick(mems, idx),
             "wrong_weights": lambda idx: pick(mems, [(i + 1) % n for i in idx])}  # the next card's weights
    if full:
        conds["no_weights"] = lambda idx: None
    answers = {c: generate(receiver, syn, prompts, f) for c, f in conds.items()}
    if full:  # v15a as trained: the same 8 vectors in the context instead
        answers["v15a_context"] = [receiver.answer_from_message(msgs[i], e.question) for i, e in enumerate(exs)]
    rows = [dict(card=e.card, question=e.question, answer=e.answer, kind=e.kind, **{c: answers[c][i] for c in answers})
            for i, e in enumerate(exs)]
    metrics = {}
    for c in answers:
        ok = [is_correct(r[c], r["answer"], r["question"]) for r in rows]
        metrics[c] = sum(ok) / n
        metrics[f"{c}_right"] = sum(ok)
        for kind in CHANCE:
            sub = [o for o, r in zip(ok, rows) if r["kind"] == kind]
            metrics[f"{c}_{kind}"] = f"{sum(sub)} of {len(sub)}"
        metrics[f"{c}_outcomes"] = dict(Counter(outcome(r[c], r["card"], r["question"], r["kind"]) for r in rows))
    metrics["n"] = n
    # wrong weights: is the answer a value from the card whose weights were written?
    metrics["wrong_weights_from_written_card"] = sum(
        from_card(r["wrong_weights"], rows[(i + 1) % n]["card"], r["question"], r["kind"]) for i, r in enumerate(rows))
    persist = []
    if persist_n:
        qs = []  # one write per card, then all 6 questions in separate prompts
        for c in range(persist_n):
            f = facts_of(exs[c].card)
            for o, name in enumerate(people(exs[c].card)):
                for kind in ATTRIBUTES:
                    qs.append(dict(card_index=c, person=["first", "second"][o], kind=kind,
                                   question=ATTRIBUTES[kind][1].format(n=name), answer=f[name][kind]))
        gen = generate(receiver, syn, [receiver.embed(receiver.ids(PROMPT.format(q=q["question"]))) for q in qs],
                       lambda idx: pick(mems, [qs[i]["card_index"] for i in idx]))
        for q, g in zip(qs, gen):
            q.update(telepathy=g, right=is_correct(g, q["answer"], q["question"]))
        per_card = [sum(q["right"] for q in qs[6 * c:6 * c + 6]) for c in range(persist_n)]
        metrics.update(persist_cards=persist_n, persist_questions=len(qs),
                       persist_right=sum(q["right"] for q in qs),
                       persist_acc=sum(q["right"] for q in qs) / len(qs),
                       persist_all_six=sum(r == 6 for r in per_card),
                       persist_right_per_card=dict(sorted(Counter(per_card).items())),
                       persist_by_kind={k: f"{sum(q['right'] for q in qs if q['kind'] == k)} of {sum(q['kind'] == k for q in qs)}" for k in ATTRIBUTES},
                       persist_by_person={p: f"{sum(q['right'] for q in qs if q['person'] == p)} of {sum(q['person'] == p for q in qs)}" for p in ("first", "second")})
        persist = [dict(card=exs[c].card, questions=qs[6 * c:6 * c + 6]) for c in range(persist_n)]
    extra = {}
    if full:
        extra["fire_map"] = fire_map(receiver, syn, mems, exs[:64])
        extra["verify"] = verify(receiver, receiver_name, mems, exs, layers)
        ids = lambda t: receiver.ids(t)
        mean = lambda xs: round(sum(xs) / len(xs), 2)
        extra["context"] = dict(
            telepathy_prompt_tokens=mean([len(ids(PROMPT.format(q=e.question))) for e in exs]),
            telepathy_message_positions=0,
            v15a_prompt_positions=mean([len(receiver.pre_ids) + SLOTS + len(ids(POST.format(q=e.question))) for e in exs]),
            v15a_message_positions=SLOTS,
            text_prompt_tokens=mean([len(ids(PRE + " " + e.card + POST.format(q=e.question))) for e in exs]),
            text_message_tokens=mean([len(ids(" " + e.card)) for e in exs]))
    writer.train()
    return metrics, rows, persist, extra


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--translator", default="runs/v15a-last-pieces/translator.pt",
                   help="the context channel whose 8 message vectors are written into the weights")
    p.add_argument("--layers", default="4,7,10,12,15,18,21,24",
                   help="receiver layers whose MLP down-projection gets the update (of 32; layers 3, 13 and 27+ "
                        "carry huge activations at the first token)")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-n", type=int, default=300)
    p.add_argument("--persist-n", type=int, default=300, help="held-out cards asked all six questions after one write")
    p.add_argument("--distill", type=float, default=0.0,
                   help="weight of the state loss: the receiver's residual stream with the written weights against "
                        "its residual stream reading the same 8 vectors in context (v15a), from the asked name on "
                        "(0 = train on the answer alone)")
    p.add_argument("--match-layers", default="8,12,16,20,24,28",
                   help="residual-stream inputs of these receiver layers are compared for --distill")
    p.add_argument("--train-translator", action="store_true",
                   help="also train the v15a translator's Linear layers (the message is then no longer v15a's)")
    p.add_argument("--init", default=None, help="writer.pt to continue from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    out_dir = Path(args.out or f"runs/telepathy-{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    log = open(out_dir / "log.jsonl", "w")

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device()
    ckpt = torch.load(args.translator, map_location=device)
    targs = ckpt["args"]
    keep = targs["keep"]
    if keep != "last-pieces" or targs["entities"] != 2:
        p.error("the writer expects v15a's 8-vector message (--keep last-pieces, two people)")
    sender = Sender(targs["sender"], targs["src_depth"], getattr(torch, targs["sender_dtype"]), device)
    receiver = Receiver(targs["receiver"], getattr(torch, targs["receiver_dtype"]), device)
    translator = TokenTranslator(**{k: v for k, v in ckpt["config"].items() if k != "kind"}).to(device)
    translator.load_state_dict(ckpt["state"])
    translator.requires_grad_(False)
    translator.eval()
    if args.train_translator:
        for mod in translator.modules():
            if isinstance(mod, nn.Linear):
                mod.requires_grad_(True)  # its nn.LayerNorm stays frozen (see Norm)

    layers = [int(x) for x in args.layers.split(",")]
    match_layers = [int(x) for x in args.match_layers.split(",")]
    cfg = receiver.model.config
    if not all(0 <= l < cfg.num_hidden_layers for l in layers + match_layers):
        p.error(f"layers must be in 0..{cfg.num_hidden_layers - 1}")  # (the last hidden state is after the final norm)
    writer = SynapseWriter(receiver.dim, cfg.intermediate_size, receiver.dim, len(layers), args.width, args.depth,
                           args.heads).to(device)
    if args.init:
        writer.load_state_dict(torch.load(args.init, map_location=device)["state"])
        print(f"continuing from {args.init}", flush=True)
    syn = Synapses(receiver.model, layers)
    params = [q for q in writer.parameters()] + [q for q in translator.parameters() if q.requires_grad]
    n_params = sum(q.numel() for q in params)
    per_layer = SLOTS * (cfg.intermediate_size + receiver.dim)
    print(f"device={device}; receiver context: '{PROMPT}' only; message: v15a's {SLOTS} vectors x {receiver.dim} "
          f"({SLOTS * receiver.dim} floats) -> rank-{SLOTS} update of down_proj in layers {layers} "
          f"({per_layer} floats per layer, {per_layer * len(layers)} in all); trained params {n_params / 1e6:.1f}M",
          flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(args.steps, 1))))))

    def save():
        state = dict(config=writer.config, state=writer.state_dict(), layers=layers, args=vars(args))
        if args.train_translator:
            state["translator_state"] = translator.state_dict()
        torch.save(state, out_dir / "writer.pt")

    t0, running, skipped = time.time(), {}, 0
    for step in range(1, args.steps + 1):
        exs = [make_example(rng, 2) for _ in range(args.batch)]
        cards = [e.card for e in exs]
        with torch.set_grad_enabled(args.train_translator):
            msgs = messages(sender, translator, cards, keep)
        mem = writer(msgs)
        log_now = step % 25 == 0 or step == 1
        syn.trace = {} if log_now else None
        loss, parts = train_loss(receiver, syn, mem, exs, msgs, args.distill, match_layers)
        trace, syn.trace = syn.trace, None
        loss.backward()
        if step in (2, 100) or (step == args.steps and args.steps < 100):
            print(f"step {step} per-parameter grad norms: " + "  ".join(
                f"{n} {q.grad.norm().item():.3g}" for n, q in writer.named_parameters() if q.grad is not None), flush=True)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not (math.isfinite(loss.item()) and math.isfinite(grad_norm.item())):
            skipped += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            print(f"step {step:5d}  skipped: non-finite loss or gradient ({skipped} so far)", flush=True)
            continue
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        for k, v in dict(loss=loss.item(), grad=grad_norm.item(), **parts).items():
            running[k] = v if k not in running else 0.95 * running[k] + 0.05 * v
        if log_now:
            rate = (time.time() - t0) / step
            write_norm = [round(trace[i][1].norm(dim=-1).mean().item(), 2) for i in range(len(layers))]
            print(f"step {step:5d}  " + "  ".join(f"{k} {v:.3f}" for k, v in running.items()) + "  |added| per layer "
                  f"{write_norm}  {rate:.2f}s/step  eta {rate * (args.steps - step) / 60:.0f} min", flush=True)
            log.write(json.dumps(dict(step=step, **running, lr=sched.get_last_lr()[0], skipped=skipped,
                                      added_norm=write_norm)) + "\n")
            log.flush()
        if step % args.eval_every == 0 and step < args.steps:
            metrics, _, _, _ = evaluate(sender, receiver, translator, writer, syn, keep, n=64)
            print(f"  eval@{step} (64): telepathy {metrics['telepathy_right']}/64  wrong weights "
                  f"{metrics['wrong_weights_right']}/64  outcomes {metrics['telepathy_outcomes']}", flush=True)
            log.write(json.dumps(dict(step=step, eval=metrics)) + "\n")
            log.flush()
            save()

    save()
    train_minutes = (time.time() - t0) / 60
    print("final evaluation ...", flush=True)
    t1 = time.time()
    metrics, rows, persist, extra = evaluate(sender, receiver, translator, writer, syn, keep, n=args.eval_n,
                                             persist_n=min(args.persist_n, args.eval_n), full=True, layers=layers,
                                             receiver_name=targs["receiver"])
    metrics["chance"] = sum(CHANCE.values()) / len(CHANCE)
    metrics["train_minutes"] = round(train_minutes, 1)
    metrics["eval_minutes"] = round((time.time() - t1) / 60, 1)
    metrics["steps"], metrics["skipped_steps"] = args.steps, skipped
    metrics["sizes"] = dict(message_floats=SLOTS * receiver.dim, layers=layers, rank_per_layer=SLOTS,
                            update_floats_factored=per_layer * len(layers),
                            update_dense_entries=len(layers) * receiver.dim * cfg.intermediate_size,
                            receiver_params=sum(q.numel() for q in receiver.model.parameters()),
                            writer_params=sum(q.numel() for q in writer.parameters()))
    metrics.update(extra)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "samples.json").write_text(json.dumps(dict(qa=rows[:40], persistence=persist[:10]), indent=2))
    log.write(json.dumps(dict(step=args.steps, final={k: v for k, v in metrics.items() if k != "verify"})) + "\n")
    log.close()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
