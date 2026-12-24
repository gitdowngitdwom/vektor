"""Vektor v0: teach a frozen receiver LLM to read a frozen sender LLM's thoughts.

The sender reads a fact card. Its hidden states go through the translator,
which emits a few message vectors in the receiver's embedding space. The
receiver gets those vectors plus a question and must answer. Only the
translator is trained; both language models stay exactly as downloaded.

    python3 run.py                      # full run, defaults below
    python3 run.py --steps 20 --eval-n 10 --out runs/smoke
"""

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from cards import CHANCE, PREFIX, RECON_QUESTION, make_example, message_tokens, token_labels
from translator import TokenTranslator, Translator

# suffix_logits pads each batch's length, and the number of answer rows, up to a multiple of this.
# On Apple GPUs every new tensor shape keeps memory outside PyTorch (4.5 GiB in open_hub's o3 and o4),
# so fewer distinct shapes mean less of it. 1 changes nothing; open_hub's --pad-to sets it.
PAD_MULTIPLE = 1

PRE = "Message:"
POST = "\nQuestion: {q}\nAnswer:"
DEMO = ("Message: Belmi lives in Paris. Belmi likes the color teal. Belmi's lucky number is 42.\n"
        "Question: Which color does Belmi like?\nAnswer: teal\n\n")


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")   # rented cards multiply several times faster this way
        return torch.device("cuda")
    if torch.accelerator.is_available() and torch.accelerator.current_accelerator().type == "tpu":   # Google's TPUs, with pip install torch_tpu
        return torch.device("tpu")   # they round the factors of matrix products to 8 significant bits; own.py's training bears that (tpu_check.py --round medium)
    return torch.device("cpu")


def load_frozen(name: str, dtype, device):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    return tok, model


class Sender:
    """Reads text and exposes one layer of its residual stream."""

    def __init__(self, name, depth_frac, dtype, device):
        self.tok, self.model = load_frozen(name, dtype, device)
        self.device = device
        n_layers = self.model.config.num_hidden_layers
        # hidden_states[i] is the residual stream after layer i. Entry 0 is the token embeddings,
        # before any layer: what each word piece is, with nothing the model worked out by reading
        # the card (a control). Stay below the last entry, which some models return after the final norm.
        self.layer = min(round(depth_frac * n_layers), n_layers - 1)
        self.dim = self.model.config.hidden_size

    @torch.no_grad()
    def encode(self, cards):
        enc = self.tok([PREFIX + c for c in cards], return_tensors="pt", padding=True).to(self.device)
        out = self.model(**enc, output_hidden_states=True)
        return out.hidden_states[self.layer].float(), enc.attention_mask, enc.input_ids


class Receiver:
    """Takes message vectors as if they were word embeddings, then answers."""

    def __init__(self, name, dtype, device):
        self.tok, self.model = load_frozen(name, dtype, device)
        self.device, self.dtype = device, dtype
        self.emb = self.model.get_input_embeddings()
        self.dim = self.model.config.hidden_size
        self.eos = self.tok.eos_token_id
        self.embed_norm = self.emb.weight.float().norm(dim=-1).mean().item()
        self.unit_emb = F.normalize(self.emb.weight.detach().float(), dim=-1)
        self.pre_ids = self.ids(PRE)
        self.demo_pre_ids = self.ids(DEMO + PRE)

    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def embed(self, ids):
        return self.emb(torch.tensor(ids, device=self.device))

    def prompt(self, msg, question, demo=False):
        """The message in place of the card's words; demo=True adds the text condition's one-shot example."""
        return torch.cat([self.embed(self.demo_pre_ids if demo else self.pre_ids), msg.to(self.dtype),
                          self.embed(self.ids(POST.format(q=question)))])

    def suffix_logits(self, contexts, suffixes):
        """Logits predicting each suffix token after its context: one (len(suffix), vocab) tensor per example."""
        seqs = [torch.cat([c, self.embed(s)]) for c, s in zip(contexts, suffixes)]
        embeds = pad_sequence(seqs, batch_first=True)
        attn = pad_sequence([torch.ones(len(s), dtype=torch.long) for s in seqs], batch_first=True)
        extra = -embeds.shape[1] % PAD_MULTIPLE  # padding at the end: causal, and masked out, so nothing changes
        if extra:
            embeds, attn = F.pad(embeds, (0, 0, 0, extra)), F.pad(attn, (0, extra))
        hidden = self.model.model(inputs_embeds=embeds, attention_mask=attn.to(self.device)).last_hidden_state
        # The logits at position i predict token i + 1, so a suffix starting at len(c) is predicted from len(c) - 1.
        rows = torch.cat([torch.full((len(s),), i, dtype=torch.long) for i, s in enumerate(suffixes)])
        cols = torch.cat([torch.arange(len(c) - 1, len(c) - 1 + len(s)) for c, s in zip(contexts, suffixes)])
        n, extra = len(rows), -len(rows) % PAD_MULTIPLE
        if extra:  # repeat the last row; its extra logits are cut off again below
            rows, cols = torch.cat([rows, rows[-1:].repeat(extra)]), torch.cat([cols, cols[-1:].repeat(extra)])
        logits = self.model.lm_head(hidden[rows.to(self.device), cols.to(self.device)]).float()[:n]
        return logits.split([len(s) for s in suffixes])

    def answer_ce(self, contexts, suffixes, answers, chunk=32):
        """Cross-entropy on each example's answer, averaged per example, without holding its logits:
        they are made `chunk` rows at a time and made again in the backward pass. A reconstruction
        example's answer (the whole card) is 130-250 tokens, and its logits over Qwen's 152k pieces,
        each of a new size, ran o6 (Qwen as the receiver) out of GPU memory by step 50."""
        seqs = [torch.cat([c, self.embed(s)]) for c, s in zip(contexts, suffixes)]
        embeds = pad_sequence(seqs, batch_first=True)
        attn = pad_sequence([torch.ones(len(s), dtype=torch.long) for s in seqs], batch_first=True)
        extra = -embeds.shape[1] % PAD_MULTIPLE
        if extra:
            embeds, attn = F.pad(embeds, (0, 0, 0, extra)), F.pad(attn, (0, extra))
        hidden = self.model.model(inputs_embeds=embeds, attention_mask=attn.to(self.device)).last_hidden_state
        lens = [len(a) for a in answers]
        rows = torch.cat([torch.full((m,), i, dtype=torch.long) for i, m in enumerate(lens)])
        # The logits at position i predict token i + 1: the answer, the last tokens of the suffix.
        cols = torch.cat([torch.arange(len(c) - 1 + len(s) - m, len(c) - 1 + len(s))
                          for c, s, m in zip(contexts, suffixes, lens)])
        gold = torch.tensor([t for a in answers for t in a])
        n, extra = len(rows), -len(rows) % chunk
        if extra:  # repeat the last row; its losses are cut off again below
            rows, cols, gold = (torch.cat([x, x[-1:].repeat(extra)]) for x in (rows, cols, gold))
        h, gold = hidden[rows.to(self.device), cols.to(self.device)], gold.to(self.device)
        head = lambda x, y: F.cross_entropy(self.model.lm_head(x).float(), y, reduction="none")
        per_row = torch.cat([checkpoint(head, h[i:i + chunk], gold[i:i + chunk], use_reentrant=False)
                             for i in range(0, len(h), chunk)])[:n]
        return torch.stack([r.mean() for r in per_row.split(lens)]).mean()

    def loss(self, examples, msgs, distill=0.0):
        """Training loss and its parts, averaged per example.

        ce: cross-entropy on the gold answer. Averaging per example (not per token) keeps a
            50-token reconstruction from outweighing a 2-token answer 25 to 1.
        kl: if distill > 0, at every question and answer position, the KL divergence from what
            the receiver predicts after reading the card as text (the 'text' condition, with
            its one-shot example) to what it predicts after reading the message. This tells
            the translator what the receiver should know at each step, not just the answer.
        """
        answers = [self.ids(" " + ex.answer) + [self.eos] for ex in examples]
        suffixes = [self.ids(POST.format(q=ex.question)) + a for ex, a in zip(examples, answers)]
        contexts = [torch.cat([self.embed(self.pre_ids), msg.to(self.dtype)]) for msg in msgs]
        if distill <= 0:
            ce = self.answer_ce(contexts, suffixes, answers)
            return ce, {"ce": ce.item()}
        student = self.suffix_logits(contexts, suffixes)
        ce = torch.stack([F.cross_entropy(lg[-len(a):], torch.tensor(a, device=self.device))
                          for lg, a in zip(student, answers)]).mean()
        parts = {"ce": ce.item()}
        if distill <= 0:
            return ce, parts
        with torch.no_grad():
            teacher = self.suffix_logits([self.embed(self.ids(DEMO + PRE + " " + ex.card)) for ex in examples],
                                         suffixes)
        # Leave out the last position: after the answer the teacher has learned from its
        # one-shot example to write a blank line, while the gold target is end-of-text.
        kl = torch.stack([F.kl_div(s[:-1].log_softmax(-1), t[:-1].log_softmax(-1), log_target=True,
                                   reduction="none").sum(-1).mean()
                          for s, t in zip(student, teacher)]).mean()
        parts["kl"] = kl.item()
        return ce + distill * kl, parts

    @torch.no_grad()
    def greedy(self, embeds, max_new=8):
        out = self.model(inputs_embeds=embeds[None], use_cache=True)
        ids = []
        for _ in range(max_new):
            nxt = int(out.logits[0, -1].argmax())
            if nxt == self.eos or "\n" in self.tok.decode([nxt]):
                break
            ids.append(nxt)
            out = self.model(input_ids=torch.tensor([[nxt]], device=self.device),
                             past_key_values=out.past_key_values, use_cache=True)
        return self.tok.decode(ids).strip()

    def answer_from_message(self, msg, question, max_new=8, demo=False):
        return self.greedy(self.prompt(msg, question, demo), max_new)

    def answer_from_text(self, card, question):
        text = DEMO + PRE + " " + card + POST.format(q=question)
        return self.greedy(self.embed(self.ids(text)))


def answer_words(generated: str, question: str) -> list:
    """The first three words of an answer that do not just echo the question."""
    asked = set(re.findall(r"[a-z0-9]+", question.lower())) | {"is", "the", "s", "in", "lives", "of", "city"}
    return [w for w in re.findall(r"[a-z0-9]+", generated.lower()) if w not in asked][:3]


def is_correct(generated: str, answer: str, question: str) -> bool:
    """True if the answer is among the first three words that do not just echo the question."""
    return answer.lower() in answer_words(generated, question)


def word_overlap(generated: str, reference: str) -> float:
    gen, ref = generated.lower().split(), reference.lower().split()
    return sum(g == r for g, r in zip(gen, ref)) / max(len(ref), 1)


def split_messages(msg, mask):
    """One message tensor per example, without padding vectors."""
    return [m[k.bool()] for m, k in zip(msg, mask)]


def keep_positions(mask, cards, keep, tok):
    """The sender positions the message is made from (see cards.message_tokens).

    With "values" the message holds no names and no "lives in": only "Riga", "2" "3", "green" and
    so on. With "names-values" it also holds each name once, apart from the values. Leaving the
    other positions out of the mask also hides them from the translator's attention, so it cannot
    copy a name into a value's vector itself. Which person a value belongs to can then only come
    from what the sender's own layers put into that position.
    """
    if keep == "all":
        return mask
    kept = torch.zeros_like(mask)
    for i, card in enumerate(cards):
        real = mask[i].nonzero().squeeze(1)
        n = len(token_labels(tok, card))
        if n != len(real):
            raise ValueError(f"{n} labels for {len(real)} sender tokens: {card!r}")
        kept[i, real[message_tokens(tok, card, keep)]] = 1
    return kept


def arrange(msg, mask, sender_mask, cards, keep, tok):
    """One message tensor per example, without padding vectors, in message order.

    Only "names-values" and "last-pieces" change the order: the names first, then the values.
    """
    if keep in ("all", "values"):
        return split_messages(msg, mask)
    return [m[real.nonzero().squeeze(1)[message_tokens(tok, card, keep)]]
            for m, real, card in zip(msg, sender_mask, cards)]


def piece_map(sender_tok, receiver_tok, size):
    """For each sender token id, the receiver token spelled exactly the same.

    Both tokenizers write pieces the same byte-level way ('Ġ' = leading space), and on the fact
    cards 97% of the sender's pieces also exist in the receiver's vocabulary. For the rest
    (' Lagos', 'qui', ...) the target is the receiver's first piece of the same text (' Lag'),
    which keeps part of the information. Pieces with no text map to -100 (no target).
    """
    table = torch.full((size,), -100, dtype=torch.long)
    receiver_vocab = receiver_tok.get_vocab()
    missing = []
    for piece, i in sender_tok.get_vocab().items():
        if i >= size:
            continue
        if piece in receiver_vocab:
            table[i] = receiver_vocab[piece]
        else:
            missing.append((i, sender_tok.convert_tokens_to_string([piece])))
    firsts = receiver_tok([text for _, text in missing], add_special_tokens=False).input_ids
    for (i, _), ids in zip(missing, firsts):
        if ids:
            table[i] = ids[0]
    return table


def align_loss(msg, mask, targets, unit_emb, scale=30.0):
    """Each per-token message vector should point at the receiver's embedding of the same word piece.

    Two terms. Cross-entropy over the receiver's whole vocabulary, with scaled cosine similarity as
    logits, makes each vector closer to its own piece than to every other one ('4' vs '5'
    included). That alone stops pushing once the right piece is clearly the nearest, which can
    leave a lot of off-target direction, so 1 - cosine pulls the vector onto the target itself.
    Returns the loss and stats: share of vectors whose nearest piece is right, mean cosine.
    """
    keep = mask.bool() & (targets != -100)
    vec, target = F.normalize(msg[keep].float(), dim=-1), targets[keep]
    logits = scale * vec @ unit_emb.T
    cos = logits.gather(1, target[:, None]).squeeze(1) / scale
    loss = F.cross_entropy(logits, target) + (1 - cos).mean()
    return loss, {"align_acc": (logits.argmax(-1) == target).float().mean().item(), "align_cos": cos.mean().item()}


@torch.no_grad()
def evaluate(sender, receiver, translator, args, n, with_text=False, recon_n=0, pieces=None):
    translator.eval()
    rng = random.Random(10_000)  # same held-out cards for every run, never seen in training
    exs = [make_example(rng, args.entities) for _ in range(n)]
    msgs, align_stats = [], []
    for i in range(0, n, 16):
        cards = [e.card for e in exs[i:i + 16]]
        h, m, ids = sender.encode(cards)
        msg, mask = translator(h, keep_positions(m, cards, args.keep, sender.tok))
        msgs.extend(arrange(msg, mask, m, cards, args.keep, sender.tok))
        if pieces is not None:
            align_stats.append(align_loss(msg, mask, pieces[ids], receiver.unit_emb)[1])
    wrong = msgs[1:] + msgs[:1]  # each question paired with another card's message

    rows = []
    for ex, msg, other in zip(exs, msgs, wrong):
        row = dict(card=ex.card, question=ex.question, answer=ex.answer, kind=ex.kind,
                   vektor=receiver.answer_from_message(msg, ex.question),
                   wrong_message=receiver.answer_from_message(other, ex.question),
                   # the text condition's exact prompt, with the vectors in place of the card's words
                   vektor_demo=receiver.answer_from_message(msg, ex.question, demo=True))
        if with_text:
            row["text"] = receiver.answer_from_text(ex.card, ex.question)
        rows.append(row)

    conds = ["vektor", "wrong_message", "vektor_demo"] + (["text"] if with_text else [])
    metrics = {c: sum(is_correct(r[c], r["answer"], r["question"]) for r in rows) / n for c in conds}
    for cond in ["vektor", "vektor_demo"]:
        for kind in CHANCE:
            sub = [r for r in rows if r["kind"] == kind]
            if sub:
                metrics[f"{cond}_{kind}"] = sum(is_correct(r[cond], r["answer"], r["question"]) for r in sub) / len(sub)
    metrics["message_vectors"] = sum(msg.shape[0] for msg in msgs) / n
    for key in (align_stats[0] if align_stats else {}):
        metrics[key] = sum(s[key] for s in align_stats) / len(align_stats)

    recon = []
    for ex, msg in list(zip(exs, msgs))[:recon_n]:
        out = receiver.answer_from_message(msg, RECON_QUESTION, max_new=80)
        recon.append(dict(card=ex.card, reconstruction=out, overlap=word_overlap(out, ex.card)))
    if recon:
        metrics["recon_word_overlap"] = sum(r["overlap"] for r in recon) / len(recon)

    translator.train()
    return metrics, rows, recon


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sender", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--receiver", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    p.add_argument("--src-depth", type=float, default=0.67,
                   help="which sender layer to read, as a fraction of depth (0 = its token embeddings: the "
                        "sender reads nothing, a control)")
    p.add_argument("--slots", type=int, default=16,
                   help="message length in vectors; 0 = one vector per sender token (no compression)")
    p.add_argument("--keep", default="all", choices=["all", "values", "names-values", "last-pieces"],
                   help="per-token translator: send a vector for every sender token; only for the pieces of "
                        "the facts' values (no names: who has which value must come from the sender's reading); "
                        "or each name once, in alphabetical order, then the values; last-pieces: the same, but one "
                        "vector per name and per value, at its last piece")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--entities", type=int, default=2, help="invented people per fact card")
    p.add_argument("--recon-frac", type=float, default=0.25, help="share of steps spent on 'repeat the message'")
    p.add_argument("--steps", type=int, default=2000, help="0 = only evaluate the --init checkpoint")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-n", type=int, default=300)
    p.add_argument("--distill", type=float, default=0.0,
                   help="weight of the KL to the receiver's own predictions when it reads the card as text (0 = off)")
    p.add_argument("--align", type=float, default=0.0,
                   help="weight of the per-vector loss pointing each message vector at the receiver's embedding "
                        "of the same word piece (per-token translator only; 0 = off)")
    p.add_argument("--no-task", action="store_true",
                   help="train on the alignment loss alone, without running the receiver (fast pretraining)")
    # The sender only runs forward, so bfloat16 is harmless there. Gradients pass through the
    # receiver: with a bfloat16 receiver, the translator's gradient has cosine 0.70-0.98 with
    # the float32 one for the 16-vector translator (and a larger norm), 0.94-0.99 for the
    # per-token one, where bfloat16 also halves the step time.
    p.add_argument("--sender-dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--receiver-dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--init", default=None, help="translator.pt to continue training from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    out_dir = Path(args.out or f"runs/{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    log = open(out_dir / "log.jsonl", "w")

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device()

    sender = Sender(args.sender, args.src_depth, getattr(torch, args.sender_dtype), device)
    receiver = Receiver(args.receiver, getattr(torch, args.receiver_dtype), device)
    if args.slots > 0:
        translator = Translator(sender.dim, receiver.dim, slots=args.slots, width=args.width,
                                depth=args.depth, tgt_norm=receiver.embed_norm).to(device)
    else:
        translator = TokenTranslator(sender.dim, receiver.dim, width=args.width,
                                     depth=args.depth, tgt_norm=receiver.embed_norm).to(device)
    if args.init:
        translator.load_state_dict(torch.load(args.init, map_location=device)["state"])
        print(f"continuing from {args.init}", flush=True)
    if (args.align > 0 or args.no_task) and args.slots > 0:
        p.error("--align and --no-task need the per-token translator (--slots 0)")
    if args.keep != "all" and args.slots > 0:
        p.error("--keep needs the per-token translator (--slots 0)")
    if args.no_task and args.align <= 0:
        p.error("--no-task trains on the alignment loss alone, so it needs --align > 0")
    pieces = None
    if args.slots == 0:
        pieces = piece_map(sender.tok, receiver.tok, sender.model.get_input_embeddings().weight.shape[0]).to(device)
    n_params = sum(p.numel() for p in translator.parameters())
    print(f"device={device} sender layer {sender.layer}/{sender.model.config.num_hidden_layers} "
          f"({sender.dim}d) -> {f'{args.slots} slots' if args.slots else 'one vector per token' if args.keep == 'all' else 'one vector per value piece' if args.keep == 'values' else 'the names, then one vector per value piece' if args.keep == 'names-values' else 'one vector per name, then one per value (last pieces)'} "
          f"-> receiver ({receiver.dim}d); "
          f"translator {n_params / 1e6:.1f}M params", flush=True)

    opt = torch.optim.AdamW(translator.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(args.steps, 1))))))

    def save():
        torch.save({"config": translator.config, "state": translator.state_dict(), "args": vars(args)},
                   out_dir / "translator.pt")

    t0, running, skipped = time.time(), {}, 0
    for step in range(1, args.steps + 1):
        exs = [make_example(rng, args.entities, args.recon_frac) for _ in range(args.batch)]
        h, m, ids = sender.encode([e.card for e in exs])
        cards = [e.card for e in exs]
        msg, mask = translator(h, keep_positions(m, cards, args.keep, sender.tok))
        if args.no_task:
            loss, parts = 0.0, {}
        else:
            loss, parts = receiver.loss(exs, arrange(msg, mask, m, cards, args.keep, sender.tok),
                                        distill=args.distill)
        if args.align > 0:
            a_loss, a_stats = align_loss(msg, mask, pieces[ids], receiver.unit_emb)
            loss = loss + args.align * a_loss
            parts.update(align=a_loss.item(), **a_stats)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        if not (math.isfinite(loss.item()) and math.isfinite(grad_norm.item())):
            # One non-finite gradient would turn every weight into NaN: drop the step instead.
            skipped += 1
            opt.zero_grad(set_to_none=True); sched.step()
            print(f"step {step:5d}  skipped: non-finite loss or gradient ({skipped} so far)", flush=True)
            continue
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

        for k, v in dict(loss=loss.item(), **parts).items():
            running[k] = v if k not in running else 0.95 * running[k] + 0.05 * v
        if step % 25 == 0 or step == 1:
            rate = (time.time() - t0) / step
            print(f"step {step:5d}  " + "  ".join(f"{k} {v:.3f}" for k, v in running.items()) +
                  f"  {rate:.2f}s/step  eta {rate * (args.steps - step) / 60:.0f} min", flush=True)
            log.write(json.dumps(dict(step=step, **running, lr=sched.get_last_lr()[0],
                                      skipped=skipped)) + "\n"); log.flush()
        if step % args.eval_every == 0 and step < args.steps:
            metrics, _, _ = evaluate(sender, receiver, translator, args, n=64, pieces=pieces)
            print(f"  eval@{step}: " + "  ".join(f"{k}={v:.2f}" for k, v in metrics.items()), flush=True)
            log.write(json.dumps(dict(step=step, eval=metrics)) + "\n"); log.flush()
            save()

    save()
    print("final evaluation ...", flush=True)
    metrics, rows, recon = evaluate(sender, receiver, translator, args, n=args.eval_n, with_text=True, recon_n=8, pieces=pieces)
    metrics["chance"] = sum(CHANCE.values()) / len(CHANCE)
    metrics["avg_card_tokens_receiver"] = sum(len(receiver.ids(r["card"])) for r in rows) / len(rows)
    metrics["train_minutes"] = (time.time() - t0) / 60
    metrics["skipped_steps"] = skipped
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "samples.json").write_text(json.dumps(dict(qa=rows[:40], recon=recon), indent=2))
    log.write(json.dumps(dict(step=args.steps, final=metrics)) + "\n"); log.close()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
