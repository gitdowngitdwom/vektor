"""Two-way exchange: the receiver asks, the sender answers, both in vectors.

Round 1, the receiver asks. SmolLM2 reads its question; a translator ("ask") turns its states at
the question's pieces into vectors in Qwen's input space: the query.
Round 2, the sender answers. Qwen reads "Facts: <card>\\nQuestion:", the query and "\\nAnswer:"; a
second translator ("reply") turns Qwen's states at the last --reply-len positions into vectors in
SmolLM2's input space: the reply. One vector cannot hold the card the way v15's eight do, so the
reply carries the answer only if Qwen read the query.
Round 3, the receiver answers. SmolLM2 reads "Message:", the reply, then its question, and answers.

Both language models stay frozen. Both translators learn from the receiver's answers alone; the ask
translator learns through Qwen.

Besides the full exchange ("vektor"), the evaluation runs:
  sender's own answer: what Qwen itself says after reading the card and the query.
  text question:       Qwen gets the question in its own word embeddings instead of the query.

--task split (and chain, see rounds.py): the receiver also holds notes with each person's job, and is asked about a job ("Where
does the doctor live?"). It sends its notes and its question together as the query. "other query" then
passes the jobs on (for two people: swaps them), so the right answer becomes the other person's value,
and "question only" sends the question without the notes (a coin flip at best). With --task chain,
Qwen's worked example is DEMO_CHAIN, questions about jobs given through facts. --task fact (see
rounds.py) has no notes: the question names the person by one of their facts ("What is the lucky number
of the person who lives in Lima?"), Qwen's worked example is DEMO_FACT (such questions about DEMO_Q's
people), and "other query" names the other person's fact instead. --task boss (v19, see rounds.py): three
people per card, notes that give everyone's boss by name, and the question asks about the boss of the person
with a fact ("What is the lucky number of the boss of the person who lives in Lima?"; DEMO_BOSS_ONE);
--task boss-named asks the same about the person by name ("What is Draash's boss's lucky number?";
DEMO_BOSS), which is round 2 of rounds.py's boss chains. For both, "other query" asks about another of the
three people, and "other notes" are not used.
  other query:        Qwen gets the query for the other person (same kind of fact) while the
                       receiver still asks about the first. If the reply follows the query, the
                       receiver now gives the other person's value.
  no query:            Qwen gets no query, only "\\nQuestion:\\nAnswer:".
  wrong reply:         the reply Qwen made for another card.

    python3 exchange.py --align-only --steps 1000 --out runs/v16-ask-align
    python3 exchange.py --init-ask runs/v16-ask-align/ask.pt --out runs/v16a-exchange
    python3 exchange.py --no-query --out runs/v16b-no-query     # control: Qwen never gets the question
"""
import argparse, copy, json, math, random, time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from cards import (ATTRIBUTES, FACT, PREFIX, REL, make_boss_example, make_boss_named_example, make_chain_example, make_example,
                   make_fact_chain_example, make_split_example)
from run import Receiver, align_loss, is_correct, load_frozen, pick_device, piece_map, split_messages
from translator import TokenTranslator

device = pick_device()
# A worked example Qwen reads before the card (--style demo), so that it answers with the bare value
# instead of starting "To answer this question, ...". Its names and values are not in the cards.
DEMO_Q = ("Facts: Pexo lives in Paris. Wulam's lucky number is 17. Pexo likes the color teal. Wulam lives in Milan. "
          "Pexo's lucky number is 42. Wulam likes the color gold.\n"
          "Question: What is Pexo's lucky number?\nAnswer: 42\n"
          "Question: Where does Wulam live?\nAnswer: Milan\n"
          "Question: Which color does Pexo like?\nAnswer: teal\n\n")
# For --task fact (and chain_check.py's "in one step"): the same facts, asked by a fact of the person.
DEMO_FACT = (DEMO_Q.split("\n")[0] + "\n"
             "Question: What is the lucky number of the person who lives in Milan?\nAnswer: 17\n"
             "Question: Where does the person whose lucky number is 42 live?\nAnswer: Paris\n"
             "Question: Which color does the person who lives in Paris like?\nAnswer: teal\n\n")
# For --task chain (and chain_check.py's "in one step" on the job chains): notes that give each job through
# a fact, then a question about a job. The same facts; the jobs are rounds.DEMO_WHO's, not in cards.JOBS.
DEMO_CHAIN = (DEMO_Q.split("\n")[0] + "\n"
              "Question: The judge lives in Milan. The miner likes the color teal. What is the judge's lucky number?\nAnswer: 17\n"
              "Question: The poet's lucky number is 17. The judge likes the color teal. Where does the poet live?\nAnswer: Milan\n"
              "Question: The miner lives in Paris. The poet lives in Milan. Which color does the miner like?\nAnswer: teal\n\n")
# For the boss chains (v19): DEMO_Q's two people and a third, Tirak, and notes that give everyone's boss by name.
DEMO_CARD3 = ("Facts: Pexo lives in Paris. Wulam's lucky number is 17. Tirak likes the color plum. Pexo likes the color teal. "
              "Wulam lives in Milan. Tirak's lucky number is 64. Pexo's lucky number is 42. Wulam likes the color gold. "
              "Tirak lives in Vienna.\n")
# --task boss-named (round 2 of rounds.py's boss chains): the person by name.
DEMO_BOSS = (DEMO_CARD3 +
             "Question: Pexo's boss is Tirak. Wulam's boss is Pexo. Tirak's boss is Wulam. What is Wulam's boss's lucky number?\nAnswer: 42\n"
             "Question: Tirak's boss is Pexo. Pexo's boss is Wulam. Wulam's boss is Tirak. Where does Pexo's boss live?\nAnswer: Milan\n"
             "Question: Wulam's boss is Tirak. Tirak's boss is Pexo. Pexo's boss is Wulam. Which color does Tirak's boss like?\nAnswer: teal\n\n")
# --task boss (the whole question in one round): the person by one of their facts.
DEMO_BOSS_ONE = (DEMO_CARD3 +
                 "Question: Pexo's boss is Tirak. Wulam's boss is Pexo. Tirak's boss is Wulam. "
                 "What is the lucky number of the boss of the person who lives in Milan?\nAnswer: 42\n"
                 "Question: Tirak's boss is Pexo. Pexo's boss is Wulam. Wulam's boss is Tirak. "
                 "Where does the boss of the person who likes the color teal live?\nAnswer: Milan\n"
                 "Question: Wulam's boss is Tirak. Tirak's boss is Pexo. Pexo's boss is Wulam. "
                 "Which color does the boss of the person whose lucky number is 64 like?\nAnswer: teal\n\n")
# Three rounds on the boss chains: who a named person's boss is (from the notes), and a named person's value.
DEMO_BOSS_WHO = (DEMO_CARD3 +
                 "Question: Pexo's boss is Tirak. Wulam's boss is Pexo. Tirak's boss is Wulam. Who is Wulam's boss?\nAnswer: Pexo\n"
                 "Question: Tirak's boss is Pexo. Pexo's boss is Wulam. Wulam's boss is Tirak. Who is Pexo's boss?\nAnswer: Wulam\n"
                 "Question: Wulam's boss is Tirak. Tirak's boss is Pexo. Pexo's boss is Wulam. Who is Tirak's boss?\nAnswer: Pexo\n\n")
DEMO_Q3 = (DEMO_CARD3 +
           "Question: What is Pexo's lucky number?\nAnswer: 42\n"
           "Question: Where does Tirak live?\nAnswer: Vienna\n"
           "Question: Which color does Wulam like?\nAnswer: gold\n\n")
DEMOS = {"fact": DEMO_FACT, "chain": DEMO_CHAIN, "boss": DEMO_BOSS_ONE, "boss-named": DEMO_BOSS}   # Qwen's worked example by task
MAKERS = {"split": make_split_example, "chain": make_chain_example, "fact": make_fact_chain_example,
          "boss": make_boss_example, "boss-named": make_boss_named_example}
NOTED = ("split", "chain", "boss", "boss-named")   # tasks where the receiver holds notes


class Asker:
    """Round 1: the receiver's own states at the pieces of its question."""

    def __init__(self, receiver, depth_frac):
        self.r = receiver
        n = receiver.model.config.num_hidden_layers
        self.layer = min(round(depth_frac * n), n - 1)

    @torch.no_grad()
    def encode(self, questions):
        enc = self.r.tok(["Question: " + q for q in questions], return_tensors="pt", padding=True,
                         add_special_tokens=False, return_offsets_mapping=True)
        own = enc.pop("offset_mapping")[:, :, 0] >= len("Question:")   # the question's own pieces
        keep = (own & enc["attention_mask"].bool()).long().to(device)
        enc = enc.to(device)
        h = self.r.model.model(**enc, output_hidden_states=True).hidden_states[self.layer].float()
        return h, keep, enc["input_ids"]


class Answerer:
    """Round 2: Qwen reads the card, then the query, and is about to answer.

    The prompt is head + card + mid + query + tail:
      style "plain": "Facts: <card>\nQuestion:<query>\nAnswer:"
      style "demo":  the same after DEMO_Q
      style "demo-space": demo ending "Answer: ", so the last piece is the space Qwen writes before a number
      style "chat":  Qwen's chat template, with the card and the query as the user's turn
    """

    def __init__(self, name, depth_frac, dtype, style="demo", demo=DEMO_Q, loaded=None):
        """demo: the worked example for the demo styles; loaded: (tokenizer, model) to share with another Answerer."""
        self.tok, self.model = loaded or load_frozen(name, dtype, device)
        n = self.model.config.num_hidden_layers
        self.layer = min(round(depth_frac * n), n - 1)
        self.dim, self.dtype = self.model.config.hidden_size, dtype
        self.emb = self.model.get_input_embeddings()
        self.embed_norm = self.emb.weight.float().norm(dim=-1).mean().item()
        self._unit_emb = None
        if style == "chat":
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": PREFIX + "\x00\nQuestion:\x00\nReply with only the answer."}],
                tokenize=False, add_generation_prompt=True)
            self.head, self.mid, self.tail = text.split("\x00")
        else:
            self.head = PREFIX
            self.mid, self.tail = "\nQuestion:", "\nAnswer:" + (" " if style == "demo-space" else "")
        self.tail_ids = self.ids(self.tail)
        # The worked example is the same in every prompt: Qwen reads it once, and every prompt continues
        # from its keys and values (cache_prefix=False puts it back in each prompt, for checking).
        self.prefix_ids = self.ids(demo) if style.startswith("demo") else []
        self.cache_prefix = True
        if self.prefix_ids:
            with torch.no_grad():
                self.prefix_cache = self.model.model(inputs_embeds=self.embed(self.prefix_ids)[None], use_cache=True).past_key_values

    @property
    def unit_emb(self):
        """Qwen's word embeddings scaled to length 1 (half a gigabyte, so made only when needed)."""
        if self._unit_emb is None:
            self._unit_emb = F.normalize(self.emb.weight.detach().float(), dim=-1)
        return self._unit_emb

    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def embed(self, ids):
        return self.emb(torch.tensor(ids, device=device))

    def prompt(self, card, query):
        """The prompt's embeddings after the cached worked example (all of it if there is none)."""
        start = [] if self.cache_prefix else self.prefix_ids
        return torch.cat([self.embed(start + self.ids(self.head + card + self.mid)), query.to(self.dtype),
                          self.embed(self.tail_ids)])

    def past(self, batch):
        """The worked example's keys and values for a batch, and its length (None, 0 if not cached)."""
        if not (self.cache_prefix and self.prefix_ids):
            return None, 0
        cache = copy.deepcopy(self.prefix_cache)
        cache.batch_repeat_interleave(batch)
        return cache, len(self.prefix_ids)

    def text_query(self, question):
        """The question as Qwen's own word embeddings: what an exact ask translator would send."""
        return self.embed(self.ids(" " + question)).float()

    def states(self, cards, queries, k):
        """Qwen's states at its last k positions, at self.layer: [batch, k, dim]."""
        seqs = [self.prompt(c, q) for c, q in zip(cards, queries)]
        lens = torch.tensor([len(s) for s in seqs], device=device)
        embeds = pad_sequence(seqs, batch_first=True)
        attn = (torch.arange(embeds.shape[1], device=device)[None] < lens[:, None]).long()
        cache, n = self.past(len(seqs))
        attn = torch.cat([torch.ones(len(seqs), n, dtype=attn.dtype, device=device), attn], 1)
        h = self.model.model(inputs_embeds=embeds, attention_mask=attn, past_key_values=cache, use_cache=cache is not None,
                             output_hidden_states=True).hidden_states[self.layer]
        idx = lens[:, None] - k + torch.arange(k, device=device)[None]
        return h[torch.arange(len(seqs), device=device)[:, None], idx].float()

    @torch.no_grad()
    def own_answer(self, card, query, max_new=6):
        cache, _ = self.past(1)
        out = self.model(inputs_embeds=self.prompt(card, query)[None], past_key_values=cache, use_cache=True)
        ids = []
        for _ in range(max_new):
            nxt = int(out.logits[0, -1].argmax())
            if nxt == self.tok.eos_token_id or "\n" in self.tok.decode([nxt]):
                break
            ids.append(nxt)
            out = self.model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=out.past_key_values, use_cache=True)
        return self.tok.decode(ids).strip()


def other_question(ex):
    """The same kind of question about the card's other person, and its answer."""
    names = list(dict.fromkeys(m.group("name") for m in FACT.finditer(ex.card)))
    asked = next(n for n in names if n in ex.question.replace("'s", " ").split())
    other = next(n for n in names if n != asked)
    value = next(m.group("value") for m in FACT.finditer(ex.card) if m.group("name") == other and REL[m.group("rel")] == ex.kind)
    return ATTRIBUTES[ex.kind][1].format(n=other), value


def ask_text(ex):
    """What the receiver sends: its question, after its notes when it has some (--task split, chain)."""
    return ex.notes + " " + ex.question if getattr(ex, "notes", "") else ex.question


def other_ask(ex):
    """The query text whose right answer is the other person's value, and that value."""
    if getattr(ex, "other_question", ""):   # fact and boss chains: the question about another person (after the notes)
        return (ex.notes + " " if ex.notes else "") + ex.other_question, ex.other_answer
    if hasattr(ex, "notes"):
        return ex.other_notes + " " + ex.question, ex.other_answer
    return other_question(ex)


def examples(rng, args, n):
    make = MAKERS.get(args.task, make_example)
    if args.task.startswith("boss"):   # always three people
        return [make(rng) for _ in range(n)]
    return [make(rng, args.entities) for _ in range(n)]


def ask_queries(asker, ask, questions, pieces=None, stats=None):
    """The queries for these questions; with pieces, also appends to stats how word-like they are."""
    h, keep, ids = asker.encode(questions)
    q, mask = ask(h, keep)
    if pieces is not None:
        stats.append(align_loss(q, mask, pieces[ids], asker.qwen_unit_emb)[1])
    return split_messages(q, mask)


def replies(answerer, reply, cards, queries, k):
    s = answerer.states(cards, queries, k)
    out, _ = reply(s, torch.ones(s.shape[:2], dtype=torch.long, device=device))
    return list(out)


@torch.no_grad()
def evaluate(asker, answerer, receiver, ask, reply, args, n, pieces=None):
    for t in (ask, reply):
        t.eval()
    rng = random.Random(10_000)  # run.py's held-out questions
    exs = examples(rng, args, n)
    others = [other_ask(e) for e in exs]
    none = lambda b: [torch.zeros(0, answerer.dim, device=device) for _ in b]
    sent = {"vektor": [], "text question": [], "other query": [], "question only": [], "no query": []}
    queries, stats = [], []
    for i in range(0, n, 16):
        b, cards = exs[i:i + 16], [e.card for e in exs[i:i + 16]]
        q = none(b) if args.no_query else ask_queries(asker, ask, [ask_text(e) for e in b], pieces, stats)
        queries += q
        sent["vektor"] += replies(answerer, reply, cards, q, args.reply_len)
        if not args.no_query:
            tq = [answerer.text_query(ask_text(e)) for e in b]
            sent["text question"] += replies(answerer, reply, cards, tq, args.reply_len)
            oq = ask_queries(asker, ask, [o[0] for o in others[i:i + 16]])
            sent["other query"] += replies(answerer, reply, cards, oq, args.reply_len)
            if args.task in NOTED:
                qo = ask_queries(asker, ask, [e.question for e in b])
                sent["question only"] += replies(answerer, reply, cards, qo, args.reply_len)
            sent["no query"] += replies(answerer, reply, cards, none(b), args.reply_len)
    sent = {c: v for c, v in sent.items() if v}
    sent["wrong reply"] = sent["vektor"][1:] + sent["vektor"][:1]
    rows = []
    for e, (oq, oa), q, *rs in zip(exs, others, queries, *sent.values()):
        row = dict(card=e.card, question=e.question, answer=e.answer, kind=e.kind, other_question=oq, other_answer=oa)
        if hasattr(e, "notes"):
            row["notes"] = e.notes
        if getattr(e, "boss", ""):   # boss chains: whose boss is asked about, and what skipping the boss would give
            row.update(name=e.name, boss=e.boss, self_answer=e.self_answer, other_person=e.other_person)
        row.update({c: receiver.answer_from_message(r, e.question) for c, r in zip(sent, rs)})
        row["sender's own answer"] = answerer.own_answer(e.card, q)
        rows.append(row)
    conds = list(sent) + ["sender's own answer"]
    metrics = {c: sum(is_correct(r[c], r["answer"], r["question"]) for r in rows) / n for c in conds}
    for kind in ATTRIBUTES:
        of_kind = [r for r in rows if r["kind"] == kind]
        metrics[f"vektor: {kind}"] = sum(is_correct(r["vektor"], r["answer"], r["question"]) for r in of_kind) / max(len(of_kind), 1)
    if stats:   # query vectors whose nearest Qwen word piece is the question's own piece, and their mean cosine to it
        metrics.update({f"query {k}": sum(x[k] for x in stats) / len(stats) for k in stats[0]})
    differ = [r for r in rows if r["other_answer"] != r["answer"]]
    if "other query" in sent:
        metrics["other query: gives the other person's value"] = sum(
            is_correct(r["other query"], r["other_answer"], r["question"]) for r in differ) / len(differ)
    for t in (ask, reply):
        t.train()
    return metrics, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sender", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--receiver", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    p.add_argument("--src-depth", type=float, default=0.84,
                   help="Qwen layer the reply is read from, as a share of its layers (0.84: layer 20 of 24, where "
                        "answer_probe.py reads the answer best)")
    p.add_argument("--ask-depth", type=float, default=0.67, help="SmolLM2 layer the question is read from")
    p.add_argument("--reply-len", type=int, default=1, help="reply vectors: Qwen's states at its last positions")
    p.add_argument("--style", default="demo", choices=["plain", "demo", "demo-space", "chat"], help="the prompt Qwen reads (see Answerer)")
    p.add_argument("--no-query", action="store_true", help="control: Qwen never gets the question")
    p.add_argument("--align-only", action="store_true",
                   help="train only the ask translator, to point at Qwen's own embedding of each question piece")
    p.add_argument("--freeze-ask", action="store_true",
                   help="keep the ask translator as loaded (--init-ask) and train only the reply translator")
    p.add_argument("--init-ask", default=None)
    p.add_argument("--init-reply", default=None)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--entities", type=int, default=2)
    p.add_argument("--task", default="card", choices=["card", "split", "chain", "fact", "boss", "boss-named"],
                   help="split: the receiver holds each person's job and is asked about a job; chain: its notes "
                        "give each job through one of the person's facts (cards.make_chain_example); fact: no "
                        "notes, the question names the person by one of their facts (cards.make_fact_chain_example); "
                        "boss: three people, notes with everyone's boss, the question asks about the boss of the person "
                        "with a fact (cards.make_boss_example); boss-named: the same, the person by name")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--ask-lr-scale", type=float, default=1.0,
                   help="the ask translator's learning rate as a share of --lr, when both translators learn")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-n", type=int, default=300)
    p.add_argument("--sender-dtype", default="bfloat16", choices=["float32", "bfloat16"])
    p.add_argument("--receiver-dtype", default="bfloat16", choices=["float32", "bfloat16"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    out_dir = Path(args.out or f"runs/{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    log = open(out_dir / "log.jsonl", "w")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    receiver = Receiver(args.receiver, getattr(torch, args.receiver_dtype), device)
    answerer = Answerer(args.sender, args.src_depth, getattr(torch, args.sender_dtype), args.style,
                        demo=DEMOS.get(args.task, DEMO_Q))
    asker = Asker(receiver, args.ask_depth)
    asker.qwen_unit_emb = answerer.unit_emb
    ask = TokenTranslator(receiver.dim, answerer.dim, width=args.width, depth=0, tgt_norm=answerer.embed_norm).to(device)
    reply = TokenTranslator(answerer.dim, receiver.dim, width=args.width, depth=0, tgt_norm=receiver.embed_norm).to(device)
    for t, path in ((ask, args.init_ask), (reply, args.init_reply)):
        if path:
            t.load_state_dict(torch.load(path, map_location=device)["state"])
            print(f"continuing from {path}", flush=True)
    pieces = piece_map(receiver.tok, answerer.tok, receiver.emb.weight.shape[0]).to(device)
    learn = [ask] if args.align_only else [reply] if args.no_query or args.freeze_ask else [ask, reply]
    for t in (ask, reply):
        t.requires_grad_(t in learn)   # a frozen ask translator needs no backward pass through Qwen
    params = [x for t in learn for x in t.parameters()]
    print(f"device={device} receiver layer {asker.layer} -> ask ({ask.config['width']} wide) -> Qwen, "
          f"reply from Qwen layer {answerer.layer}, {args.reply_len} vector(s) -> receiver; "
          f"training {'the ask translator to match Qwen pieces' if args.align_only else 'the reply translator, no query' if args.no_query else 'the reply translator, ask frozen' if args.freeze_ask else 'both translators'} "
          f"({sum(x.numel() for x in params) / 1e6:.1f}M params)", flush=True)

    groups = [{"params": list(t.parameters()), "lr": args.lr * (args.ask_lr_scale if t is ask and not args.align_only else 1)}
              for t in learn]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(args.steps, 1))))))

    def save():
        for name, t in (("ask", ask), ("reply", reply)):
            torch.save({"config": t.config, "state": t.state_dict(), "args": vars(args)}, out_dir / f"{name}.pt")

    t0, running, skipped = time.time(), {}, 0
    for step in range(1, args.steps + 1):
        exs = examples(rng, args, args.batch)
        if args.align_only:
            h, keep, ids = asker.encode([ask_text(e) for e in exs])
            q, mask = ask(h, keep)
            loss, parts = align_loss(q, mask, pieces[ids], answerer.unit_emb)
        else:
            none = [torch.zeros(0, answerer.dim, device=device) for _ in exs]
            queries = none if args.no_query else ask_queries(asker, ask, [ask_text(e) for e in exs])
            loss, parts = receiver.loss(exs, replies(answerer, reply, [e.card for e in exs], queries, args.reply_len))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not (math.isfinite(loss.item()) and math.isfinite(grad_norm.item())):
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
            log.write(json.dumps(dict(step=step, **running, skipped=skipped)) + "\n"); log.flush()
        if not args.align_only and step % args.eval_every == 0 and step < args.steps:
            metrics, _ = evaluate(asker, answerer, receiver, ask, reply, args, 64, pieces)
            print(f"  eval@{step}: " + "  ".join(f"{k}={v:.2f}" for k, v in metrics.items()), flush=True)
            log.write(json.dumps(dict(step=step, eval=metrics)) + "\n"); log.flush()
            save()
    save()

    print("final evaluation ...", flush=True)
    if args.align_only:
        # how well the query spells the question in Qwen's pieces, and what Qwen answers when it reads it
        rng = random.Random(10_000)
        exs = examples(rng, args, args.eval_n)
        stats, said, said_text = [], [], []
        with torch.no_grad():
            for i in range(0, len(exs), 16):
                b = exs[i:i + 16]
                h, keep, ids = asker.encode([ask_text(e) for e in b])
                q, mask = ask(h, keep)
                stats.append(align_loss(q, mask, pieces[ids], answerer.unit_emb)[1])
                said += [answerer.own_answer(e.card, x) for e, x in zip(b, split_messages(q, mask))]
                said_text += [answerer.own_answer(e.card, answerer.text_query(ask_text(e))) for e in b]
        metrics = {k: sum(s[k] for s in stats) / len(stats) for k in stats[0]}
        metrics["sender's own answer"] = sum(is_correct(s, e.answer, e.question) for s, e in zip(said, exs)) / len(exs)
        metrics["sender's own answer, text question"] = sum(
            is_correct(s, e.answer, e.question) for s, e in zip(said_text, exs)) / len(exs)
        rows = [dict(question=e.question, answer=e.answer, said=s, said_text=t) for e, s, t in zip(exs, said, said_text)]
    else:
        metrics, rows = evaluate(asker, answerer, receiver, ask, reply, args, args.eval_n, pieces)
    metrics["train_minutes"] = (time.time() - t0) / 60
    metrics["skipped_steps"] = skipped
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "answers.json").write_text(json.dumps(rows, indent=1))
    log.write(json.dumps(dict(step=args.steps, final=metrics)) + "\n"); log.close()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
