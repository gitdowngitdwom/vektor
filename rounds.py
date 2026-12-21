"""Two rounds (v18): the receiver asks who, then asks about that person, all in vectors.

The receiver (SmolLM2) holds notes that give each person's job through one of that person's facts
("The chef lives in Lima. The tailor likes the color blue."), and is asked about a job: "What is the
chef's lucky number?". The sender (Qwen) holds the card. Neither can answer alone, and the receiver
cannot even say whom it is asking about until the sender has told it who the chef is.

Round 1, the receiver asks who. SmolLM2 reads its notes and "Who is the chef?"; the ask translator
turns its states into a query in Qwen's input space. Qwen reads a worked example of such questions,
the card, the query and "Answer:"; the first reply translator turns its state there into one vector
in SmolLM2's input space: r1, the answer to "who".
Round 2, the receiver asks about that person. SmolLM2 reads "What is", r1, "'s lucky number?", with r1
where a name would stand; the same ask translator turns its states, r1's included, into a second
query. Qwen answers it as in v17 (worked example, "Answer: "), and the second reply translator turns
its state into one vector, r2.
Then the receiver answers: SmolLM2 reads "Message:", r2 and its question ("What is the chef's lucky
number?"), and answers.

Round 2's query holds none of the notes, and round 1's no question about a fact, so the person can
only reach round 2 through r1. Both models stay frozen; the three translators learn from the
receiver's answers alone, round 1's through round 2.

Evaluation conditions besides the full exchange ("vektor"):
  r1 for the other job:  round 1 asks "Who is the tailor?" instead; round 2 and the answer are as
                         before. If round 2 follows r1, the receiver now gives the other person's value.
  r1 from another card:  round 2 gets the r1 made for another example's card.
  name in words:         round 2 gets the person's name as words ("What is Rutoka's lucky number?"),
                         as if round 1 never failed.
  round 1 in words:      Qwen gets round 1's notes and question in its own word embeddings.
  Qwen's own answers:    what Qwen says after round 1's query (the name?) and after round 2's (the value?).
  nearest pieces:        whether r1 is nearest SmolLM2's first piece of the person's name, and whether
                         round 2's query vector in r1's place is nearest Qwen's first piece of it.
  the receiver reads r1: SmolLM2 reads "Message:", r1 and "Who is the chef?": does it say the name?
                         (and for the other job's r1, the other person's name?)

--task fact drops the notes: the receiver's question names the person by one of their facts ("What is
the lucky number of the person who lives in Lima?"), round 1 asks "Who lives in Lima?" (Qwen reads
DEMO_REV), and "r1 for the other job" asks about the other person's fact. Same cards, people and kinds
as the job chains.

--task boss (v19): three people per card, and the receiver's notes give everyone's boss by name ("Draash's
boss is Rutoka."). The question asks about the boss of the person with a fact: "What is the lucky number of
the boss of the person who lives in Lima?". Round 1 asks "Who lives in Lima?" without the notes (Qwen reads
DEMO_REV3); round 2 sends the notes with "What is", r1, "'s boss's lucky number?" (Qwen reads DEMO_BOSS).
"r1 for the other job" asks round 1 about another of the three people; the receiver should then give that
person's boss's value.

--task boss3 asks the boss chains in three rounds, one step each: who has the fact (round 1, as above), whose
boss that person is (round 2: SmolLM2 sends its notes and "Who is", r1, "'s boss?"; Qwen reads DEMO_BOSS_WHO; a
reply translator of its own, replyb, turns Qwen's state into rb), and the boss's value (round 3: "What is", rb,
"'s lucky number?", through ask2 and reply2, always frozen). --stage align1 trains reply1 and replyb to point r1
and rb at the first pieces of the person's and the boss's names; the chain stage trains ask1, reply1, askb and
replyb on the receiver's answer, plus --align1-weight times both alignments. evaluate3 adds: r1 for another
person, rb from another card, the person's name in words in round 2, the boss's name in words in round 3, the
boss's first piece in rb's place, and Qwen's own answers in each round.

--freeze-round2 gives round 2 its own ask translator and keeps it and the second reply translator as
they were loaded, so only round 1 learns (through round 2). --stage who trains round 1 alone, on the
receiver reading r1 as in "the receiver reads r1" (the name is the answer); round 2 then stays as
loaded, and the evaluation runs the full exchange with it. --stage align1 trains only the first reply
translator, to point r1 at SmolLM2's word vector for the first piece of the right name (the alignment
of v8 and v16, for r1): a vector round 2 can read in a name's place ("the name's first piece in r1's
place"). --align1-weight adds that alignment, weighted, to the full exchange's loss, so that r1 keeps
pointing at a name while round 1 learns the task (and the ask translator learns from it through Qwen).

    python3 rounds.py --init-ask runs/v17a-split/ask.pt --init-reply runs/v17a-split/reply.pt --out runs/v18a-rounds
    python3 rounds.py --stage who --init-ask runs/v17a-split/ask.pt --init-reply runs/v17a-split/reply.pt --out runs/v18c-who
"""
import argparse, json, math, random, time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from cards import ATTRIBUTES, BOSS_NAMED, FACT, make_boss_example, make_chain_example, make_fact_chain_example
from exchange import DEMO_BOSS, DEMO_BOSS_WHO, DEMO_CARD3, DEMO_Q, Answerer, Asker, ask_queries, device, replies
from run import Receiver, align_loss, is_correct, load_frozen, split_messages
from translator import TokenTranslator

# Round 1's worked example: DEMO_Q's two people, asked who holds a job. Its jobs are not in cards.JOBS.
DEMO_WHO = ("Facts: Pexo lives in Paris. Wulam's lucky number is 17. Pexo likes the color teal. Wulam lives in Milan. "
            "Pexo's lucky number is 42. Wulam likes the color gold.\n"
            "Question: The judge lives in Milan. The miner likes the color teal. Who is the judge?\nAnswer: Wulam\n"
            "Question: The poet's lucky number is 17. The judge lives in Paris. Who is the judge?\nAnswer: Pexo\n"
            "Question: The miner likes the color gold. The poet's lucky number is 42. Who is the poet?\nAnswer: Pexo\n\n")
# Round 1's worked example for --task fact: the same people, asked who holds a fact.
DEMO_REV = (DEMO_WHO.split("\n")[0] + "\n"
            "Question: Who lives in Milan?\nAnswer: Wulam\n"
            "Question: Who likes the color teal?\nAnswer: Pexo\n"
            "Question: Whose lucky number is 17?\nAnswer: Wulam\n\n")
# Round 1's worked example for --task boss: DEMO_BOSS's three people, asked who holds a fact.
DEMO_REV3 = (DEMO_CARD3 +
             "Question: Who lives in Milan?\nAnswer: Wulam\n"
             "Question: Who likes the color plum?\nAnswer: Tirak\n"
             "Question: Whose lucky number is 42?\nAnswer: Pexo\n\n")
# examples, round 1's worked example, round 2's
TASKS = {"job": (make_chain_example, DEMO_WHO, DEMO_Q), "fact": (make_fact_chain_example, DEMO_REV, DEMO_Q),
         "boss": (make_boss_example, DEMO_REV3, DEMO_BOSS),
         "boss3": (make_boss_example, DEMO_REV3, DEMO_Q)}   # three rounds; round 2's worked example is DEMO_BOSS_WHO
CONDITIONS = ["vektor", "r1 for the other job", "r1 from another card", "name in words", "round 1 in words"]
# Can round 2 read a name given as SmolLM2 word vectors in r1's place: all its pieces, the first, or one average?
NAME_SLOTS = {"the name's pieces in r1's place": "pieces", "the name's first piece in r1's place": "first",
              "the name's pieces averaged into one vector in r1's place": "mean"}
CONDITIONS += list(NAME_SLOTS)


def name_slot(receiver, name, how):
    """The name as SmolLM2's word vectors, to stand where r1 does: all pieces [k, dim], or one vector."""
    v = receiver.embed(receiver.ids(" " + name)).float()
    if how == "pieces":
        return v
    if how == "first":
        return v[:1]
    return F.normalize(v.mean(0, keepdim=True), dim=-1) * receiver.embed_norm   # the norm r1 has


def is_boss(e):
    return bool(getattr(e, "boss", ""))


def round1_text(e, other=False):
    """What round 1 sends: the job chains' notes and "Who is the chef?"; the fact and boss chains' "Who lives
    in Lima?" alone (the boss chains' notes only matter once the person is known)."""
    who = e.other_who if other else e.who
    return e.notes + " " + who if e.notes and not is_boss(e) else who


def slot_parts(e, how=None):
    """A question on either side of a person given as a vector. how: "value" ("What is", "'s lucky number?"
    for numbers), "boss value" (round 2 of the boss chains: "<notes> What is", "'s boss's lucky number?"),
    "boss who" (round 2 of three: "<notes> Who is", "'s boss?"); by default, round 2 of two rounds."""
    how = how or ("boss value" if is_boss(e) else "value")
    if how == "boss who":
        return e.notes + " Who is", "'s boss?"
    pre, post = (BOSS_NAMED if how == "boss value" else {k: spec[1] for k, spec in ATTRIBUTES.items()})[e.kind].split("{n}")
    return (e.notes + " " if how == "boss value" else "") + pre.rstrip(), post


def named_text(e):
    """Round 2's question with the person's name in words."""
    return e.notes + " " + e.named if is_boss(e) else e.named


def encode_slot(asker, exs, slots, how=None):
    """SmolLM2's states for "Question: What is", a vector, "'s lucky number?" (gradients flow into the
    vectors; a slot may also hold several vectors). Returns the states, the mask of the question's own
    positions, and the slot's (first) place among them."""
    r = asker.r
    seqs, keeps, at = [], [], []
    for e, s in zip(exs, slots):
        pre, post = slot_parts(e, how)
        enc = r.tok("Question: " + pre, add_special_tokens=False, return_offsets_mapping=True)
        own = [int(a >= len("Question:")) for a, _ in enc["offset_mapping"]]
        post_ids = r.ids(post)
        s = s.reshape(-1, s.shape[-1])
        seqs.append(torch.cat([r.embed(enc["input_ids"]), s.to(r.dtype), r.embed(post_ids)]))
        keeps.append(torch.tensor(own + [1] * (len(s) + len(post_ids))))
        at.append(sum(own))
    lens = torch.tensor([len(x) for x in seqs], device=device)
    embeds = pad_sequence(seqs, batch_first=True)
    attn = (torch.arange(embeds.shape[1], device=device)[None] < lens[:, None]).long()
    h = r.model.model(inputs_embeds=embeds, attention_mask=attn, output_hidden_states=True).hidden_states[asker.layer]
    return h.float(), pad_sequence(keeps, batch_first=True).to(device), at


def round1(asker, ask, who_ans, reply1, exs, other=False, words=False):
    """r1 for each example (one [1, dim] vector each) and round 1's queries."""
    texts = [round1_text(e, other) for e in exs]
    q1 = [who_ans.text_query(t) for t in texts] if words else ask_queries(asker, ask, texts)
    return replies(who_ans, reply1, [e.card for e in exs], q1, 1), q1


def round2(asker, ask, val_ans, reply2, exs, r1, how=None):
    """r2 for each example, round 2's queries, and where r1 sits in each query."""
    h, keep, at = encode_slot(asker, exs, r1, how)
    q, mask = ask(h, keep)
    q2 = split_messages(q, mask)
    return replies(val_ans, reply2, [e.card for e in exs], q2, 1), q2, at


def align_r1(receiver, exs, r1, names=None, tag=""):
    """--stage align1's loss: each r1 should point at SmolLM2's first piece of the right name (or of names)."""
    names = names or [e.name for e in exs]
    targets = torch.tensor([[receiver.ids(" " + n)[0]] for n in names], device=device)
    loss, parts = align_loss(torch.stack(r1), torch.ones_like(targets), targets, receiver.unit_emb)
    return loss, {f"align{tag}": loss.item(), **{k + tag: v for k, v in parts.items()}}


# Three rounds on the boss chains (--task boss3): who has the fact (round 1, as in two rounds), whose boss that
# person is (round 2: SmolLM2 sends its notes and "Who is", r1, "'s boss?"; Qwen answers after DEMO_BOSS_WHO, and
# its own reply translator turns its state into rb, a name), and the boss's value (round 3: "What is", rb,
# "'s lucky number?", through round 2's translators of the two-round runs, frozen).
def round_boss(asker, ask, boss_ans, reply, exs, r1):
    """rb for each example, round 2's queries, and where r1 sits in each query."""
    h, keep, at = encode_slot(asker, exs, r1, "boss who")
    q, mask = ask(h, keep)
    qb = split_messages(q, mask)
    return replies(boss_ans, reply, [e.card for e in exs], qb, 1), qb, at


def near(receiver, v, name):
    return int((F.normalize(v.reshape(-1).float(), dim=-1) @ receiver.unit_emb.T).argmax()) == receiver.ids(" " + name)[0]


@torch.no_grad()
def evaluate3(asker, who_ans, boss_ans, val_ans, receiver, t, n, make=make_boss_example):
    """Three rounds; t holds the translators: ask1, reply1, askb, replyb, ask2, reply2."""
    for x in set(t.values()):
        x.eval()
    rng = random.Random(10_000)
    exs = [make(rng) for _ in range(n)]
    conds = ["vektor", "r1 for another person", "rb from another card", "the person's name in words in round 2",
             "the boss's name in words in round 3", "the boss's first piece in rb's place"]
    sent = {c: [] for c in conds}
    own1, ownb, own3, near1, nearb = [], [], [], [], []
    three = lambda b, r1: round2(asker, t["ask2"], val_ans, t["reply2"], b, round_boss(asker, t["askb"], boss_ans, t["replyb"], b, r1)[0], "value")
    for i in range(0, n, 16):
        b = exs[i:i + 16]
        r1, q1 = round1(asker, t["ask1"], who_ans, t["reply1"], b)
        rb, qb, _ = round_boss(asker, t["askb"], boss_ans, t["replyb"], b, r1)
        r3, q3, _ = round2(asker, t["ask2"], val_ans, t["reply2"], b, rb, "value")
        sent["vektor"] += r3
        sent["r1 for another person"] += three(b, round1(asker, t["ask1"], who_ans, t["reply1"], b, other=True)[0])[0]
        sent["rb from another card"] += round2(asker, t["ask2"], val_ans, t["reply2"], b, rb[1:] + rb[:1], "value")[0]
        sent["the person's name in words in round 2"] += three(b, [name_slot(receiver, e.name, "pieces") for e in b])[0]
        named3 = [ATTRIBUTES[e.kind][1].format(n=e.boss) for e in b]
        sent["the boss's name in words in round 3"] += replies(val_ans, t["reply2"], [e.card for e in b], ask_queries(asker, t["ask2"], named3), 1)
        sent["the boss's first piece in rb's place"] += round2(asker, t["ask2"], val_ans, t["reply2"], b,
                                                               [name_slot(receiver, e.boss, "first") for e in b], "value")[0]
        own1 += [who_ans.own_answer(e.card, q) for e, q in zip(b, q1)]
        ownb += [boss_ans.own_answer(e.card, q) for e, q in zip(b, qb)]
        own3 += [val_ans.own_answer(e.card, q) for e, q in zip(b, q3)]
        near1 += [near(receiver, v, e.name) for e, v in zip(b, r1)]
        nearb += [near(receiver, v, e.boss) for e, v in zip(b, rb)]
    rows = []
    for j, e in enumerate(exs):
        row = dict(card=e.card, notes=e.notes, question=e.question, answer=e.answer, kind=e.kind, name=e.name, boss=e.boss,
                   self_answer=e.self_answer, other_answer=e.other_answer, other_person=e.other_person, who=e.who,
                   other_who=e.other_who, round1=round1_text(e))
        row.update({c: receiver.answer_from_message(v[j], e.question) for c, v in sent.items()})
        row["Qwen's own answer, round 1"], row["Qwen's own answer, round 2"], row["Qwen's own answer, round 3"] = own1[j], ownb[j], own3[j]
        rows.append(row)
    right = lambda r, c, key="answer": is_correct(r[c], r[key], r["question"])
    metrics = {c: sum(right(r, c) for r in rows) / n for c in conds}
    for kind in ATTRIBUTES:
        of_kind = [r for r in rows if r["kind"] == kind]
        metrics[f"vektor: {kind}"] = sum(right(r, "vektor") for r in of_kind) / max(len(of_kind), 1)
    metrics["vektor: the person's own value (boss skipped)"] = sum(
        right(r, "vektor", "self_answer") and not right(r, "vektor") for r in rows) / n
    differ = [r for r in rows if r["other_answer"] != r["answer"]]
    metrics["r1 for another person: gives that person's boss's value"] = sum(
        right(r, "r1 for another person", "other_answer") for r in differ) / max(len(differ), 1)
    metrics["Qwen's own answer, round 1: the person"] = sum(
        is_correct(r["Qwen's own answer, round 1"], r["name"], r["round1"]) for r in rows) / n
    metrics["Qwen's own answer, round 2: the boss"] = sum(
        (r["Qwen's own answer, round 2"].strip().split() or [""])[0].strip(".,") == r["boss"] for r in rows) / n
    metrics["Qwen's own answer, round 3: the value"] = sum(right(r, "Qwen's own answer, round 3") for r in rows) / n
    metrics["r1 nearest the person's first piece"] = sum(near1) / n
    metrics["rb nearest the boss's first piece"] = sum(nearb) / n
    for x in set(t.values()):
        x.train()
    return metrics, rows


def other_name(e):
    if getattr(e, "other_person", ""):   # boss chains: three people, other_who is about this one
        return e.other_person
    names = list(dict.fromkeys(m.group("name") for m in FACT.finditer(e.card)))
    return next(n for n in names if n != e.name)


@torch.no_grad()
def evaluate(asker, who_ans, val_ans, receiver, ask1, ask2, reply1, reply2, n, make=make_chain_example):
    """ask1 asks round 1, ask2 round 2 (the same translator unless round 2 has its own)."""
    translators = list(dict.fromkeys([ask1, ask2, reply1, reply2]))
    for t in translators:
        t.eval()
    rng = random.Random(10_000)   # the held-out questions, as in run.py
    exs = [make(rng) for _ in range(n)]
    sent = {c: [] for c in CONDITIONS}
    own1, own2, near_r1, near_slot, read_r1, read_other = [], [], [], [], [], []
    for i in range(0, n, 16):
        b = exs[i:i + 16]
        r1, q1 = round1(asker, ask1, who_ans, reply1, b)
        r1_other = round1(asker, ask1, who_ans, reply1, b, other=True)[0]
        r2, q2, at = round2(asker, ask2, val_ans, reply2, b, r1)
        sent["vektor"] += r2
        sent["r1 for the other job"] += round2(asker, ask2, val_ans, reply2, b, r1_other)[0]
        sent["r1 from another card"] += round2(asker, ask2, val_ans, reply2, b, r1[1:] + r1[:1])[0]
        sent["name in words"] += replies(val_ans, reply2, [e.card for e in b], ask_queries(asker, ask2, [named_text(e) for e in b]), 1)
        sent["round 1 in words"] += round2(asker, ask2, val_ans, reply2, b, round1(asker, ask1, who_ans, reply1, b, words=True)[0])[0]
        for cond, how in NAME_SLOTS.items():
            sent[cond] += round2(asker, ask2, val_ans, reply2, b, [name_slot(receiver, e.name, how) for e in b])[0]
        own1 += [who_ans.own_answer(e.card, q) for e, q in zip(b, q1)]
        own2 += [val_ans.own_answer(e.card, q) for e, q in zip(b, q2)]
        read_r1 += [receiver.answer_from_message(v, e.who) for e, v in zip(b, r1)]
        read_other += [receiver.answer_from_message(v, e.other_who) for e, v in zip(b, r1_other)]
        for e, v, q, a in zip(b, r1, q2, at):
            near_r1.append(int((F.normalize(v.reshape(-1).float(), dim=-1) @ receiver.unit_emb.T).argmax()) == receiver.ids(" " + e.name)[0])
            near_slot.append(int((F.normalize(q[a].float(), dim=-1) @ val_ans.unit_emb.T).argmax()) == val_ans.ids(" " + e.name)[0])
    rows = []
    for j, e in enumerate(exs):
        row = dict(card=e.card, notes=e.notes, question=e.question, answer=e.answer, kind=e.kind, name=e.name,
                   other_answer=e.other_answer, who=e.who, other_who=e.other_who, other_name=other_name(e),
                   round1=round1_text(e))
        if is_boss(e):
            row.update(boss=e.boss, self_answer=e.self_answer)
        row.update({c: receiver.answer_from_message(v[j], e.question) for c, v in sent.items()})
        row["Qwen's own answer, round 1"], row["Qwen's own answer, round 2"] = own1[j], own2[j]
        row["the receiver reads r1"], row["the receiver reads r1 for the other job"] = read_r1[j], read_other[j]
        rows.append(row)
    right = lambda r, c: is_correct(r[c], r["answer"], r["question"])
    metrics = {c: sum(right(r, c) for r in rows) / n for c in CONDITIONS}
    for kind in ATTRIBUTES:
        of_kind = [r for r in rows if r["kind"] == kind]
        metrics[f"vektor: {kind}"] = sum(right(r, "vektor") for r in of_kind) / max(len(of_kind), 1)
    differ = [r for r in rows if r["other_answer"] != r["answer"]]
    metrics["r1 for the other job: gives the other person's value"] = sum(
        is_correct(r["r1 for the other job"], r["other_answer"], r["question"]) for r in differ) / max(len(differ), 1)
    metrics["Qwen's own answer, round 1: the name"] = sum(
        is_correct(r["Qwen's own answer, round 1"], r["name"], r["round1"]) for r in rows) / n
    metrics["Qwen's own answer, round 2: the value"] = sum(right(r, "Qwen's own answer, round 2") for r in rows) / n
    metrics["r1 nearest the name's first piece"] = sum(near_r1) / n
    metrics["round 2 query at r1's place nearest the name's first piece"] = sum(near_slot) / n
    metrics["the receiver reads r1: the name"] = sum(
        is_correct(r["the receiver reads r1"], r["name"], r["who"]) for r in rows) / n
    metrics["the receiver reads r1 for the other job: the other name"] = sum(
        is_correct(r["the receiver reads r1 for the other job"], r["other_name"], r["other_who"]) for r in rows) / n
    for t in translators:
        t.train()
    return metrics, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sender", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--receiver", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    p.add_argument("--src-depth", type=float, default=0.84, help="Qwen layer the replies are read from (layer 20 of 24)")
    p.add_argument("--ask-depth", type=float, default=0.67, help="SmolLM2 layer the queries are read from (layer 21 of 32)")
    p.add_argument("--task", default="job", choices=list(TASKS),
                   help="job: notes give each job through a fact, the question names a job; fact: no notes, the "
                        "question names the person by their fact (cards.make_fact_chain_example); boss: three people, "
                        "notes give everyone's boss, the question asks about the boss of the person with a fact "
                        "(cards.make_boss_example); boss3: the same in three rounds (who has the fact, whose boss that "
                        "is, the boss's value), the last frozen")
    p.add_argument("--stage", default="chain", choices=["chain", "who", "align1"],
                   help="chain: the receiver answers after both rounds; who: round 1 alone, the receiver reads r1 and says "
                        "who; align1: only reply1 learns, r1 should point at the name's first piece")
    p.add_argument("--align1-weight", type=float, default=0.0,
                   help="chain stage: add this times --stage align1's loss (r1 toward the name's first piece)")
    p.add_argument("--freeze-round2", action="store_true",
                   help="round 2 gets its own ask translator; it and the second reply translator stay as loaded")
    p.add_argument("--init-ask", default=None, help="starting point for the ask translator(s)")
    p.add_argument("--init-ask1", default=None, help="overrides --init-ask for round 1")
    p.add_argument("--init-ask2", default=None, help="overrides --init-ask for round 2's own ask translator")
    p.add_argument("--init-reply", default=None, help="starting point for both reply translators")
    p.add_argument("--init-reply1", default=None, help="overrides --init-reply for round 1")
    p.add_argument("--init-reply2", default=None, help="overrides --init-reply for round 2")
    p.add_argument("--init-askb", default=None, help="--task boss3: starting point for round 2's ask translator (whose boss)")
    p.add_argument("--init-replyb", default=None, help="--task boss3: starting point for round 2's reply translator")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=1, help="split each batch into this many slices (less memory, same gradient)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--ask-lr-scale", type=float, default=0.3, help="the ask translator's learning rate as a share of --lr")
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
    qwen_dtype = getattr(torch, args.sender_dtype)
    loaded = load_frozen(args.sender, qwen_dtype, device)
    make, demo1, demo2 = TASKS[args.task]
    who_ans = Answerer(args.sender, args.src_depth, qwen_dtype, "demo", demo=demo1, loaded=loaded)
    val_ans = Answerer(args.sender, args.src_depth, qwen_dtype, "demo-space", demo=demo2, loaded=loaded)
    three = args.task == "boss3"
    boss_ans = Answerer(args.sender, args.src_depth, qwen_dtype, "demo", demo=DEMO_BOSS_WHO, loaded=loaded) if three else None
    asker = Asker(receiver, args.ask_depth)
    new_ask = lambda: TokenTranslator(receiver.dim, val_ans.dim, width=args.width, depth=0, tgt_norm=val_ans.embed_norm).to(device)
    ask1 = new_ask()
    frozen2 = args.freeze_round2 or args.stage != "chain" or three   # round 1 alone leaves round 2 as it was
    ask2 = new_ask() if frozen2 else ask1
    new_reply = lambda: TokenTranslator(val_ans.dim, receiver.dim, width=args.width, depth=0, tgt_norm=receiver.embed_norm).to(device)
    reply1, reply2 = new_reply(), new_reply()
    askb, replyb = (new_ask(), new_reply()) if three else (None, None)   # three rounds: round 2 (whose boss); round 3 is ask2, reply2
    starts = [(ask1, args.init_ask1 or args.init_ask), (reply1, args.init_reply1 or args.init_reply),
              (reply2, args.init_reply2 or args.init_reply)] + ([(ask2, args.init_ask2 or args.init_ask)] if frozen2 else [])
    if three:
        starts += [(askb, args.init_askb), (replyb, args.init_replyb)]
    for t, path in starts:
        if path:
            t.load_state_dict(torch.load(path, map_location=device)["state"])
            print(f"continuing from {path}", flush=True)
    learn = [reply1] if args.stage == "align1" else [ask1, reply1] if frozen2 else [ask1, reply1, reply2]
    if three:
        learn = [reply1, replyb] if args.stage == "align1" else [ask1, reply1, askb, replyb]
    every = [x for x in (ask1, ask2, reply1, reply2, askb, replyb) if x is not None]
    for t in every:
        t.requires_grad_(t in learn)   # frozen translators still pass gradients back to r1
    params = [x for t in learn for x in t.parameters()]
    if three:
        what = ("round 2, SmolLM2 reads its notes and r1 in 'Who is .. 's boss?' -> askb -> Qwen (boss) -> replyb -> rb; round 3, "
                "SmolLM2 reads rb in its question -> ask2 -> Qwen (value) -> reply2 (both frozen) -> receiver answers" +
                ("; only reply1 and replyb learn, r1 and rb should point at the names' first pieces" if args.stage == "align1" else ""))
    elif args.stage == "who":
        what = "round 1 alone: the receiver reads r1 and says who; round 2 stays as loaded"
    elif args.stage == "align1":
        what = "only reply1 learns: r1 should point at SmolLM2's first piece of the name; the rest stays as loaded"
    else:
        what = ("round 2, SmolLM2 reads r1 in its question -> " + ("its own ask (frozen)" if frozen2 else "the same ask") +
                " -> Qwen (value) -> reply2" + (" (frozen)" if frozen2 else "") + " -> receiver answers")
    print(f"device={device}: round 1, SmolLM2 layer {asker.layer} -> ask -> Qwen (who) layer {who_ans.layer} -> reply1 -> "
          f"r1; {what}; {sum(x.numel() for x in params) / 1e6:.1f}M params learn", flush=True)

    opt = torch.optim.AdamW([{"params": list(t.parameters()), "lr": args.lr * (args.ask_lr_scale if t in (ask1, askb) else 1)}
                             for t in learn], lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(args.steps, 1))))))

    def save():
        named = [("ask", ask1), ("reply1", reply1), ("reply2", reply2)] + ([("ask2", ask2)] if frozen2 else [])
        named += [("askb", askb), ("replyb", replyb)] if three else []
        for name, t in named:
            torch.save({"config": t.config, "state": t.state_dict(), "args": vars(args)}, out_dir / f"{name}.pt")

    ts = dict(ask1=ask1, reply1=reply1, askb=askb, replyb=replyb, ask2=ask2, reply2=reply2)
    t0, running, skipped = time.time(), {}, 0
    def batch_loss(exs):
        r1, _ = round1(asker, ask1, who_ans, reply1, exs)
        if three:
            rb, _, _ = round_boss(asker, askb, boss_ans, replyb, exs, r1)
            a1, more1 = align_r1(receiver, exs, r1)
            ab, moreb = align_r1(receiver, exs, rb, [e.boss for e in exs], "_b")
            if args.stage == "align1":
                loss, parts = a1 + ab, {**more1, **moreb}
            else:
                r3, _, _ = round2(asker, ask2, val_ans, reply2, exs, rb, "value")
                loss, parts = receiver.loss(exs, r3)
                loss = loss + args.align1_weight * (a1 + ab)
                parts.update(more1); parts.update(moreb)
        elif args.stage == "who":
            loss, parts = receiver.loss([SimpleNamespace(question=e.who, answer=e.name) for e in exs], r1)
        elif args.stage == "align1":
            loss, parts = align_r1(receiver, exs, r1)
        else:
            r2, _, _ = round2(asker, ask2, val_ans, reply2, exs, r1)
            loss, parts = receiver.loss(exs, r2)
            if args.align1_weight > 0:
                extra, more = align_r1(receiver, exs, r1)
                loss = loss + args.align1_weight * extra
                parts.update(more)
        return loss, parts

    for step in range(1, args.steps + 1):
        exs_all = [make(rng) for _ in range(args.batch)]
        size = math.ceil(len(exs_all) / args.accum)   # --accum: the batch in slices, gradients summed
        total, parts, ok = 0.0, {}, True
        for i in range(0, len(exs_all), size):
            chunk = exs_all[i:i + size]
            loss, more = batch_loss(chunk)
            if not math.isfinite(loss.item()):
                ok = False
                break
            w = len(chunk) / len(exs_all)
            (loss * w).backward()
            total += loss.item() * w
            for k, v in more.items():
                parts[k] = parts.get(k, 0.0) + float(v) * w
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not (ok and math.isfinite(grad_norm.item())):
            skipped += 1
            opt.zero_grad(set_to_none=True); sched.step()
            print(f"step {step:5d}  skipped: non-finite loss or gradient ({skipped} so far)", flush=True)
            continue
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        for k, v in dict(loss=total, **parts).items():
            running[k] = v if k not in running else 0.95 * running[k] + 0.05 * v
        if step % 25 == 0 or step == 1:
            rate = (time.time() - t0) / step
            print(f"step {step:5d}  " + "  ".join(f"{k} {v:.3f}" for k, v in running.items()) +
                  f"  {rate:.2f}s/step  eta {rate * (args.steps - step) / 60:.0f} min", flush=True)
            log.write(json.dumps(dict(step=step, **running, skipped=skipped)) + "\n"); log.flush()
        if step % args.eval_every == 0 and step < args.steps:
            metrics, _ = (evaluate3(asker, who_ans, boss_ans, val_ans, receiver, ts, 64, make) if three else
                          evaluate(asker, who_ans, val_ans, receiver, ask1, ask2, reply1, reply2, 64, make))
            print(f"  eval@{step}: " + "  ".join(f"{k}={v:.2f}" for k, v in metrics.items()), flush=True)
            log.write(json.dumps(dict(step=step, eval=metrics)) + "\n"); log.flush()
            save()
    if args.steps:
        save()

    print("final evaluation ...", flush=True)
    metrics, rows = (evaluate3(asker, who_ans, boss_ans, val_ans, receiver, ts, args.eval_n, make) if three else
                     evaluate(asker, who_ans, val_ans, receiver, ask1, ask2, reply1, reply2, args.eval_n, make))
    metrics["train_minutes"] = (time.time() - t0) / 60
    metrics["skipped_steps"] = skipped
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "answers.json").write_text(json.dumps(rows, indent=1))
    log.write(json.dumps(dict(step=args.steps, final=metrics)) + "\n"); log.close()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
