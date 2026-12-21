"""Who links the job to the person in v17: the receiver, in its question, or Qwen, from the notes?

The receiver's query has two parts: the vectors for its notes ("Rutoka is a chef. Draash is a
tailor.") and the vectors for its question ("What is the chef's lucky number?"). SmolLM2 reads the
notes before the question, so its states at the question can already hold who the chef is. This
mixes the two parts from two readings: the original notes, and the notes with the jobs swapped.

  full:                          notes and question from the original reading (as trained)
  question part only:            the question's vectors alone (read after the original notes)
  swapped notes, same question:  notes from the swapped reading, question from the original one
  same notes, swapped question:  notes from the original reading, question from the swapped one
  question read without notes:   SmolLM2 reads only the question ("question only" in exchange.py)

and sorts the receiver's answers into the original owner's value, the other person's value, or
something else. It also asks, for the query vector at the question's job word ("chef"), whether it
points more at the owner's name than at the other person's (cosine to Qwen's embedding of each
name's first piece).

    python3 split_parts.py runs/v17a-split
"""
import json, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from cards import make_split_example
from exchange import Answerer, Asker, device, replies
from run import Receiver, is_correct
from translator import TokenTranslator

run = Path(sys.argv[1])
cfg = json.load(open(run / "config.json"))
receiver = Receiver(cfg["receiver"], getattr(torch, cfg["receiver_dtype"]), device)
answerer = Answerer(cfg["sender"], cfg["src_depth"], getattr(torch, cfg["sender_dtype"]), cfg["style"])
asker = Asker(receiver, cfg["ask_depth"])


def load(name):
    ck = torch.load(run / f"{name}.pt", map_location=device)
    t = TokenTranslator(**{k: v for k, v in ck["config"].items() if k != "kind"}).to(device)
    t.load_state_dict(ck["state"])
    return t.eval()


ask, reply = load("ask"), load("reply")


@torch.no_grad()
def parts(notes, questions):
    """For each text "Question: <notes> <question>": the query vectors of the notes and of the question."""
    texts = ["Question: " + (n + " " if n else "") + q for n, q in zip(notes, questions)]
    enc = receiver.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
    start = enc.pop("offset_mapping")[:, :, 0]
    real = enc["attention_mask"].bool()
    enc = enc.to(device)
    h = receiver.model.model(**enc, output_hidden_states=True).hidden_states[asker.layer].float()
    q, _ = ask(h, real.long().to(device))
    out = []
    for i, n in enumerate(notes):
        cut = len("Question: ") + len(n) if n else len("Question:")   # the question's first piece starts with its space
        nm = real[i] & (start[i] >= len("Question:")) & (start[i] < cut)
        qm = real[i] & (start[i] >= cut)
        ids = enc["input_ids"][i].cpu()
        out.append(dict(notes=q[i][nm.to(device)], question=q[i][qm.to(device)],
                        question_pieces=receiver.tok.convert_ids_to_tokens(ids[qm].tolist())))
    return out


rng = random.Random(10_000)   # the held-out questions
exs = [make_split_example(rng) for _ in range(300)]
conds = ["full", "question part only", "swapped notes, same question", "same notes, swapped question",
         "question read without notes"]
tally = {c: [0, 0, 0] for c in conds}   # original owner's value, other person's value, something else
cos_owner, cos_other = [], []
qemb = answerer.unit_emb
for i in range(0, len(exs), 16):
    b = exs[i:i + 16]
    orig = parts([e.notes for e in b], [e.question for e in b])
    swap = parts([e.other_notes for e in b], [e.question for e in b])
    bare = parts(["" for e in b], [e.question for e in b])
    queries = {
        "full": [torch.cat([o["notes"], o["question"]]) for o in orig],
        "question part only": [o["question"] for o in orig],
        "swapped notes, same question": [torch.cat([s["notes"], o["question"]]) for o, s in zip(orig, swap)],
        "same notes, swapped question": [torch.cat([o["notes"], s["question"]]) for o, s in zip(orig, swap)],
        "question read without notes": [x["question"] for x in bare],
    }
    with torch.no_grad():
        for c, qs in queries.items():
            for e, r in zip(b, replies(answerer, reply, [e.card for e in b], qs, cfg["reply_len"])):
                said = receiver.answer_from_message(r, e.question)
                k = 0 if is_correct(said, e.answer, e.question) else 1 if (
                    e.other_answer != e.answer and is_correct(said, e.other_answer, e.question)) else 2
                tally[c][k] += 1
    # the job word in the question: does its vector point at the owner's name?
    for e, o in zip(b, orig):
        owner = {job: name for name, job in re.findall(r"(\w+) is a (\w+)\.", e.notes)}
        job = next(j for j in owner if j in e.question.replace("'s", " ").split())
        other = next(n for n in owner.values() if n != owner[job])
        pos = next((j for j, piece in enumerate(o["question_pieces"]) if piece.lstrip("Ġ") == job), None)
        if pos is None:   # a job split into several pieces: skip
            continue
        v = F.normalize(o["question"][pos].float(), dim=-1)
        first = lambda name: answerer.ids(" " + name)[0]
        cos_owner.append((v @ qemb[first(owner[job])]).item())
        cos_other.append((v @ qemb[first(other)]).item())

print(f"{run.name}: the receiver's answers on 300 held-out questions")
print(f"{'':32s} {'original owner':>15s} {'other person':>13s} {'something else':>15s}")
for c in conds:
    a, o, x = tally[c]
    print(f"{c:32s} {a:15d} {o:13d} {x:15d}")
co, ct = torch.tensor(cos_owner), torch.tensor(cos_other)
print(f"\nquery vector at the question's job word: cosine to the owner's first name piece {co.mean():.3f}, "
      f"to the other person's {ct.mean():.3f}; higher for the owner in {(co > ct).float().mean():.1%} of questions")
