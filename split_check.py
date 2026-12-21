"""Split knowledge: can a model combine the receiver's notes with the sender's card, reading words?

The sender's card is as before (two people: city, color, lucky number). The receiver also holds
notes the sender does not have: each person's job ("Rutoka is a doctor. Draash is a pilot.").
The question names a job, not a person: "Where does the doctor live?". Answering needs both:
the notes say who the doctor is, the card says where that person lives.

This checks, with everything given as words and a worked example in front:
  Qwen, notes in the question:  Facts: <card>\\nQuestion: <notes> <question>\\nAnswer:
  Qwen, notes in the facts:     Facts: <card> <notes>\\nQuestion: <question>\\nAnswer:
  Qwen, name given:             Facts: <card>\\nQuestion: <question with the name>\\nAnswer:  (one hop)
  SmolLM2, everything:          the same as "notes in the facts"
  SmolLM2, name given

    python3 split_check.py
"""
import random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from cards import ATTRIBUTES, PREFIX, make_split_example
from run import is_correct, load_frozen, pick_device

DEMO_CARD = ("Pexo lives in Paris. Wulam's lucky number is 17. Pexo likes the color teal. Wulam lives in Milan. "
             "Pexo's lucky number is 42. Wulam likes the color gold.")
DEMO_NOTES = "Wulam is a judge. Pexo is a miner."
DEMO_QA = [("What is the miner's lucky number?", "42"), ("Where does the judge live?", "Milan"),
           ("Which color does the miner like?", "teal")]
device = pick_device()


def make_split(rng):
    """cards.make_split_example as a dict, plus the question naming the person ("named")."""
    e = make_split_example(rng)
    owner = {job: name for name, job in re.findall(r"(\w+) is a (\w+)\.", e.notes)}
    job = next(j for j in owner if j in e.question.replace("'s", " ").split())
    return dict(card=e.card, notes=e.notes, kind=e.kind, question=e.question, answer=e.answer,
                named=ATTRIBUTES[e.kind][1].format(n=owner[job]), other_answer=e.other_answer)


def prompts(ex, layout):
    demo_ex = dict(card=DEMO_CARD, notes=DEMO_NOTES)
    def one(e, q, a=None):
        if layout == "notes in question":
            body = PREFIX + e["card"] + "\nQuestion: " + e["notes"] + " " + q
        elif layout == "notes in facts":
            body = PREFIX + e["card"] + " " + e["notes"] + "\nQuestion: " + q
        else:  # name given
            body = PREFIX + e["card"] + "\nQuestion: " + q
        return body + "\nAnswer:" + (f" {a}\n" if a else "")
    if layout == "name given":
        demo = (PREFIX + DEMO_CARD + "\n" + "".join(f"Question: {q}\nAnswer: {a}\n" for q, a in
                [("What is Pexo's lucky number?", "42"), ("Where does Wulam live?", "Milan"), ("Which color does Pexo like?", "teal")]) + "\n")
        return demo + one(ex, ex["named"])
    demo = "".join(one(demo_ex, q, a) for q, a in DEMO_QA) + "\n"
    return demo + one(ex, ex["question"])


@torch.no_grad()
def greedy(tok, model, text, max_new=8):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0]


rng = random.Random(10_000)
exs = [make_split(rng) for _ in range(300)]
print("example:", exs[0]["card"], "|", exs[0]["notes"], "|", exs[0]["question"], "->", exs[0]["answer"], flush=True)
for name, layouts in (("Qwen/Qwen2.5-0.5B-Instruct", ["notes in question", "notes in facts", "name given"]),
                      ("HuggingFaceTB/SmolLM2-360M-Instruct", ["notes in facts", "name given"])):
    tok, model = load_frozen(name, torch.bfloat16, device)
    for layout in layouts:
        said = [greedy(tok, model, prompts(e, layout)) for e in exs]
        q = lambda e: e["named"] if layout == "name given" else e["question"]
        ok = [is_correct(s, e["answer"], q(e)) for e, s in zip(exs, said)]
        other = sum(not k and e["other_answer"] != e["answer"] and is_correct(s, e["other_answer"], q(e))
                    for e, s, k in zip(exs, said, ok))
        per = "  ".join(f"{k} {sum(o for e, o in zip(exs, ok) if e['kind'] == k)}/{sum(e['kind'] == k for e in exs)}" for k in ATTRIBUTES)
        print(f"{name.split('/')[1]:24s} {layout:18s}: {sum(ok)}/300 right, {other} the other person's value  ({per})", flush=True)
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
