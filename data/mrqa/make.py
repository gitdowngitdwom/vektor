"""BioASQ's questions as MRQA's shared task gave them out (its test set for new fields): asked by biomedical experts, each with abstracts from PubMed in which the answer stands word for word. turns.py --medicine
makes one library of all these abstracts; nothing of ours ever practised on them. BioASQ (http://bioasq.org) is by Tsatsaronis et al., CC BY 2.5; MRQA by Fisch et al. (2019). The file is
plain_text/test-00000-of-00001.parquet of https://huggingface.co/datasets/mrqa-workshop/mrqa, saved here as test.parquet. Needs pyarrow.

  bioasq.json    {"texts": [passages], "questions": [{"q", "a": [accepted answers], "texts": [passages of the abstracts named for this question that hold one of them]}]}

An abstract longer than LONG letters is cut between sentences, into parts of about the same length.

    python3 -I data/mrqa/make.py
"""
import json, math, re
from pathlib import Path

import pyarrow.parquet as pq

LONG = 1200
here = Path(__file__).resolve().parent


def parts(text):
    """An abstract as passages of whole sentences."""
    lines = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", text)
    many = math.ceil(len(text) / LONG)
    out, now = [], ""
    for line in lines:
        if now and len(out) < many - 1 and len(now) + len(line) / 2 > len(text) / many:
            out.append(now)
            now = ""
        now = f"{now} {line}".strip()
    return out + [now]


asked, cut = {}, {}
for r in pq.read_table(here / "test.parquet", columns=["subset", "context", "question", "answers"]).to_pylist():
    if r["subset"] == "BioASQ":
        text, q = " ".join(r["context"].split()), " ".join(r["question"].split())
        cut.setdefault(text, parts(text))
        e = asked.setdefault(q, {"a": [], "in": []})
        e["a"] += [" ".join(a.split()) for a in r["answers"]]
        e["in"].append(text)
texts = list(dict.fromkeys(t for some in cut.values() for t in some))
where, questions, lost = {t: i for i, t in enumerate(texts)}, [], 0
for q, e in asked.items():
    gold = list(dict.fromkeys(e["a"]))
    good = [where[t] for text in dict.fromkeys(e["in"]) for t in cut[text] if any(a.lower() in t.lower() for a in gold)]
    lost += not good
    if good:
        questions.append({"q": q, "a": gold, "texts": sorted(set(good))})
json.dump({"texts": texts, "questions": questions}, open(here / "bioasq.json", "w"), ensure_ascii=False)
n = sorted(len(t) for t in texts)
print(f"{len(cut)} abstracts in {len(texts)} passages of {n[len(n) // 2]} letters (longest {n[-1]}); {len(questions)} questions, {lost} left out; a question has {sum(len(q['texts']) for q in questions) / len(questions):.1f} right passages")
