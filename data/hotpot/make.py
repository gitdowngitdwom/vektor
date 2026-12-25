"""HotpotQA (distractor setting), made ready for two experiments. HotpotQA (https://hotpotqa.github.io) is by Yang et al., CC BY-SA 4.0. fetch_data.sh downloads the files. Needs pyarrow.

  dev-two.json                        for two.py: the dev set, each question with its two supporting paragraphs
  steps-train.json, steps-dev.json    for second.py: only questions that truly need two steps. The first text names the second one's subject, the question does not, and the answer stands
                                      in the second text alone. "The actor playing Father Gabriel Stokes was born when?" Each with the eight paragraphs that a word search found for it
                                      and that do not help

    python3 -I data/hotpot/make.py
"""
import json, re
from pathlib import Path

import pyarrow.parquet as pq

here = Path(__file__).resolve().parent
name = lambda title: re.sub(r"\s*\(.*?\)\s*$", "", title).lower()   # "Belle de Jour (film)" is belle de jour


def rows(file):
    for r in pq.read_table(here / file).to_pylist():
        gold = list(dict.fromkeys(r["supporting_facts"]["title"]))
        paras = dict(zip(r["context"]["title"], r["context"]["sentences"]))
        if len(gold) == 2 and all(t in paras for t in gold):
            yield r, gold, paras


out = []
for r, gold, paras in rows("validation.parquet"):
    need = {t: sorted({i for t2, i in zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]) if t2 == t}) for t in gold}
    out.append({"id": r["id"], "type": r["type"], "level": r["level"], "q": " ".join(r["question"].split()), "a": r["answer"].strip(),
                "titles": gold, "texts": [" ".join("".join(paras[t]).split()) for t in gold],
                "need": [[" ".join(paras[t][i].split()) for i in need[t] if i < len(paras[t])] for t in gold]})
(here / "dev-two.json").write_text(json.dumps(out))
print(len(out), "questions with two paragraphs")

for split, files in (("dev", ["validation.parquet"]), ("train", ["train/0.parquet", "train/1.parquet"])):
    out = []
    for r, gold, paras in (x for f in files if (here / f).exists() for x in rows(f)):
        texts, a = {t: " ".join("".join(s).split()) for t, s in paras.items()}, r["answer"].strip()
        has = [a in texts[t] for t in gold]
        if r["type"] != "bridge" or a.lower() in ("yes", "no") or sum(has) != 1:
            continue
        end, start = gold[has.index(True)], gold[has.index(False)]
        if name(end) in r["question"].lower() or name(end) not in texts[start].lower():
            continue
        others = [t for t in texts if t not in gold and texts[t]]
        out.append({"id": r["id"], "q": " ".join(r["question"].split()), "a": a, "start": start, "end": end, "others": others, "texts": {t: texts[t] for t in (start, end, *others)}})
    (here / f"steps-{split}.json").write_text(json.dumps(out))
    print(split, len(out), "questions that need two steps")
