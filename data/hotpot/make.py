"""HotpotQA's dev set (distractor setting), cut down to each question's two supporting paragraphs: dev-two.json for two.py.

HotpotQA (https://hotpotqa.github.io) is by Yang et al., CC BY-SA 4.0. fetch_data.sh downloads validation.parquet. Needs pyarrow.

    python3 -I data/hotpot/make.py
"""
import json
from pathlib import Path

import pyarrow.parquet as pq

here, out = Path(__file__).resolve().parent, []
for r in pq.read_table(here / "validation.parquet").to_pylist():
    gold = list(dict.fromkeys(r["supporting_facts"]["title"]))
    paras = dict(zip(r["context"]["title"], r["context"]["sentences"]))
    if len(gold) != 2 or any(t not in paras for t in gold):
        continue
    need = {t: sorted({i for t2, i in zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]) if t2 == t}) for t in gold}
    out.append({"id": r["id"], "type": r["type"], "level": r["level"], "q": " ".join(r["question"].split()), "a": r["answer"].strip(),
                "titles": gold, "texts": [" ".join("".join(paras[t]).split()) for t in gold],
                "need": [[" ".join(paras[t][i].split()) for i in need[t] if i < len(paras[t])] for t in gold]})
(here / "dev-two.json").write_text(json.dumps(out))
print(len(out), "questions")
