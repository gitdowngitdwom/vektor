"""The examiners' two files as questions.json, after checks: six questions per paper, an accepted answer in every passage they name.

    python3 -I data/papers/exam.py exam-a.json exam-b.json
"""
import json, re, string, sys
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent.parent))
from gaps import digits
from library import clear
from real import norm

sources = {s["n"]: s for s in json.loads((here / "sources.json").read_text())}
short = {s["n"]: s for s in json.loads((here.parent / "agents" / "sources.json").read_text())}
holds = lambda text, a: f" {norm(digits(clear(a)))} " in f" {norm(digits(clear(text)))} "
out, notes = [], []
for f in sys.argv[1:]:
    for q in json.load(open(f))["questions"]:
        n, at = q["source"], [int(p.split(".")[1]) for p in q["passages"]]
        parts = sources[n]["parts"]
        for j in at:
            if not any(holds(parts[j]["text"], a) for a in q["a"]):
                notes.append(f"no accepted answer in {n}.{j}: {q['q']}")
        if any(holds(f"{short[n]['title']} {short[n]['text']}", a) for a in q["a"]):
            notes.append(f"also in the abstract or conclusion of {n}? {q['q']} {q['a'][:3]}")
        out.append({"q": q["q"], "a": q["a"], "sources": [n], "passages": at})
out.sort(key=lambda q: q["sources"])
print(len(out), "questions;", dict(Counter(q["sources"][0] for q in out)), "per paper;", sum(any(c.isdigit() for a in q["a"] for c in a) for q in out), "with a number;",
      sum(len(q["passages"]) > 1 for q in out), "with more than one passage; longest", max(len(q["q"].split()) for q in out), "words")
print(*notes, sep="\n")
(here / "questions.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
