"""Reviews of ten papers with experts' questions, for review.py: COVID-QA's papers (fetch_data.sh), ten at a time.

From every paper the passage with the most questions; ten papers of one field per review, so every question is asked among ten
passages. Two sets: "dev" from the 60 papers that also choose the maps (gaps.covid("dev")), "test" from the others, for the end.

    python3 -I data/covid/make.py
"""
import json, random, sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from gaps import covid

for kind in ("dev", "test"):
    papers = {}
    for e in covid(kind):
        papers.setdefault(e["title"], []).append(e)
    mine = sorted(papers)
    random.Random(6).shuffle(mine)
    best = [max(papers[t], key=lambda e: (len(e["qs"]), len(e["text"]))) for t in mine]
    best = best[:len(best) // 10 * 10]
    sources, questions = [], []
    for i, e in enumerate(best):
        n, group = i + 1, [i // 10 * 10 + k + 1 for k in range(10)]
        title, _, text = e["text"].partition(": ")
        sources.append({"n": n, "title": title, "text": text, "id": e["id"]})
        questions += [{"q": q, "a": a, "sources": [n], "among": group} for _, q, a in e["qs"]]
    folder = here / kind
    folder.mkdir(exist_ok=True)
    (folder / "sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False))
    (folder / "questions.json").write_text(json.dumps(questions, indent=1, ensure_ascii=False))
    print(kind, len(sources), "papers in", len(sources) // 10, "reviews,", len(questions), "questions")
