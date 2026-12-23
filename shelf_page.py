"""The shelf of ten full papers as a web page: pick a question, see which memories explain it, and what Qwen answers from them.

Puts finished runs of library.py on data/papers into page/shelf.html. The words come from data/papers/page.json.

    python3 -I shelf_page.py --runs small=runs/library-papers-small+runs/library-papers-small-more,big=runs/library-papers-big+runs/library-papers-big-more --graded data/papers/by-meaning.json --out page/papers.html
"""
import argparse, json, re
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
NAMES = {"small": "Small Qwen", "big": "Bigger Qwen"}
WAYS = (("memories", "SmolLM2’s memories alone"), ("texts", "Qwen goes through all the texts"), ("Qwen3/30: texts", "A search model picks 30, Qwen goes through their texts"), ("BM25", "Word search picks 3, Qwen reads them"),
        ("Qwen3", "A search model picks 3, Qwen reads them"))
cut = lambda s: re.split(r"\s*(?:Message|Question|Answer):", s)[0].strip() or s.strip()   # the reader sometimes goes on with the next example


def lit(v):
    """How brightly each memory lights up for a question: 0 at the middle of the shelf, 9 at the best one."""
    m = np.median(v)
    return "".join(str(int(round(9 * max(0.0, min(1.0, (x - m) / (v.max() - m)))))) for x in v)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="small=folder,big=folder")
    p.add_argument("--graded", required=True, help="{question: {answer in small letters: right, wrong or unsure}}")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    runs = {k: [Path(f) for f in v.split("+")] for k, v in (x.split("=") for x in args.runs.split(","))}
    load = lambda f: json.loads(Path(f).read_text())
    sources, questions, about = load(here / "data/papers/sources.json"), load(here / "data/papers/questions.json"), load(here / "data/papers/page.json")
    labels, papers, first = load(here / "data/agents/page.json")["labels"], [], 0
    for s, label in zip(sources, labels):
        names = list(dict.fromkeys(x["section"].rstrip(".") for x in s["parts"]))
        papers.append({"n": s["n"], "short": label, "title": s["title"], "authors": s["authors"], "url": s["url"], "license": s["license"], "first": first, "sections": names, "of": [names.index(x["section"].rstrip(".")) for x in s["parts"]]})
        first += len(s["parts"])
    start = {x["n"]: x["first"] for x in papers}
    data = {"papers": papers, "readers": [{"key": k, "name": NAMES[k]} for k in runs], "questions": [], "scores": {}, "start": about.get("start", 0), **{k: about[k] for k in ("deck", "found_title", "found_text", "note", "exam", "care")}}
    got = {}
    graded = load(args.graded)
    for k, folders in runs.items():
        rows = {}
        for f in reversed(folders):   # the first run counts where two have the same way
            for line in open(f / "answers.jsonl"):
                r = json.loads(line)
                rows[(r["way"], r["i"])] = {**r, "said": cut(r["said"]), "right": graded[str(r["i"])].get(cut(r["said"]).lower()) == "right"}
        got[k] = rows, np.load(folders[0] / "scores.npz")["memories"]
        pct = lambda way, what: round(100 * np.mean([rows[(way, i)][what] for i in range(len(questions))]))
        data["scores"][k] = {a: [{"name": n, "v": pct(w, b), "memory": w == "memories"} for w, n in WAYS] for a, b in (("find", "passage"), ("right", "right"))}
        print(k, {w: (pct(w, "right"), pct(w, "passage")) for w in dict.fromkeys(w for w, _ in rows) if w.split(":")[0] != "given"}, {w: pct(w, "right") for w in dict.fromkeys(w for w, _ in rows) if w.startswith("given")})
    for i, q in enumerate(questions):
        n = q["sources"][0]
        by = {k: {"said": (m := rows[("memories", i)])["said"], "right": m["right"], "at": m["part"], "lit": lit(asked[i]), "text": (t := rows[("texts", i)])["said"], "text_right": t["right"]} for k, (rows, asked) in got.items()}
        data["questions"].append({"q": q["q"], "a": q["a"][0], "n": n, "gold": [start[n] + j for j in q["passages"]], "by": by})
    html = (here / "page" / "shelf.html").read_text()
    assert html.count("/*DATA*/null") == 1
    Path(args.out).write_text(html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")))
    print(args.out, len(html), "characters of template,", len(json.dumps(data)), "of data")


if __name__ == "__main__":
    main()
