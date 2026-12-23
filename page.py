"""The review as a web page: who read what, every answer with its source, the findings table and the scores.

Puts the finished runs of review.py (and point.py's sentences) for one folder of sources into page/template.html.

    python3 -I page.py --folder data/practice --memories runs/review-practice-sq5 --others runs/review-practice-whole,runs/review-practice --out page/practice.html
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
NAMES = {"S": "SmolLM2", "L": "LFM2", "Q": "Qwen"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", required=True)
    p.add_argument("--memories", required=True, help="the run whose memories the page shows (one memory per source)")
    p.add_argument("--others", default="", help="runs with the other routes; for each route the first run that has it counts")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    folder, run = Path(args.folder), Path(args.memories)
    load = lambda f: json.loads(Path(f).read_text())
    sources, questions, about = load(folder / "sources.json"), load(folder / "questions.json"), load(folder / "page.json")
    c, res, table = load(run / "config.json"), load(run / "results.json"), load(folder / "table.json")
    runs = [run] + [Path(r) for r in args.others.split(",") if r]
    route = {}   # route: (results, final answers by question)
    for r in runs:
        final = load(r / "final.json")
        for k in dict.fromkeys(f["route"] for f in final):
            route.setdefault(k, (load(r / "results.json"), {f["i"]: f for f in final if f["route"] == k}))
    who = {s["n"]: c["team"][i % len(c["team"])] for i, s in enumerate(sources)}
    strip = load(run / "strips.json")
    place = {a["i"]: a for a in load(run / "sentences.json")["answers"] if a["route"] == "memories"} if (run / "sentences.json").exists() else {}
    say = lambda f: {"said": f["said"], "right": f["right"], "n": f["n"]}
    cells = {(x["n"], x["column"]): x for x in load(run / "table.json") if x["route"] == "memories"} if (run / "table.json").exists() else {}
    mem, ms = route["memories"][1], res["milliseconds per passage, median"]
    readers = {k: NAMES[k] for k in dict.fromkeys(who.values())}
    right, named, n = sum(f["right"] for f in mem.values()), sum(f["named"] for f in mem.values()), len(questions)
    pct = lambda k: round(100 * route[k][0][k]["right"])
    thing, things = about.get("thing", "study"), about.get("things", "studies")

    def short(s):
        """page.json's label for the source; else surname and year: "Alves CR, ..." in Europe PMC, "Ahmed Almasoud, ..." in arXiv."""
        if about.get("labels"):
            return about["labels"][s["n"] - 1]
        first = s["authors"].split(",")[0].strip().rstrip(".")
        return f"{first.split()[-1] if s['journal'] == 'arXiv' else ' '.join(w for w in first.split() if not w.isupper() or len(w) > 3)} {s['year']}"
    second = lambda v: f"{v / 1000:.1f} seconds" if v >= 1000 else f"{v:.0f} milliseconds"
    note = next((r[0]["milliseconds per passage, median"]["writing a note"] for r in route.values() if r[0]["milliseconds per passage, median"].get("writing a note")), None)
    data = {
        "topic": about["topic"], "answer": about.get("answer", ""), "more": about.get("answer more", []), "by": about.get("answer by", ""), "search": about.get("search", ""), "thing": thing, "things": things, "labels": bool(about.get("labels")),
        "deck": f"{' and '.join(readers.values())}, {'two tiny language models' if len(readers) > 1 else 'a tiny language model'}, read ten {things}. Qwen, {'a third one' if len(readers) > 1 else 'another one'}, "
                f"answered from {'their memories' if len(readers) > 1 else 'its memory'} alone and never saw a word of the text. It got {right} of {n} questions right and named the right {thing} {named} times.",
        "readers": readers, "start": next(i for i in range(n) if mem[i]["right"] and mem[i]["named"] and place.get(i, {"holds an answer": True})["holds an answer"]),
        "sources": [{"n": s["n"], "title": s["title"], "authors": s["authors"].rstrip("."), "year": s["year"], "journal": s["journal"], "doi": s["doi"], "short": short(s), "license": s["license"].upper().replace("CC BY-SA", "CC BY-SA"), "who": who[s["n"]], "strip": strip[i]} for i, s in enumerate(sources)],
        "table": {"title": about["table title"], "text": about.get("table text", f"Qwen filled in every cell from the memory of one {thing}. Mistakes are crossed out, with the correct entry below."), "facts": about.get("facts"),
                  "columns": [x["name"] for x in table["columns"]],
                  "rows": [[{"said": (x := cells[(s["n"], col["name"])])["said"], "right": x["right"], "truth": None if table["gold"][i][j] is None else table["gold"][i][j][0]}
                            for j, col in enumerate(table["columns"])] for i, s in enumerate(sources)] if cells else []},
        "score_title": about.get("score title", "What gets lost on the way"),
        "score_text": f"The same {n} questions, answered by the same Qwen. Only what it had to go by was different.",
        "scores": [{"name": name, "v": pct(k), **({"who": "S" if len(readers) == 1 else ""} if k == "memories" else {})} for k, name in
                   (("texts", f"The text of the {things}"), ("memories", "The readers’ memories" if len(readers) > 1 else f"{next(iter(readers.values()))}’s memory"), ("notes", "Notes the readers wrote" if len(readers) > 1 else f"Notes {next(iter(readers.values()))} wrote"), ("nothing", "Nothing at all")) if k in route],
        "time_text": f"How long Qwen has to wait for one more {thing}, once its reader has read it.",
        "times": [{"name": a, "v": v, "show": second(v)} for a, v in (("Take over the memory", ms["handing over the memory"]), ("Read the text itself", ms["Qwen reads the text"]), ("Wait for a written note", note)) if v],
        "fair": about.get("exam", f"The questions and correct answers were written from the {things} before any model had answered.") + " " + about.get("fair", f"When Qwen reads the text instead, it gets {pct('texts')}% right, so memory still loses detail, numbers and technical terms most of all."),
        "care": about["care"],
        "questions": [{"q": q["q"], "a": q["a"][0], "sources": q["sources"], "memory": {**say(mem[i]), "at": place.get(i, {}).get("at"), "sentence": place.get(i, {}).get("sentence"), "of": place.get(i, {}).get("of")}, "text": say(route["texts"][1][i])} for i, q in enumerate(questions)]}
    html = (Path(__file__).resolve().parent / "page" / "template.html").read_text()
    if about.get("search"):
        html = re.sub(r'(<meta name="claude:search" content=")[^"]*', lambda m: m[1] + about["search"].replace("&", "&amp;").replace('"', "&quot;"), html)
        html = html.replace("<title>Silent research team</title>", f"<title>{about['topic']}</title>")
    assert html.count("/*DATA*/null") == 1
    Path(args.out).write_text(html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")))
    print(args.out, len(html), "characters of template,", len(json.dumps(data)), "of data")


if __name__ == "__main__":
    main()
