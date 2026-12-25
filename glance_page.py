"""What the reader asks to see, to look at: page/glance.html filled with the first paragraphs of the test, the places Qwen asked for, and its answers (glance.py).

Which ways of talking the page shows, from which runs, and what it says about them stands in page/glance.json.

    python3 -I glance_page.py --out page/glance-page.html
"""
import argparse, json, random, re, sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from real import load, pieces, spread


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--texts", type=int, default=12)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
    about = json.loads((here / "page" / "glance.json").read_text())   # what the page says
    result = lambda run, way: json.loads((here / "runs" / run / "results.json").read_text())[way]
    answers = lambda run, way: {r["id"]: r for r in map(json.loads, open(here / "runs" / run / "answers.jsonl")) if r["way"] == way}
    ways = [{**w, "said": answers(w["run"], w["way"]), "asked": answers(w["run"], w.get("places", w["way"])), "before": answers(*w["first"]) if "first" in w else {}} for w in about["ways"]]
    texts = []
    for e in spread(load("dev", 3, 1000), 96, 5, random.Random(6))[:args.texts]:
        covers = pieces(tok, e["text"])[1]
        words, qs = [(w.start() + 1, w.end() + 1, w[0]) for w in re.finditer(r"\S+", e["text"])], []   # + 1: the pieces count from a space before the text
        for i, q, gold in e["qs"]:
            x = {"q": q, "gold": gold[0]}
            for w in ways:
                r, at = w["said"][i], w["asked"][i]   # where the run did not write down the places, another way with the same request did
                assert at["of"] == len(covers), "other pieces than in the run"
                spans = [covers[j] for j in at["asked for"]]
                x[w["key"]] = {"at": [n for n, (a, b, _) in enumerate(words) if any(s < b and t > a for s, t in spans)], "said": [r["said"], r["right"]],
                               **({"first": [w["before"][i]["said"], w["before"][i]["right"]]} if w["before"] else {})}
            qs.append(x)
        texts.append({"title": e["title"].replace("_", " "), "words": [w for *_, w in words], "qs": qs})

    def bar(row):
        """A row's number comes from its run, never from the page's text file."""
        got = result(row["run"], row["way"]) if "run" in row else {"right": row["right"] / 100}
        return {"name": row["name"], "tracks": row.get("tracks", "").format(round(got.get("tracks per piece", 0))), "right": round(100 * got["right"], 1), "key": row.get("key", False)}
    tell = [{"key": w["key"], "name": w["name"], "how": w["how"].format(round(result(w["run"], w["way"])["tracks per piece"])), "then": w["then"]} for w in about["ways"]]
    # questions that take two thoughts (second.py): the first ones of the test, with what came back each time
    asked = [json.loads(l) for l in open(here / "runs" / about["second"]["run"] / "answers.jsonl")]
    asked = [r for r in asked if r["way"] == about["second"]["way"]][:args.texts]
    pool = {e["id"]: e["texts"] for e in json.loads((here / "data" / "hotpot" / "steps-dev.json").read_text())}
    everywhere = {name: t for texts_ in pool.values() for name, t in texts_.items()}

    def shown(name, at):
        text = everywhere[name]
        spans = [pieces(tok, text)[1][j] for j in at]
        words = [(w.start() + 1, w.end() + 1, w[0]) for w in re.finditer(r"\S+", text)]
        return {"title": name, "words": [w for *_, w in words], "at": [n for n, (a, b, _) in enumerate(words) if any(s < b and t > a for s, t in spans)]}
    two = [{"q": r["q"], "gold": r["a"], "said": r["said"], "right": r["right"], "first": shown(r["first text"], r["first places"]), "second": shown(r["text"], r["places"])} for r in asked]
    def finds(r):
        z = json.loads((here / "runs" / r["run"] / "results.json").read_text())
        return {"name": r["name"], "tracks": "", "right": round(100 * z.get("finds", z)[r["way"]][about["find_what"]], 1), "key": r.get("key", False)}
    data = {**about, "ways": tell, "texts": texts, "main": [bar(r) for r in about["main"]], "why": [bar(r) for r in about["why"]], "two": two, "find": [finds(r) for r in about["find"]]}
    page = (here / "page" / "glance.html").read_text().replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    Path(args.out).write_text(page)
    for w in tell:
        print(f"{w['name']}: right {100 * np.mean([x[w['key']]['said'][1] for t in texts for x in t['qs']]):.0f}% of the {sum(len(t['qs']) for t in texts)} questions about these {len(texts)} paragraphs")
    print(f"two thoughts: {sum(x['right'] for x in two)} of the {len(two)} shown are right; {[(x['q'][:50], x['said'][:24], x['right']) for x in two]}")
    print(f"{len(page) // 1024} kB")
    for n, t in enumerate(texts):
        print(n, t["title"], [(k, *(int(x[w["key"]]["said"][1]) for w in tell)) for k, x in enumerate(t["qs"])])


if __name__ == "__main__":
    main()
