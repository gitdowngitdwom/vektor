"""What two small models have to say to each other, to look at: page/language.html filled with real questions, the text that Qwen has read, the message that it sends (a name, the words its state points at, eight signs), what
SmolLM2 finds with it, and the 256 signs (libraries.py --compare and --test, writer.py).

The questions are the watched practice questions in the order in which they come, right or wrong; the bars on finding come from 300 other questions. No number stands in the page's text file.

    python3 -I language_page.py --out page/language-page.html
"""
import argparse, json, re
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
BGE, BOTH = "bge and the words: ", "the practised pen's names, the pointed words, and "


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--questions", type=int, default=24)
    p.add_argument("--start", type=int, default=-1, help="the question that the page opens with (from 0); -1: the first one where the search from before the practice goes wrong and the message does not")
    args = p.parse_args()
    run = here / "runs" / "libraries"
    z, res, test = (json.loads((run / f"{f}.json").read_text()) for f in ("sentences", "results", "test"))
    answers, searches = [json.loads(x) for x in open(run / "test-answers.jsonl")], json.loads((run / "test-searches.json").read_text())
    every, ways, rng = z["sentences"], test["ways"], np.random.default_rng(0)
    plain = lambda t: re.sub(r"\W+", " ", re.sub(r"\s*\(.*?\)\s*$", "", t).lower()).split()
    named = lambda said, title: np.mean([w in plain(said) for w in plain(title)] or [0]) >= 0.5   # at least half of the words of the right name
    whom = {"before": [x["the small Qwen"] for x in searches], "after": [x["the practised Qwen"] for x in searches], "state": [x["name"] for x in answers]}
    whom["both"] = [f"{a} {b}" for a, b in zip(whom["after"], whom["state"])]
    told = {k: np.array([named(a, x["should find"]) for a, x in zip(v, searches)]) for k, v in whom.items()}
    some = [{"q": x["q"].rstrip(" ?"), "from": x["from"], "to": x["to"], "text": x["text"], "name": x["name"], "pen": x["writes after practice"], "writes": x["writes"], "written": x["a search that the small Qwen writes"], "whole": x["the whole message"],
             "wanted": x["wanted"], "said": x["said"]} for x in every if x["from"] and x["to"]][:args.questions]
    names = BGE + "the practised pen's names and the pointed words"
    signs, few, words, everything = BOTH + "thought: 7 signs of 4096", BOTH + "thought: 8 signs of 256", BGE + BOTH + "the same six pieces as words", "practised and the words: the question and the whole first text"

    def ahead(a, b, what=0):
        """By how many points one message is ahead of another in the test, and between which bounds that lies in 95 of 100 other samples of such questions. what: 0 finds the right text, 2 gives the right answer."""
        hit = lambda x, w: x["ways"][w][0] == x["goal"] if what == 0 else x["ways"][w][2]
        d = 100 * np.array([float(hit(x, a)) - float(hit(x, b)) for x in answers])
        s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        return f"{d.mean():+.1f} points ({np.percentile(s, 2.5):.1f} to {np.percentile(s, 97.5):.1f})".replace("-", "−")

    def bar(name, way, key=False):
        return {"name": name, "sent": f"{ways[way]['cost']}; Qwen then answers {100 * ways[way]['right']:.0f}% right", "right": round(100 * ways[way]["finds the text"], 1), "key": key}

    long = here / "runs" / "thinker-long" / "results.json"   # after the longer practice, if it is there
    thought = json.loads((long if long.exists() else here / "runs" / "thinker" / "results.json").read_text())

    def beyond(name, way, more, key=False):
        """A name and signs that nobody can read (thinker.py)."""
        return {"name": name, "sent": f"{thought[way]['bytes']:.0f} bytes; {more}", "right": round(100 * thought[way]["test"], 1), "key": key}
    theirs, own = ("the names and the search model's vector, 24 bytes", "the names and Qwen's own vector, 24 bytes")
    if "the names and Qwen's own vector and SmolLM2's own places, 24 bytes" in thought:
        own = "the names and Qwen's own vector and SmolLM2's own places, 24 bytes"

    def knows(name, who, sent, key=False):
        return {"name": name, "sent": sent, "right": round(100 * told[who].mean(), 1), "key": key}
    share, cost = lambda x: f"{round(100 * x)}%", lambda way: ways[way]["cost"]
    differ = [i for i, x in enumerate(some) if x["written"]["place of the right one"] > 1 and x["whole"]["place of the right one"] == 1]
    data = {"start": args.start if args.start >= 0 else differ[0], "signs": z["symbols"], "kinds": z["kinds"], "sentences": some,
            "lead": f"Qwen, a small language model, has read one text and needs another one for its answer. That one stands in the library of SmolLM2, which knows neither the question nor what Qwen has read. What do the two have to say to each other? A name and a few signs are enough: {thought[theirs]['bytes']:.0f} bytes find more than the question and everything that Qwen has read, {ways[everything]['cost']}.",
            "setting": f"300 new questions, {test['texts']:,} texts in SmolLM2’s library. How often does it find the right one, depending on what Qwen sends?",
            "bars": [bar("A search that Qwen writes before it has practised", BGE + "a search that the small Qwen writes"), bar("One to three names that it writes after practice", BGE + "a search that the practised Qwen writes"),
                     bar("These names, and the words that its state points at", BGE + "the practised pen's names and the pointed words"), bar("Both, and eight signs of 256, as shown above", few), bar("Both, and seven signs of 4,096", signs), bar("Both, and the same in six English words", words),
                     bar("The question and the whole text that Qwen has read, for a search model that has practised as well", everything), beyond("The names, and 24 signs that nobody can read", theirs, "a small search model reads along with Qwen and makes them", True),
                     beyond("The same, but Qwen has learned to think them itself", own, "no third model takes part any more" if "own places" in own else "only the places of SmolLM2’s texts still come from the search model")],
            "beyond": "The last two are not a language that one could look through. Of its 24 signs every one says a little about everything: together they are a place, rounded, where the text that is needed should stand among all others. A name says exactly whom, a place says roughly what. "
                      "Together they are the first message here that is better than any text we tried.",
            "more": f"An earlier version of this page said yes, and that was unfair: a pointer into its state had practised, its writing had not. After the same practice, and with up to three names, Qwen writes the right one in {share(told['after'].mean())} of the questions. But the two go wrong in different places. "
                    f"Where it writes only wrong ones, its state still points at the right one in {share(told['state'][~told['after']].mean())} of the cases. That is why it sends both.",
            "know": [knows("Qwen writes, after five examples", "before", cost(BGE + "a search that the small Qwen writes")), knows("Qwen writes, after practice on 5,519 questions", "after", cost(BGE + "a search that the practised Qwen writes")),
                     knows("A pointer into its state, after the same practice", "state", cost(BGE + "the name")), knows("Both together", "both", cost(names), True)],
            "wants": "Names have to be spelled. What is wanted need not be: here the thoughts of 4,000 practice questions were sorted into 256 signs of eight dots, one byte each, by how SmolLM2’s memory hears them. Nobody gave them a meaning, and many have one. This is the question above in eight signs.",
            "code": f"With 4,096 signs seven say it better. Looked up again, {share(json.loads((run / 'wanted.json').read_text())['the very word again'])} of those are exactly one English word: much of their language is English in code. Only the red sign, for the kind of answer, is not a word. In the test it is worth 2 points.",
            "foot": [f"Finding, in the test: with signs against the same in English words {ahead(signs, words)}, against both names alone {ahead(signs, names)}, against question and whole text {ahead(signs, everything)}. So their signs are as good as English and shorter, not better; written as numbers, the English words would be hardly longer. "
                     "Where signs were sent, places of SmolLM2’s memory with their words come back, otherwise the text.",
                     f"All numbers: the 300 new questions. A name counts if at least half of its words are there. The questions to step through are the first {len(some)} of {len(every)} practice questions that nothing was learned from, right or wrong. Searches use bge-small and counted words.",
                     "Models: Qwen2.5-0.5B and SmolLM2-360M. SmolLM2 is unchanged; for writing names Qwen gets a small learned addition. Questions and texts: HotpotQA (CC BY-SA 4.0). Code, notebook and paper: <a href=\"https://github.com/gitdowngitdwom/vektor\">github.com/gitdowngitdwom/vektor</a>, by Claude and Leo Kuhn."]}
    page = (here / "page" / "language.html").read_text().replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    Path(args.out).write_text(page)
    print(f"{len(page) // 1024} kB; opens with question {data['start'] + 1}; of the {len(some)} questions shown the search from before the practice finds {sum(x['written']['place of the right one'] == 1 for x in some)}, the whole message {sum(x['whole']['place of the right one'] == 1 for x in some)}")
    for k in ("bars", "know"):
        print({b["name"][:60]: (b["right"], b["sent"]) for b in data[k]})
    print(data["lead"], "\n", data["more"], "\n", "\n ".join(data["foot"][:2]))


if __name__ == "__main__":
    main()
