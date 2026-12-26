"""What a small model knows and does not say, to look at: page/language.html filled with real questions, the text that Qwen has read with the words its state points at, the search that it writes when asked, what either finds,
and the 256 signs for what is wanted (libraries.py --compare).

The questions are the watched practice questions in the order in which they come, right or wrong; no number stands in the page's text file.

    python3 -I language_page.py --out page/language-page.html
"""
import argparse, json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--questions", type=int, default=24)
    p.add_argument("--start", type=int, default=-1, help="the question that the page opens with (from 0); -1: the first one where the written search goes wrong and the pointed words do not")
    args = p.parse_args()
    run = here / "runs" / "libraries"
    z, res, ranks = (json.loads((run / f"{f}.json").read_text()) for f in ("sentences", "results", "ranks"))
    every, told = z["sentences"], res["who names the right thing"]
    written, pointed = "a search that the small Qwen writes", "the name"
    some = [{"q": x["q"].rstrip(" ?"), "from": x["from"], "to": x["to"], "text": x["text"], "name": x["name"], "writes": x["writes"], "written": x[written], "pointed": x[pointed], "wanted": x["wanted"], "said": x["said"]}
            for x in every if x["from"] and x["to"]][:args.questions]
    rng = np.random.default_rng(0)

    def ahead(a, b):
        """By how many points one message is ahead of another, and between which bounds that lies in 95 of 100 other samples of such questions."""
        d = 100 * ((np.array(ranks[a]) == 1).astype(float) - (np.array(ranks[b]) == 1))
        x = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        return f"{d.mean():.1f} points ({np.percentile(x, 2.5):.1f} to {np.percentile(x, 97.5):.1f})".replace("-", "−")
    bge = "bge and the words: "

    def bar(name, way, key=False):
        return {"name": name, "sent": res[way]["cost"], "right": round(100 * res[way]["first"], 1), "key": key}
    share = lambda x: f"{round(100 * x)}%"
    differ = [i for i, x in enumerate(some) if x["written"]["place of the right one"] > 1 and x["pointed"]["place of the right one"] == 1]
    data = {"start": args.start if args.start >= 0 else differ[0], "signs": z["symbols"], "kinds": z["kinds"], "sentences": some,
            "lead": f"Qwen, a small language model, has read one text and needs another one for its answer. What should it look for next? When it writes that down, it names the right thing in {share(told['the small Qwen']['at least half of it'])} of the cases, "
                    f"a Qwen three times its size in {share(told['a Qwen three times its size']['at least half of it'])}. But its inner state knows better: a straight pointer in it hits the right name in {share(told['the pointer']['at least half of it'])}.",
            "setting": f"The next text stands in the library of another model, SmolLM2, which knows neither the question nor what Qwen has read. So everything has to be said. How often does it find the right one among 6,825 texts?",
            "bars": [bar("Qwen writes a search", bge + written), bar("A Qwen three times its size writes it", bge + "a search that a Qwen three times its size writes"), bar("The words that Qwen’s state points at", bge + pointed, True),
                     bar("The question, and the whole text that Qwen has read", bge + "the question and the whole first text"), bar("The question, and the search that Qwen writes", bge + "the question and a search that the small Qwen writes"),
                     bar("The question, and the words that its state points at", bge + "the question and the name", True), bar("The question and the whole text, for a search model that has practised on 5,800 such questions", "practised and the words: the question and the whole first text")],
            "wants": f"Names have to be spelled. What is wanted need not be: here the thoughts of 4,000 practice questions were sorted into 256 signs of eight dots, one byte each, by how SmolLM2’s memory hears them. Nobody gave them a meaning, and many have one. "
                     f"This is the question above in eight signs. As a language they are not better than English yet: the name and the same six pieces as English words find {share(res[bge + 'the name and the same six pieces as words']['first'])}, the name and eight signs {share(res['the name and 8 symbols']['first'])}.",
            "foot": [f"{len(every)} practice questions that nothing was learned from. A message names the right thing if it holds at least half of the words of the right name. The pointer is the more generous one: it says {res[bge + pointed]['cost']} on average, often two or three candidates, the written search {res[bge + written]['cost']}. Question and pointed words are ahead of question and written search by {ahead(bge + 'the question and the name', bge + 'the question and a search that the small Qwen writes')}. "
                     "Searches use bge-small and counted words.",
                     "Models: Qwen2.5-0.5B and SmolLM2-360M, both unchanged. Questions and texts: HotpotQA (CC BY-SA 4.0). Code, notebook and paper: <a href=\"https://github.com/gitdowngitdwom/vektor\">github.com/gitdowngitdwom/vektor</a>, by Claude and Leo Kuhn."]}
    page = (here / "page" / "language.html").read_text().replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    Path(args.out).write_text(page)
    print(f"{len(page) // 1024} kB; of the {len(some)} questions shown the written search finds {sum(x['written']['place of the right one'] == 1 for x in some)}, the pointed words {sum(x['pointed']['place of the right one'] == 1 for x in some)}")
    print({b["name"][:46]: (b["right"], b["sent"]) for b in data["bars"]})
    print(data["lead"], "\n", data["foot"][0])


if __name__ == "__main__":
    main()
