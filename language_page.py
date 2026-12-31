"""What two small models have to say to each other, to look at: page/language.html filled with real questions, the text that Qwen has read, the message that it sends (a name, the words its state points at, eight signs), what
SmolLM2 finds with it, and the 256 signs (libraries.py --compare and --test, writer.py). And what it answers itself when it feels sixteen signs (reply.py --test and --compare).

The questions are the watched practice questions in the order in which they come, right or wrong; the bars on finding come from 300 other questions. No number stands in the page's text file.

    python3 -I language_page.py --out page/language-page.html
"""
import argparse, json, re
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
TALK, ALONE, AIR, SPEAK, HEAR = "together-more", "together-more-name", "chord-2", "newcomer-2", "listener-2"   # the runs with the signs that both have practised (together.py)
BGE, BOTH = "bge and the words: ", "the practised pen's names, the pointed words, and "
WIDER = "elsewhere-three"   # other kinds of questions after the wider practice
TALKS, CLOCK, SOLO = "converse-3", "pace-one-look", "solo"   # the conversations about a folder, the stopwatch, and Qwen alone after practice on whole folders
SURE, SURE_CLOCK = {"a sentence": "threads-plan", "words": "threads-words", "names and signs": "threads-signs"}, "pace-sure"   # whole plans in which SmolLM2 takes the answer that it is surest of (threads.py), and the stopwatch for them
SHOWN = "threads-nods-show"   # a finger and a nod, step by step (threads.py --nods --show)
ENGLISH, POINTS, BOTH_ = "a sentence", "words", "names and signs"   # (with --with-words all the pointed words stand beside the signs)


def join():
    """Who can speak with these signs, and who understands them (newcomer.py, listener.py, reply.py): right answers with the right text at hand."""
    new, big, own = json.loads((here / "runs" / SPEAK / "results.json").read_text()), json.loads((here / "runs" / HEAR / "R.json").read_text()), {**json.loads((here / "runs" / TALK / "results.json").read_text()), "the name": json.loads((here / "runs" / ALONE / "results.json").read_text())["the name"]}
    theirs = {k: next((round(100 * v["right"]) for n, v in big.items() if n.endswith(k) and isinstance(v, dict)), None) for k in ("LFM2-350M", "Qwen2.5-1.5B-Instruct")}
    given = lambda way: round(100 * own[way]["right answers with the right text"])
    rows = [("The name alone", given("the name"), round(100 * big["told the name"]["right"]), False), ("Qwen’s signs", round(100 * new["Qwen"]["right"]), round(100 * big["told the name, and Qwen's sixteen signs"]["right"]), False),
            ("LFM2’s signs", round(100 * new["L, 2000 questions"]["right"]), theirs["LFM2-350M"], True), ("The bigger Qwen’s signs", round(100 * new["R, 2000 questions"]["right"]), theirs["Qwen2.5-1.5B-Instruct"], False),
            ("The question in English", given("the name and the question"), round(100 * big["told the name and the question"]["right"]), False)]
    return {"others": f"LFM2 comes from another family and has never met the two. It read 2,000 example questions and saw which signs Qwen sends for them. A straight map from its own state to these signs is all that it learned, in a few minutes. SmolLM2 does not notice who is speaking. After 100 examples it is {100 * new['L, 100 questions']['right']:.0f}% already.",
            "join": [{"name": n, "one": a, "two": b, "key": k} for n, a, b, k in rows],
            "met": f"A Qwen three times as big learned to listen in the same way, without any practice. LFM2 asks, the bigger Qwen answers: two models that have never met, in signs that were made for neither of them. A search model cannot learn to speak like that ({100 * new['B, 2000 questions']['right']:.0f}%): it knows what a question is about, not what is to be done with it."}


def ways():
    """What came out of the 600 conversations about a folder, for every way of asking, turn by turn and with the whole plan at once (converse.py), and how long one takes (pace.py)."""
    run, load = here / "runs" / TALKS, lambda k: json.loads(next(f for f in (here / "runs" / r / f"results{k}.json" for r in (TALKS, "converse-4")) if f.exists()).read_text())["test"]["conversations"]
    plain, words = "-folder-speaks", "-folder-speaks-with-words"
    turns, once = {**load(plain), BOTH_: load(words)[BOTH_]}, {**load(f"-at-once{plain}"), BOTH_: load(f"-at-once{words}")[BOTH_]}
    clock = json.loads((here / "runs" / CLOCK / "results.json").read_text())["ways"]

    def bar(name, way, plan, key=False):
        r = (once if plan else turns)[way]
        return {"name": name, "sent": f"{clock[f'{way}, read anew' + ', a plan' * plan]['seconds']:.2f} seconds, {r['bytes there']:.0f} + {r['bytes back']:.0f} bytes", "right": round(100 * r["right"], 1), "key": key}
    return turns, once, clock, bar, run


def conversations():
    """Questions of two to four steps, and a folder of some 20 texts, turn by turn (converse.py, pace.py, goes_wrong.py)."""
    turns, _, _, bar, _ = ways()
    wrong = json.loads((here / "runs/goes-wrong-3/results-test.json").read_text())
    finds = lambda k: f"{100 * wrong['finds'][k]['the right passage first']:.0f}%"
    return {"talk": "Some questions take several steps: “What instrument is played by the person from The Blackout All-Stars?” Qwen has the question, SmolLM2 a folder of some 20 texts. In every step Qwen says what it needs next, SmolLM2 finds a text and answers in a few words, until Qwen believes that it knows. "
                    "600 new questions of two to four steps. This often the last answer is right:",
            "talks": [bar("Qwen only points at words", POINTS, False), bar("Words and signs", BOTH_, False, True), bar("Qwen writes a sentence in English in every step", ENGLISH, False)],
            "asks": "Signs come close to English, which has to be written, one piece after the other. And most of what goes wrong has nothing to do with how it is said: Qwen often asks for the wrong thing. "
                    f"If it asked the right question, SmolLM2 would find the right text at once in {finds('the sentence that was due')} of the steps instead of {finds('the sentence, its own')}."}


def pays():
    """Is it worth talking at all? Qwen alone after practice of its own (solo.py), about a folder that it can take in, and among more texts than it can read (threads.py --library)."""
    load = lambda f: json.loads((here / "runs" / f).read_text())
    alone, took, first, clock = load(f"{SOLO}/results.json"), load(f"{SOLO}/pace.json"), load("converse/results-reads.json")["Qwen reads the whole folder"], load(f"{SURE_CLOCK}/results.json")["ways"]
    ours = lambda w, more="": load(f"threads-library-{w.replace(' ', '-')}/results.json" if more else f"{SURE[w]}/results.json")["test"][f"{w}, a plan"]["1 threads"]["right"]
    time = lambda w: "{:.2f} seconds, {:.2f} when the folder is known already".format(*(clock[f"{w}, {k}, a plan, the surest answer"]["seconds"] for k in ("read anew", "still in mind")))
    row = lambda name, right, sent, key=False: {"name": name, "sent": sent, "right": round(100 * right, 1), "key": key}
    self_ = lambda run: load(f"{run}/results.json")["test"][f"{BOTH_}, a plan"]["1 threads"]["right"]   # (one Qwen that does everything by itself: alone.py)
    self_time = lambda run: load(f"{run}/results.json")["ways"][f"{BOTH_}, read anew, a plan, the surest answer"]["seconds"]
    lib, far, f = load(f"{SOLO}/results-library.json"), {}, here / "runs/pace-library/results.json"
    both = lambda run, w: 100 * load(f"{run}/results.json")["test"][f"{w}, a plan"]["1 threads"]["right"]
    if f.exists() and (here / "runs" / SOLO / "pace-library.json").exists():
        far = {**{w: f"{v['seconds']:.2f} seconds" for w in SURE for v in [json.loads(f.read_text())["ways"][f"{w}, read anew, a plan, the surest answer"]]}, "alone": f"{load(f'{SOLO}/pace-library.json')['seconds']:.2f} seconds"}
    return {"worth": f"Would one model do better alone? Qwen by itself, with the whole folder in front of it, gets {100 * first['right']:.0f}% right as it was downloaded. But that is no fair rival, the two have practised for days. So Qwen practised, too: five hours, 6,000 such folders.",
            "single": [row("Qwen alone, after its practice", alone["right"], "{:.2f} seconds, {:.2f} when the folder is known already".format(took["seconds"], took["seconds, still in mind"])), row("The two, words and signs", ours(BOTH_), time(BOTH_), True)],
            "shelf": f"For a folder that one model can take in, talking hardly pays, and when many questions go to the same folder, Qwen alone is faster. Now the same questions with all 21,100 texts. The two search again at every step. Qwen alone gets the 20 best that the same search finds with the whole question; in {100 * (1 - lib['all that is needed is among them']):.0f}% of the questions something that it needs is missing there:",
            "far": [row("Qwen alone, after its practice", lib["right"], far.get("alone", "the 20 best texts")), row("Only the words", ours(POINTS, 1), far.get(POINTS, "three texts for every step")), row("The plan in English", ours(ENGLISH, 1), far.get(ENGLISH, "three texts for every step")), row("Words and signs", ours(BOTH_, 1), far.get(BOTH_, "three texts for every step"), True)],
            "takes": "So with more than one can read the two are right twice as often. But is it the second model that helps, or searching again at every step? One Qwen learned to do all of it by itself: it plans, searches, reads three texts for every step, always with the whole question in front of it, and answers.",
            "lone": [row(f"{where}: {who}", right, sent, key) for where, who, right, sent, key in (
                ("Some 20 texts", "one Qwen, all by itself", self_("threads-alone-names-and-signs"), "{:.2f} seconds".format(self_time("pace-sure-alone")), False), ("Some 20 texts", "the two, words and signs", ours(BOTH_), "{:.2f} seconds".format(clock[f"{BOTH_}, read anew, a plan, the surest answer"]["seconds"]), True),
                ("All 21,100 texts", "one Qwen, all by itself", self_("threads-alone-library-names-and-signs"), "{:.2f} seconds".format(self_time("pace-library-alone")), False), ("All 21,100 texts", "the two, words and signs", ours(BOTH_, 1), far.get(BOTH_, ""), True))],
            "then": "One does at least as well as two, in the same time. So where one model may read everything itself, it does not take a second one of its size. Two are for the other cases: when the texts belong to somebody else, or when the one who asks is so big that reading is expensive. "
                    "And there is something that SmolLM2 was never told: the question itself. “Who does the performer of Don’t Be Cruel play in The Wire?” Both find Bobby Brown and read the same text about the series. SmolLM2, which has only heard words and signs, says “Wallace”. Qwen, with the question in front of it, says “Western District uniformed officer”. "
                    "So now it gets the question, too, once, in the beginning. That is also the toughest test for the signs: when both know the task, are the words not enough? Here are the 600 questions that people wrote:",
            "bothknow": [row(name, load(f"{run}/results.json")["test"][f"{w}, a plan"]["1 threads"]["right"], sent, key) for name, run, w, sent, key in (
                ("Only the words", "threads-other-words", POINTS, "SmolLM2 does not know the question", False), ("Only the words", "threads-knows-other-words", POINTS, "it knows the question", False),
                ("Words and signs", "threads-other-names-and-signs", BOTH_, "SmolLM2 does not know the question", False), ("Words and signs", "threads-knows-other-names-and-signs", BOTH_, "it knows the question", False),
                ("Only the words", "threads-knows-other-last-words", POINTS, "it knows the question, and hears it again at the last step", False),
                ("Words and signs", "threads-knows-other-last-names-and-signs", BOTH_, "it knows the question, and hears it again at the last step", True),
                ("One Qwen, all by itself", "threads-alone-other-names-and-signs", BOTH_, "it reads, too", False))],
            "still": f"They are not: with signs {both('threads-knows-other-names-and-signs', BOTH_) - both('threads-knows-other-words', POINTS):.0f} points more end right, and {(both('threads-knows-other-names-and-signs', BOTH_) - both('threads-knows-other-words', POINTS) + both('threads-knows-names-and-signs', BOTH_) - both('threads-knows-words', POINTS)) / 2:.0f} over both kinds of questions together. "
                     f"Then we looked for something simpler that does the same. SmolLM2 was told at which step of the plan it is, and practised with that: it changes nothing. To say the question itself once more when the last step has come does help on these questions, even as much as the signs. "
                     f"On the others it rather does harm ({both('threads-knows-last-words', POINTS):.0f} instead of {both('threads-knows-words', POINTS):.0f}%). And with both, the question at the end and the signs before it, the two do best. (For a day this page said that the signs are of no use to somebody who knows the question. That was too hasty.)"}


def plans(many):
    """The whole plan from one look, and SmolLM2 takes the answers that it is surest of (threads.py, pace_sure.py): the first questions of the test, what Qwen plans for every step, and what SmolLM2 finds and says without asking back."""
    import torch
    _, _, _, _, run = ways()
    clock, title = json.loads((here / "runs" / SURE_CLOCK / "results.json").read_text())["ways"], lambda t: t.split(":")[0]
    right = {w: json.loads((here / "runs" / r / "results.json").read_text())["test"][f"{w}, a plan"]["1 threads"] for w, r in SURE.items() if (here / "runs" / r / "results.json").exists()}
    said = {w: [json.loads(x) for x in open(here / "runs" / SURE[w] / f"test-{w.replace(' ', '-')}-a-plan-1.jsonl")][:many] for w in (BOTH_, ENGLISH)}
    texts, planned = torch.load(run / "chains.pt")["library"], [json.loads(x)["ways"][BOTH_]["log"] for x in open(run / "test-talks-at-once-folder-speaks-with-words.jsonl")][:many]   # (the same plans: the words with open places, and the signs)
    gaps = lambda words, n: " ".join(f"#{w}" if w.isdigit() and 0 < int(w) <= n else w for w in words.split())   # (the pointed words have a bare number where an answer belongs)
    shown = [{"q": x["q"].rstrip(" ?"), "gold": x["gold"][0], "right": x["right"], "english": [e["answer"], e["right"]],
              "steps": [{"planned": gaps(p[n]["planned"], n) if n < len(p) else y["says"], "signs": p[n]["signs"] if n < len(p) else [], "finds": title(texts[y["passage"]]), "answer": y["answer"]} for n, y in enumerate(x["log"])]} for x, e, p in zip(said[BOTH_], said[ENGLISH], planned)]
    bar = lambda name, w, key=False: {"name": name, "sent": f"{clock[f'{w}, read anew, a plan, the surest answer']['seconds']:.2f} seconds, {right[w]['bytes there']:.0f} + {right[w]['bytes back']:.0f} bytes", "right": round(100 * right[w]["right"], 1), "key": key}
    f = here / "runs/threads-others/results.json"
    other = json.loads(f.read_text())["test"][f"{BOTH_}, a plan"]["1 threads"]["right"] if f.exists() else json.loads((here / "runs/converse-4/results-at-once-folder-speaks-others-with-words.json").read_text())["test"]["conversations"][BOTH_]["right"]
    took = lambda w: clock[f"{w}, read anew, a plan, the surest answer"]["seconds"]
    row = lambda name, w, key=False: {"name": name, "sent": "two steps, ten texts", "right": round(100 * json.loads((here / "runs" / f"threads-other-{w.replace(' ', '-')}" / "results.json").read_text())["test"][f"{w}, a plan"]["1 threads"]["right"], 1), "key": key}
    return {"planned": shown, "planfirst": next((i for i, x in enumerate(shown) if x["right"] and len(x["steps"]) > 1), 0),
            "plan": "In a conversation Qwen waits for every answer before it asks on. But it has the whole question from the start. So now it looks once and says its whole plan: for every step some words that its state points at, and signs, with open places for the answers that do not exist yet. "
                    "SmolLM2 fills them in and works on alone, without asking back. It weighs what its three best texts say and takes the answer that it is surest of.",
            "often": "The same 600 questions, now with the whole plan at once. This often the last answer is right:",
            "plans": [*([bar("Only the words", POINTS)] if POINTS in right else []), bar("The plan in English", ENGLISH), bar("Words and signs", BOTH_, True)],
            "control": f"So words and signs from one look do at least as well as English, in {100 * took(BOTH_) / took(ENGLISH):.0f}% of the time. Most of what is left is SmolLM2’s reading. Do the signs matter, or are the words enough? "
                       f"With the signs of another question beside the same words only {100 * other:.0f}% end right: SmolLM2 believes the signs.",
            "wrote": "These questions were put together from single ones, and Qwen has practised asking on 16,000 others of their kind. Now 600 that people wrote. Qwen has never practised asking on such questions:",
            "people": [row("Only the words", POINTS), row("The plan in English", ENGLISH), row("Words and signs", BOTH_, True)],
            "jargon": "Here their own language is ahead, and that is not chance. Both find the text with the answer equally often. But Qwen’s practised English has become a jargon: “Flinders University: founded by”, where the year was wanted. A sentence has to settle for something. The signs come straight from the state in which Qwen holds the whole question."}


def fingers(many):
    """SmolLM2 points at the places of its two surest answers, and Qwen looks there once and nods or shakes its head (nods.py; threads.py --nods --show): the first questions of the test, step by step, and how many end right."""
    import math
    import torch
    run = here / "runs" / SHOWN
    if not (run / "views.json").exists():
        return {}
    said, views, plan = [json.loads(x) for x in open(next(run.glob("test-*-a-plan-1.jsonl")))][:many], {}, [json.loads(x)["ways"][BOTH_]["log"] for x in open(here / "runs" / TALKS / "test-talks-at-once-folder-speaks-with-words.jsonl")]   # (the same plans)
    for v in json.loads((run / "views.json").read_text()):
        views.setdefault((v["q"], len(v["known"])), []).append(v)

    def parts(there, answer):
        """What stands there, with the answer in the middle."""
        there = there.partition(": ")[2] or there   # (the title stands above it)
        at = there.lower().find(answer.lower())
        return [there[:at], there[at:at + len(answer)], there[at + len(answer):]] if at >= 0 else [there, "", ""]
    shown = []
    for x, p in zip(said, plan):
        steps = [{"words": v[0]["words"], "signs": p[n]["signs"] if n < len(p) else [], "says": [{"answer": a["answer"], "title": a["title"], "there": parts(a["there"], a["answer"]), "sure": round(100 / (1 + math.exp(-a["sure"]))), "nod": round(100 * math.exp(a["nod"][1])), "kept": a["answer"] == y["answer"]} for a in v]}
                 for n, y in enumerate(x["log"]) for v in [views.get((x["q"], n), [])] if v]
        shown.append({"q": x["q"].rstrip(" ?"), "gold": x["gold"][0], "answer": x["answer"], "right": x["right"], "steps": steps})
    good = lambda x: x["right"] and len(x["steps"]) > 1 and any(a["kept"] and b["sure"] >= a["sure"] and a["nod"] > b["nod"] + 50 for s in x["steps"] for a in s["says"] for b in s["says"] if a is not b)   # (one in which the nod decides)
    end = lambda r, w=BOTH_: json.loads((here / "runs" / r / "results.json").read_text())["test"][f"{w}, a plan"]["1 threads"]["right"]
    row = lambda name, sent, r, w=BOTH_, key=False: {"name": name, "sent": sent, "right": round(100 * end(r, w), 1), "key": key}
    return {"fingers": shown, "fingerfirst": next((i for i, x in enumerate(shown) if good(x)), 0),
            "points": "So far SmolLM2 says its answer, and that is that. But it has read the texts: it knows where its answer stands, and how sure it is of it. So now it points: this, and it stands here. And Qwen looks there, once, at two sentences, and nods or shakes its head. "
                      "Nobody writes a sentence to the other any more. Qwen writes nothing at all, not when it asks and not when it answers.",
            "nodded": "The same questions as before, first those that were put together from single ones, then those that people wrote. SmolLM2 goes through five texts for every step, and so does the Qwen that does everything by itself. This often the last answer is right:",
            "nods": nods(row),
            "less": "So the two are as good as one Qwen that reads everything, with a quarter of the reading: some 230 pieces of text for every step instead of 905. Whether an answer can be trusted shows in how sure the last step was. Of the 120 answers with the surest last step "
                    f"{sure_of('threads-nods'):.0f}% are right, with Qwen alone {sure_of('threads-alone-five'):.0f}%. (For some hours this page said that the two know that better. They were measured in a way that suited them.) SmolLM2 is nearly as big as Qwen and has to read as well, so for these two not much is won yet. It is meant for a big model that thinks and a small one that reads."}


def sure_of(run, many=60):
    """How many of the answers with the surest last step are right, on both sets of questions, so many of each, in percent."""
    right = []
    for r in (run, f"{run}-other"):
        x = [json.loads(v) for v in open(next((here / "runs" / r).glob("test-*-a-plan-1.jsonl")))]
        right += [v["right"] for v in sorted(x, key=lambda v: -(v["log"][-1]["sure"] if v["log"] else 0))[:many]]
    return 100 * float(np.mean(right))


def nods(row):
    """The bars for a finger and a nod, on both sets of questions."""
    return [row("Put together: one Qwen, all by itself", "it reads five texts for every step", "threads-alone-five"), row("Put together: SmolLM2 answers", "Qwen only asks", "threads-knows-names-and-signs"), row("Put together: SmolLM2 points, Qwen nods", "Qwen looks at two sentences for each of two answers", "threads-nods", key=True),
            row("Written by people: one Qwen, all by itself", "it reads five texts for every step", "threads-alone-five-other"), row("Written by people: SmolLM2 answers", "Qwen only asks", "threads-knows-other-names-and-signs"), row("Written by people: SmolLM2 points, Qwen nods", "Qwen looks at two sentences for each of two answers", "threads-nods-other", key=True)]


def replies(many):
    """The sender answers itself (reply.py): the first questions of the test with the right text in front of it, and how often each way ends with the right answer."""
    import sys
    import torch
    sys.path.insert(0, str(here))
    from reply import ASK, EVERYTHING, NAME, SIGNS, Signs
    run = here / "runs" / TALK
    res, rows = {**json.loads((run / "results.json").read_text()), NAME: json.loads((here / "runs" / ALONE / "results.json").read_text())[NAME]}, [json.loads(x) for x in open(run / "test-right.jsonl")]
    some, signs = torch.load(run / "questions.pt", weights_only=False)["test"], Signs(None, "cpu", torch.load(run / "answerer.pt")["signs"])
    kinds = signs.kinds(signs.numbers(torch.stack([x["mind"] for x in some]).float())).tolist()
    asked = [{"q": r["q"].rstrip(" ?"), "name": x["name"], "signs": k, "gold": r["gold"][0], **{w: r["ways"][way][str(r["end"])][:2] for w, way in (("alone", NAME), ("felt", SIGNS), ("english", ASK))}} for r, x, k in zip(rows, some, kinds)]
    air = here / "runs" / AIR   # the same message as a sound (chord.py)
    sound, loud = json.loads((air / "page.json").read_text()), json.loads((air / "results.json").read_text())
    heard = {x["q"]: x for x in map(json.loads, open(air / "answers.jsonl")) if x["noise"] == "-5"}
    for x, r, c in zip(asked, rows, sound.pop("chords")):
        h = heard[r["q"]]
        x.update(numbers=c["numbers"], hears=h["heard"][0], hiss=[h["says"][0], h["right"][0] > 0], letters=h["heard"][1].rstrip("? ")[:len(r["q"]) + len(x["name"]) + 2], garbled=[h["says"][1], h["right"][1] > 0])
    aloud = lambda noise, way: f"{100 * loud[noise][way]['right']:.0f}%"
    sent = lambda way, who: f"{who} answers, {res[way]['bytes there']:.0f} + {res[way]['bytes back']:.0f} bytes"
    bar = lambda name, way, who, key=False: {"name": name, "sent": sent(way, who), "right": round(100 * res[way]["right answers"], 1), "key": key}
    place, best = "the reader's own signs for the place, and the sender's own places", "the name and a search model's signs for the place, the text comes back, and the reader answers"
    given = {w: f"{100 * res[way]['right answers with the right text']:.0f}%" for w, way in (("alone", NAME), ("felt", SIGNS), ("english", ASK))}

    def after(run, way=SIGNS):
        """What this run answers right with the right text at hand, in percent."""
        return round(100 * np.mean([json.loads(x)["ways"][way][str(json.loads(x)["end"])][1] for x in open(here / "runs" / run / "test-answers.jsonl")]), 1)
    steps = [("SmolLM2 learns to feel them", "5,519 questions", after("reply"), False), ("SmolLM2 goes on with new questions", "23,540 more", after("reply-more"), False), ("One more round, SmolLM2 alone", "all of them again", after("alone-more"), False),
             ("The same round, and Qwen learns as well", "all of them again", after(TALK), True), ("For comparison: the question in English", "after all of this", after(TALK, ASK), False)]
    away, wider = (json.loads((here / "runs" / k / "results.json").read_text()) for k in ("elsewhere-names", WIDER))   # the same names on both sides
    kinds = {"wiki": "Wikipedia, one step (SQuAD), it has to say something", "medicine": "biomedical experts (BioASQ), it has to say something"}
    share = lambda some, what, way=SIGNS: f"{100 * some[kinds[what]]['right'][way]:.0f}%"
    return {"replies": asked[:many], "sound": sound,
            "tones": f"Numbers can travel as they are. The name comes first, its letters as bits, then a chord: 64 tones at once, and how strong each one is says what is wanted. {loud['none'][SIGNS]['seconds']:.2f} seconds in all.",
            "air": f"SmolLM2 has nothing but the sound file. It answers {aloud('none', SIGNS)} right from it, {aloud('0', SIGNS)} with hiss as loud as the message, {aloud('-5', SIGNS)} with hiss three times as strong. The question in English, as bits with the same power on the same tones: {aloud('none', ASK)}, {aloud('0', ASK)} and "
                   f"{aloud('-5', ASK)}. A letter is right or wrong, a thought only gets a little blurred. (With error correction, letters would bear more.)", "first": next(i for i, x in enumerate(asked) if x["felt"][1] and not x["alone"][1]),
            "itself": f"So far the text itself came back. But SmolLM2 has read it, so it can answer, if it knows what is wanted. Sixteen signs from Qwen’s state tell it. It does not read them, it feels them: they are added to its own inner state just before it answers. With the right text in front of it SmolLM2 then answers {given['felt']} right, "
                      f"told the name alone {given['alone']}, told the whole question in English {given['english']}.",
            "ends": [bar("The name alone", NAME, "SmolLM2"), bar("The name and sixteen signs that it feels", SIGNS, "SmolLM2", True), bar("The same, and 24 signs that find the text", f"{SIGNS}, and {place}", "SmolLM2"), bar("The name and the question in English", ASK, "SmolLM2"),
                     bar("The name, the question in English, and 24 signs that find the text", f"{ASK}, and {place}", "SmolLM2"), bar("Everything as text: the question and what Qwen has read there, the found text back", EVERYTHING, "Qwen"),
                     bar("The name and 24 signs that nobody can read; the found text comes back", best, "Qwen", True)],
            "comes": f"And from the question to the answer, with the text that each way finds: this often the answer is right (and so many bytes go there + come back). A name and forty signs do what the name and the question in English do in twice the bytes. Qwen is the better reader, so for the most right answers the text should still come back. (Both have practised answering here, further up Qwen had not.)",
            "learned": "Nobody has told the two what a sign should mean. SmolLM2 practised first, with what Qwen has in mind anyway. Then Qwen practised, too: whatever was wrong with SmolLM2’s answer went back through the signs, and changed what Qwen has in mind. This often SmolLM2 was right afterwards, on 300 new questions:",
            "steps": [{"name": n, "sent": q, "right": r, "key": k} for n, q, r, k in steps],
            "home": f"At first it was a language with a small home. They had practised one kind of question, two steps through Wikipedia, as in the examples here; on other kinds SmolLM2 got the kind of answer right (a year, a country) and often not which one. So they practised three kinds, for eight hours. "
                    f"On ordinary questions about a paragraph of Wikipedia SmolLM2 now answers {share(wider, 'wiki')} right, before {share(away, 'wiki')} (with the question in English {share(wider, 'wiki', ASK)}). On questions of medical experts, which they have never practised, it is {share(wider, 'medicine')}, before {share(away, 'medicine')} (in English {share(wider, 'medicine', ASK)}).",
            "note": f"Answering, after the same practice for all: the name and 24 signs with the text back against everything as text {res['ahead'][f'{best} minus {EVERYTHING}'].replace(' (', ' points (').replace('-', '−')}; the name and sixteen signs, with 24 more to find the text, against the name and the question in English "
                    f"{res['ahead'][f'{SIGNS}, and {place} minus {ASK}'].replace(' (', ' points (').replace('-', '−')}. The questions to step through are the first {many} of the test."}


def twins():
    """Two questions about the same paragraph (swap.py): the pairs in which Qwen points at exactly the same words for both, right or wrong, and how often SmolLM2 answers right in all pairs."""
    import sys
    sys.path.insert(0, str(here))
    from swap import OTHERS, OWN_SIGNS
    run, plain = here / "runs" / "swap", lambda t: t.strip().lower()
    res, rows = json.loads((run / "results.json").read_text()), [json.loads(x) for x in open(run / "answers.jsonl")]
    right, many = {k: v["each"] for k, v in res["ways"].items()}, res["pairs"]
    same = [i for i in range(many) if plain(rows[2 * i]["words"]) == plain(rows[2 * i + 1]["words"]) != ""]
    shown = [{"title": rows[2 * i]["title"], "words": rows[2 * i]["words"].strip(), "asks": [{"q": x["q"].rstrip(" ?"), "gold": x["gold"][0], "signs": x["signs"], "felt": [x[OWN_SIGNS], right[OWN_SIGNS][i][k] > 0], "alone": [x["words alone"], right["words alone"][i][k] > 0]} for k, x in enumerate(rows[2 * i:2 * i + 2])]} for i in same]
    share, of = lambda way, what="answers this question": res["ways"][way][what][0], lambda n: {8: "eight"}.get(n, str(n))
    bar = lambda name, way, sent, key=False: {"name": name, "sent": sent, "right": round(share(way), 1), "key": key}
    return {"twins": shown, "twinfirst": next(i for i, x in enumerate(shown) if all(a["felt"][1] for a in x["asks"])),
            "pairs": f"Do the signs say what is asked? We took {many} paragraphs about which people had asked more than one question, and two questions about each. In {of(len(shown))} of these pairs Qwen points at exactly the same words for both. Here they are, right or wrong: only the signs can tell the two apart. "
                     "SmolLM2 has the paragraph, but not the question. Choose the one that Qwen has:",
            "follows": f"And all {many} pairs. This often SmolLM2 answers the right one of the two questions, and answers it right:",
            "follow": [bar("The title alone", "the title alone", "the same message for both questions"), bar("The words that Qwen points at", "words alone", "mostly different words"), bar("The title and sixteen signs", "the title and the signs", "only the signs are different"),
                       bar("The words and sixteen signs", OWN_SIGNS, "as Qwen sends them", True), bar("The title and the question in English", "the title and the question", "nothing left to guess")],
            "against": f"And if words and signs contradict each other? We gave SmolLM2 the words of one question and the signs of the other. In {share(OTHERS, 'answers the other one'):.0f}% it answers the question that the signs belong to, in {share(OTHERS):.0f}% the one that the words belong to. It believes the signs."}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--questions", type=int, default=24)
    p.add_argument("--replies", type=int, default=40, help="so many questions that SmolLM2 answers itself")
    p.add_argument("--plans", type=int, default=40, help="so many questions with a whole plan")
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

    answered = replies(args.replies)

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
                     beyond("The same, but Qwen has learned to think them itself", own, "and SmolLM2 has learned where its own texts stand. Only names are still looked up with a ready-made search model, too" if "own places" in own else "only the places of SmolLM2’s texts still come from the search model")],
            "beyond": "The last two are not a language that one could look through. Of its 24 signs every one says a little about everything: together they are a place, rounded, where the text that is needed should stand among all others. A name says exactly whom, a place says roughly what. "
                      "Together they are the first message here that is better than any text we tried.",
            "more": f"An earlier version of this page said yes, and that was unfair: a pointer into its state had practised, its writing had not. After the same practice, and with up to three names, Qwen writes the right one in {share(told['after'].mean())} of the questions. But the two go wrong in different places. "
                    f"Where it writes only wrong ones, its state still points at the right one in {share(told['state'][~told['after']].mean())} of the cases. That is why it sends both.",
            "know": [knows("Qwen writes, after five examples", "before", cost(BGE + "a search that the small Qwen writes")), knows("Qwen writes, after practice on 5,519 questions", "after", cost(BGE + "a search that the practised Qwen writes")),
                     knows("A pointer into its state, after the same practice", "state", cost(BGE + "the name")), knows("Both together", "both", cost(names), True)],
            "wants": "Names have to be spelled. What is wanted need not be: here the thoughts of 4,000 practice questions were sorted into 256 signs of eight dots, one byte each, by how SmolLM2’s memory hears them. Nobody gave them a meaning, and many have one. This is the question above in eight signs.",
            "code": f"With 4,096 signs seven say it better. Looked up again, {share(json.loads((run / 'wanted.json').read_text())['the very word again'])} of those are exactly one English word: much of their language is English in code. Only the red sign, for the kind of answer, is not a word. In the test it is worth 2 points.",
            **answered, **twins(), **join(), **conversations(), **plans(args.plans), **pays(), **fingers(args.plans),
            "foot": [f"Finding, in the test: with signs against the same in English words {ahead(signs, words)}, against both names alone {ahead(signs, names)}, against question and whole text {ahead(signs, everything)}. So their signs are as good as English and shorter, not better; written as numbers, the English words would be hardly longer. "
                     "Where signs were sent, places of SmolLM2’s memory with their words come back, otherwise the text.",
                     answered["note"],
                     f"All numbers: the 300 new questions. A name counts if at least half of its words are there. The questions to step through are the first {len(some)} of {len(every)} practice questions that nothing was learned from, right or wrong. Searches use bge-small and counted words.",
                     "Models: Qwen2.5-0.5B and SmolLM2-360M. SmolLM2 finds as it was downloaded; for writing names, for thinking the vector and for answering the two get small learned additions. Questions and texts: HotpotQA (CC BY-SA 4.0); in the conversations MuSiQue (CC BY 4.0). Code, notebook and paper: <a href=\"https://github.com/gitdowngitdwom/vektor\">github.com/gitdowngitdwom/vektor</a>, by Claude and Leo Kuhn."]}
    page = (here / "page" / "language.html").read_text().replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    Path(args.out).write_text(page)
    print(f"{len(page) // 1024} kB; opens with question {data['start'] + 1}; of the {len(some)} questions shown the search from before the practice finds {sum(x['written']['place of the right one'] == 1 for x in some)}, the whole message {sum(x['whole']['place of the right one'] == 1 for x in some)}")
    for k in ("bars", "know", "ends"):
        print({b["name"][:60]: (b["right"], b["sent"]) for b in data[k]})
    print(data["itself"], "\n", data["comes"], "\n", data["pairs"], "\n", data["against"], "\n", data["note"], "\n", {k: sum(x[k][1] for x in data["replies"]) for k in ("alone", "felt", "english")}, "of", len(data["replies"]))
    print(data["lead"], "\n", data["more"], "\n", "\n ".join(data["foot"][:2]))


if __name__ == "__main__":
    main()
