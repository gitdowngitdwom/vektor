"""Who finds the right text? The thought, the words as they are written, search models, and the reader asking in words of its own.

What turns.py's requests rest on, measured on the 400 watched practice questions (nothing was learned from them; 193 need two texts) among the 6,825 texts of its practice library:

  first look     from the question to the text that has the answer or leads on
  second look    behind the text that leads on, to the one with the answer. The thought starts from the places that came back. A search with text can take the question and the whole first text, or its best one to
                 three sentences, or the words of the places that the thought had asked for; or the reader writes down what to look for next, as language agents do (five worked examples; the small Qwen, and
                 one three times its size)

The thoughts have practised on 12,000 questions of these kinds. A ready-made search model has not; "practised" is the same model after it has learned from the same questions (rival.py).

Each alone and together with the counted words of its own request (BM25). How much either counts is learned on four fifths of the questions and looked at on the rest.

    python3 -I names.py --out runs/names            # after rival.py; half an hour, most of it for the larger search model and the larger Qwen
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glance import sentences
from library import SEARCH, Counted
from turns import Library, pile, worth

SHOWN = {   # what the reader is shown before it writes its own search
    '"Scream Like a Baby" is a song written by a songwriter born in which year ?': "David Bowie year of birth",
    "Samira Khashoggi was the first wife of a billionaire who owns which hotel in Paris ?": "Mohamed Al-Fayed owner of hotel in Paris",
    "In what year was the force that Aki Ra was conscripted in formed?": "Khmer Rouge year formed",
    "Ernest Gottlieb Sihler was born in what county?": "Fort Wayne, Indiana county",
    "The Toyota Owners 400 was sponsored from 2007 to 2011 by a brand that is owned by which company?": "Crown Royal whisky owned by company"}
WRITERS = {"the small Qwen": "Qwen/Qwen2.5-0.5B-Instruct", "a Qwen three times its size": "Qwen/Qwen2.5-1.5B-Instruct"}


def places(fits, gold, but=None):
    """The rank of the right text for every request, with several searches added up as other requests say. fits: [searches, requests, texts]; but: one text per request that is out of question."""
    fits, fold = np.array(fits), np.arange(len(gold)) % 5
    s = np.zeros(fits.shape[1:])
    for k in range(5):
        w = worth(fits[:, fold != k], gold[fold != k], None if but is None else but[fold != k])
        s[fold == k] = np.tensordot(w, fits[:, fold == k], 1)
    if but is not None:
        s[np.arange(len(s)), but] = -np.inf
    return (s > s[np.arange(len(s)), gold][:, None]).sum(1)


def embedder(which, device):
    """A search model as a function from texts to vectors of length one."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    name, pool, before = SEARCH[which]
    tok, model = AutoTokenizer.from_pretrained(name, padding_side="left" if pool == "last" else "right"), AutoModel.from_pretrained(name, dtype=torch.float32 if which == "bge" else torch.float16).to(device).eval()

    def embed(xs, ask=False):
        order, out = sorted(range(len(xs)), key=lambda i: len(xs[i])), [None] * len(xs)
        with torch.no_grad():
            for c in range(0, len(order), 16):
                some = order[c:c + 16]
                enc = tok([before * ask + xs[i] for i in some], padding=True, truncation=True, max_length=512, pad_to_multiple_of=64, return_tensors="pt").to(device)
                h = model(**enc).last_hidden_state
                for i, v in zip(some, torch.nn.functional.normalize((h[:, 0] if pool == "first" else h[:, -1]).float(), dim=1).cpu()):
                    out[i] = v
                if c % 800 == 0 and device.type == "mps":
                    torch.mps.empty_cache()
        return torch.stack(out)
    return embed


def write(name, qs, texts, device):
    """What a model would look for next, in its own words."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    pool = {e["q"]: e for e in json.load(open("data/hotpot/steps-train.json"))}
    assert not set(SHOWN) & {" ".join(q.split()) for q in qs}, "an example is among the questions"
    head = "Some questions need two texts. Here is the first one. What has to be looked up next? Write a short search with the name that the first text gives.\n\n"
    head += "".join(f"Question: {q}\nText: {pool[q]['texts'][pool[q]['start']]}\nSearch: {a}\n\n" for q, a in SHOWN.items())
    tok, model = AutoTokenizer.from_pretrained(name, padding_side="left"), AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(device).eval()
    asks, out, t0 = [f"{head}Question: {q}\nText: {t}\nSearch:" for q, t in zip(qs, texts)], [None] * len(qs), time.time()
    order, few = sorted(range(len(asks)), key=lambda i: len(asks[i])), 8 if "0.5B" in name else 2
    with torch.no_grad():
        for c in range(0, len(order), few):
            some = order[c:c + few]
            enc = tok([asks[i] for i in some], padding=True, pad_to_multiple_of=64, return_tensors="pt").to(device)
            said = model.generate(**enc, max_new_tokens=24, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)[:, enc.input_ids.shape[1]:]
            for i, x in zip(some, said):
                out[i] = tok.decode(x, skip_special_tokens=True).split("\n")[0].strip()
            if device.type == "mps":
                torch.mps.empty_cache()
    print(f"{name}: {(time.time() - t0) / len(qs):.2f} s for a search", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--turns", default="runs/turns-2", help="a run of turns.py: its practice questions, texts and requests")
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--line", default="fixed:1024")
    p.add_argument("--first", default="runs/want-spell/want.pt")
    p.add_argument("--share", type=float, default=0.2)
    p.add_argument("--intro", type=int, default=12)
    p.add_argument("--searches", default="bge,practised,Qwen3", help="practised: bge after rival.py, which learned from the same questions as the thoughts")
    p.add_argument("--writers", default=",".join(WRITERS))
    args = p.parse_args()
    import torch
    from second import Pair
    out, run = Path(args.out), Path(args.turns)
    out.mkdir(parents=True, exist_ok=True)
    args.watch, args.looks, args.text, args.mute, args.thought_only, args.both = 400, 2000, "", True, False, False
    items, texts, keys = pile(args, run)
    items, pair = items[:args.watch], Pair(args)
    start, end, kind = (np.array([x[k] for x in items]) for k in ("start", "end", "kind"))
    two, device, res, ranks = np.where(kind == 2)[0], pair.R.device, {"first": {}, "second": {}}, {"first": {}, "second": {}}

    def tell(look, name, fits):
        p = places(fits, *((start, None) if look == "first" else (end[two], start[two])))
        ranks[look][name] = (p + 1).tolist()   # question by question, for differences
        r = res[look][name] = {"first": float((p < 1).mean()), "among three": float((p < 3).mean()), "among six": float((p < 6).mean())}
        if look == "first":
            r |= {"first, one step": float((p < 1)[kind == 1].mean()), "first, two steps": float((p < 1)[kind == 2].mean())}
        print(f"{look} look, {name}: " + ", ".join(f"{a} {b:.1%}" for a, b in r.items()), flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))
        (out / "ranks.json").write_text(json.dumps(ranks))
    with torch.no_grad():
        lib, asks = Library(args, run, pair, texts, keys), [x["ask"] for x in items]
        alone = lib.alone(asks)
        qs, one, straight = [r[3] for r in alone], lib.fits(1, alone), lib.fits(0, lib.alone(asks, 0))
        behind = [{"turn": 1, "request": alone[i], "before": [], "text": int(start[i])} for i in two]
        lib.look(behind, [asks[i] for i in two])
        then = lib.fits(2, [x["next"] for x in behind])
    came, count = [lib.words(x["text"], x["places"]) for x in behind], lib.counted
    tell("first", "a thought straight for the answer", straight[:1])
    tell("first", "the thought", one[:1])
    tell("first", "the words", one[1:])
    tell("first", "the thought and the words", one)
    tell("second", "the thought", then[:1])
    tell("second", "the words of the question and of the places", then[1:])
    tell("second", "the thought and the words", then)
    del lib, pair
    if device.type == "mps":
        torch.mps.empty_cache()
    mine, first = [qs[i] for i in two], [texts[start[i]] for i in two]
    wrote = {who: write(WRITERS[who], mine, first, device) for who in args.writers.split(",") if who}
    (out / "searches.json").write_text(json.dumps([{"q": q, "should find": texts[end[i]][:80], **{w: s[n] for w, s in wrote.items()}} for n, (q, i) in enumerate(zip(mine, two))], indent=1, ensure_ascii=False))
    for which in [x for x in args.searches.split(",") if x]:
        embed = embedder(which, device)
        there = embed(texts).T
        s = (embed(qs, True) @ there).numpy()
        tell("first", which, [s])
        tell("first", f"{which} and the words", [s, count(qs)])
        parts = [[t[a:b].strip() for a, b in sentences(t)] for t in first]
        each, at, q = embed([x for some in parts for x in some]), np.cumsum([0] + [len(some) for some in parts]), embed(mine, True)
        ways = {"the question and the whole first text": first, "the question and the words of the thought's places": came}
        for n in (1, 2, 3):
            best = [sorted((each[at[j]:at[j + 1]] @ q[j]).topk(min(n, len(some))).indices.tolist()) for j, some in enumerate(parts)]
            ways[f"the question and the best {n} sentence{'s' * (n > 1)}"] = [" ".join(some[k] for k in keep) for some, keep in zip(parts, best)]
        ways |= {f"the question and what {who} writes": said for who, said in wrote.items()}
        for name, more in ways.items():
            search = [f"{a} {b}" for a, b in zip(mine, more)]
            s = (embed(search, True) @ there).numpy()
            tell("second", f"{which}, {name}", [s])
            tell("second", f"{which} and the words, {name}", [s, count(search)])
        for who, said in wrote.items():
            s = (embed(said, True) @ there).numpy()
            tell("second", f"{which} and the words, only what {who} writes", [s, count(said)])
        del embed
        if device.type == "mps":
            torch.mps.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
