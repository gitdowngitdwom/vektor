"""The rival practises, too: a search model learns from the same questions as the thoughts.

The requests of turns.py have learned from 12,000 questions of just the two kinds that they are tested with. A ready-made search model has seen hundreds of millions of pairs, but not that a question can come with a
first text in tow and mean the second one. So that the comparison is fair, bge-small learns here from the same practice questions, all of it, 33 million numbers (the requests are 1.5 million):

  first look     the question; the text to start from should be nearest
  second look    the question and the whole first text; the text with the answer should be nearest (as in multi-hop dense retrieval, https://arxiv.org/abs/2009.12756)

Among the texts of all questions of a step, with those that only look right (the other text of a question, and one that does not help). Nothing is learned from the watched questions or their texts.

    python3 -I rival.py --out runs/rival-bge           # twenty minutes; turns.py --text practised and names.py --searches practised take it from there

With --messages the second look has neither the question nor the first text, only a short message in English, as libraries.py sends it: names, the words that the reader's state points at, and six words of the question. So that
such messages have the same practice as everything that is compared with them.

    python3 -I rival.py --out runs/rival-messages --messages
"""
import argparse, json, math, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from library import SEARCH
from vote import PROMPTS
from want import VOCABULARIES


def messages(args, texts, rng):
    """{question: (a name, the rest of a short message in English)}, as in the test of libraries.py. The names that the reader writes are there for the watched questions; it has learned to write them from the others and would hardly ever be wrong
    there, so those get the right name as often as it is right on new questions, and else the first words that the pointer says."""
    import torch
    from second import named
    items, title = torch.load(Path(args.libraries) / "questions-second.pt"), {t: n for e in json.load(open("data/hotpot/steps-train.json")) for n, t in e["texts"].items()}
    seen = {x[k] for x in items[:args.watch] for k in ("start", "end")}
    items = items[:args.watch] + [x for x in items[args.watch:] if x["start"] not in seen and x["end"] not in seen]
    six, wrote, out = torch.load(args.picked)["said"], json.loads(Path(args.written).read_text()), {}
    for i, (x, y) in enumerate(zip(items, six)):
        if i < len(wrote):
            name = wrote[i]["the practised Qwen"]
        elif i < args.watch:
            continue
        else:
            right = named(texts[x["start"]], title[texts[x["end"]]])
            name = right if right and rng.random() < 0.86 else x["say"].split(" ...")[0]
        out[tuple(x["ask"])] = name, f"{x['say']} {' '.join(w.strip() for w in y['words'])}"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--turns", default="runs/turns", help="a run of turns.py: its practice questions and texts")
    p.add_argument("--model", default="bge")
    p.add_argument("--watch", type=int, default=400)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch", type=int, default=16, help="questions of either look per step")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--heat", type=float, default=0.02)
    p.add_argument("--look", type=int, default=200)
    p.add_argument("--messages", action="store_true", help="the second look has only short messages in English (from the runs below)")
    p.add_argument("--libraries", default="runs/libraries", help="what the pointer says; for the practice questions from pointers that have not learned from them")
    p.add_argument("--picked", default="runs/reads/picked.pt", help="the six words of every question (reads.py --pick)")
    p.add_argument("--written", default="runs/names/searches.json", help="the names that the reader writes for the watched questions")
    args = p.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer
    out, run, rng, dev = Path(args.out), Path(args.turns), random.Random(0), torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    torch.manual_seed(0)
    name, pool, before = SEARCH[args.model]
    tok, model, q = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name, dtype=torch.float32).to(dev), AutoTokenizer.from_pretrained(VOCABULARIES["Q"])
    texts, items, (a, b) = torch.load(run / "texts.pt", mmap=True)["texts"], torch.load(run / "questions.pt"), PROMPTS["three"][1].split("{q}")
    watch, near = items[:args.watch], {x[k] for x in items[:args.watch] for k in ("start", "end")}
    items = [x for x in items[args.watch:] if x["start"] not in near and x["end"] not in near]
    two = [x for x in items if x["kind"] == 2]
    ask = lambda x: q.decode(x["ask"])[len(a):-len(b)]
    second = lambda x: f"{before}{ask(x)} {texts[x['start']]}"
    if args.messages:
        said = {k: " ".join(v) for k, v in messages(args, texts, rng).items()}
        two, watch = [x for x in two if tuple(x["ask"]) in said], [x for x in watch if x["kind"] == 1 or tuple(x["ask"]) in said]
        second = lambda x: before + said[tuple(x["ask"])]
        print("for example:", [said[tuple(x["ask"])] for x in two[:3]], flush=True)
    print(len(items), "questions for the first look,", len(two), "for the second", flush=True)
    model.eval()   # no dropout: every text goes through twice, and should come out the same

    def embed(xs):
        enc = tok(xs, padding=True, truncation=True, max_length=512, pad_to_multiple_of=64, return_tensors="pt").to(dev)
        h = model(**enc).last_hidden_state
        return torch.nn.functional.normalize(h[:, 0] if pool == "first" else (h * enc.attention_mask[..., None]).sum(1) / enc.attention_mask.sum(1, keepdim=True), dim=1)

    def look():
        """How often the right text is the nearest one, among the texts of the watched questions."""
        shelf = list(dict.fromkeys(x[k] for x in watch for k in ("start", "end", "other")))
        at = {t: i for i, t in enumerate(shelf)}
        with torch.no_grad():
            there = torch.cat([embed([texts[t] for t in shelf[c:c + 32]]).cpu() for c in range(0, len(shelf), 32)])
            one = torch.cat([embed([before + ask(x) for x in watch[c:c + 32]]).cpu() for c in range(0, len(watch), 32)]) @ there.T
            pairs = [x for x in watch if x["kind"] == 2]
            then = torch.cat([embed([second(x) for x in pairs[c:c + 32]]).cpu() for c in range(0, len(pairs), 32)]) @ there.T
        then[torch.arange(len(pairs)), [at[x["start"]] for x in pairs]] = -9
        right = [float((s.argmax(1) == torch.tensor([at[x[k]] for x in some])).float().mean()) for s, some, k in ((one, watch, "start"), (then, pairs, "end"))]
        return f"the right text first among {len(shelf)}: first look {right[0]:.1%}, second look {right[1]:.1%}", right
    print("before:", look()[0], flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    mean, t0, log = None, time.time(), []
    for step in range(1, args.steps + 1):
        total = 0.0
        opt.zero_grad()
        for some, asks, aim in ((s := rng.sample(items, args.batch), [before + ask(x) for x in s], "start"), (s := rng.sample(two, args.batch), [second(x) for x in s], "end")):
            shelf = list(dict.fromkeys(x[k] for k in ("start", "end", "other") for x in some))
            # all of them compete at once, but only a few go through the model at a time: first what they come out as and how each should change, then each again for its own part (https://arxiv.org/abs/2101.06983)
            parts = [[xs[c:c + 8] for c in range(0, len(xs), 8)] for xs in (asks, [texts[t] for t in shelf])]
            with torch.no_grad():
                one, there = (torch.cat([embed(xs) for xs in some_]) for some_ in parts)
            one.requires_grad_(), there.requires_grad_()
            fit = one @ there.T / args.heat
            if aim == "end":   # the second look does not look again at the text it has
                fit = fit.masked_fill(torch.tensor([[t == x["start"] for t in shelf] for x in some], device=dev), -1e4)
            loss = torch.nn.functional.cross_entropy(fit, torch.tensor([shelf.index(x[aim]) for x in some], device=dev))
            loss.backward()
            for some_, change in zip(parts, (one.grad, there.grad)):
                for i, xs in enumerate(some_):
                    (embed(xs) * change[8 * i:8 * i + len(xs)]).sum().backward()
            total += loss.item() / 2
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        mean = total if mean is None else 0.98 * mean + 0.02 * total
        if step % 10 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % args.look == 0 or step == args.steps:
            say, right = look()
            log.append({"step": step, "loss": mean, "first look": right[0], "second look": right[1]})
            print(f"step {step}: loss {mean:.3f}; {say}; {(time.time() - t0) / step:.2f} s per step", flush=True)
            model.save_pretrained(out / "model")
            tok.save_pretrained(out / "model")
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


if __name__ == "__main__":
    main()
