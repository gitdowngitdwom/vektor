"""Practice with questions that people wrote, and with both of their steps.

On 1 January 2027 we looked where plans for HotpotQA's questions fail (first_steps.py). SmolLM2 has the first text among those that it reads in 95 of 100, and still the name that leads on is right in 57 only. With the right name the plan ends right in 67%, without it
in 25%. Nobody has ever practised such first steps. Qwen learned to ask from MuSiQue's questions, which were put together from single ones, and speaks their jargon: asked who produced the sitcom starring Janet Dibley, it begins with "Janet Dibley: spouse".

HotpotQA's training set has 29,759 questions that truly need two steps (data/hotpot/make.py), and for each of them both are known: the first text, and the name in it that leads to the second one; the second text, and the answer. What nobody has written down is the
question in between.

  --make     the questions. Left out is every one whose first or second text any question of the dev set needs, for from there come all tests, those to come as well
  --asks     the bigger Qwen (1.5 billion) puts both steps into words, each by itself. It does not have to solve anything: the whole question, the text of this step and what should come out of it are in front of it, and five examples that we wrote
  --checks   the small Qwen gets only such a question and its text. The right name has to be among its first three answers, the right answer among its first two, or the whole question is left out. (Not the first one: many a first step cannot be decided by the first text alone.
             "Which film did Donna Gigliotti produce in 2008?" It names four, without a year; only the second text tells.) What is left gets what MuSiQue's steps have, too: the words of it that the asker should point at (converse.py), and what its signs for the search should say
  --says     what the asker says in these steps today, before it has practised them, mistakes included: who listens to it should be used to that

    for n in make asks checks says; do python3 -I people.py --out runs/people --$n; done      # an hour, most of it for --asks
    python3 -I onelook.py --out runs/people-both --run runs/converse-3 --speaks runs/knows --knows --with-words --people runs/people --steps 1000      # Qwen and SmolLM2 practise together, half of the time with these
    python3 -I alone.py --out runs/people-alone --start runs/alone --people runs/people --steps 1000      # and the Qwen that does everything by itself, and that looks where SmolLM2 points
"""
import argparse, gc, json, random, re, sys, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

WHOSE = ("people's questions, first step", "people's questions, second step")
TASKS = ("A question that needs two steps is taken apart. Here is the first step: a short question of its own, in the words of the whole question.\n\n", "A question that needs two steps is taken apart. Here is the second step: a short question of its own, in the words of the whole question.\n\n")
TAUGHT = (("How long is the tributary that the Grand Street Bridge crosses over?", "Grand Street Bridge: The Grand Street Bridge is a swing bridge between the New York City boroughs of Brooklyn and Queens. The bridge crosses Newtown Creek, and opened in December 1902.", "Newtown Creek",
           "Newtown Creek: Newtown Creek, a 3.5 mi long tributary of the East River, is an estuary that forms part of the border between the boroughs of Brooklyn and Queens.", "3.5 mi", "Which tributary does the Grand Street Bridge cross over?", "How long is Newtown Creek?"),
          ("What was the army rank of Mildred Gale's grandson?", "Mildred Gale: Mildred Gale (1671–1701), born Mildred Warner in the Colony of Virginia, was the paternal grandmother of George Washington, the first president of the United States.", "George Washington",
           "George Washington: He served as Commander-in-Chief of the Continental Army during the American Revolutionary War.", "Commander-in-Chief", "Who was Mildred Gale's grandson?", "What was the army rank of George Washington?"),
          ("Who produced the American computer-animated science fiction comedy film in which Jessie Flower acted?", "Jessie Flower: Jessica \"Jessie\" Flower is an American voice actress. Jessie has been in several movies, including \"Meet the Robinsons\" and \"Over the Hedge\".", "Meet the Robinsons",
           "Meet the Robinsons: Meet the Robinsons is a 2007 American computer-animated science fiction comedy film produced by Walt Disney Animation Studios.", "Walt Disney Animation Studios", "In which American computer-animated science fiction comedy film has Jessie Flower acted?", "Who produced Meet the Robinsons?"),
          ("What is the position of the footballer that won the PFA Players' Player of the Year award in 2017?", "PFA Players' Player of the Year: The award is given to the player who is adjudged to have been the best of the year in English football. The winner in 2017 was N'Golo Kanté.", "N'Golo Kanté",
           "N'Golo Kanté: N'Golo Kanté is a French professional footballer who plays as a defensive midfielder for English club Chelsea.", "defensive midfielder", "Which footballer won the PFA Players' Player of the Year award in 2017?", "What is the position of N'Golo Kanté?"),
          ("Loring Mandel's notable works include a TV movie that delves into the psychology of who?", "Loring Mandel: Loring Mandel is an American playwright and screenwriter whose notable works include the TV movie \"Conspiracy\".", "Conspiracy",
           "Conspiracy (2001 film): The film delves into the psychology of Nazi officials involved in the \"Final Solution of the Jewish Question\" during World War II.", "Nazi officials", "Which TV movie is one of Loring Mandel's notable works?", "Conspiracy delves into the psychology of who?"))


def make(args, out):
    import torch
    from real import norm
    from second import named
    rng, key = random.Random(0), lambda e, t: f"{t}: {e['texts'][t]}"
    pool, dev = (json.loads(Path(f"data/hotpot/steps-{side}.json").read_text()) for side in ("train", "dev"))
    kept, asked = {key(e, t) for e in dev for t in (e["start"], e["end"])}, {e["q"] for e in dev} | {x[0] for x in TAUGHT}
    left = [e for e in pool if key(e, e["start"]) not in kept and key(e, e["end"]) not in kept and e["q"] not in asked and e["others"]]

    def chain(e):
        first, second, others = key(e, e["start"]), key(e, e["end"]), [key(e, t) for t in e["others"]]
        name = named(e["texts"][e["start"]], e["end"])
        turn = lambda known, text, a: {"known": known, "ask": "", "text": -1, "passage": text, "a": a, "words": [], "names": [], "wrong": [t for t in others if norm(a) not in norm(t)]}   # (a wrong text in which the right name stands would be no lesson)
        return {"q": e["q"], "gold": [e["a"]], "known": [name, e["a"].strip(" .")], "turns": [turn([], first, name), turn([name], second, e["a"])]}
    rng.shuffle(left)
    watched, practice, seen = left[:args.watch], [], {key(e, t) for e in left[:args.watch] for t in (e["start"], e["end"])}
    for e in left[args.watch:]:
        if len(practice) < args.many and key(e, e["start"]) not in seen and key(e, e["end"]) not in seen:
            practice.append(e)
    some = {"practice": [c for c in map(chain, practice) if all(t["wrong"] for t in c["turns"])], "watched": [c for c in map(chain, watched) if all(t["wrong"] for t in c["turns"])]}
    keep(out, some)
    print(f"{len(pool)} questions, {len(left)} of them share no text with the dev set; {len(some['practice'])} to practise on, {len(some['watched'])} watched", flush=True)


def keep(out, z):
    import torch
    torch.save(z, out / "chains.pt.new")
    (out / "chains.pt.new").replace(out / "chains.pt")


def asks(args, out):
    """Both steps of every question in words, each by itself: in front of the one who writes are the whole question, the text of this step and what should come out of it (at the first step it does not see the last answer, so it cannot give it away). What the
    examples say is read only once."""
    import torch
    from quote import around
    from room import Room, share_heads
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from want import VOCABULARIES
    share_heads()
    z, t0 = torch.load(out / "chains.pt", weights_only=False), time.time()
    dev = torch.device("cpu" if args.cpu else "mps" if torch.backends.mps.is_available() else "cuda")
    tok, model = AutoTokenizer.from_pretrained(VOCABULARIES[args.who]), AutoModelForCausalLM.from_pretrained(VOCABULARIES[args.who], dtype=torch.bfloat16).to(dev).eval()
    enc, eos, line = lambda t: tok(t, add_special_tokens=False)["input_ids"], tok.eos_token_id, {i for i in range(len(tok)) if "\n" in tok.decode([i]) or "?" in tok.decode([i]) or tok.decode([i]).startswith("<|end")}   # (a question is at its end where its mark stands)

    def shown(k, q, text, name, a):
        return f"Whole question: {q}\nText: {text}\nThe part of it{f' about {name}' if k else ''} whose answer is \"{a if k else name}\":"
    begun = []
    with torch.no_grad():
        for k in (0, 1):
            head = enc(TASKS[k] + "".join(f"{shown(k, x[0], x[3] if k else x[1], x[2], x[4])} {x[5 + k]}\n\n" for x in TAUGHT))
            begun.append((len(head), DynamicCache()))
            model.model(input_ids=torch.tensor([head], device=dev), past_key_values=begun[k][1], use_cache=True)
    for side in ("watched", "practice"):
        chains = z[side] = z[side][:args.few or (args.only if side == "practice" else None) or None]
        if side == "watched" and all("asked" in c for c in chains):   # (written down already, before somebody stopped)
            continue
        rows = {(i, k): enc(shown(k, c["q"], around(c["turns"][k]["passage"], [c["turns"][k]["a"]], 2), c["turns"][0]["a"], c["turns"][1]["a"])) for i, c in enumerate(chains) for k in (0, 1)}
        wrote, hands = {}, []
        for k in (0, 1):
            order = sorted((x for x in rows if x[1] == k and len(rows[x]) <= 480), key=lambda x: len(rows[x]))
            hands += [(k, order[c:c + args.at_once]) for c in range(0, len(order), args.at_once)]
        for n, (k, part) in enumerate(hands):
            part = part + [part[-1]] * (args.at_once - len(part))
            w, (far, first) = max(len(rows[x]) for x in part), begun[k]
            w += -w % 32
            seen, ids = DynamicCache(), torch.tensor([[eos] * (w - len(rows[x])) + rows[x] for x in part], device=dev)
            on = torch.tensor([[1] * far + [0] * (w - len(rows[x])) + [1] * len(rows[x]) for x in part], device=dev)
            got, alive = [[] for _ in part], [True] * len(part)
            with torch.no_grad():
                for l, x in enumerate(first.layers):
                    seen.update(x.keys.expand(len(part), -1, -1, -1), x.values.expand(len(part), -1, -1, -1), l)
                at, full, spots = (on.cumsum(1) - 1)[:, -ids.shape[1]:], torch.cat([on, on.new_ones(len(part), 32)], 1).bool(), torch.arange(on.shape[1] + 32, device=dev)
                for j in range(32):
                    if j == 1:
                        seen, at = Room(seen, 1, 32), at[:, -1:]
                    last = model.lm_head(model.model(input_ids=ids, attention_mask=on if not j else (full & (spots < on.shape[1] + j))[:, None, None], position_ids=at + j, past_key_values=seen.step(on.shape[1] + j - 1) if j else seen, use_cache=True).last_hidden_state[:, -1])
                    for r, t in enumerate(last.argmax(-1).tolist()):
                        if alive[r]:
                            got[r].append(t)
                            alive[r] = t != eos and t not in line
                    if not any(alive):
                        break
                    ids = torch.tensor([[g[-1]] for g in got], device=dev)
            wrote.update((x, m[1]) for x, g in zip(part, got) for m in [re.match(r"\s*([^\n?]+\?)", tok.decode(g))] if m)   # (what is no question does not count)
            del seen
            if dev.type == "mps":   # (every new word makes the memory of all rows anew, one piece longer, and the card keeps the old ones: with 32 rows, and another job on the processor, this Mac began to swap)
                torch.mps.empty_cache()
            if n % 50 == 0 or n + 1 == len(hands):
                print(f"  {side}: {n + 1} of {len(hands)} hands, {(time.time() - t0) / 60:.1f} minutes", flush=True)
        for i, c in enumerate(chains):
            c["asked"] = (wrote[i, 0], wrote[i, 1]) if wrote.get((i, 0)) and wrote.get((i, 1)) else None
        keep(out, z)
    for c in z["watched"][:args.show]:
        print(f"  {c['q']}\n     {c.get('asked')}   [{c['turns'][0]['a']}; {c['turns'][1]['a']}]")


def checks(args, out):
    """Is a step asked well? Somebody who knows nothing else answers it from its text. Then the words of it that the asker should point at, and what it has in mind for the search when it is told this question: the same as for MuSiQue's steps."""
    import torch
    from alone import lone
    from converse import ASKING, WAYS, Asker, plain
    from real import grade, norm
    from reply import ASK, Signs
    from threads import several
    z, t0 = torch.load(out / "chains.pt", weights_only=False), time.time()
    texts = torch.load("runs/converse-3/chains.pt", weights_only=False)["texts"][::20 if args.few else 1]
    many, often = len(texts), Counter(w for t in texts for w in set(plain(t)))
    del texts
    B, kinds = lone(args.reader, args.cpu), {}
    for side in ("watched", "practice"):
        fine = []
        for c in z[side]:
            if not c.get("asked"):
                kinds["nothing that can be read"] = kinds.get("nothing that can be read", 0) + 1
                continue
            (one, two), (first, second) = c["asked"], c["turns"]
            stands = lambda a, t: f" {norm(a)} " in f" {norm(t)} "
            why = "the name stands in the first step" if stands(first["a"], one) else "the last answer stands in the first step" if stands(second["a"], one) and not stands(second["a"], c["q"]) else "the name is missing in the second step" if not stands(first["a"], two) else "the answer stands in the second step" if stands(second["a"], two) else \
                "the first step has nothing to do with the question" if not {w for w in plain(one) if w not in ASKING and often[w] < 0.1 * many} & set(plain(c["q"])) else "the first step is the whole question" if len(set(plain(c["q"])) & set(plain(one))) > 0.85 * len(set(plain(c["q"]))) else \
                "too long" if max(len(one.split()), len(two.split())) > 40 else ""
            if why:
                kinds[why] = kinds.get(why, 0) + 1
                continue
            for t, ask in zip(c["turns"], (one, two)):   # (as in converse.py)
                here, there = set(plain(" ".join([c["q"], *t["known"]]))), set(plain(t["passage"]))
                words = [w for w in dict.fromkeys(plain(ask)) if w in here and (often[w] < 0.1 * many or w in ASKING)]
                t.update(ask=ask, words=words, names=[w for w in words if w in there and often[w] < 0.01 * many])
            fine.append(c)
        jobs = [(ASK, {"name": " ".join(t["names"]), "q": t["ask"], "short": "", "whole": "", "known": [], "of": 0}, t["passage"]) for c in fine for t in c["turns"]]
        right = [any(grade(a, [t["a"]])[0] for a, *_ in said[:3 - n % 2]) for n, (said, t) in enumerate(zip(several(B, jobs, 3), (t for c in fine for t in c["turns"])))]
        ok = [all(right[2 * i:2 * i + 2]) for i in range(len(fine))]
        for i, c in enumerate(fine):
            if not ok[i]:
                k = f"not answered: {' and '.join(w for w, r in zip(('the first', 'the second'), right[2 * i:2 * i + 2]) if not r)} step"
                kinds[k] = kinds.get(k, 0) + 1
        print(f"  {side}: of {len(z[side])} questions {len(fine)} can be read, in {sum(ok)} the right answers are among the first ones in both steps (first {sum(right[::2]) / max(1, len(fine)):.1%}, second {sum(right[1::2]) / max(1, len(fine)):.1%}); {(time.time() - t0) / 60:.1f} minutes", flush=True)
        z[side] = [c for c, v in zip(fine, ok) if v]
    del B
    gc.collect()
    about = SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    A = Asker(about, torch.load("runs/converse/asker.pt", weights_only=False))
    signs = Signs(None, A.dev, torch.load("runs/converse/knower.pt", weights_only=False)["signs"], parts=24)
    with torch.no_grad():
        for side in ("watched", "practice"):
            some = [t for c in z[side] for t in c["turns"]]
            for c in range(0, len(some), 1024):
                part = some[c:c + 1024]
                for t, v in zip(part, signs.numbers(torch.stack([g["mind"] for g in A.looks([(t["ask"], []) for t in part])]).float().to(A.dev)).flatten(1).cpu()):
                    t["sought"] = v.half().clone()
    keep(out, z)
    print("left out: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda v: -v[1])), flush=True)
    for c in random.Random(1).sample(z["practice"], min(8, len(z["practice"]))):
        print(f"  {c['q']}\n" + "\n".join(f"     {k}: {t['ask']} -> {t['a']}   [{' '.join(t['words'])}]" for k, t in enumerate(c["turns"], 1)))


def says(args, out):
    """What the asker says in all of these steps, now and then with the name in sight, mostly as in a plan."""
    import torch
    from converse import WAYS, Asker
    from three import says as looks
    z, t0, rng = torch.load(out / "chains.pt", weights_only=False), time.time(), random.Random(0)
    about = SimpleNamespace(**{**json.loads(Path("runs/converse/config.json").read_text())["converse"], "cpu": args.cpu, "ways": ";".join(WAYS)})
    A = Asker(about, torch.load(args.asker, weights_only=False))
    for side in ("watched", "practice"):
        some = [{"q": c["q"], **t, "turn": t} for c in z[side] for t in c["turns"]]
        for c in range(0, len(some), 1024):
            part = some[c:c + 1024]
            plan = [side == "watched" or bool(x["known"]) and rng.random() < args.plan for x in part]
            wrote = A.writes([(x["q"], [f"#{j}" for j in range(1, len(x["known"]) + 1)] if p else x["known"]) for x, p in zip(part, plan)])
            for x, g, (w, _) in zip(part, looks(A, part, plan), wrote):
                x["turn"]["now"] = g["names"], g["words"], g["wanted"].half().clone()
                x["turn"]["once"] = g["names"], g["words"], re.sub(r"#(\d)", lambda m: x["known"][int(m[1]) - 1] if 0 < int(m[1]) <= len(x["known"]) else m[0], w) or x["ask"]
            print(f"  {side}: {c + len(part)} of {len(some)} steps, {(time.time() - t0) / 60:.1f} minutes", flush=True)
    keep(out, z)
    for c in z["watched"][:6]:
        print(f"  {c['q']}\n" + "\n".join(f"     {k}: «{t['now'][1]}» / {t['once'][2]}   (right would be «{' '.join(t['words'])}» / {t['ask']})" for k, t in enumerate(c["turns"], 1)))


def steps(run, side):
    """These steps as onelook.py, knows.py and alone.py practise them: with the wrong texts of the same folder, and the other one of the two that are needed, as far as the answer does not stand there."""
    import torch
    from real import norm
    out = []
    for c in torch.load(Path(run) / "chains.pt", weights_only=False)[side]:
        for k, t in enumerate(c["turns"]):
            if "once" not in t or "sought" not in t:
                raise SystemExit(f"{run}: not ready (people.py --checks, --says)")
            other = c["turns"][1 - k]["passage"]
            out.append({"q": c["q"], **t, "wanted": t["now"][2].float(), "sought": t["sought"].float(), "long": 2, "hard": [other] if norm(t["a"]) not in norm(other) else [], "whose": WHOSE[k]})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    for step in ("make", "asks", "checks", "says"):
        p.add_argument(f"--{step}", action="store_true")
    p.add_argument("--many", type=int, default=8000, help="so many questions to practise on, before the checks")
    p.add_argument("--watch", type=int, default=200, help="and so many that are only watched; none of their texts is needed in practice")
    p.add_argument("--who", default="R", help="with --asks: who puts the steps into words")
    p.add_argument("--only", type=int, default=0, help="with --asks: only so many of the questions to practise on (0: all)")
    p.add_argument("--at-once", type=int, default=16)
    p.add_argument("--show", type=int, default=12)
    p.add_argument("--reader", default="runs/alone", help="with --checks: who answers them (alone.py)")
    p.add_argument("--asker", default="runs/converse-3/asker.pt", help="with --says")
    p.add_argument("--plan", type=float, default=0.7, help="so often the second step comes as in a plan (knows.py)")
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for step in ("make", "asks", "checks", "says"):
        if getattr(args, step):
            globals()[step](args, out)
    print("done", flush=True)


if __name__ == "__main__":
    main()
