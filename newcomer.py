"""A third model joins the conversation. In reply.py Qwen says with sixteen signs what it wants to know, and SmolLM2 has practised to feel them. LFM2, a model from another family, and a Qwen three times as big have never met either of them.
Can they use the same signs?

A newcomer reads practice questions, each behind the text that the one who asks has read, and is told which 64 numbers Qwen has sent for them. A straight map in closed form, from its own state at the end of a question to these numbers, is
all that it learns. Nothing changes on SmolLM2's side; it does not know who is speaking.

    python3 -I newcomer.py --who L --cpu     # LiquidAI/LFM2-350M: it reads for a quarter of an hour, then the 300 questions of the test, with the right text in front of SmolLM2
    python3 -I newcomer.py --who R --cpu     # Qwen2.5-1.5B-Instruct, twenty minutes
    python3 -I newcomer.py --who B --cpu     # for comparison a search model, which has a vector for every question, but nothing to say about it
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reply import SIGNS, Answerer

MODELS = {"L": "LiquidAI/LFM2-350M", "R": "Qwen/Qwen2.5-1.5B-Instruct", "Q": "Qwen/Qwen2.5-0.5B-Instruct", "B": "BAAI/bge-small-en-v1.5"}


def states(who, some, texts, at_once=8):
    """The state at the end of every question behind its text, in the middle and further up [questions, depths * size]."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if who == "B":   # not a language model: a search model, and the vector that it gives a question
        from names import embedder
        return embedder("bge", torch.device("cpu"))([x["q"] for x in some], True).float() * 384 ** 0.5
    tok, model = AutoTokenizer.from_pretrained(MODELS[who]), AutoModelForCausalLM.from_pretrained(MODELS[who], dtype=torch.float32).eval()
    first = [tok.bos_token_id] if who == "L" else []
    rows = [first + tok(f"Message: {texts[x['start']][:1600]}\nQuestion: {x['q']}\nAnswer:", add_special_tokens=False)["input_ids"] for x in some]
    n = model.config.num_hidden_layers
    depths, order, out, t0 = [round(n * f) for f in (0.5, 0.67, 0.75, 0.83)], sorted(range(len(rows)), key=lambda i: len(rows[i])), [None] * len(rows), time.time()
    with torch.no_grad():
        for c in range(0, len(order), at_once):
            part = order[c:c + at_once]
            w = max(len(rows[i]) for i in part)
            ids, on = torch.tensor([rows[i] + [tok.eos_token_id] * (w - len(rows[i])) for i in part]), torch.tensor([[1] * len(rows[i]) + [0] * (w - len(rows[i])) for i in part])
            h = model.model(input_ids=ids, attention_mask=on, use_cache=False, output_hidden_states=True).hidden_states
            each, end = torch.arange(len(part)), torch.tensor([len(rows[i]) - 1 for i in part])
            m = torch.cat([F.layer_norm(h[d][each, end].float(), (h[d].shape[-1],)) for d in depths], 1).half()
            for i, v in zip(part, m):
                out[i] = v.clone()
            if c % 800 == 0:
                print(f"  {MODELS[who]}, state before the layers {depths} of {n}: {c + len(part)} of {len(rows)} questions, {(time.time() - t0) / 60:.1f} minutes", flush=True)
    return torch.stack(out)


def straight(X, Y, ridge):
    """A straight map in closed form [rows, numbers] -> [rows, numbers]."""
    import torch
    mean, std, usual = X.mean(0), X.std(0).clamp(min=1e-6), Y.mean(0)
    x = (X - mean) / std
    A = x.T @ torch.linalg.solve(x @ x.T + ridge * torch.eye(len(x)), Y - usual)
    return lambda new: (new - mean) / std @ A + usual


def closed(X, Y, ridge):
    """The same map in its parts, for whoever wants to go on from it: what is usual, how wide, the map, and what is always added."""
    import torch
    mean, std, usual = X.mean(0), X.std(0).clamp(min=1e-6), Y.mean(0)
    x = (X - mean) / std
    A = x.T @ torch.linalg.solve(x @ x.T + ridge * torch.eye(len(x)), Y - usual)
    return mean, std, A, usual


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/newcomer")
    p.add_argument("--reply", default="runs/reply")
    p.add_argument("--who", default="L", choices=list(MODELS))
    p.add_argument("--into", default="12,16,20")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--questions", type=int, default=2000, help="so many practice questions that the newcomer reads")
    p.add_argument("--many", default="100,300,1000,2000", help="and learns its map from so many of them")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import torch
    from real import grade
    out, run, t0 = Path(args.out), Path(args.reply), time.time()
    out.mkdir(parents=True, exist_ok=True)
    z = torch.load(run / "questions.pt", weights_only=False)
    rest, test = [x for x in z["practice"] if not x["watched"]], z["test"]
    pick = torch.randperm(len(rest), generator=torch.Generator().manual_seed(7))[:args.questions].tolist()
    f = out / f"{args.who}.pt"
    if not f.exists():
        torch.save({"practice": states(args.who, [rest[i] for i in pick], z["texts"]), "test": states(args.who, test, z["library"])}, f)
    has = {k: v.float() for k, v in torch.load(f).items()}
    speaks, args.ways = args.who, SIGNS
    args.who = "S"
    A = Answerer(args, z, torch.load(run / "answerer.pt"))
    with torch.no_grad():
        told, own = (A.signs.numbers(torch.stack([x["mind"] for x in some]).float().to(A.dev)).flatten(1).cpu() for some in ([rest[i] for i in pick], test))   # what Qwen sends for these questions
    size = told.std(0)

    def rounded(v):
        v = v.to(A.dev).view(len(v), A.signs.parts, -1)
        return A.signs.books[torch.arange(A.signs.parts, device=A.dev)[None], A.signs.kinds(v)].flatten(1), A.signs.kinds(v)
    A.felt_by = lambda jobs, spot: (torch.arange(len(jobs), device=A.dev), torch.full((len(jobs),), spot, device=A.dev), torch.stack([x["sent"] for _, _, x in jobs]).to(A.dev))
    res, rng = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}, np.random.default_rng(0)
    qwen, kinds = rounded(own)

    def answers(numbers):
        got = A.answers([(SIGNS, {**x, "sent": v}, z["library"][x["end"]]) for x, v in zip(test, numbers)], "test")
        return np.array([float(grade(said, x["gold"])[0]) for (said, *_), x in zip(got, test)]), [said for said, *_ in got]
    if "Qwen" not in res:
        right, said = answers(qwen)
        res["Qwen"] = {"right": float(right.mean()), "each": right.tolist(), "said": said}
    base = np.array(res["Qwen"]["each"])
    print(f"Qwen's own signs: {base.mean():.1%} right", flush=True)
    for n in [int(k) for k in args.many.split(",")]:
        cut, best = int(0.9 * n), None
        for ridge in (300.0, 1000.0, 3000.0, 10000.0, 30000.0):   # how strong the map is held back, from a tenth of its own questions
            off = float((((straight(has["practice"][:cut], told[:cut], ridge)(has["practice"][cut:n]) - told[cut:n]) / size) ** 2).mean())
            best = min(best or (off, ridge), (off, ridge))
        sent = straight(has["practice"][:n], told[:n], best[1])(has["test"])
        signs, mine = rounded(sent)
        right, said = answers(signs)
        d = 100 * (right - base)
        m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
        res[f"{speaks}, {n} questions"] = {"right": float(right.mean()), "minus Qwen": f"{d.mean():+.1f} ({np.percentile(m, 2.5):.1f} to {np.percentile(m, 97.5):.1f})", "tells of Qwen's numbers": 1 - float((((sent - own) / size) ** 2).mean() / (((own - told.mean(0)) / size) ** 2).mean()),
                                           "the same signs": float((mine == kinds).float().mean()), "ridge": best[1], "each": right.tolist(), "said": said}
        r = res[f"{speaks}, {n} questions"]
        print(f"{MODELS[speaks]}, map from {n} questions: {r['right']:.1%} right, minus Qwen {r['minus Qwen']}; it tells {r['tells of Qwen' + chr(39) + 's numbers']:.0%} of Qwen's numbers, {r['the same signs']:.1%} of the signs are the same; {(time.time() - t0) / 60:.1f} minutes", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("done", flush=True)


if __name__ == "__main__":
    main()
