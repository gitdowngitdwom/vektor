"""The rival for a conversation, after practice of its own: one model that has the whole folder in front of it.

In converse.py Qwen has the question and SmolLM2 the texts, and both have practised for days. Qwen alone, with all of the folder's some 20 passages in view and as it was downloaded, gets 10% of the 600 questions right. That is not a fair
rival. So here it practises on the same chains of questions: its folder in chance order, the question, and then it writes the answers of all steps, one after the other, and the last one counts. (Without the steps in between: --plain.)
In practice a folder has the passages that are needed and 6 to 18 others, in the test all of them.

    python3 -I solo.py --out runs/solo --learn      # some three hours
    python3 -I solo.py --out runs/solo --test       # the 600 questions of converse.py, half an hour
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from want import VOCABULARIES


class Reader:
    def __init__(self, args, state=None):
        import torch
        import writer
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from vote import PROMPTS
        self.dev, name = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps"), VOCABULARIES["Q"]
        self.tok, self.model = AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if args.cpu else torch.bfloat16).to(self.dev).eval()
        self.learned, self.eos, self.enc = writer.add(self.model, args.rank, self.dev, state), self.tok.eos_token_id, lambda t: self.tok(t, add_special_tokens=False)["input_ids"]
        self.front = lambda texts, q: self.enc(PROMPTS["one"][0]) + self.enc("\n\n".join(texts)) + self.enc(PROMPTS["three"][1].format(q=q))

    def answers(self, rows, most):
        """What it writes behind these rows, one at a time; it reads them in portions, so the table of its attention stays small."""
        import torch
        from transformers import DynamicCache
        out = []
        with torch.no_grad():
            for n, ids in enumerate(rows):
                pad = -len(ids) % 512   # (few sizes: the card keeps memory for every one of them)
                x, on = torch.tensor([[self.eos] * pad + ids], device=self.dev), torch.tensor([[0] * pad + [1] * len(ids)], device=self.dev)
                at, seen, got = (on.cumsum(1) - 1).clamp(min=0), DynamicCache(), []
                for a in range(0, x.shape[1], 256):
                    h = self.model.model(input_ids=x[:, a:a + 256], attention_mask=on[:, :a + 256], position_ids=at[:, a:a + 256], past_key_values=seen, use_cache=True).last_hidden_state[:, -1:]
                for k in range(most):
                    got.append(int(self.model.lm_head(h)[0, 0].argmax()))
                    if got[-1] == self.eos:
                        break
                    on = torch.cat([on, on[:, -1:]], 1)
                    h = self.model.model(input_ids=torch.tensor([[got[-1]]], device=self.dev), attention_mask=on, position_ids=at[:, -1:] + k + 1, past_key_values=seen, use_cache=True).last_hidden_state
                out.append(self.tok.decode([g for g in got if g != self.eos]).split("\n")[0].strip())
                if n % 4 == 0 and self.dev.type == "mps":
                    torch.mps.empty_cache()
        return out


def goal(c, args):
    """What should be written: the answers of all steps, the last one at last."""
    return c["gold"][0] if args.plain else "; ".join([t["a"].strip(" .") for t in c["turns"][:-1]] + [c["gold"][0]])


def folder(c, texts, rng, others):
    need = [t["text"] for t in c["turns"]]
    wrong = [t for t in dict.fromkeys(t for x in c["turns"] for t in x["wrong"]) if t not in need]
    some = list(dict.fromkeys(need)) + rng.sample(wrong, min(len(wrong), others))
    return [texts[t] for t in rng.sample(some, len(some))]


def learn(args, out):
    import torch
    import torch.nn.functional as F
    z, rng = torch.load(Path(args.converse) / "chains.pt"), random.Random(0)
    R, t0 = Reader(args), time.time()
    R.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW(R.learned.values(), lr=args.lr, weight_decay=0.01)
    chains = [c for c in z["practice"] for _ in range({3: 2, 4: 4}.get(len(c["turns"]), 1))]   # most have two steps; those of three come twice, those of four four times, as for the asker
    steps = args.steps or args.questions // args.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    pile, mean, log, watch = [], None, [], z["watched"][::args.every]

    def look():
        from real import grade
        R.model.eval()
        said = R.answers([R.front(folder(c, z["texts"], random.Random(i), 99), c["q"]) for i, c in enumerate(watch)], args.most)
        return float(np.mean([grade(a.split(";")[-1].strip(), c["gold"])[0] for a, c in zip(said, watch)])), said[:3]
    print(f"{len(chains)} questions to learn from, {steps} steps of {args.batch}; {len(watch)} watched", flush=True)
    for step in range(1, steps + 1):
        opt.zero_grad()
        R.model.train()
        for _ in range(args.batch):
            pile = pile or rng.sample(range(len(chains)), len(chains))
            c = chains[pile.pop()]
            ids, a = R.front(folder(c, z["texts"], rng, rng.randint(6, 18)), c["q"]), R.enc(f" {goal(c, args)}") + [R.eos]
            ids = ids[-(3584 - len(a)):] if len(ids) + len(a) > 3584 else ids
            row, n = ids + a[:-1], len(ids) - 1
            row = row + [R.eos] * (-len(row) % 256)
            h = R.model.model(input_ids=torch.tensor([row], device=R.dev), use_cache=False).last_hidden_state[0, n:n + len(a)]
            loss = F.cross_entropy(R.model.lm_head(h).float(), torch.tensor(a, device=R.dev))
            (loss / args.batch).backward()
            mean = loss.item() if mean is None else 0.98 * mean + 0.02 * loss.item()
        torch.nn.utils.clip_grad_norm_(R.learned.values(), 1.0)
        opt.step()
        sched.step()
        if R.dev.type == "mps":
            torch.mps.empty_cache()
        if step % 25 == 0:
            print(f"step {step} of {steps}: {mean:.3f}; {(time.time() - t0) / step:.2f} s per step", flush=True)
        if step % args.look == 0 or step == steps:
            right, some = look()
            log.append({"step": step, "loss": mean, "watched": right})
            print(f"  after {step} steps: {right:.1%} of the watched right; {some}", flush=True)
            torch.save({k: v.detach().cpu() for k, v in R.learned.items()}, out / "reader.pt")
            (out / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    print("done", flush=True)


def test(args, out):
    import torch
    from real import grade
    z, t0 = torch.load(Path(args.converse) / "chains.pt"), time.time()
    chains, R = z["test"][:args.few or None], Reader(args, torch.load(out / "reader.pt"))
    rows = [R.front([z["library"][t] for t in random.Random(i).sample(f, len(f))], c["q"]) for i, (c, f) in enumerate((c, sorted({t for x in c["turns"] for t in (x["text"], *x["wrong"])})) for c in chains)]   # (in the same order as converse.py --reads)
    said, long = R.answers(rows, args.most), np.array([len(c["turns"]) for c in chains])
    right = np.array([float(grade(a.split(";")[-1].strip(), c["gold"])[0]) for a, c in zip(said, chains)])
    res = {"right": float(right.mean()), **{f"{n} turns": float(right[long == n].mean()) for n in (2, 3, 4) if (long == n).any()}, "pieces": float(np.mean([len(r) for r in rows])), "each": right.tolist(), "said": said}
    print(f"Qwen alone, after practice, reads the whole folder: right {right.mean():.1%} (" + ", ".join(f"{n} turns {right[long == n].mean():.1%}" for n in (2, 3, 4) if (long == n).any()) + f"); {(time.time() - t0) / 60:.1f} minutes", flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--learn", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--converse", default="runs/converse", help="where the questions are")
    p.add_argument("--plain", action="store_true", help="only the last answer, without the steps in between")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--questions", type=int, default=6000)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--look", type=int, default=250)
    p.add_argument("--every", type=int, default=3, help="every so-manieth watched question is looked at")
    p.add_argument("--most", type=int, default=48)
    p.add_argument("--few", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    for step in ("learn", "test"):
        if getattr(args, step):
            about[step] = vars(args)
            (out / "config.json").write_text(json.dumps(about, indent=1))
            globals()[step](args, out)


if __name__ == "__main__":
    main()
