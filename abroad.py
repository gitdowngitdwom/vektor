"""Does practice carry over? Qwen has practised reading on Wikipedia questions that take two texts (reply.py, runs/reply-reader). Here it gets the questions of biomedical experts (data/mrqa), the right abstract in front of it: as it was
downloaded, after that practice, and after that practice when it may not say "nothing". On the CPU, five minutes.

    python3 -I abroad.py --out runs/abroad
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import grade
from vote import PROMPTS
from want import VOCABULARIES


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/abroad")
    p.add_argument("--practised", default="runs/reply-reader/answerer.pt")
    args = p.parse_args()
    import torch
    import writer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out, z, rng = Path(args.out), json.loads(Path("data/mrqa/bioasq.json").read_text()), np.random.default_rng(0)
    out.mkdir(parents=True, exist_ok=True)
    some = [{"q": x["q"], "gold": x["a"], "text": z["texts"][min(x["texts"])]} for x in z["questions"]]
    tok, model = AutoTokenizer.from_pretrained(VOCABULARIES["Q"]), AutoModelForCausalLM.from_pretrained(VOCABULARIES["Q"], dtype=torch.float32).eval()
    enc, eos, res, each = lambda t: tok(t, add_special_tokens=False)["input_ids"], tok.eos_token_id, {}, {}

    def tell(what, rows, never=None):
        said, order = [None] * len(rows), sorted(range(len(rows)), key=lambda i: len(rows[i]))
        for c in range(0, len(order), 8):
            part = order[c:c + 8]
            w = max(len(rows[i]) for i in part)
            with torch.no_grad():
                got = model.generate(input_ids=torch.tensor([[eos] * (w - len(rows[i])) + rows[i] for i in part]), attention_mask=torch.tensor([[0] * (w - len(rows[i])) + [1] * len(rows[i]) for i in part]), max_new_tokens=20, do_sample=False,
                                     temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=eos, eos_token_id=eos, **({"bad_words_ids": never} if never else {}))[:, w:]
            for i, g in zip(part, got):
                said[i] = tok.decode(g, skip_special_tokens=True).split("\n")[0].strip()
        each[what] = np.array([float(grade(s, x["gold"])[0]) for s, x in zip(said, some)])
        res[what] = {"right": float(each[what].mean()), "says nothing": float(np.mean([s.lower().startswith("nothing") for s in said])), "said": said}
        if len(each) > 1:
            d = 100 * (each[what] - next(iter(each.values())))
            m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
            res[what]["minus as downloaded"] = f"{d.mean():+.1f} ({np.percentile(m, 2.5):.1f} to {np.percentile(m, 97.5):.1f})"
        print(f"{what}: {res[what]['right']:.1%} right, says nothing in {res[what]['says nothing']:.1%}; {res[what].get('minus as downloaded', '')}", flush=True)
    head, tail = PROMPTS["three"]
    tell("as downloaded", [enc(head) + enc(" " + x["text"])[:700] + enc(tail.format(q=x["q"])) for x in some])
    writer.add(model, 16, torch.device("cpu"), torch.load(args.practised)["lora"])
    rows = [enc(x["text"])[:700] + enc(f"\nQuestion: {x['q']}\nAnswer:") for x in some]
    tell("practised", rows)
    tell("practised, and it may not say nothing", rows, [enc(t) for t in (" nothing", " Nothing", "nothing")])
    (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("done", flush=True)


if __name__ == "__main__":
    main()
