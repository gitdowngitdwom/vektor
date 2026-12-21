"""Zip: a learned dense code over Qwen's own pieces, read by frozen Qwen.

cram.py finds, card by card, K vectors that frozen Qwen reads back (gradient descent through Qwen for
every card). Zip learns to write such vectors in one pass. An encoder reads the card as Qwen's own
token pieces (what the spelled protocol delivers; here the true pieces) and writes K vectors into
Qwen's input space. Qwen, frozen, gets "Message: <K vectors>" and must repeat the card word for word
and answer its questions. Training cards use training words only; the test cards use held-out words.
A code over pieces rather than words should carry new words as well as known ones, and K vectors for
a 68-piece card is 68/K pieces per vector.

Encoder (trained, about 20M numbers): Qwen's input embeddings of the card's pieces (frozen) ->
Linear(896->d) + learned positions -> a pre-norm transformer encoder over the pieces -> K learned
queries, each block self-attention among the queries then cross-attention to the pieces ->
LayerNorm -> Linear(d->896) times a learned scale (it starts at the typical size of one number of a
Qwen word embedding).

    python3 gpu_lock.py -- python3 -I -u zip.py --k 8 --out runs/zip-k8

The final evaluation is cram.py's: for 64 held-out-word and 64 training-word cards, every question
answered from the vectors, from Qwen's repeat of the card, from the card as text, and from the next
card's vectors; and the repeat itself (whole cards word for word, facts whose sentence survives).
During training, every --eval-every steps: the teacher-forced losses on 64 held-out-word cards.
"""
import argparse, json, math, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

import run
from run import POST, Receiver
from cards import RECON_QUESTION
from hub import MODELS
from open_hub import eval_set, make_ex, vocab
from cram import card_questions, evaluate, per_example_ce


class ZipEncoder(nn.Module):
    def __init__(self, emb_dim, k, emb_std, d=512, enc_layers=2, query_layers=4, heads=8, max_len=256):
        super().__init__()
        self.inp = nn.Linear(emb_dim, d)
        self.pos = nn.Embedding(max_len, d)
        layer = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer(), enc_layers, enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.randn(k, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, query_layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, emb_dim)
        nn.init.normal_(self.out.weight, std=1.0 / math.sqrt(d))
        nn.init.zeros_(self.out.bias)
        self.scale = nn.Parameter(torch.tensor(float(emb_std)))

    def forward(self, emb, mask):
        """emb [B, T, 896] float32, mask [B, T] True at real pieces -> [B, K, 896] float32."""
        b, t, _ = emb.shape
        x = self.inp(emb) + self.pos(torch.arange(t, device=emb.device))[None]
        x = self.enc(x, src_key_padding_mask=~mask)
        y = self.dec(self.queries[None].expand(b, -1, -1), x, memory_key_padding_mask=~mask)
        return self.out(self.norm(y)) * self.scale


def pieces(R, exs):
    ids = [torch.tensor(R.ids(" " + ex.card)) for ex in exs]
    emb = R.emb(pad_sequence(ids, batch_first=True).to(R.device)).float()
    mask = pad_sequence([torch.ones(len(i), dtype=torch.bool) for i in ids], batch_first=True).to(R.device)
    return emb, mask


def losses(R, exs, msgs, qa_per_card):
    """Mean cross-entropy of the repeat and of the questions (qa_per_card of each card's, at random)."""
    pre = R.embed(R.pre_ids)
    ctx = [torch.cat([pre, m.to(R.dtype)]) for m in msgs]
    rec = per_example_ce(R, ctx, [R.ids(POST.format(q=RECON_QUESTION)) + R.ids(" " + ex.card) + [R.eos] for ex in exs],
                         [R.ids(" " + ex.card) + [R.eos] for ex in exs]).mean()
    items = []
    for i, ex in enumerate(exs):
        qs = card_questions(ex)
        items += [(i, q, a) for q, a, _, _ in (random.sample(qs, qa_per_card) if qa_per_card < len(qs) else qs)]
    qa = per_example_ce(R, [ctx[i] for i, _, _ in items], [R.ids(POST.format(q=q)) + R.ids(" " + a) + [R.eos] for _, q, a in items],
                        [R.ids(" " + a) + [R.eos] for _, q, a in items]).mean()
    return rec, qa


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", type=int, default=8, help="vectors per card")
    p.add_argument("--people", default="2", help="people per training card, e.g. 2 or 2,3,4")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--qa-per-card", type=int, default=8, help="questions per card per step (a 2-person card has 8)")
    p.add_argument("--recon-weight", type=float, default=1.0)
    p.add_argument("--qa-weight", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--enc-layers", type=int, default=2)
    p.add_argument("--query-layers", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-cards", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--receiver", default="Q")
    p.add_argument("--eval-only", action="store_true",
                   help="the final evaluation again (cram.evaluate as it is now, reworded questions included) "
                        "with --out's zip.pt and config.json; writes results-eval.json")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.eval_only:  # the encoder as it was trained
        trained = json.loads((out / "config.json").read_text())
        for key in ("k", "d", "enc_layers", "query_layers", "receiver", "eval_cards", "people", "seed"):
            setattr(args, key, trained[key])
        args.steps = 0
    else:
        (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    vals = vocab()
    people = [int(x) for x in args.people.split(",")]
    test_cards = eval_set(vals["test"], 300, 2, 10_000)[:args.eval_cards]
    train_cards = eval_set(vals["train"], 300, 2, 10_000)[:args.eval_cards]

    device = run.pick_device()
    R = Receiver(MODELS[args.receiver], torch.bfloat16, device)
    emb_std = R.emb.weight.float().std().item()
    E = ZipEncoder(R.dim, args.k, emb_std, args.d, args.enc_layers, args.query_layers).to(device)
    if args.eval_only:
        E.load_state_dict(torch.load(out / "zip.pt", map_location=device))
    n_params = sum(x.numel() for x in E.parameters())
    opt = torch.optim.AdamW(E.parameters(), lr=args.lr, weight_decay=0.01)
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s / max(args.steps, 1), 1.0)))))
    print(f"zip: K={args.k}, {n_params / 1e6:.1f}M encoder numbers, people {people}, batch {args.batch}", flush=True)

    R.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rng = random.Random(args.seed + 1)
    log = open(out / "log.jsonl", "a" if args.eval_only else "w")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        R.model.train()  # Qwen2 has no dropout: train() only turns on checkpointing
        E.train()
        exs = [make_ex(rng, vals["train"], rng.choice(people), 0.0) for _ in range(args.batch)]
        emb, mask = pieces(R, exs)
        msgs = E(emb, mask)
        rec, qa = losses(R, exs, msgs, args.qa_per_card)
        loss = args.recon_weight * rec + args.qa_weight * qa
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(E.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            row = {"step": step, "recon": round(rec.item(), 4), "qa": round(qa.item(), 4),
                   "msg_norm_vs_emb": round(msgs.norm(dim=-1).mean().item() / R.embed_norm, 2),
                   "s_per_step": round((time.time() - t0) / step, 3)}
            if device.type == "mps":
                row["gpu_gib"] = round(torch.mps.driver_allocated_memory() / 2**30, 2)
            eta = (args.steps - step) * (time.time() - t0) / step / 60
            print(f"step {step:5d}  recon {row['recon']:.3f}  qa {row['qa']:.3f}  norm {row['msg_norm_vs_emb']}  "
                  f"{row['s_per_step']:.2f}s/step  eta {eta:.0f} min", flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            R.model.eval()
            E.eval()
            with torch.no_grad():
                checks = {}
                for tag, cards in (("held-out", test_cards), ("training", train_cards)):
                    parts = []
                    for i in range(0, len(cards), 16):
                        emb, mask = pieces(R, cards[i:i + 16])
                        parts.append(losses(R, cards[i:i + 16], E(emb, mask), 8))
                    checks[f"{tag} recon"] = round(sum(r.item() for r, _ in parts) / len(parts), 4)
                    checks[f"{tag} qa"] = round(sum(q.item() for _, q in parts) / len(parts), 4)
            print(f"  eval@{step}: " + "  ".join(f"{k}={v:.3f}" for k, v in checks.items()), flush=True)
            log.write(json.dumps({"step": step, "eval": checks}) + "\n")
            log.flush()
            torch.save(E.state_dict(), out / "zip.pt")
    log.close()

    R.model.gradient_checkpointing_disable()
    R.model.eval()
    E.eval()
    results = {}
    with open(out / ("answers-eval.jsonl" if args.eval_only else "answers.jsonl"), "w") as rows, torch.no_grad():
        for tag, cards in (("held-out words, 2 people", test_cards), ("training words, 2 people", train_cards)):
            msgs = torch.cat([E(*pieces(R, cards[i:i + 16])) for i in range(0, len(cards), 16)])
            res = evaluate(R, cards, {("zip", args.k): msgs.float()}, {}, rows)
            results[tag] = res[f"zip:{args.k}"]
    results["encoder numbers"] = n_params
    if not args.eval_only:
        results["train_minutes"] = round((time.time() - t0) / 60, 1)
    (out / ("results-eval.json" if args.eval_only else "results.json")).write_text(json.dumps(results, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
