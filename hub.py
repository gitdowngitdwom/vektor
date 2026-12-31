"""Vektor hub: one shared message space; every model has its own writer and its own reader.

So far each pair of models needed its own translator (Qwen -> SmolLM2). With N models that is N^2
translators. Here a message is a sequence of hub codes: 512-dimensional vectors, normalized to
mean 0 and variance 1. Each model M has
    writer W_M: M's states (2/3 deep) at the last piece of each name and each value -> hub codes
    reader R_M: hub codes -> vectors in M's input-embedding space, which M reads in place of words
so any writer can talk to any reader: 2N small maps instead of N^2.

v15a's trained translator is already such a pair: its first Linear is Qwen's writer and its
LayerNorm + Linear is SmolLM2's reader (Q>S reproduces v15a exactly).

The question this script asks: is the hub a language or a private channel? SmolLM2 learns to WRITE
the hub by talking to itself (S>S through its existing reader), and Qwen learns to READ the hub by
listening to itself (Q>Q from its existing writer). The two new parts never meet in training.
Then S>Q is tested on first contact. If SmolLM2's writing and Qwen's reading agree without ever
having been trained together, the hub works like a shared language: a new model joins by learning
its own two maps, not one per partner.

    python3 gpu_lock.py -- python3 -u hub.py --learn WS RQ --pairs S>S Q>Q --out runs/h1-independent
    python3 gpu_lock.py -- python3 -u hub.py --learn WS --ws-init rosetta --steps 0 --init-hub runs/h1-independent --out runs/h2-rosetta

--ws-init rosetta fits SmolLM2's writer in closed form (ridge regression) to Qwen's codes for the same
cards: the newcomer learns by reading the same cards as a native speaker, with no gradient through
any model. --align-steps first points the new maps at the model's own word pieces (what made every
earlier channel start learning).

Evaluation (300 held-out questions, the same as run.py): every writer > reader pair, each with a
wrong-message control (another card's codes), plus how close SmolLM2's and Qwen's codes are for
the same card (cosine; nearest-code retrieval).
"""
import argparse, json, math, random, time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from cards import CHANCE, PREFIX, make_example, message_tokens
from run import DEMO, POST, PRE, Receiver, align_loss, is_correct, load_frozen, pick_device
from translator import source_norm

HUB = 512
MODELS = {"Q": "Qwen/Qwen2.5-0.5B-Instruct", "S": "HuggingFaceTB/SmolLM2-360M-Instruct",
          "L": "LiquidAI/LFM2-350M",   # a third family (convolution + attention hybrid), the newcomer
          "R": "Qwen/Qwen2.5-1.5B-Instruct", "U": "Qwen/Qwen2.5-7B-Instruct"}   # Qwen's bigger sisters: only as the reader, mostly on a rented card (real.py, asks.py, review.py, borrow.py)
NEEDS_BOS = {"L"}   # LFM2 is trained to see its start token first; Qwen and SmolLM2 have none
device = pick_device()


def plain_norm(x, eps=1e-5):
    """LayerNorm without parameters, as plain tensor ops. On the Apple GPU, nn.LayerNorm's backward
    returns stale memory as the weight gradient when its input needs no gradient (measured: the
    gradient equalled the previous backward's bias gradient value for value), so no learnable
    LayerNorm is used here."""
    x = x - x.mean(-1, keepdim=True)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class Writer(nn.Module):
    """A model's states -> hub codes."""

    def __init__(self, src_dim, hub=HUB):
        super().__init__()
        self.inp = nn.Sequential(source_norm(src_dim), nn.Linear(src_dim, hub))

    def forward(self, h):
        return plain_norm(self.inp(h))


class Reader(nn.Module):
    """Hub codes -> a model's input-embedding space, at the length of its word embeddings.
    gamma, beta and lin are v15a's out = [LayerNorm(512), Linear(512 -> dim)]."""

    def __init__(self, tgt_dim, tgt_norm, hub=HUB):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(hub))
        self.beta = nn.Parameter(torch.zeros(hub))
        self.lin = nn.Linear(hub, tgt_dim)
        self.tgt_norm = tgt_norm

    def forward(self, z):
        return F.normalize(self.lin(plain_norm(z) * self.gamma + self.beta), dim=-1) * self.tgt_norm


class FSQ(nn.Module):
    """Finite scalar quantization (Mentzer et al. 2023): each of d numbers is squashed into
    (-1, 1) and rounded to one of L levels, so a vector becomes d small integers: a 'word' from a
    vocabulary of L^d, with no codebook to learn or collapse. Gradients pass the rounding
    straight through."""

    def __init__(self, levels):
        super().__init__()
        self.register_buffer("span", (torch.tensor(levels, dtype=torch.float32) - 1) / 2)
        self.bits = float(torch.log2(torch.tensor(levels, dtype=torch.float64)).sum())

    def forward(self, x):
        b = torch.tanh(x) * self.span
        return (b + (torch.round(b) - b).detach()) / self.span

    def words(self, x):
        """The integers themselves (for counting and printing words)."""
        return torch.round(torch.tanh(x) * self.span).long()


class Codec(nn.Module):
    """One shared alphabet for every model: hub code (512) -> d numbers -> L levels each -> back to 512."""

    def __init__(self, levels, hub=HUB):
        super().__init__()
        self.down = nn.Linear(hub, len(levels))
        self.fsq = FSQ(levels)
        self.up = nn.Linear(len(levels), hub)

    def forward(self, z):
        return self.up(self.fsq(self.down(z)))

    def words(self, z):
        return self.fsq.words(self.down(z))


def parse_levels(spec):
    """'5x8' -> [5]*8; '7,7,5,5' -> [7, 7, 5, 5]."""
    if "x" in spec:
        level, count = spec.split("x")
        return [int(level)] * int(count)
    return [int(v) for v in spec.split(",")]


class Party(Receiver):
    """One frozen model in both roles. Reading reuses run.Receiver's prompt, loss and greedy decoding
    ("Message:" + vectors + "\\nQuestion: q\\nAnswer:"); the model is loaded once for both roles."""

    def __init__(self, key, depth, dtype):
        self.key = key
        self.tok, self.model = load_frozen(MODELS[key], dtype, device)
        self.device, self.dtype = device, dtype
        self.emb = self.model.get_input_embeddings()
        self.dim = self.model.config.hidden_size
        self.eos = self.tok.eos_token_id
        self.embed_norm = self.emb.weight.float().norm(dim=-1).mean().item()
        self.bos = [self.tok.bos_token_id] if key in NEEDS_BOS else []
        self.pre_ids, self.demo_pre_ids = self.bos + self.ids(PRE), self.bos + self.ids(DEMO + PRE)
        n = self.model.config.num_hidden_layers
        self.layer = min(round(depth * n), n - 1)
        self._unit_emb = None

    @property
    def unit_emb(self):
        if self._unit_emb is None:
            self._unit_emb = F.normalize(self.emb.weight.detach().float(), dim=-1)
        return self._unit_emb

    def answer_from_text(self, card, question):
        """The text baseline, with the start token for models that need one."""
        text = DEMO + PRE + " " + card + POST.format(q=question)
        return self.greedy(self.embed(self.bos + self.ids(text)))

    @torch.no_grad()
    def read_cards(self, cards):
        """States at the message positions (cards.message_tokens 'last-pieces'): [batch, 8, dim], and
        the token id at each position (for --align-steps)."""
        seqs = [self.bos + self.tok(PREFIX + c, add_special_tokens=False).input_ids for c in cards]
        width = max(map(len, seqs))
        ids = torch.tensor([q + [self.tok.pad_token_id] * (width - len(q)) for q in seqs], device=device)
        mask = torch.tensor([[1] * len(q) + [0] * (width - len(q)) for q in seqs], device=device)
        h = self.model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[self.layer].float()
        pos = [[i + len(self.bos) for i in message_tokens(self.tok, c, "last-pieces")] for c in cards]
        assert all(max(p) < len(q) for p, q in zip(pos, seqs)), "message position past the end of a card"
        idx = torch.tensor(pos, device=device)
        rows = torch.arange(len(cards), device=device)[:, None]
        return h[rows, idx], ids[rows, idx]


@torch.no_grad()
def code_bank(parties, writers, key, n_cards, seed):
    """Codes that model `key`'s writer writes for n_cards fresh cards (all 8 positions): a sample of what
    the language looks like, with no link to any other model's reading of the same cards."""
    rng = random.Random(seed)
    zs = []
    for i in range(0, n_cards, 32):
        cards = [make_example(rng, 2).card for _ in range(min(32, n_cards - i))]
        h, _ = parties[key].read_cards(cards)
        zs.append(writers[key](h).reshape(-1, HUB))
    print(f"code bank: {n_cards} cards written by {key}", flush=True)
    return torch.cat(zs)


def sliced_wasserstein(z, bank, n_dirs=128):
    """How differently shaped the batch's cloud of codes is from as many codes drawn from the bank,
    compared along random directions (sorted projections). Unpaired: it never says which code should
    stand for which card, only what codes in this language look like."""
    z = z.reshape(-1, z.shape[-1]).float()
    ref = bank[torch.randint(len(bank), (len(z),), device=bank.device)]
    dirs = F.normalize(torch.randn(z.shape[-1], n_dirs, device=z.device), dim=0)
    a, _ = torch.sort(z @ dirs, dim=0)
    b, _ = torch.sort(ref @ dirs, dim=0)
    return (a - b).pow(2).mean()


def load_v15a(writers, readers, path):
    state = torch.load(path, map_location=device)["state"]
    writers["Q"].inp[1].load_state_dict({"weight": state["inp.1.weight"], "bias": state["inp.1.bias"]})
    readers["S"].gamma.data.copy_(state["out.0.weight"]); readers["S"].beta.data.copy_(state["out.0.bias"])
    readers["S"].lin.load_state_dict({"weight": state["out.1.weight"], "bias": state["out.1.bias"]})


@torch.no_grad()
def rosetta(parties, writers, n_cards, seed, ridge=1e-2, new="S", ref="Q"):
    """Fit model `new`'s writer to model `ref`'s codes for the same cards: least squares from new's
    normalized states to ref's hub codes (positions match one to one: the same names and values)."""
    rng = random.Random(seed)
    xs, ys = [], []
    for i in range(0, n_cards, 32):
        cards = [make_example(rng, 2).card for _ in range(min(32, n_cards - i))]
        hs, _ = parties[new].read_cards(cards)
        hq, _ = parties[ref].read_cards(cards)
        xs.append(writers[new].inp[0](hs).reshape(-1, hs.shape[-1]).cpu())
        ys.append(writers[ref](hq).reshape(-1, HUB).cpu())
    x, y = torch.cat(xs).double(), torch.cat(ys).double()
    x1 = torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype)], 1)
    a = x1.T @ x1 + ridge * len(x) * torch.eye(x1.shape[1], dtype=x.dtype)
    sol = torch.linalg.solve(a, x1.T @ y)                       # [dim + 1, 512]
    lin = writers[new].inp[1]
    lin.weight.copy_(sol[:-1].T.float()); lin.bias.copy_(sol[-1].float())
    fit = F.cosine_similarity((x1 @ sol).float(), y.float(), dim=-1).mean().item()
    print(f"rosetta: fit {new}'s writer to {ref}'s codes on {len(x)} vectors ({n_cards} cards); "
          f"mean cosine on the fit data {fit:.3f}", flush=True)
    return fit


@torch.no_grad()
def evaluate(parties, writers, readers, n, pairs, codec=None, mean_control=False):
    for m in list(writers.values()) + list(readers.values()):
        m.eval()
    rng = random.Random(10_000)  # run.evaluate's held-out cards
    exs = [make_example(rng, 2) for _ in range(n)]
    codes = {}
    for k in parties:
        zs = []
        for i in range(0, n, 16):
            h, _ = parties[k].read_cards([e.card for e in exs[i:i + 16]])
            zs.append(writers[k](h))
        codes[k] = torch.cat(zs)                                 # [n, 8, 512]
    metrics, rows = {}, [dict(card=e.card, question=e.question, answer=e.answer, kind=e.kind) for e in exs]
    if codec is not None:
        for k in codes:
            words = codec.words(codes[k])                        # [n, 8, d] small integers
            for row, wd in zip(rows, words.tolist()):
                row[f"words {k}"] = wd
            flat = [tuple(v) for v in words.reshape(-1, words.shape[-1]).tolist()]
            metrics[f"distinct words written by {k}"] = len(set(flat))
        if "Q" in codes and "S" in codes:
            metrics["same word from S and Q, same card and position"] = (
                (codec.words(codes["Q"]) == codec.words(codes["S"])).all(-1).float().mean().item())
        metrics["bits per vector"] = codec.fsq.bits
        metrics["bits per card (8 vectors)"] = 8 * codec.fsq.bits
        codes = {k: codec(v) for k, v in codes.items()}
    for pair in pairs:
        w, r = pair.split(">")
        msgs = readers[r](codes[w])
        for i, (row, ex) in enumerate(zip(rows, exs)):
            row[pair] = parties[r].answer_from_message(msgs[i], ex.question)
            row[pair + " wrong"] = parties[r].answer_from_message(msgs[(i + 1) % n], ex.question)
        if mean_control:   # the same average message for every question: what the reader does with no card in it
            avg = msgs.mean(0)
            for row, ex in zip(rows, exs):
                row[pair + " mean"] = parties[r].answer_from_message(avg, ex.question)
        for cond in (pair, pair + " wrong") + ((pair + " mean",) if mean_control else ()):
            metrics[cond] = sum(is_correct(x[cond], x["answer"], x["question"]) for x in rows) / n
        for kind in CHANCE:
            sub = [x for x in rows if x["kind"] == kind]
            if sub:
                metrics[f"{pair}: {kind}"] = sum(is_correct(x[pair], x["answer"], x["question"]) for x in sub) / len(sub)
    for new in [k for k in codes if k not in ("Q", "S")]:
        for base in [k for k in ("Q", "S") if k in codes]:
            a, b = codes[new].reshape(-1, HUB), codes[base].reshape(-1, HUB)
            metrics[f"code cosine {new} vs {base}, same card and position"] = F.cosine_similarity(a, b, dim=-1).mean().item()
            metrics[f"code cosine {new} vs {base}, another card"] = F.cosine_similarity(a, b.roll(8, 0), dim=-1).mean().item()
    if "Q" in codes and "S" in codes:
        q, s = codes["Q"].reshape(-1, HUB), codes["S"].reshape(-1, HUB)
        metrics["code cosine S vs Q, same card and position"] = F.cosine_similarity(q, s, dim=-1).mean().item()
        metrics["code cosine S vs Q, another card"] = F.cosine_similarity(q, s.roll(8, 0), dim=-1).mean().item()
        sim = F.normalize(s, dim=-1) @ F.normalize(q, dim=-1).T
        metrics["S code's nearest Q code is the same card and position"] = (
            sim.argmax(1) == torch.arange(len(s), device=s.device)).float().mean().item()
    for m in list(writers.values()) + list(readers.values()):
        m.train()
    if device.type == "mps":
        torch.mps.empty_cache()   # hand cached GPU memory back, so a second job can share the Mac
    return metrics, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="*", default=["Q", "S"], choices=list(MODELS),
                   help="who is in the hub: Q = Qwen, S = SmolLM2, L = LFM2 (the newcomer)")
    p.add_argument("--learn", nargs="*", default=["WS", "RQ"],
                   help="which maps learn: W = writer, R = reader, then the model's letter (WS, RQ, WL, RL, ...); "
                        "C = the --fsq codec")
    p.add_argument("--pairs", nargs="*", default=["S>S", "Q>Q"], help="writer>reader pairs trained on")
    p.add_argument("--eval-pairs", nargs="*", default=["Q>S", "S>S", "Q>Q", "S>Q"])
    p.add_argument("--v15a", default="runs/v15a-last-pieces/translator.pt", help="Qwen's writer and SmolLM2's reader")
    p.add_argument("--init-hub", default=None, help="a hub run's folder to load all four maps from")
    p.add_argument("--ws-init", default="random", choices=["random", "rosetta"],
                   help="rosetta: fit --rosetta-new's writer to --rosetta-ref's codes before anything else")
    p.add_argument("--rosetta-new", default="S", help="whose writer --ws-init/--rosetta-curve fit (S or L)")
    p.add_argument("--rosetta-ref", default="Q", help="whose codes it is fit to")
    p.add_argument("--rosetta-cards", type=int, default=2000)
    p.add_argument("--rosetta-curve", default=None,
                   help="e.g. 10,30,100,300,1000,3000: for each number of shared cards, fit SmolLM2's writer on "
                        "that many and evaluate (no training); writes rosetta_curve.json")
    p.add_argument("--align-steps", type=int, default=300,
                   help="first point each learning map's output at the model's own word piece")
    p.add_argument("--align-weight", type=float, default=0.0,
                   help="keep that pull on during training, at this weight: anchors every model's messages to "
                        "the words themselves, so separately trained writers and readers drift less apart")
    p.add_argument("--clip", default="global", choices=["global", "per-map"],
                   help="gradient clipping to norm 1 over all learning maps together (as before) or each map on "
                        "its own, so one map's large gradients cannot throttle another's")
    p.add_argument("--code-noise", type=float, default=0.0,
                   help="training only: add Gaussian noise of this std to every code before it is read (codes have "
                        "unit variance per number), so readers learn to tolerate another writer's accent")
    p.add_argument("--match-codes", type=float, default=0.0,
                   help="weight of an unpaired loss pulling each learning writer's cloud of codes onto the shape "
                        "of --match-ref's codes on OTHER cards (sliced Wasserstein): the newcomer learns what "
                        "the language's codes look like, never which code means what")
    p.add_argument("--state-match", type=float, default=0.0,
                   help="weight of a loss on each learning reader: the reader's model's own states (at its writer "
                        "layer) where it hears the message should be the states it has where it reads the card "
                        "itself (1 - cosine, per vector). Hearing then leaves the trace reading leaves, so the "
                        "model's own writer can say on what it heard (relay; hub_probe.py --tests relay)")
    p.add_argument("--match-ref", default="Q")
    p.add_argument("--match-cards", type=int, default=2000)
    p.add_argument("--fsq", default=None, help="discrete hub: a shared codec with these levels, e.g. 5x8 (8 numbers, 5 levels each)")
    p.add_argument("--depth", type=float, default=0.67, help="writers read this deep (Qwen 16/24, SmolLM2 21/32)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--recon-frac", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-n", type=int, default=300)
    p.add_argument("--seed", type=int, default=20)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    log = open(out / "log.jsonl", "a")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    if not {"Q", "S"} <= set(args.models):
        p.error("--models must include Q and S (the v15a channel the hub starts from)")
    bad = [key for key in args.learn if key != "C" and not (len(key) == 2 and key[0] in "WR" and key[1] in args.models)]
    if bad:
        p.error(f"--learn: unknown maps {bad} for --models {args.models}")
    parties = {k: Party(k, args.depth, torch.bfloat16) for k in args.models}
    writers = {k: Writer(parties[k].dim).to(device) for k in parties}
    readers = {k: Reader(parties[k].dim, parties[k].embed_norm).to(device) for k in parties}
    load_v15a(writers, readers, args.v15a)
    if "C" in args.learn and not args.fsq:
        p.error("--learn C needs --fsq")
    codec = Codec(parse_levels(args.fsq)).to(device) if args.fsq else None
    if args.init_hub:
        saved = torch.load(Path(args.init_hub) / "hub.pt", map_location=device)
        for k in parties:
            if k in saved["writers"]:
                writers[k].load_state_dict(saved["writers"][k]); readers[k].load_state_dict(saved["readers"][k])
        if codec is not None and saved.get("codec") is not None and saved["args"].get("fsq") == args.fsq:
            codec.load_state_dict(saved["codec"])
            print("loaded the codec too", flush=True)
        print(f"loaded the maps of {sorted(saved['writers'])} from {args.init_hub}", flush=True)
    if args.ws_init == "rosetta":
        rosetta(parties, writers, args.rosetta_cards, seed=args.seed + 1, new=args.rosetta_new, ref=args.rosetta_ref)
    if args.rosetta_curve:
        # How many cards read by both models does a newcomer need to join? Each point refits SmolLM2's
        # writer from scratch on the first N shared cards (the same draw for every N).
        curve = []
        for n_cards in [int(v) for v in args.rosetta_curve.split(",")]:
            fit = rosetta(parties, writers, n_cards, seed=args.seed + 1, new=args.rosetta_new, ref=args.rosetta_ref)
            metrics, _ = evaluate(parties, writers, readers, args.eval_n, args.eval_pairs)
            metrics.update(shared_cards=n_cards, fit_cosine=fit)
            curve.append(metrics)
            print(f"  {n_cards} shared cards: " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()
                                                        if " wrong" not in k and ": " not in k), flush=True)
            (out / "rosetta_curve.json").write_text(json.dumps(curve, indent=2))
        return

    learn = {f"{role}{k}": (writers if role == "W" else readers)[k] for k in parties for role in "WR"}
    bank = None
    if args.match_codes > 0:
        bank = code_bank(parties, writers, args.match_ref, args.match_cards, seed=args.seed + 7)
    if codec is not None:
        learn["C"] = codec
    params = [q for key in args.learn for q in learn[key].parameters()]
    for m in list(writers.values()) + list(readers.values()) + ([codec] if codec is not None else []):
        m.requires_grad_(False)
    for key in args.learn:
        learn[key].requires_grad_(True)
    print(f"device={device}; writers read layers " + ", ".join(f"{k} {parties[k].layer}" for k in parties) + "; "
          f"learning {args.learn} on {args.pairs}; {sum(q.numel() for q in params) / 1e6:.2f}M params", flush=True)

    def save(tag=""):
        torch.save({"writers": {k: w.state_dict() for k, w in writers.items()},
                    "readers": {k: r.state_dict() for k, r in readers.items()},
                    "codec": codec.state_dict() if codec is not None else None, "args": vars(args)},
                   out / f"hub{tag}.pt")

    t0, skipped = time.time(), 0
    if params and args.steps > 0:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
        total = args.align_steps + args.steps
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(total, 1))))))
        running = {}
        for step in range(1, total + 1):
            aligning = step <= args.align_steps
            exs = [make_example(rng, 2, 0.0 if aligning else args.recon_frac) for _ in range(args.batch)]
            cards = [e.card for e in exs]
            parts, ok, why = {}, True, ""
            for pair in args.pairs:
                w, r = pair.split(">")
                if not ({f"W{w}", f"R{r}", "C"} & set(args.learn)):
                    continue
                h, ids = parties[w].read_cards(cards)
                z = writers[w](h)
                zz = codec(z) if codec is not None else z
                if args.code_noise > 0:
                    zz = zz + args.code_noise * torch.randn_like(zz)
                msg = readers[r](zz)
                if aligning:
                    # the reader's model's own piece for the same word: the same text, re-tokenized by r
                    if w == r:
                        targets = ids
                    else:
                        _, targets = parties[r].read_cards(cards)
                    loss, stats = align_loss(msg, torch.ones(msg.shape[:2], device=device), targets, parties[r].unit_emb)
                    parts.update({f"{pair} align": loss.item(), f"{pair} align_acc": stats["align_acc"]})
                else:
                    loss, lp = parties[r].loss(exs, list(msg))
                    parts[f"{pair} ce"] = lp["ce"]
                    if args.align_weight > 0:
                        targets = ids if w == r else parties[r].read_cards(cards)[1]
                        al, _ = align_loss(msg, torch.ones(msg.shape[:2], device=device), targets, parties[r].unit_emb)
                        loss = loss + args.align_weight * al
                        parts[f"{pair} align"] = al.item()
                if args.state_match > 0 and f"R{r}" in args.learn and not aligning:
                    pr = parties[r]
                    pre = pr.embed(pr.pre_ids)
                    x = torch.cat([pre[None].expand(len(msg), -1, -1), msg.to(pr.dtype)], 1)
                    heard = pr.model.model(inputs_embeds=x, output_hidden_states=True).hidden_states[pr.layer]
                    heard = plain_norm(heard[:, len(pr.pre_ids):].float())
                    read = plain_norm((h if w == r else pr.read_cards(cards)[0]).float())
                    sm = (1 - F.cosine_similarity(heard, read, dim=-1)).mean()
                    loss = loss + args.state_match * sm
                    parts[f"{pair} state"] = sm.item()
                if bank is not None and f"W{w}" in args.learn and w != args.match_ref:
                    sw = sliced_wasserstein(z, bank)
                    loss = loss + args.match_codes * sw
                    parts[f"{pair} shape"] = sw.item()
                if not math.isfinite(loss.item()):
                    ok, why = False, f"{pair} loss {loss.item()}"
                    break
                loss.backward()
            if args.clip == "per-map":
                norms = [torch.nn.utils.clip_grad_norm_(list(learn[key].parameters()), 1.0) for key in args.learn]
                norm = torch.stack([n.float() for n in norms]).norm()
            else:
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not (ok and math.isfinite(norm.item())):
                skipped += 1
                opt.zero_grad(set_to_none=True); sched.step()
                bad = [n for m in learn.values() for n, q in m.named_parameters()
                       if q.grad is not None and not torch.isfinite(q.grad).all()]
                print(f"step {step:5d}  skipped: {why or f'gradient norm {norm.item()}'}; non-finite grads in {bad} "
                      f"({skipped} so far)", flush=True)
                continue
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            for k, v in parts.items():
                running[k] = v if k not in running else 0.95 * running[k] + 0.05 * v
            if step % 25 == 0 or step == 1:
                rate = (time.time() - t0) / step
                print(f"step {step:5d}  " + "  ".join(f"{k} {v:.3f}" for k, v in running.items()) +
                      f"  {rate:.2f}s/step  eta {rate * (total - step) / 60:.0f} min", flush=True)
                log.write(json.dumps(dict(step=step, **running, lr=sched.get_last_lr()[0])) + "\n"); log.flush()
            if step == args.align_steps:
                running = {}
                save("-aligned")
            if step > args.align_steps and (step - args.align_steps) % args.eval_every == 0 and step < total:
                metrics, _ = evaluate(parties, writers, readers, 64, args.eval_pairs, codec)
                print(f"  eval@{step}: " + "  ".join(f"{k}={v:.2f}" for k, v in metrics.items()), flush=True)
                log.write(json.dumps(dict(step=step, eval=metrics)) + "\n"); log.flush()
                save()
    save()

    print("final evaluation ...", flush=True)
    metrics, rows = evaluate(parties, writers, readers, args.eval_n, args.eval_pairs, codec, mean_control=True)
    metrics["chance"] = sum(CHANCE.values()) / len(CHANCE)
    metrics["train_minutes"] = (time.time() - t0) / 60
    metrics["skipped_steps"] = skipped
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "answers.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    log.write(json.dumps(dict(final=metrics)) + "\n"); log.close()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
