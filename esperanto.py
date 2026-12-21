"""Vektor Esperanto: can a FIXED external standard be the shared language between two LLMs?

Part 1. The standard is a small frozen sentence encoder, MiniLM (sentence-transformers/all-MiniLM-L6-v2: 6 layers,
384 wide). It reads "[CLS] Facts: <card> [SEP]"; its last-layer states at the 8 message positions (the last piece of
each name, names sorted, then of each value in card order: cards.message_tokens with MiniLM's own WordPiece tokenizer,
shifted by one for [CLS]) are the card's code, hub.plain_norm(state): 384 numbers per vector. Each LLM X learns, alone:
    reader R_X: codes -> X's input-embedding space (hub.Reader with hub=384), trained through X's own answer loss on
                MiniLM's codes (M>X): 300 alignment steps, then 2000 task steps, 25% of them "Repeat the message";
    writer W_X: X's layer-2/3 states at the same 8 positions -> codes (hub.Writer, 960 or 896 -> 384), fitted by ridge
                regression to MiniLM's codes for the same cards: no gradient through any LLM.
No two LLMs ever train together; the only shared thing is the frozen standard. First contact: Q>S = W_Q -> R_S and
S>Q = W_S -> R_Q. --std ml swaps in the multilingual MiniLM (paraphrase-multilingual-MiniLM-L12-v2, XLM-R pieces,
shifted by one for <s>), and --langs reads the held-out cards rendered by babel.render in other languages.

Part 2. A newcomer joins the learned hub (hub.py: 512-d codes; W_Q and R_S are v15a's, W_S and R_Q were learned):
MiniLM gets its own writer W_M (hub.Writer, 384 -> 512) on the same last-layer states,
    (a) trained only through SmolLM2's frozen hub reader (M>S), then tested on Qwen's hub reader (M>Q), which never
        met MiniLM ("join"),
    (b) fitted by ridge regression to Qwen's hub codes (W_Q) on N shared cards ("writers --hub", evaluated by "cross").

    python3 esperanto.py check                                    # tokenizers only: positions for both MiniLMs
    python3 gpu_lock.py --timeout 7200 -- python3 -u esperanto.py smoke
    python3 gpu_lock.py --timeout 7200 -- python3 -u esperanto.py reader --llm S --cache --langs en de --out runs/esp-RS
    python3 gpu_lock.py --timeout 7200 -- python3 -u esperanto.py reader --llm Q --cache --out runs/esp-RQ
    python3 esperanto.py writers --hub runs/h1b-independent-align  # CPU only: ridge writers + Part 2b's ridge curve
    python3 gpu_lock.py --timeout 7200 -- python3 -u esperanto.py cross --hub runs/h1c-independent-recon --out runs/esp-cross
    python3 gpu_lock.py --timeout 7200 -- python3 -u esperanto.py join --hubs runs/h1b-independent-align --out runs/esp-join
    python3 gpu_lock.py --timeout 7200 -- python3 -u esperanto.py reader --llm S --std ml --cache --langs en de fr es ru --out runs/esp-RS-ml

Evaluation everywhere: run.evaluate's 300 held-out questions (random.Random(10_000), make_example(rng, 2)), scored by
run.is_correct, each pair with a wrong-message control (the next card's message) and a mean-message control (the
average message of all 300 cards), as hub.evaluate does.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # everything is cached; never reach the network
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch
import torch.nn.functional as F
from torch import nn

import babel
from cards import CHANCE, PREFIX, make_example, message_tokens
from hub import Party, Reader, Writer, device, plain_norm
from run import align_loss, is_correct

STANDARDS = {"l6": "sentence-transformers/all-MiniLM-L6-v2",
             "ml": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"}
SPLITS = {"train": (40, 4000), "val": (41, 500)}   # seed, cards; never the held-out seed 10_000
CURVE = [10, 30, 100, 300, 1000, 3000]
HUB = 512


def held_out(n):
    rng = random.Random(10_000)   # run.evaluate's held-out questions
    return [make_example(rng, 2) for _ in range(n)]


def split_cards(split, n=None):
    if split == "eval":
        return [e.card for e in held_out(n or 300)]
    seed, size = SPLITS[split]
    rng = random.Random(seed)
    return [make_example(rng, 2).card for _ in range(n or size)]


class Standard:
    """A frozen sentence encoder's reading of a card: its last-layer states at the 8 message positions."""

    def __init__(self, key):
        from transformers import AutoModel, AutoTokenizer
        self.key, self.name = key, STANDARDS[key]
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModel.from_pretrained(self.name, dtype=torch.float32).to(device).eval()
        self.model.requires_grad_(False)
        self.dim = self.model.config.hidden_size

    @torch.no_grad()
    def read(self, texts, positions):
        """Last-layer states [B, 8, dim] at positions counted without special tokens (so + 1 for [CLS] / <s>)."""
        enc = self.tok(texts, return_tensors="pt", padding=True).to(device)
        idx = torch.tensor(positions, device=device) + 1
        rows = torch.arange(len(texts), device=device)[:, None]
        bare = self.tok(texts, add_special_tokens=False).input_ids
        assert enc.input_ids[rows, idx].tolist() == [[ids[p] for p in pos] for ids, pos in zip(bare, positions)], \
            "special-token shift is off"
        h = self.model(**enc).last_hidden_state.float()
        return h[rows, idx]

    def read_cards(self, cards):
        return self.read([PREFIX + c for c in cards], [message_tokens(self.tok, c, "last-pieces") for c in cards])

    def read_lang(self, cards, lang):
        if lang == "en":
            return self.read_cards(cards)
        rends = [babel.render(c, lang) for c in cards]
        return self.read([r.text for r in rends], [babel.last_pieces(self.tok, r.text, r.text_spans) for r in rends])


@torch.no_grad()
def collect(read, cards, bs=32):
    return torch.cat([read(cards[i:i + bs]).cpu() for i in range(0, len(cards), bs)])


def cache_file(cache, key, split):
    return Path(cache) / f"{key}-{split}.pt"


def save_cache(cache, key, split, states, cards, **meta):
    f = cache_file(cache, key, split)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + f".tmp{os.getpid()}")
    torch.save(dict(states=states, cards=cards, **meta), tmp)
    os.replace(tmp, f)   # atomic: two jobs may write the same standard's codes
    print(f"cached {f} {tuple(states.shape)}", flush=True)


def load_cache(cache, key, split):
    return torch.load(cache_file(cache, key, split), map_location="cpu")


def fill_cache(cache, party, std, splits=("train", "val", "eval"), sizes=None):
    for split in splits:
        cards = split_cards(split, (sizes or {}).get(split))
        if party is not None and not cache_file(cache, party.key, split).exists():
            states = collect(lambda cs: party.read_cards(cs)[0], cards).to(torch.bfloat16)   # lossless: bf16 model
            save_cache(cache, party.key, split, states, cards, model=party.tok.name_or_path, layer=party.layer)
        if std is not None and not cache_file(cache, std.key, split).exists():
            save_cache(cache, std.key, split, collect(std.read_cards, cards), cards, model=std.name)
    if device.type == "mps":
        torch.mps.empty_cache()


# ------------------------------------------------------------------------------------------------ training

def piece_ids(party, cards):
    """The LLM's own token at each of the 8 positions (the alignment targets; Party.read_cards's ids, no forward)."""
    rows = []
    for c in cards:
        ids = party.tok(PREFIX + c, add_special_tokens=False).input_ids
        rows.append([ids[p] for p in message_tokens(party.tok, c, "last-pieces")])
    return torch.tensor(rows, device=device)


def train(params, encode, party, a, log, quick_eval=None):
    """hub.py's loop for one pair: a.align_steps steps pointing each message vector at the reader LLM's own piece
    for the same word, then a.steps steps on its answer loss (a.recon_frac of them "Repeat the message").
    encode(cards) -> messages [B, 8, party.dim] with gradient to params."""
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    total = a.align_steps + a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(total, 1))))))
    rng = random.Random(a.seed)
    running, skipped, t0 = {}, 0, time.time()
    for step in range(1, total + 1):
        aligning = step <= a.align_steps
        exs = [make_example(rng, 2, 0.0 if aligning else a.recon_frac) for _ in range(a.batch)]
        cards = [e.card for e in exs]
        msg = encode(cards)
        if aligning:
            loss, st = align_loss(msg, torch.ones(msg.shape[:2], device=device), piece_ids(party, cards),
                                  party.unit_emb)
            parts = {"align": loss.item(), "align_acc": st["align_acc"]}
        else:
            loss, lp = party.loss(exs, list(msg))
            parts = {"ce": lp["ce"]}
        ok = math.isfinite(loss.item())
        if ok:
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            ok = math.isfinite(norm.item())
        if not ok:
            skipped += 1
            opt.zero_grad(set_to_none=True); sched.step()
            print(f"step {step:5d}  skipped: non-finite loss or gradient ({skipped} so far)", flush=True)
            continue
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        for k, v in parts.items():
            running[k] = v if k not in running else 0.95 * running[k] + 0.05 * v
        if step % 25 == 0 or step == 1:
            rate = (time.time() - t0) / step
            print(f"step {step:5d}  " + "  ".join(f"{k} {v:.3f}" for k, v in running.items()) +
                  f"  {rate:.2f}s/step  eta {rate * (total - step) / 60:.0f} min", flush=True)
            log.write(json.dumps(dict(step=step, **running, lr=sched.get_last_lr()[0])) + "\n"); log.flush()
        if step == a.align_steps:
            running = {}
        if quick_eval and step > a.align_steps and (step - a.align_steps) % a.eval_every == 0 and step < total:
            quick_eval(step)
    return dict(train_minutes=(time.time() - t0) / 60, skipped_steps=skipped)


# ------------------------------------------------------------------------------------------------ evaluation

def blank_rows(exs):
    return [dict(card=e.card, question=e.question, answer=e.answer, kind=e.kind) for e in exs]


@torch.no_grad()
def answer_pair(party, msgs, exs, rows, tag, controls=True, lang="en"):
    """The reader's LLM answers each question from its card's message; with controls also from the next card's
    message (wrong) and from the average message of all cards (mean), as hub.evaluate does."""
    n = len(exs)
    msgs = msgs.to(device)
    for i, (row, ex) in enumerate(zip(rows, exs)):
        row[tag] = party.answer_from_message(msgs[i], ex.question)
        if controls:
            row[tag + " wrong"] = party.answer_from_message(msgs[(i + 1) % n], ex.question)
    conds = [tag]
    if controls:
        avg = msgs.mean(0)
        for row, ex in zip(rows, exs):
            row[tag + " mean"] = party.answer_from_message(avg, ex.question)
        conds += [tag + " wrong", tag + " mean"]
    m = {c: sum(is_correct(r[c], r["answer"], r["question"]) for r in rows) / n for c in conds}
    for kind in CHANCE:
        sub = [r for r in rows if r["kind"] == kind]
        if sub:
            m[f"{tag}: {kind}"] = sum(is_correct(r[tag], r["answer"], r["question"]) for r in sub) / len(sub)
    if lang != "en":   # right value, but said as the card said it in its language
        m[f"{tag}: local value"] = sum(not is_correct(r[tag], r["answer"], r["question"]) and
                                       babel.gives_local(r[tag], lang, r["kind"], r["answer"]) for r in rows) / n
    if device.type == "mps":
        torch.mps.empty_cache()
    print("  " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()), flush=True)
    return m


def code_stats(pred, target, prefix, retrieval=True):
    """How close predicted codes are to the target codes of the same cards: mean cosine (all, names, values) and
    how often a predicted code's nearest target code (among all cards' and positions') is its own."""
    p, t = plain_norm(pred.float()), plain_norm(target.float())
    cos = F.cosine_similarity(p, t, dim=-1)                       # [n, 8]
    out = {f"{prefix} cosine": cos.mean().item(), f"{prefix} cosine, names": cos[:, :2].mean().item(),
           f"{prefix} cosine, values": cos[:, 2:].mean().item(),
           f"{prefix} cosine, another card": F.cosine_similarity(p, t.roll(1, 0), dim=-1).mean().item()}
    if retrieval and p.shape[0] * p.shape[1] <= 4800:
        pf, tf = F.normalize(p.reshape(-1, p.shape[-1]), dim=-1), F.normalize(t.reshape(-1, t.shape[-1]), dim=-1)
        out[f"{prefix} nearest code is its own"] = ((pf @ tf.T).argmax(1) == torch.arange(len(pf))).float().mean().item()
    return out


def load_reader(path, party, hub_dim):
    r = Reader(party.dim, party.embed_norm, hub=hub_dim).to(device)
    r.load_state_dict(torch.load(path, map_location=device)["state"])
    r.requires_grad_(False)
    return r.eval()


def load_hub(path, parties):
    """The hub's readers for the given parties (hub.Reader, 512)."""
    saved = torch.load(Path(path) / "hub.pt", map_location=device)
    out = {}
    for k, party in parties.items():
        r = Reader(party.dim, party.embed_norm).to(device)
        r.load_state_dict(saved["readers"][k])
        out[k] = r.requires_grad_(False).eval()
    return out, saved


# ------------------------------------------------------------------------------------------------ commands

def cmd_check(a):
    """Tokenizers only. The MiniLM positions: the + 1 shift for the first special token, babel.last_pieces ==
    cards.message_tokens on English cards, each position inside its word and its word's last piece, and how many
    last pieces straddle into neighbouring characters, in each language."""
    from transformers import AutoTokenizer
    rng = random.Random(a.seed)
    cards = [make_example(rng, 2).card for _ in range(a.n)] + split_cards("eval")
    for key, name in STANDARDS.items():
        tok = AutoTokenizer.from_pretrained(name)
        for c in cards:
            text = PREFIX + c
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            full = tok(text).input_ids
            assert full[0] in (tok.cls_token_id, tok.bos_token_id) and full[1:1 + len(enc.input_ids)] == enc.input_ids
            pos = message_tokens(tok, c, "last-pieces")
            r = babel.render(c, "en")
            assert babel.last_pieces(tok, r.text, r.text_spans) == pos, (key, c)
            offs = enc.offset_mapping
            for p, (s, e, _, _) in zip(pos, babel.message_spans(r.text_spans)):
                assert offs[p][0] < e and offs[p][1] > s, (key, c, p)
                assert p + 1 == len(offs) or not (offs[p + 1][0] < e and offs[p + 1][1] > s), (key, c, p)
        print(f"{key} ({name}): on {len(cards)} English cards the + 1 shift holds, babel.last_pieces == "
              f"cards.message_tokens, and every position is the last piece inside its word")
        c = cards[0]
        ids = tok(PREFIX + c, add_special_tokens=False).input_ids
        print(f"  e.g. {c}\n  -> {tok.convert_ids_to_tokens([ids[p] for p in message_tokens(tok, c, 'last-pieces')])}")
        for lang in (["en", "de", "fr", "es", "ru", "zh"] if key == "ml" else ["en", "de"]):
            st = [babel.straddles(tok, babel.render(c, lang).text, babel.render(c, lang).text_spans) for c in cards]
            flat = [x for s in st for x in s]
            names, vals = [x for x in flat if x["role"] == "name"], [x for x in flat if x["role"] != "name"]
            amb = sum(x["ambiguous"] for x in flat)
            print(f"  {lang}: last piece also covers neighbouring characters: names {sum(x['neighbour'] for x in names) / len(names):.1%}, "
                  f"values {sum(x['neighbour'] for x in vals) / len(vals):.1%}; ambiguous {amb}")
            r = babel.render(cards[1], lang)
            ids = tok(r.text, add_special_tokens=False).input_ids
            print(f"    {r.text}\n    -> {tok.convert_ids_to_tokens([ids[p] for p in babel.last_pieces(tok, r.text, r.text_spans)])}")


def cmd_reader(a):
    """Part 1: train one LLM's reader on the standard's codes (M>X), alone; evaluate M>X with both controls, in
    each of --langs (the held-out cards rendered by babel.render; the question and answer stay English)."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    log = open(out / "log.jsonl", "a")
    torch.manual_seed(a.seed)
    party = Party(a.llm, a.depth, torch.bfloat16)
    std = Standard(a.std)
    print(f"device={device}; {a.llm} reads codes from {std.name} ({std.dim}d); {a.llm}'s writer layer {party.layer}",
          flush=True)
    if a.cache:
        fill_cache(a.cache_dir, party, std, sizes=a.cache_sizes)
    reader = Reader(party.dim, party.embed_norm, hub=std.dim).to(device)
    if "en" not in a.langs:
        a.langs = ["en"] + list(a.langs)
    exs = held_out(a.eval_n)
    codes = {lang: plain_norm(collect(lambda cs: std.read_lang(cs, lang), [e.card for e in exs])) for lang in a.langs}
    tag = lambda lang: f"M>{a.llm}" if lang == "en" else f"M({lang})>{a.llm}"

    def quick_eval(step):
        reader.eval()
        n = min(64, len(exs))
        with torch.no_grad():
            msgs = reader(codes["en"][:n].to(device))
        m = answer_pair(party, msgs, exs[:n], blank_rows(exs[:n]), tag("en"), controls=False)
        log.write(json.dumps(dict(step=step, eval=m)) + "\n"); log.flush()
        reader.train()
        torch.save(dict(state=reader.state_dict(), args=vars(a), hub=std.dim), out / "reader.pt")

    stats = train(list(reader.parameters()), lambda cards: reader(plain_norm(std.read_cards(cards))), party, a, log,
                  quick_eval)
    torch.save(dict(state=reader.state_dict(), args=vars(a), hub=std.dim), out / "reader.pt")
    print("final evaluation ...", flush=True)
    reader.eval()
    rows, metrics = blank_rows(exs), dict(stats)
    with torch.no_grad():
        for lang in a.langs:
            metrics.update(answer_pair(party, reader(codes[lang].to(device)), exs, rows, tag(lang), lang=lang))
    metrics["chance"] = sum(CHANCE.values()) / len(CHANCE)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "answers.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    log.write(json.dumps(dict(final=metrics)) + "\n"); log.close()
    print(json.dumps(metrics, indent=2))


def ridge(x, y, lam):
    """Least squares with an intercept and an L2 penalty lam * n on the weights (hub.rosetta's form)."""
    x, y = x.double(), y.double()
    x1 = torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype)], 1)
    a = x1.T @ x1 + lam * len(x) * torch.eye(x1.shape[1], dtype=x.dtype)
    return torch.linalg.solve(a, x1.T @ y)                                     # [dim + 1, out]


def as_writer(sol, src_dim, hub_dim):
    w = Writer(src_dim, hub=hub_dim)
    with torch.no_grad():
        w.inp[1].weight.copy_(sol[:-1].T.float()); w.inp[1].bias.copy_(sol[-1].float())
    return w.eval()


class MLPWriter(nn.Module):
    """Writer with one hidden layer: source_norm -> Linear -> GELU -> Linear -> plain_norm."""

    def __init__(self, src_dim, hub_dim, width=1024):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(src_dim, elementwise_affine=False), nn.Linear(src_dim, width),
                                 nn.GELU(), nn.Linear(width, hub_dim))

    def forward(self, h):
        return plain_norm(self.inp(h))


def fit_mlp(xs, ys, src_dim, hub_dim, epochs, seed=0):
    """Regression by cosine on cached states (CPU), keeping the epoch with the best validation cosine."""
    torch.manual_seed(seed)
    m = MLPWriter(src_dim, hub_dim)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
    x, y = xs["train"].reshape(-1, src_dim), ys["train"].reshape(-1, hub_dim)
    best, best_state = -1.0, None
    for ep in range(epochs):
        perm = torch.randperm(len(x))
        m.train()
        for i in range(0, len(x), 256):
            j = perm[i:i + 256]
            loss = 1 - F.cosine_similarity(m(x[j]), y[j], dim=-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            val = F.cosine_similarity(m(xs["val"]), ys["val"], dim=-1).mean().item()
        if val > best:
            best, best_state = val, {k: v.clone() for k, v in m.state_dict().items()}
        print(f"    mlp epoch {ep + 1}: val cosine {val:.4f}", flush=True)
    m.load_state_dict(best_state)
    return m.eval(), best


def cmd_writers(a):
    """CPU only, from the cached states. Part 1: each LLM's writer to the standard's codes, by ridge (the penalty
    chosen on the validation cards) and optionally by a small MLP. Part 2b: MiniLM's hub writer W_M fitted by ridge to
    Qwen's hub codes (W_Q) on the first N training cards, for each N in --curve."""
    torch.set_num_threads(max(1, os.cpu_count() - 2))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = ("train", "val", "eval")
    std = {s: load_cache(a.cache_dir, a.std, s) for s in splits}
    target = {s: plain_norm(std[s]["states"].float()) for s in splits}
    report = {}
    for k in a.llms:
        raw = {s: load_cache(a.cache_dir, k, s) for s in splits}
        for s in splits:
            assert raw[s]["cards"] == std[s]["cards"], f"{k} and {a.std} cached different {s} cards"
        dim = raw["train"]["states"].shape[-1]
        x = {s: nn.functional.layer_norm(raw[s]["states"].float(), (dim,)) for s in splits}   # hub.Writer's source_norm
        sweep = {}
        for lam in a.lams:
            sol = ridge(x["train"].reshape(-1, dim), target["train"].reshape(-1, target["train"].shape[-1]), lam)
            w = as_writer(sol, dim, target["train"].shape[-1])
            with torch.no_grad():
                sweep[lam] = F.cosine_similarity(w(raw["val"]["states"].float()), target["val"], dim=-1).mean().item()
            print(f"{k}: ridge {lam:g}: val cosine {sweep[lam]:.4f}", flush=True)
        lam = max(sweep, key=sweep.get)
        sol = ridge(x["train"].reshape(-1, dim), target["train"].reshape(-1, target["train"].shape[-1]), lam)
        w = as_writer(sol, dim, target["train"].shape[-1])
        with torch.no_grad():
            codes = {s: w(raw[s]["states"].float()) for s in splits}
        fit = {"ridge": lam, "ridge sweep (val cosine)": sweep}
        for s in splits:
            fit.update(code_stats(codes[s], target[s], f"{s}"))
        print(f"{k}: ridge {lam:g}: " + "  ".join(f"{kk}={v:.3f}" for kk, v in fit.items() if not isinstance(v, dict)),
              flush=True)
        torch.save(dict(state=w.state_dict(), kind="ridge", eval_codes=codes["eval"], fit=fit, std=a.std),
                   out / f"{k}-ridge.pt")
        report[f"W_{k} ridge"] = fit
        if a.mlp_epochs:
            m, best = fit_mlp({s: raw[s]["states"].float() for s in ("train", "val")},
                              {s: target[s] for s in ("train", "val")}, dim, target["train"].shape[-1], a.mlp_epochs)
            with torch.no_grad():
                codes = {s: m(raw[s]["states"].float()) for s in splits}
            fit = {"mlp val cosine (best epoch)": best}
            for s in splits:
                fit.update(code_stats(codes[s], target[s], f"{s}"))
            print(f"{k}: mlp: " + "  ".join(f"{kk}={v:.3f}" for kk, v in fit.items()), flush=True)
            torch.save(dict(state=m.state_dict(), kind="mlp", eval_codes=codes["eval"], fit=fit, std=a.std),
                       out / f"{k}-mlp.pt")
            report[f"W_{k} mlp"] = fit
    if a.hub:   # Part 2b: W_M by ridge to Qwen's hub codes on N shared cards
        saved = torch.load(Path(a.hub) / "hub.pt", map_location="cpu")
        q = {s: load_cache(a.cache_dir, "Q", s) for s in splits}
        wq = Writer(q["train"]["states"].shape[-1])
        wq.load_state_dict(saved["writers"]["Q"])
        with torch.no_grad():
            hubq = {s: wq.eval()(q[s]["states"].float()) for s in splits}                 # [n, 8, 512]
        curve = []
        for n in a.curve:
            sol = ridge(target["train"][:n].reshape(-1, target["train"].shape[-1]), hubq["train"][:n].reshape(-1, HUB),
                        a.join_lam)
            wm = as_writer(sol, target["train"].shape[-1], HUB)
            with torch.no_grad():
                codes = {s: wm(std[s]["states"].float()) for s in splits}
            point = dict(shared_cards=n, ridge=a.join_lam, state=wm.state_dict(), eval_codes=codes["eval"])
            for s in ("train", "val", "eval"):
                point.update(code_stats(codes[s] if s != "train" else codes[s][:n], hubq[s] if s != "train" else hubq[s][:n],
                                        f"W_M vs W_Q, {s}"))
            print(f"join-b N={n}: " + "  ".join(f"{kk}={v:.3f}" for kk, v in point.items()
                                                 if isinstance(v, float) and "train" not in kk), flush=True)
            curve.append(point)
        torch.save(dict(curve=curve, hub=str(a.hub)), out / "join-b.pt")
        report["join-b"] = [{k: v for k, v in p.items() if k not in ("state", "eval_codes")} for p in curve]
    (out / "fits.json").write_text(json.dumps(report, indent=2))


def cmd_cross(a):
    """Part 1's first contact (and each LLM's writer to its own reader) through the standard, and Part 2b's ridge
    curve through the hub's readers, all on cached codes."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    parties = {k: Party(k, a.depth, torch.bfloat16) for k in ("S", "Q")}
    exs = held_out(a.eval_n)
    metrics, answers = {}, {}
    mfile, afile = out / "metrics.json", out / "answers.json"
    if mfile.exists():   # a later call adds to an earlier one's results
        metrics = json.loads(mfile.read_text())
    if afile.exists():
        answers = json.loads(afile.read_text())
    save = lambda: (mfile.write_text(json.dumps(metrics, indent=2)),
                    afile.write_text(json.dumps(answers, indent=1, ensure_ascii=False)))
    if a.part1:
        readers = {"S": load_reader(Path(a.rs) / "reader.pt", parties["S"], 384),
                   "Q": load_reader(Path(a.rq) / "reader.pt", parties["Q"], 384)}
        for kind in a.writer_kinds:
            codes = {k: torch.load(Path(a.writers) / f"{k}-{kind}.pt", map_location="cpu")["eval_codes"][:a.eval_n]
                     for k in ("S", "Q")}
            rows = blank_rows(exs)
            for pair in a.pairs:
                w, r = pair.split(">")
                with torch.no_grad():
                    msgs = readers[r](codes[w].to(device))
                metrics.update(answer_pair(parties[r], msgs, exs, rows, f"{pair} ({kind})"))
                answers[f"part1-{kind}"] = rows
                save()
    if a.hub:
        hub_readers, saved = load_hub(a.hub, parties)
        curve = torch.load(Path(a.writers) / "join-b.pt", map_location="cpu")["curve"]
        rows = blank_rows(exs)
        for point in curve:
            if point["shared_cards"] not in a.curve:
                continue
            for r in a.join_readers:
                with torch.no_grad():
                    msgs = hub_readers[r](point["eval_codes"][:a.eval_n].to(device))
                metrics.update(answer_pair(parties[r], msgs, exs, rows,
                                           f"join-b M>{r} N={point['shared_cards']} [{Path(a.hub).name}]"))
                answers["join-b"] = rows
                save()
    if a.hub and a.join_a:   # Part 2a's W_M (trained through SmolLM2's hub reader) on this hub's readers
        wm = Writer(384).to(device)
        wm.load_state_dict(torch.load(Path(a.join_a) / "writer.pt", map_location=device)["state"])
        states = load_cache(a.cache_dir, "l6", "eval")["states"][:a.eval_n]
        assert load_cache(a.cache_dir, "l6", "eval")["cards"][:a.eval_n] == [e.card for e in exs]
        rows = blank_rows(exs)
        with torch.no_grad():
            codes = wm.eval()(states.to(device))
        for r in a.join_readers:
            with torch.no_grad():
                msgs = hub_readers[r](codes)
            metrics.update(answer_pair(parties[r], msgs, exs, rows, f"join-a M>{r} [{Path(a.hub).name}]"))
            answers["join-a"] = rows
            save()
    save()
    print(json.dumps(metrics, indent=2))


def cmd_join(a):
    """Part 2a: MiniLM's hub writer W_M (384 -> 512) trained only through SmolLM2's frozen hub reader (M>S), then
    tested on each hub's Qwen reader (M>Q), which never trained with MiniLM."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    log = open(out / "log.jsonl", "a")
    torch.manual_seed(a.seed)
    parties = {k: Party(k, a.depth, torch.bfloat16) for k in ("S", "Q")}
    std = Standard("l6")
    # only finished hub runs (hub.py saves hub.pt during training too; metrics.json comes at the end)
    hubs = {Path(h).name: load_hub(h, parties) for h in a.hubs if (Path(h) / "metrics.json").exists()}
    first = next(iter(hubs.values()))[0]
    for name, (readers, _) in hubs.items():    # SmolLM2's hub reader is v15a's in every hub run: check
        for k, v in readers["S"].state_dict().items():
            assert torch.equal(v, first["S"].state_dict()[k]), f"{name}'s SmolLM2 reader differs"
    r_s = first["S"]
    wm = Writer(std.dim).to(device)
    print(f"W_M ({std.dim} -> {HUB}) learns through SmolLM2's hub reader; hubs for M>Q: {list(hubs)}", flush=True)
    exs = held_out(a.eval_n)
    with torch.no_grad():
        states = collect(std.read_cards, [e.card for e in exs])                     # [n, 8, 384] raw

    def quick_eval(step):
        wm.eval()
        n = min(64, len(exs))
        with torch.no_grad():
            msgs = r_s(wm(states[:n].to(device)))
        m = answer_pair(parties["S"], msgs, exs[:n], blank_rows(exs[:n]), "M>S", controls=False)
        log.write(json.dumps(dict(step=step, eval=m)) + "\n"); log.flush()
        wm.train()
        torch.save(dict(state=wm.state_dict(), args=vars(a)), out / "writer.pt")

    stats = train(list(wm.parameters()), lambda cards: r_s(wm(std.read_cards(cards))), parties["S"], a, log,
                  quick_eval)
    torch.save(dict(state=wm.state_dict(), args=vars(a)), out / "writer.pt")
    print("final evaluation ...", flush=True)
    wm.eval()
    rows, metrics = blank_rows(exs), dict(stats)
    with torch.no_grad():
        codes = wm(states.to(device))
        metrics.update(answer_pair(parties["S"], r_s(codes), exs, rows, "M>S"))
        for name, (readers, saved) in hubs.items():
            metrics.update(answer_pair(parties["Q"], readers["Q"](codes), exs, rows, f"M>Q [{name}]"))
        # how close MiniLM's hub codes are to Qwen's (W_Q, v15a's in every hub) for the same cards
        wq = Writer(parties["Q"].dim).to(device)
        wq.load_state_dict(next(iter(hubs.values()))[1]["writers"]["Q"])
        hq = collect(lambda cs: parties["Q"].read_cards(cs)[0], [e.card for e in exs])
        metrics.update(code_stats(codes.cpu(), wq.eval()(hq.to(device)).cpu(), "W_M vs W_Q, eval"))
    metrics["chance"] = sum(CHANCE.values()) / len(CHANCE)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "answers.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    log.write(json.dumps(dict(final=metrics)) + "\n"); log.close()
    print(json.dumps(metrics, indent=2))


def pct(m, k):
    return f"{100 * m[k]:.1f}" if k in m else "-"


def row3(m, tag):
    return " | ".join(pct(m, k) for k in (tag, tag + " wrong", tag + " mean")) + " | " + \
        " / ".join(pct(m, f"{tag}: {kind}") for kind in CHANCE)


def cmd_table(a):
    """Markdown tables from the run folders (no model)."""
    load = lambda f: json.loads(Path(f).read_text()) if Path(f).exists() else {}
    rs, rq, cross = load("runs/esp-RS/metrics.json"), load("runs/esp-RQ/metrics.json"), load(f"{a.cross}/metrics.json")
    fits = load("runs/esp-writers/fits.json")
    print("| pair | writer -> reader | right | wrong msg | mean msg | city / color / number |\n|---|---|---|---|---|---|")
    print(f"| M>S | MiniLM's codes -> R_S | {row3(rs, 'M>S')} |")
    print(f"| M>Q | MiniLM's codes -> R_Q | {row3(rq, 'M>Q')} |")
    for kind in ("ridge", "mlp"):
        for pair, desc in (("S>S", "W_S -> R_S"), ("Q>Q", "W_Q -> R_Q"), ("Q>S", "W_Q -> R_S (first contact)"),
                           ("S>Q", "W_S -> R_Q (first contact)")):
            if f"{pair} ({kind})" in cross:
                print(f"| {pair} | {desc}, {kind} writers | {row3(cross, f'{pair} ({kind})')} |")
    for h in ("h1b-independent-align", "h1c-independent-recon", "h3-joint-recon"):
        m = load(f"runs/{h}/metrics.json")
        if m:
            print(f"| S>Q | hub {h}, zero-shot | {row3(m, 'S>Q')} |")
    print()
    print("| writer | ridge | held-out cosine (all / names / values) | another card | nearest code is its own (eval) |\n|---|---|---|---|---|")
    for k, f in fits.items():
        if k.startswith("W_"):
            print(f"| {k} | {f.get('ridge', '-')} | {f['val cosine']:.3f} / {f['val cosine, names']:.3f} / "
                  f"{f['val cosine, values']:.3f} | {f['val cosine, another card']:.3f} | "
                  f"{f.get('eval nearest code is its own', float('nan')):.3f} |")
    print()
    join, ml = load("runs/esp-join/metrics.json"), load("runs/esp-RS-ml/metrics.json")
    hubs = [k[len("M>Q ["):-1] for k in join if k.startswith("M>Q [") and k.endswith("]")]
    hubs += sorted({k.split("[")[1].rstrip("]") for k in cross if k.startswith("join-") and "[" in k} - set(hubs))
    print("| W_M | M>S right / wrong / mean | " + " | ".join(f"M>Q [{h}] right / wrong / mean" for h in hubs) +
          " | cosine to W_Q (eval) |\n|---|---|" + "---|" * len(hubs) + "---|")
    trip = lambda m, t: " / ".join(pct(m, k) for k in (t, t + " wrong", t + " mean"))
    cells = []
    for h in hubs:
        cells.append(trip(join, f"M>Q [{h}]") if f"M>Q [{h}]" in join else trip(cross, f"join-a M>Q [{h}]"))
    print(f"| (a) trained through R_S | {trip(join, 'M>S')} | " + " | ".join(cells) +
          f" | {join.get('W_M vs W_Q, eval cosine', float('nan')):.3f} |")
    for p in fits.get("join-b", []):
        n = p["shared_cards"]
        s_key = next((k for k in cross if k.startswith(f"join-b M>S N={n} [")), None)
        cells = [trip(cross, f"join-b M>Q N={n} [{h}]") for h in hubs]
        print(f"| (b) ridge to W_Q, N={n} | {trip(cross, s_key) if s_key else '-'} | " + " | ".join(cells) +
              f" | {p['W_M vs W_Q, eval cosine']:.3f} |")
    print()
    if ml:
        print("| card language | multilingual MiniLM -> R_S (right / wrong / mean) | said in the card's language | "
              "English MiniLM -> R_S |\n|---|---|---|---|")
        for lang in babel.LANGS:
            t = "M>S" if lang == "en" else f"M({lang})>S"
            if t in ml:
                print(f"| {lang} | {trip(ml, t)} | {pct(ml, t + ': local value')} | {trip(rs, t) if t in rs else '-'} |")


def cmd_smoke(a):
    """Every GPU path at toy size, into runs/esp-smoke: caching, the readers (both LLMs; English and multilingual
    MiniLM), writers, Part 1's cross evaluation; with --part2 also Part 2's paths."""
    base = Path(a.out)
    common = dict(depth=0.67, batch=2, lr=5e-4, warmup=2, recon_frac=0.25, eval_every=2, seed=30,
                  cache_dir=str(base / "cache"), cache_sizes={"train": 40, "val": 16, "eval": 8})
    for llm, std, langs in (("S", "l6", ["en", "de"]), ("Q", "l6", ["en"]), ("S", "ml", ["en", "de"])):
        cmd_reader(argparse.Namespace(**common, llm=llm, std=std, cache=True, langs=langs, align_steps=2, steps=3,
                                      eval_n=8, out=str(base / f"R{llm}-{std}")))
    cmd_writers(argparse.Namespace(cache_dir=common["cache_dir"], std="l6", llms=["S", "Q"], lams=[1e-2, 1e-1],
                                   mlp_epochs=1, hub=a.hub if a.part2 else None, curve=[10, 30], join_lam=1e-2,
                                   out=str(base / "writers")))
    cmd_cross(argparse.Namespace(depth=0.67, eval_n=8, out=str(base / "cross"), part1=True, rs=str(base / "RS-l6"),
                                 rq=str(base / "RQ-l6"), writers=str(base / "writers"), writer_kinds=["ridge", "mlp"],
                                 pairs=["Q>S", "S>Q"], hub=a.hub if a.part2 else None, curve=[10, 30],
                                 join_readers=["S", "Q"], join_a=None, cache_dir=common["cache_dir"]))
    if a.part2:
        cmd_join(argparse.Namespace(**{k: v for k, v in common.items() if k not in ("cache_dir", "cache_sizes")},
                                    hubs=[a.hub], align_steps=2, steps=3, eval_n=8, out=str(base / "join")))
        cmd_cross(argparse.Namespace(depth=0.67, eval_n=8, out=str(base / "cross"), part1=False, rs=None, rq=None,
                                     writers=str(base / "writers"), writer_kinds=[], pairs=[], hub=a.hub, curve=[],
                                     join_readers=["Q"], join_a=str(base / "join"), cache_dir=common["cache_dir"]))
    (base / "PASSED").write_text("ok\n")
    print("smoke: all paths ran", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def training(sp, seed):
        sp.add_argument("--depth", type=float, default=0.67, help="LLM writers read this deep (Qwen 16/24, SmolLM2 21/32)")
        sp.add_argument("--align-steps", type=int, default=300)
        sp.add_argument("--steps", type=int, default=2000)
        sp.add_argument("--batch", type=int, default=8)
        sp.add_argument("--lr", type=float, default=5e-4)
        sp.add_argument("--warmup", type=int, default=100)
        sp.add_argument("--recon-frac", type=float, default=0.25)
        sp.add_argument("--eval-every", type=int, default=500)
        sp.add_argument("--eval-n", type=int, default=300)
        sp.add_argument("--seed", type=int, default=seed)
        sp.add_argument("--out", required=True)

    c = sub.add_parser("check")
    c.add_argument("--n", type=int, default=2000)
    c.add_argument("--seed", type=int, default=1234)
    r = sub.add_parser("reader")
    r.add_argument("--llm", required=True, choices=["S", "Q"])
    r.add_argument("--std", default="l6", choices=list(STANDARDS))
    r.add_argument("--cache", action="store_true", help="first cache the LLM's states and the standard's states")
    r.add_argument("--cache-dir", default="runs/esp-cache")
    r.add_argument("--langs", nargs="+", default=["en"], choices=list(babel.LANGS))
    training(r, 30)
    r.set_defaults(cache_sizes=None)
    w = sub.add_parser("writers")
    w.add_argument("--cache-dir", default="runs/esp-cache")
    w.add_argument("--std", default="l6", choices=list(STANDARDS))
    w.add_argument("--llms", nargs="+", default=["S", "Q"])
    w.add_argument("--lams", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    w.add_argument("--mlp-epochs", type=int, default=0)
    w.add_argument("--hub", default=None, help="a hub run: also fit W_M to its W_Q codes (Part 2b)")
    w.add_argument("--curve", type=int, nargs="+", default=CURVE)
    w.add_argument("--join-lam", type=float, default=1e-2, help="hub.rosetta's penalty")
    w.add_argument("--out", default="runs/esp-writers")
    x = sub.add_parser("cross")
    x.add_argument("--depth", type=float, default=0.67)
    x.add_argument("--eval-n", type=int, default=300)
    x.add_argument("--part1", action="store_true")
    x.add_argument("--rs", default="runs/esp-RS")
    x.add_argument("--rq", default="runs/esp-RQ")
    x.add_argument("--writers", default="runs/esp-writers")
    x.add_argument("--writer-kinds", nargs="+", default=["ridge"])
    x.add_argument("--pairs", nargs="+", default=["Q>S", "S>S", "S>Q", "Q>Q"])
    x.add_argument("--hub", default=None, help="a hub run for Part 2b's curve")
    x.add_argument("--curve", type=int, nargs="+", default=CURVE)
    x.add_argument("--join-readers", nargs="+", default=["S", "Q"])
    x.add_argument("--join-a", default=None, help="Part 2a's run folder: test its W_M on --hub's readers too")
    x.add_argument("--cache-dir", default="runs/esp-cache")
    x.add_argument("--out", required=True)
    j = sub.add_parser("join")
    j.add_argument("--hubs", nargs="+", required=True, help="hub runs: the first one's SmolLM2 reader trains W_M; "
                                                             "every one's Qwen reader tests M>Q")
    training(j, 50)
    t = sub.add_parser("table")
    t.add_argument("--cross", default="runs/esp-cross")
    s = sub.add_parser("smoke")
    s.add_argument("--hub", default="runs/h1b-independent-align")
    s.add_argument("--part2", action="store_true")
    s.add_argument("--out", default="runs/esp-smoke")
    a = p.parse_args()
    {"check": cmd_check, "reader": cmd_reader, "writers": cmd_writers, "cross": cmd_cross, "join": cmd_join,
     "smoke": cmd_smoke, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
