"""A separate speller for the open hub: how a word is written, from the sender's token embeddings
to the receiver's word pieces, learned from the two models' embedding tables alone.

o5's spelled slots come out of the same 512-number code as the word's meaning, through a linear
writer and a small MLP. Held-out words come out right about 70% of the time, and some come out as
a known word of like meaning (chestnut -> cranberry): the code carries meaning and the speller
uses it. With every spelled slot made right, o5 answers 95% of held-out questions (o5's oracle
evaluation), so the spelling is what is left. This speller reads only Qwen's input embeddings of
the word's pieces (no layer above them, so no meaning) and writes SmolLM2's pieces one at a time,
each knowing the ones before it. Neither model runs: the two embedding tables and the two
tokenizers are all it needs, so it trains in minutes on every string of the spelling drill (none
of them held out) and is tested on the held-out words. open_hub.py --speller puts its pieces into
o5's messages in place of o5's own.

Either way round (--src, --tgt: the model whose embeddings it reads, the one whose pieces it
writes). Besides the drill's strings it learns made-up names like the cards' and the numbers, so it
can spell every word of a message. A word's pieces are cut as in a card: " " + the word, without a
lone leading space piece (in a card the space before a number is a piece of its own and not part of
the number). It writes only the receiver's pieces that occur in its training targets: Qwen has
151,936 pieces, most of them never part of a word like these, and its softmax is the slow part.

    python3 gpu_lock.py -- python3 -I -u speller.py --out runs/sp1-speller
    python3 gpu_lock.py -- python3 -I -u speller.py --src S --tgt Q --names 30000 --restrict --out runs/sp2-speller-S-Q
"""
import argparse
import re, json, math, random, sys, time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer

from cards import NUMBERS, make_name
from hub import MODELS, device
from open_hub import drill_words, vocab

K = 4        # the receiver's last 4 pieces of each word, right-aligned, blank before a short word (as open_hub)
MAX_IN = 8   # the sender's last 8 pieces of the word
SCALE = 30.0  # cosine logits, as run.align_loss


def embedding_table(name):
    """A model's input embedding table, read from its weights file without loading the model."""
    with safe_open(hf_hub_download(name, "model.safetensors", local_files_only=True), "pt") as f:
        return f.get_tensor("model.embed_tokens.weight")


class Side:
    """One model's tokenizer and embedding table."""

    def __init__(self, key):
        self.tok = AutoTokenizer.from_pretrained(MODELS[key])
        self.table = embedding_table(MODELS[key]).to(device)
        self.unit = F.normalize(self.table.float(), dim=-1)
        self.blank = self.tok.convert_tokens_to_ids("Ġ")

    def pieces(self, word):
        """The word's pieces as in a card: " " + word, without a lone leading space piece."""
        p = self.tok(" " + word, add_special_tokens=False).input_ids
        return p[1:] if len(p) > 1 and p[0] == self.blank else p


def source_rows(ids_list):
    """The sender's last MAX_IN pieces of each word, right-aligned: ids [B, MAX_IN] and mask."""
    ids = torch.zeros(len(ids_list), MAX_IN, dtype=torch.long)
    mask = torch.zeros(len(ids_list), MAX_IN, dtype=torch.bool)
    for b, p in enumerate(ids_list):
        p = p[-MAX_IN:]
        ids[b, MAX_IN - len(p):] = torch.tensor(p)
        mask[b, MAX_IN - len(p):] = True
    return ids.to(device), mask.to(device)


def target_rows(S, ids_list, align="right"):
    """The receiver's last K pieces of each word: right-aligned, blank before a short word (as
    open_hub reads them), or left-aligned, blank after it (as a speller trained with --align left
    writes them: the blank is where it stops)."""
    rows = [p[-K:] for p in ids_list]
    return torch.tensor([[S.blank] * (K - len(p)) + p if align == "right" else p + [S.blank] * (K - len(p))
                         for p in rows], device=device)


def right_align(row, blank):
    """A row written left to right (its pieces, then blanks) as open_hub reads it: the pieces before
    the first blank, right-aligned."""
    p = list(row)
    p = p[:p.index(blank)] if blank in p else p
    return [blank] * (K - len(p)) + p


class Speller(nn.Module):
    def __init__(self, src_dim, tgt_dim, d=512, layers=3, heads=8, allowed=None, align="right"):
        super().__init__()
        # The order it writes a word's pieces in: right-aligned (the blanks first, so it must know the
        # number of pieces before it writes one), or left to right, then a blank to stop.
        self.align = align
        # The receiver's pieces it can write (those in its training targets), or None: all of them.
        if allowed is not None:
            self.register_buffer("allowed", torch.as_tensor(allowed, dtype=torch.long))
        else:
            self.allowed = None
        self.inp = nn.Sequential(nn.LayerNorm(src_dim), nn.Linear(src_dim, d))
        self.pos = nn.Parameter(torch.randn(MAX_IN, d) * 0.02)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True),
            layers, enable_nested_tensor=False)
        self.prev = nn.Linear(tgt_dim, d)  # the piece written before, as the receiver's unit embedding
        self.slot = nn.Parameter(torch.randn(K, d) * 0.02)
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True), layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, tgt_dim))

    def choices(self, unit):
        """The rows of the receiver's unit embeddings it can write."""
        return unit if self.allowed is None else unit[self.allowed]

    def to_ids(self, idx):
        return idx if self.allowed is None else self.allowed[idx]

    def encode(self, src, mask):
        return self.enc(self.inp(src.float()) + self.pos, src_key_padding_mask=~mask)

    def decode(self, mem, mask, prev, unit):
        """Output vectors for slots 0..len(prev), each knowing the pieces before it."""
        n = prev.shape[1] + 1
        x = self.slot[:n].expand(len(mem), -1, -1)
        if n > 1:
            x = x + F.pad(self.prev(unit[prev]), (0, 0, 1, 0))
        causal = torch.triu(torch.full((n, n), float("-inf"), device=mem.device), 1)
        return self.out(self.dec(x, mem, tgt_mask=causal, memory_key_padding_mask=~mask))

    def loss(self, src, mask, tgt, unit, table, index):
        """table: self.choices(unit); index: each receiver piece's row in it."""
        out = F.normalize(self.decode(self.encode(src, mask), mask, tgt[:, :-1], unit).float(), dim=-1)
        logits = SCALE * out.flatten(0, 1) @ table.T
        target = index[tgt.flatten()]
        cos = logits.gather(1, target[:, None]).squeeze(1) / SCALE
        return F.cross_entropy(logits, target) + (1 - cos).mean()

    @torch.no_grad()
    def spell(self, src, mask, unit):
        """Greedy: the receiver's pieces for each word [B, K]."""
        mem, prev = self.encode(src, mask), torch.zeros(len(src), 0, dtype=torch.long, device=src.device)
        table = self.choices(unit)
        for _ in range(K):
            out = F.normalize(self.decode(mem, mask, prev, unit)[:, -1].float(), dim=-1)
            prev = torch.cat([prev, self.to_ids((out @ table.T).argmax(-1, keepdim=True))], 1)
        return prev

    @torch.no_grad()
    def spell_beam(self, src, mask, unit, beam=4):
        """Beam search: each word's beam best piece sequences, best first [B, beam, K]."""
        n = len(src)
        mem, m = self.encode(src, mask).repeat_interleave(beam, 0), mask.repeat_interleave(beam, 0)
        prev = torch.zeros(n * beam, 0, dtype=torch.long, device=src.device)
        score = torch.full((n, beam), float("-inf"), device=src.device)
        score[:, 0] = 0
        table = self.choices(unit)
        for _ in range(K):
            out = F.normalize(self.decode(mem, m, prev, unit)[:, -1].float(), dim=-1)
            logp = F.log_softmax(SCALE * out @ table.T, -1).view(n, beam, -1)
            score, idx = (score[:, :, None] + logp).view(n, -1).topk(beam, -1)
            keep = (idx // logp.shape[-1])[:, :, None].expand(-1, -1, prev.shape[1])
            prev = torch.cat([prev.view(n, beam, -1).gather(1, keep), self.to_ids(idx % logp.shape[-1])[:, :, None]], 2)
            prev = prev.view(n * beam, -1)
        return prev.view(n, beam, K)


def canonical(tok, row):
    """The receiver's own cut of the text a row of its pieces spells: "chest|nut" -> "chestnut". Only
    the receiver's tokenizer is used, never the word that was sent. A row that does not start at a
    word's start (a word longer than K pieces) is left as it is."""
    blank = tok.convert_tokens_to_ids("Ġ")
    text = tok.decode([t for t in row if t != blank])
    if not text.startswith(" ") or not text.strip():
        return list(row)
    p = tok(" " + text.strip(), add_special_tokens=False).input_ids[-K:]
    return [blank] * (K - len(p)) + p


def spell_words(sp, src_table, tgt_tok, tgt_unit, ids_list, how="greedy", beam=4):
    """The receiver's K pieces for each word (a list of the sender's piece ids). how: 'greedy';
    'canonical', greedy and then cut the receiver's way; 'beam', beam search; 'beam-canonical', the
    best beam that already is the receiver's cut, else the best beam cut the receiver's way;
    'beam-recut', the best beam cut the receiver's way."""
    src, mask = source_rows(ids_list)
    blank = tgt_tok.convert_tokens_to_ids("Ġ")
    fix = (lambda r: right_align(r, blank)) if getattr(sp, "align", "right") == "left" else (lambda r: r)
    if how in ("greedy", "canonical"):
        rows = [fix(r) for r in sp.spell(src_table[src], mask, tgt_unit).tolist()]
        return [canonical(tgt_tok, r) for r in rows] if how == "canonical" else rows
    out = []
    for cands in sp.spell_beam(src_table[src], mask, tgt_unit, beam).tolist():
        cands = [fix(c) for c in cands]
        if how == "beam":
            out.append(cands[0])
        elif how == "beam-recut":
            out.append(canonical(tgt_tok, cands[0]))
        else:
            cut = [c for c in cands if canonical(tgt_tok, c) == c]
            out.append(cut[0] if cut else canonical(tgt_tok, cands[0]))
    return out


def spell_candidates(sp, src_table, tgt_tok, tgt_unit, ids_list, beam=4):
    """Each word's distinct beam candidates, cut the receiver's way, best first: the first is
    spell_words' 'beam-recut'. The others are the speller's own near misses (open_hub --spell-noise)."""
    src, mask = source_rows(ids_list)
    blank = tgt_tok.convert_tokens_to_ids("Ġ")
    fix = (lambda r: right_align(r, blank)) if getattr(sp, "align", "right") == "left" else (lambda r: r)
    out = []
    for cands in sp.spell_beam(src_table[src], mask, tgt_unit, beam).tolist():
        seen = []
        for c in cands:
            c = canonical(tgt_tok, fix(c))
            if c not in seen:
                seen.append(c)
        out.append(seen)
    return out


def latin_pieces(tok):
    """A tokenizer's Latin-script pieces: a word or a part of one (letters, with ' . - inside), a
    number, or the blank. A speller trained to write a restricted set of pieces (--restrict) reads out
    over these instead: the pieces it never wrote in training, most of a large vocabulary's whole
    words, were never pushed down in training either, and so it can write them. With the reverse
    speller (sp2) this takes held-out words from 32% to 98% (beam-recut)."""
    return [i for i in range(len(tok)) if re.fullmatch(r" ?[A-Za-z][A-Za-z'.\-]*| ?[0-9]+| ", tok.decode([i]))]


def load(path):
    """A trained speller and the two sides it was trained between: the sender's, the receiver's."""
    saved = torch.load(path, map_location=device)
    snd, rcv = Side(saved.get("src", "Q")), Side(saved.get("tgt", "S"))
    sp = Speller(snd.table.shape[1], rcv.table.shape[1], **saved["shape"], allowed=saved.get("allowed")).to(device)
    sp.load_state_dict(saved["speller"]); sp.eval()
    return sp, snd, rcv


def accuracy(sp, Q, S, words, chunk=None, how="greedy"):
    """Share of words whose K slots all come out right. A beam spells beam rows a word: fewer words a chunk."""
    chunk = chunk or (256 if how in ("greedy", "canonical") else 64)
    sp.eval()
    right = 0
    for i in range(0, len(words), chunk):
        ws = words[i:i + chunk]
        pred = torch.tensor(spell_words(sp, Q.table, S.tok, S.unit, [Q.pieces(w) for w in ws], how), device=device)
        right += (pred == target_rows(S, [S.pieces(w) for w in ws])).all(-1).sum().item()
    sp.train()
    return right / len(words)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=12_000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--src", default="Q", help="the model whose input embeddings the speller reads")
    p.add_argument("--tgt", default="S", help="the model whose pieces it writes")
    p.add_argument("--names", type=int, default=0, help="made-up names like the cards' to learn as well")
    p.add_argument("--align", default="right", choices=["right", "left"],
                   help="the order it writes a word's pieces in: right-aligned as open_hub reads them (the blanks "
                        "first), or left to right and then a blank to stop (turned back to open_hub's order)")
    p.add_argument("--restrict", action="store_true",
                   help="write only the receiver's pieces that occur in the training targets")
    p.add_argument("--metrics-only", action="store_true",
                   help="no training: the final checks of the speller saved in --out, with the settings it was trained with")
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.metrics_only:
        args = SimpleNamespace(**{**vars(args), **json.loads((out / "config.json").read_text()),
                                  "out": args.out, "metrics_only": True})
    else:
        (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    torch.manual_seed(args.seed)

    Q, S = Side(args.src), Side(args.tgt)  # Q: the sender's side, S: the receiver's, whichever models they are
    pool = drill_words([SimpleNamespace(tok=Q.tok), SimpleNamespace(tok=S.tok)])
    # Cities come capitalized on the cards, the drill's strings in lower case: both forms, and the numbers.
    train = [w for x in pool for w in (x, x.capitalize())] + [str(n) for n in NUMBERS] * 10
    vals = vocab()
    held = {w.lower() for kind, ws in vals["test"].items() for w in ws}
    names = sorted({make_name(random.Random(10_000_000 + i)) for i in range(args.names)} - {w.capitalize() for w in held})
    train += names
    plural = {"city": "cities", "color": "colors", "word": "words"}
    tests = {f"held-out {plural[kind]}": ws for kind, ws in vals["test"].items() if kind != "number"}
    tests["training words (all kinds)"] = random.Random(1).sample(
        [w for kind, ws in vals["train"].items() for w in ws if kind != "number"], 2000)
    if args.names:
        tests["numbers"] = [str(n) for n in NUMBERS]
        tests["made-up names (learned: there are only so many)"] = random.Random(2).sample(names, min(1000, len(names)))
    seen = {w.lower() for w in train}
    leaks = sum(w.lower() in seen for kind, ws in vals["test"].items() if kind != "number" for w in ws)
    print(f"{len(pool)} drill strings, {len(train)} to train on; held-out words among them: {leaks}; "
          f"held-out: {({k: len(v) for k, v in tests.items()})}", flush=True)

    src_all, mask_all = source_rows([Q.pieces(w) for w in train])
    tgt_all = target_rows(S, [S.pieces(w) for w in train], args.align)
    allowed = sorted(set(tgt_all.flatten().tolist())) if args.restrict else None
    sp = Speller(Q.table.shape[1], S.table.shape[1], d=args.d, layers=args.layers, allowed=allowed,
                 align=args.align).to(device)
    if args.metrics_only:
        sp.load_state_dict(torch.load(out / "speller.pt", map_location=device)["speller"])
    table = sp.choices(S.unit)
    index = torch.full((len(S.unit),), -1, dtype=torch.long, device=device)
    index[torch.as_tensor(allowed, device=device) if allowed else torch.arange(len(S.unit), device=device)] = \
        torch.arange(len(table), device=device)
    print(f"it writes {len(table)} of the receiver's {len(S.unit)} pieces", flush=True)
    # Trained on a restricted set of pieces, it is checked as it will be used: reading out over every
    # Latin-script piece of the receiver (the held-out words' own pieces are mostly not in the set).
    latin = torch.tensor(latin_pieces(S.tok), dtype=torch.long, device=device) if args.restrict else None

    def check(how="greedy"):
        trained = sp.allowed
        if latin is not None:
            sp.allowed = latin
        try:
            return {name: accuracy(sp, Q, S, ws, how=how) for name, ws in tests.items()}
        finally:
            sp.allowed = trained
    opt = torch.optim.AdamW(sp.parameters(), lr=args.lr, weight_decay=0.01)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    log = open(out / "log.jsonl", "a" if args.metrics_only else "w")
    t0, order, at = time.time(), torch.randperm(len(train)), 0
    for step in range(1, 0 if args.metrics_only else args.steps + 1):
        if at + args.batch > len(train):
            order, at = torch.randperm(len(train)), 0
        idx = order[at:at + args.batch].to(device); at += args.batch
        loss = sp.loss(Q.table[src_all[idx]], mask_all[idx], tgt_all[idx], S.unit, table, index)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(sp.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 100 == 0:
            rate = (time.time() - t0) / step
            row = {"step": step, "spell_loss": loss.item(), "lr": sched.get_last_lr()[0]}
            if step % args.eval_every == 0 or step == args.steps:
                row["check"] = check()
            log.write(json.dumps(row) + "\n"); log.flush()
            print(f"step {step:6d}  loss {loss.item():.3f}  {rate:.3f}s/step  eta {rate * (args.steps - step) / 60:.0f} min"
                  + (f"  {({k: round(v, 3) for k, v in row['check'].items()})}" if "check" in row else ""), flush=True)
    if not args.metrics_only:
        torch.save({"speller": sp.state_dict(), "shape": {"d": args.d, "layers": args.layers, "align": args.align},
                    "src": args.src, "tgt": args.tgt, "allowed": allowed}, out / "speller.pt")
    # The training's cached GPU memory is given back first: a beam read out over a large vocabulary's
    # pieces needs it (sp4, Qwen's 150k pieces, ran out of memory here).
    del opt
    if device.type == "mps":
        torch.mps.empty_cache()
    metrics = check()
    metrics.update({f"{name} (beam-recut)": v for name, v in check("beam-recut").items()})
    metrics["readout"] = "Latin-script pieces" if args.restrict else "all pieces"
    metrics["train_minutes"] = ((out / "speller.pt").stat().st_mtime - (out / "config.json").stat().st_mtime) / 60 \
        if args.metrics_only else (time.time() - t0) / 60
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.write(json.dumps({"final": metrics}) + "\n"); log.close()
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
