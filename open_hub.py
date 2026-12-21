"""Vektor 3, step 1: an open vocabulary.

hub_probe.py found that the round table's code is a closed code book. It carries the 16 cities, 12
colors and 90 numbers it was trained on and almost nothing else (cities and colors it never saw: 0-2%;
pets and jobs: 0-16%; the receiver answers a known word instead, violet -> purple), and its
who-owns-what holds for 2 people only. Here Qwen's writer and SmolLM2's reader keep learning, from the
round table's maps, on cards drawn from thousands of real words:

  city    single-word cities of 100,000 people or more (GeoNames, CC BY 4.0)
  color   the one-word color names of the xkcd color survey (CC0), plus the 12 old colors
  word    "Rutoka's lucky word is harbor.": common English words (google-10000-english, ranks 200 on)
  number  10 to 99, as before

with 2, 3 or 4 people per card. A fixed fifth of all words, whatever their role, is held out and never
trained on, and so are hub_probe.py's test words (its new cities and colors, pets and jobs). The 16
old cities and 12 old colors stay in training.

Evaluation (300 questions each): held-out words, the training words, held-out words with 3 and 4
people, the old cards; another card's message as the control; SmolLM2 and Qwen reading the held-out
cards as text. Then hub_probe.py on the saved hub (it keeps every other map of the round table).

    python3 gpu_lock.py -- python3 -I -u open_hub.py --out runs/o1-open-vocab
    python3 gpu_lock.py -- python3 -u hub_probe.py --hub runs/o1-open-vocab --pairs 'Q>S' --text S Q --out runs/probe-o1

It reads downloaded files, hence python3 -I (no imports from the working directory); the script's own
folder is put on the path below.
"""
import argparse, json, math, random, re, sys, time, zlib
from dataclasses import dataclass, field, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

from cards import CITIES, COLORS, JOBS as CARD_JOBS, NUMBERS, PREFIX, RECON_QUESTION, make_name
from hub import Party, Reader, Writer, device, plain_norm
from translator import source_norm
from hub_probe import JOBS as PROBE_JOBS, NEW_CITIES, NEW_COLORS, PETS, fact_regex, last_pieces
import run
from run import align_loss, answer_words, is_correct

DATA = Path(__file__).resolve().parent / "data"
TEMPLATES = {
    "city": ("{n} lives in {v}.", "Where does {n} live?"),
    "color": ("{n} likes the color {v}.", "Which color does {n} like?"),
    "number": ("{n}'s lucky number is {v}.", "What is {n}'s lucky number?"),
    "word": ("{n}'s lucky word is {v}.", "What is {n}'s lucky word?"),
}
# Two other wordings of each question, never trained on (probe_cram.py, open_hub.py --reworded)
REWORDED = {
    "city": ["Which city is {n}'s home?", "Name the city {n} lives in."],
    "color": ["What is {n}'s favorite color?", "Name the color {n} likes."],
    "number": ["Which number is lucky for {n}?", "Name {n}'s lucky number."],
    "word": ["Which word is lucky for {n}?", "Name {n}'s lucky word."],
}
OLD = {"city": CITIES, "color": COLORS, "number": NUMBERS}
REGEX =fact_regex({k: (t, q, None) for k, (t, q) in TEMPLATES.items()})


def held_out(word):
    """A fixed fifth of all words, by a hash of the word: the same word is held out in every role."""
    return zlib.crc32(word.lower().encode()) % 5 == 0


def vocab():
    rows = [line.rstrip("\n").split("\t") for line in open(DATA / "geonames/cities15000.txt", encoding="utf-8")]
    cities = {r[2] for r in rows if re.fullmatch(r"[A-Z][a-z]{2,11}", r[2]) and int(r[14]) >= 100_000}
    xkcd = [line.split("\t")[0] for line in open(DATA / "xkcd/rgb.txt", encoding="utf-8") if not line.startswith("#")]
    colors = {c for c in xkcd if re.fullmatch(r"[a-z]{3,12}", c)}
    common = [w.strip() for w in open(DATA / "words/google-10000-english-no-swears.txt", encoding="utf-8")]
    words = {w for w in common[200:] if re.fullmatch(r"[a-z]{4,10}", w)}
    banned = {w.lower() for w in NEW_CITIES + NEW_COLORS + PETS + PROBE_JOBS + CARD_JOBS}
    old = {w.lower() for w in CITIES + COLORS}
    out = {"train": {}, "test": {}}
    for kind, ws in (("city", cities | set(CITIES)), ("color", colors | set(COLORS)), ("word", words)):
        ws = sorted(w for w in ws if w.lower() not in banned)
        out["train"][kind] = [w for w in ws if w.lower() in old or not held_out(w)]
        out["test"][kind] = [w for w in ws if w.lower() not in old and held_out(w)]
    for split in out:
        out[split]["number"] = NUMBERS
    return out


def drill_words(parties, seed=7, blends=60_000):
    """Strings for the spelling drill (--drill): every alphabetic word piece of the given models,
    every GeoNames city of 15,000+ people, the whole common-word list and the xkcd colors, plus
    made-up blends of two or three of them. None is held out (the test split's hash) or one of the
    probe's words, so every held-out word stays unseen as a word; its pieces can occur inside other
    strings, as they already did inside training words."""
    banned = {w.lower() for w in NEW_CITIES + NEW_COLORS + PETS + PROBE_JOBS + CARD_JOBS}
    ok = lambda w: re.fullmatch(r"[a-z]{3,12}", w) is not None and not held_out(w) and w not in banned
    pool = set()
    for party in parties:
        pool |= {party.tok.convert_tokens_to_string([p]).strip().lower() for p in party.tok.get_vocab()}
    pool |= {r.split("\t")[2].lower() for r in open(DATA / "geonames/cities15000.txt", encoding="utf-8")}
    pool |= {w.strip().lower() for w in open(DATA / "words/google-10000-english-no-swears.txt", encoding="utf-8")}
    pool |= {r.split("\t")[0].lower() for r in open(DATA / "xkcd/rgb.txt", encoding="utf-8") if not r.startswith("#")}
    real = sorted(w for w in pool if ok(w))
    rng, made = random.Random(seed), set()
    while len(made) < blends:
        w = "".join(rng.choice(real) for _ in range(rng.choice((2, 2, 3))))
        if ok(w):
            made.add(w)
    return real + sorted(made)


@dataclass
class Ex:
    card: str
    question: str
    answer: str
    kind: str
    name: str = ""
    facts: dict = field(default_factory=dict)


def make_ex(rng, vals, entities, recon_frac=0.0, kinds=tuple(TEMPLATES)):
    names = []
    while len(names) < entities:
        name = make_name(rng)
        if name not in names:
            names.append(name)
    facts = {n: {k: rng.choice(vals[k]) for k in kinds} for n in names}
    sentences = [TEMPLATES[k][0].format(n=n, v=v) for n in names for k, v in facts[n].items()]
    rng.shuffle(sentences)
    card = " ".join(sentences)
    if rng.random() < recon_frac:
        return Ex(card, RECON_QUESTION, card, "recon", "", facts)
    name, kind = rng.choice(names), rng.choice(list(kinds))
    return Ex(card, TEMPLATES[kind][1].format(n=name), facts[name][kind], kind, name, facts)


def eval_set(vals, n, entities, seed, kinds=tuple(TEMPLATES)):
    rng = random.Random(seed)
    return [make_ex(rng, vals, entities, 0.0, kinds) for _ in range(n)]


@torch.no_grad()
def states(party, cards):
    """party's states at each card's message positions (padded) and which positions are real."""
    seqs = [party.bos + party.tok(PREFIX + c, add_special_tokens=False).input_ids for c in cards]
    width = max(map(len, seqs))
    ids = torch.tensor([q + [party.tok.pad_token_id] * (width - len(q)) for q in seqs], device=device)
    mask = torch.tensor([[1] * len(q) + [0] * (width - len(q)) for q in seqs], device=device)
    h = party.model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[party.layer].float()
    pos = [[i + len(party.bos) for i in last_pieces(party.tok, c, REGEX)] for c in cards]
    n = max(map(len, pos))
    idx = torch.tensor([p + [p[-1]] * (n - len(p)) for p in pos], device=device)
    vmask = torch.tensor([[1] * len(p) + [0] * (n - len(p)) for p in pos], device=device)
    return h[torch.arange(len(cards), device=device)[:, None], idx], vmask


def own_pieces(party, cards, n):
    """The receiver's own last piece of each message word (the alignment target), -100 as padding."""
    out = []
    for c in cards:
        toks = party.tok(PREFIX + c, add_special_tokens=False).input_ids
        p = last_pieces(party.tok, c, REGEX)
        out.append([toks[i] for i in p] + [-100] * (n - len(p)))
    return torch.tensor(out, device=device)


ORDER = "names-first"  # --order: "names-first" (every name, then every value) or "grouped" (each name, then its values)


def word_pieces(tok, card):
    """Like last_pieces, but every piece of each message word: a list of token indices per word."""
    offsets = tok(PREFIX + card, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    a = len(PREFIX)
    pieces = lambda s, e: [i for i, (x, y) in enumerate(offsets) if x < e and y > s]
    matches = list(REGEX.finditer(card))
    first = {}
    for m in matches:
        first.setdefault(m.group("name"), (a + m.start("name"), a + m.end("name")))
    if ORDER == "grouped":  # each name, then that person's values in card order: who has what is the order
        words = []
        for nm in sorted(first):
            words.append(pieces(*first[nm]))
            words += [pieces(a + m.start("value"), a + m.end("value")) for m in matches if m.group("name") == nm]
        return words
    return ([pieces(*first[nm]) for nm in sorted(first)] +
            [pieces(a + m.start("value"), a + m.end("value")) for m in matches])


def word_is_name(card):
    """For each message word, in word_pieces' order: is it a name (True) or a value (False)?"""
    matches = list(REGEX.finditer(card))
    names = sorted({m.group("name") for m in matches})
    if ORDER == "grouped":
        return [f for nm in names for f in [True] + [False] * sum(m.group("name") == nm for m in matches)]
    return [True] * len(names) + [False] * len(matches)


def word_texts(card):
    """Each message word as the card writes it, in word_pieces' order."""
    matches = list(REGEX.finditer(card))
    names = sorted({m.group("name") for m in matches})
    if ORDER == "grouped":
        return [w for nm in names for w in [nm] + [m.group("value") for m in matches if m.group("name") == nm]]
    return names + [m.group("value") for m in matches]


KNOWN = set()  # the shared lexicon (--spell-drop, --short-known): the training words, which may travel as one vector


PAIR, RECEIVER = "Q>S", "S"  # the direction (--sender, --receiver), for the metrics' names
NAMES = {"Q": "Qwen", "S": "SmolLM2", "L": "LFM2"}
PAD_TO = 1  # piece_states pads its batch to a multiple of this (--pad-to; see run.PAD_MULTIPLE)


@torch.no_grad()
def piece_states(party, cards, k, form_layer=None):
    """party's states at the last k pieces of each message word, right-aligned and zero-padded:
    [B, n, k, dim], which of them are real [B, n, k], and which words are real [B, n]. With
    form_layer, that layer's states at the same pieces (0: the token embeddings, how the word is
    written) follow the writer layer's in the last dimension: [B, n, k, 2 * dim]."""
    seqs = [party.bos + party.tok(PREFIX + c, add_special_tokens=False).input_ids for c in cards]
    width = -(-max(map(len, seqs)) // PAD_TO) * PAD_TO
    ids = torch.tensor([q + [party.tok.pad_token_id] * (width - len(q)) for q in seqs], device=device)
    mask = torch.tensor([[1] * len(q) + [0] * (width - len(q)) for q in seqs], device=device)
    hs = party.model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
    h = hs[party.layer].float()
    if form_layer is not None:
        h = torch.cat([h, hs[form_layer].float()], -1)
    words = [word_pieces(party.tok, c) for c in cards]
    n = max(map(len, words))
    idx = torch.zeros(len(cards), n, k, dtype=torch.long)
    pmask = torch.zeros(len(cards), n, k)
    for b, ws in enumerate(words):
        for j, p in enumerate(ws):
            p = p[-k:]
            idx[b, j, k - len(p):] = torch.tensor(p) + len(party.bos)
            pmask[b, j, k - len(p):] = 1
    wmask = torch.tensor([[1] * len(ws) + [0] * (n - len(ws)) for ws in words], device=device)
    rows = torch.arange(len(cards), device=device)[:, None, None]
    return h[rows, idx.to(device)] * pmask.to(device)[..., None], pmask.to(device), wmask


def spell_targets(party, cards, n, k, blank):
    """The receiver's own last k pieces of each message word, right-aligned, blank before a short
    word, -100 for padding: [B, n * k]."""
    out = []
    for c in cards:
        toks = party.tok(PREFIX + c, add_special_tokens=False).input_ids
        ws = word_pieces(party.tok, c)
        row = []
        for p in ws:
            p = [toks[i] for i in p][-k:]
            row += [blank] * (k - len(p)) + p
        out.append(row + [-100] * (k * (n - len(ws))))
    return torch.tensor(out, device=device)


class WordWriter(nn.Module):
    """One hub code per word, from the sender's states at the word's last k pieces. Starts as the
    round table's writer (the last piece only): the other pieces enter through zeroed weights.
    With form_layer, the sender's states at that layer for the same pieces (0: its own token
    embeddings) enter through a further zeroed map, so how a word is written can reach the code:
    the layer-16 states carry what it means, and new words came out as known ones of like meaning
    (o2: swamp -> grass, copper -> bronze)."""

    def __init__(self, base, k, form_layer=None):
        super().__init__()
        self.norm, self.last = base.inp[0], base.inp[1]
        self.prev = nn.Linear(self.last.in_features * (k - 1), self.last.out_features, bias=False)
        nn.init.zeros_(self.prev.weight)
        self.form_layer = form_layer
        if form_layer is not None:
            dim = self.last.in_features
            self.form_norm = source_norm(dim)
            self.form = nn.Linear(dim * k, self.last.out_features, bias=False)
            nn.init.zeros_(self.form.weight)

    def forward(self, h, pmask):
        dim = self.last.in_features
        x = self.norm(h[..., :dim]) * pmask[..., None]
        code = self.last(x[..., -1, :]) + self.prev(x[..., :-1, :].flatten(-2))
        if self.form_layer is not None:
            code = code + self.form((self.form_norm(h[..., dim:]) * pmask[..., None]).flatten(-2))
        return plain_norm(code)


class SpellReader(nn.Module):
    """Each hub code -> k slots in the receiver's own word pieces (the spelling, learned with an
    alignment loss) and then the round table's reader of the code (the meaning, and whose it is)."""

    def __init__(self, base, k, hidden):
        super().__init__()
        self.base, self.k = base, k
        hub, dim = base.lin.in_features, base.lin.out_features
        self.mlp = nn.Sequential(nn.Linear(hub, hidden), nn.GELU(), nn.Linear(hidden, k * dim))

    def forward(self, z):
        spelled = F.normalize(self.mlp(plain_norm(z)).unflatten(-1, (self.k, -1)), dim=-1) * self.base.tgt_norm
        return spelled, torch.cat([spelled, self.base(z)[:, :, None]], 2).flatten(1, 2)


def nearest(vecs, table, chunk=256):
    """Each vector's nearest row of table (unit rows, by cosine), a few hundred vectors at a time:
    all slots of 16 cards at once against SmolLM2's 49k pieces ran out of GPU memory (o2)."""
    flat = F.normalize(vecs.float().flatten(0, -2), dim=-1)
    near = torch.cat([(flat[i:i + chunk] @ table.T).argmax(-1) for i in range(0, len(flat), chunk)])
    return near.view(vecs.shape[:-1])


SPELLED = {}  # (the sender's pieces of a word, how) -> the separate speller's pieces for it
NEAR_MISSES = {}  # the sender's pieces of a word -> the speller's other beam candidates for it
NOISE = [0, 0]  # with --spell-noise: words given a near miss, words spelled


def separate_spelling(sp, Q, S, cards, n, k, how="greedy", every=False, tables=None, noise=0.0, rng=None):
    """The separate speller's pieces (speller.py) for each value word, from Qwen's own pieces of it
    in the card: [B, n, k] receiver piece ids, -1 for padding and for the names and numbers, which
    keep the writer's own spelling (it spells all of them right, and in a card a number's pieces lack
    the space the speller learned it with: the space is a piece of its own there). how: the
    speller's way of decoding (speller.spell_words). every: every word, names and numbers too (a run
    trained with the speller has no spelling of its own). tables: the sender's embeddings and the
    receiver's unit embeddings on the speller's device, if not the Parties' own. noise (training,
    --spell-noise): this share of the words get one of the speller's near misses in place of its
    spelling, picked by rng; the answer stays the right word."""
    from speller import spell_candidates, spell_words
    out = torch.full((len(cards), n, k), -1, dtype=torch.long)
    where, words = [], []
    for b, c in enumerate(cards):
        toks = Q.tok(PREFIX + c, add_special_tokens=False).input_ids
        for j, (p, name) in enumerate(zip(word_pieces(Q.tok, c), word_is_name(c))):
            ids = [toks[i] for i in p]
            if every or (not name and not Q.tok.decode(ids).strip().isdigit()):
                where.append((b, j)); words.append(tuple(ids))
    todo = sorted({w for w in words if (w, how) not in SPELLED})
    src, unit = tables or (Q.emb.weight, S.unit_emb)
    if todo:
        for w, ids in zip(todo, spell_words(sp, src, S.tok, unit, [list(w) for w in todo], how)):
            SPELLED[w, how] = ids
    todo = sorted({w for w in words if w not in NEAR_MISSES}) if noise else []
    if todo:
        for w, cands in zip(todo, spell_candidates(sp, src, S.tok, unit, [list(w) for w in todo])):
            NEAR_MISSES[w] = [c for c in cands if c != SPELLED[w, how]]
    for (b, j), w in zip(where, words):
        ids = SPELLED[w, how]
        if noise:
            NOISE[1] += 1
            if NEAR_MISSES[w] and rng.random() < noise:
                ids = rng.choice(NEAR_MISSES[w])
                NOISE[0] += 1
        out[b, j] = torch.tensor(ids)
    return out.to(device)


def encode(Q, W, R, cards, spell, snap=None, oracle=None, speller=None, noise=0.0, rng=None, blank=None,
           shorten=None):
    """The messages for cards (one [length, dim] tensor each), and what the alignment loss needs:
    the vectors to align and which words are real. With snap (the receiving Party), each spelled
    slot is replaced by the receiver's own embedding of its nearest piece, so wherever the spelling
    is right the receiver reads exactly the pieces it would read in text; meaning slots stay as sent.
    With oracle (the receiving Party), each spelled slot is the receiver's embedding of the right
    piece, as if the spelling were perfect: what the rest of the message is worth (eval only).
    With speller (a speller.Speller and the receiving Party), the values' spelled slots are the
    separate speller's pieces and the names' are o5's own, snapped (eval only). noise, rng: see
    separate_spelling (training with --spell-noise). With blank (the receiving Party), every spelled
    slot is the receiver's blank piece: what the meaning slots carry alone (eval only). With shorten
    (a set of known words, a share p and an rng), that share of the values in the set travel as
    their meaning slot alone, their spelled slots left out of the message (p 1: all of them)."""
    if spell:
        h, pmask, wmask = piece_states(Q, cards, spell, W.form_layer)
        spelled, msg = R(W(h, pmask))
        if snap is not None:
            exact = snap.emb.weight[nearest(spelled, snap.unit_emb)].to(msg.dtype)
            parts = msg.unflatten(1, (-1, spell + 1))
            msg = torch.cat([exact, parts[:, :, spell:]], 2).flatten(1, 2)
        if speller is not None:
            sp, S, how, every, tables = speller
            ids = (torch.full(spelled.shape[:-1], S.tok.convert_tokens_to_ids("Ġ"), device=spelled.device)
                   if every else nearest(spelled, S.unit_emb))
            new = separate_spelling(sp, Q, S, cards, ids.shape[1], spell, how, every, tables, noise, rng)
            spelled = S.emb.weight[torch.where(new >= 0, new, ids)].float()
            parts = msg.unflatten(1, (-1, spell + 1))
            msg = torch.cat([spelled.to(msg.dtype), parts[:, :, spell:]], 2).flatten(1, 2)
        if oracle is not None:
            blank = oracle.tok.convert_tokens_to_ids("Ġ")
            tg = spell_targets(oracle, cards, wmask.shape[1], spell, blank).view(len(cards), -1, spell)
            exact = oracle.emb.weight[tg.clamp(min=0)].to(msg.dtype)
            parts = msg.unflatten(1, (-1, spell + 1))
            msg = torch.cat([exact, parts[:, :, spell:]], 2).flatten(1, 2)
        if blank is not None:
            parts = msg.unflatten(1, (-1, spell + 1))
            empty = blank.emb.weight[blank.tok.convert_tokens_to_ids("Ġ")].to(msg.dtype)
            msg = torch.cat([empty.expand_as(parts[:, :, :spell]), parts[:, :, spell:]], 2).flatten(1, 2)
        keep = wmask.bool().cpu()[:, :, None].repeat(1, 1, spell + 1)  # the real words' slots
        if shorten is not None:  # a known value: its meaning slot alone
            known, p, rng_s = shorten
            for b, c in enumerate(cards):
                for j, (w, name) in enumerate(zip(word_texts(c), word_is_name(c))):
                    if not name and w in known and (p >= 1 or rng_s.random() < p):
                        keep[b, j, :spell] = False
        keep = keep.flatten(1).to(msg.device)
        return [m[kb] for m, kb in zip(msg, keep)], spelled, wmask
    h, vmask = states(Q, cards)
    msg = R(W(h))
    return [m[: int(k.sum())] for m, k in zip(msg, vmask)], msg, vmask


def miss_kind(gen, ex):
    if is_correct(gen, ex.answer, ex.question):
        return "right"
    words = set(answer_words(gen, ex.question))
    others = {f[ex.kind].lower() for nm, f in ex.facts.items() if nm != ex.name}
    return "other person's value" if others & words else "off-card"


@torch.no_grad()
def evaluate(Q, S, W, R, exs, tag, metrics, rows, text=(), spell=0, snap=False, answers=True, oracle=False,
             speller=None, meaning_only=False, shorten=None):
    """answers=False: the spelling measurements only (no receiver passes), for the drill phase."""
    W.eval(); R.eval()
    msgs, sp, said = [], [0, 0, 0, 0], {}
    for i in range(0, len(exs), 16):
        cards = [e.card for e in exs[i:i + 16]]
        m, spelled, wmask = encode(Q, W, R, cards, spell, snap=S if snap else None, oracle=S if oracle else None,
                                   speller=speller, blank=S if meaning_only else None, shorten=shorten)
        msgs += m
        if spell:
            # Does the code carry the spelling? Each slot's nearest piece in the receiver's vocabulary.
            blank = S.tok.convert_tokens_to_ids("Ġ")
            tg = spell_targets(S, cards, wmask.shape[1], spell, blank).view(len(cards), -1, spell)
            pred = nearest(spelled, S.unit_emb)
            piece, real = (tg >= 0) & (tg != blank), tg >= 0
            sp[0] += ((pred == tg) & piece).sum().item(); sp[1] += piece.sum().item()
            sp[2] += ((pred == tg) | ~real).all(-1)[wmask.bool()].sum().item(); sp[3] += wmask.sum().item()
            ok = ((pred == tg) | ~real).all(-1).tolist()  # each word: every slot spelled right?
            for c in range(len(cards)):
                for j in range(int(wmask[c].sum())):
                    word = S.tok.decode([t for t in tg[c, j].tolist() if t >= 0 and t != blank]).strip()
                    said.setdefault(i + c, {})[word] = ok[c][j]
    if spell:
        metrics[f"{tag}: spelling, pieces nearest the right one"] = sp[0] / sp[1]
        metrics[f"{tag}: spelling, words with every slot right"] = sp[2] / sp[3]
    metrics[f"{tag}: vectors per message"] = sum(map(len, msgs)) / len(msgs)
    metrics[f"{tag}: {NAMES[RECEIVER]} tokens per card as text"] = sum(len(S.ids(" " + e.card)) for e in exs) / len(exs)
    if not answers:
        W.train(); R.train()
        return
    n = len(exs)
    for i, e in enumerate(exs):
        row = dict(set=tag, card=e.card, question=e.question, answer=e.answer, kind=e.kind)
        if spell:  # None: the answer is longer than the spelled pieces
            row["asked word spelled right"] = said.get(i, {}).get(e.answer)
        row[PAIR] = S.answer_from_message(msgs[i], e.question)
        row[PAIR + " wrong"] = S.answer_from_message(msgs[(i + 1) % n], e.question)
        for who, party in text:
            row[f"text {who}"] = party.answer_from_text(e.card, e.question)
        rows.append(row)
    mine = rows[-n:]
    metrics[f"{tag}: {PAIR}"] = sum(is_correct(r[PAIR], e.answer, e.question) for r, e in zip(mine, exs)) / n
    metrics[f"{tag}: {PAIR} wrong"] = sum(is_correct(r[PAIR + " wrong"], e.answer, e.question) for r, e in zip(mine, exs)) / n
    for kind in sorted({e.kind for e in exs}):
        sub = [(r, e) for r, e in zip(mine, exs) if e.kind == kind]
        metrics[f"{tag}: {PAIR} {kind}"] = sum(is_correct(r[PAIR], e.answer, e.question) for r, e in sub) / len(sub)
    # One vector per word: can the receiver say a word that takes it several tokens? (Numbers are
    # always 3 tokens in SmolLM2, a space and two digits, so they are left out here.)
    by_len = {}
    for r, e in zip(mine, exs):
        if e.kind != "number":
            n_tok = len(S.ids(" " + e.answer))
            key = f"{e.kind}, {n_tok if n_tok < 4 else '4+'} tokens"
            by_len.setdefault(key, []).append(is_correct(r[PAIR], e.answer, e.question))
    metrics[f"{tag}: {PAIR} by the answer's length in {NAMES[RECEIVER]} tokens"] = {
        k: f"{sum(v) / len(v):.3f} of {len(v)}" for k, v in sorted(by_len.items())}
    if spell and not oracle:
        for flag, name in ((True, "right"), (False, "wrong"), (None, "longer than the spelled pieces")):
            sub = [is_correct(r[PAIR], e.answer, e.question) for r, e in zip(mine, exs)
                   if r["asked word spelled right"] is flag]
            if sub:
                metrics[f"{tag}: {PAIR} when the asked word's spelling is {name}"] = f"{sum(sub) / len(sub):.3f} of {len(sub)}"
    kinds = [miss_kind(r[PAIR], e) for r, e in zip(mine, exs)]
    metrics[f"{tag}: {PAIR} misses"] = {k: kinds.count(k) for k in ("right", "other person's value", "off-card")}
    for who, _ in text:
        metrics[f"{tag}: text {who}"] = sum(is_correct(r[f"text {who}"], e.answer, e.question) for r, e in zip(mine, exs)) / n
    W.train(); R.train()
    if device.type == "mps":
        torch.mps.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init-hub", default="runs/t1-round-table")
    p.add_argument("--entities", nargs="*", type=int, default=[2, 3, 4])
    p.add_argument("--spell", type=int, default=0,
                   help="k > 0: one code per word from the sender's last k pieces; the reader spells it in k of "
                        "the receiver's own pieces (aligned to them) before the round table's vector of it")
    p.add_argument("--hidden", type=int, default=2048, help="width of the spelling reader's MLP")
    p.add_argument("--align-weight", type=float, default=1.0,
                   help="with --spell: weight of the spelling alignment loss after the alignment-only steps")
    p.add_argument("--align-steps", type=int, default=300)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro", type=int, default=2, help="examples per forward pass; gradients are added up")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--recon-frac", type=float, default=0.25)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-n", type=int, default=300)
    p.add_argument("--seed", type=int, default=60)
    p.add_argument("--out", required=True)
    p.add_argument("--eval-only", action="store_true",
                   help="load the trained maps from --out (spell.pt, or hub.pt) and run only the final evaluation; "
                        "give the same --spell and --hidden as the training run")
    p.add_argument("--form-layer", type=int, default=None,
                   help="with --spell: the writer also reads the sender's states at this layer for each word's "
                        "pieces (0: its token embeddings), through a zeroed map")
    p.add_argument("--init-spell", default=None, help="with --spell: start from this spell.pt's writer and reader")
    p.add_argument("--drill", type=int, default=0,
                   help="with --spell: cards per step of extra strings (drill_words) for the spelling loss alone")
    p.add_argument("--drill-micro", type=int, default=8)
    p.add_argument("--snap-train", action="store_true",
                   help="in answer training the receiver reads the exact embedding of each spelled slot's nearest "
                        "piece, so the answer loss trains only the meaning slots and spelling only the spelling loss")
    p.add_argument("--order", choices=["names-first", "grouped"], default="names-first",
                   help="message word order: every name then every value, or each name followed by its own values")
    p.add_argument("--pad-to", type=int, default=1,
                   help="pad batches to a multiple of this; fewer tensor shapes, less GPU memory outside PyTorch")
    p.add_argument("--sender", default="Q", help="the model that writes the messages")
    p.add_argument("--receiver", default="S", help="the model that reads them")
    p.add_argument("--speller", default=None,
                   help="a separate speller (speller.py's speller.pt). In training: it spells every word, its "
                        "pieces fixed, and only the meaning is learned. With --eval-only of a run trained "
                        "without it: it spells the values in place of the run's own spelling, and the files "
                        "are metrics-speller.json and answers-speller.json")
    p.add_argument("--speller-readout", default=None, choices=["trained", "latin"],
                   help="with --speller: the pieces it may write: those it was trained to write (default), "
                        "or every Latin-script piece of the receiver (speller.latin_pieces)")
    p.add_argument("--speller-decode", default="greedy",
                   choices=["greedy", "canonical", "beam", "beam-canonical", "beam-recut"],
                   help="with --speller: how it decodes (speller.spell_words); other than greedy, the files "
                        "are named metrics-speller-<this>.json and answers-speller-<this>.json")
    p.add_argument("--spell-drop", type=float, default=0.0,
                   help="with --spell: this share of the values that are training words (the shared lexicon) travel "
                        "as their meaning slot alone, without their spelled slots, so the meaning slot must carry them")
    p.add_argument("--short-known", action="store_true",
                   help="with --eval-only: every value that is a training word as its meaning slot alone; writes "
                        "metrics-short.json and answers-short.json")
    p.add_argument("--spell-noise", type=float, default=0.0,
                   help="with --speller, in training: this share of the words get one of the speller's near "
                        "misses (its other beam candidates) in place of its spelling, the answer still the right "
                        "word, so that the reader learns to read past a misspelling with the meaning slot")
    p.add_argument("--oracle-spell", action="store_true",
                   help="with --eval-only: the held-out sets with every spelled slot made right, to see what "
                        "spelling costs; writes metrics-oracle.json and answers-oracle.json")
    p.add_argument("--blank-spelling", action="store_true",
                   help="with --eval-only: held-out and training cards with every spelled slot left blank, to see "
                        "what the meaning slots carry alone; writes metrics-blank.json and answers-blank.json (the "
                        "spelling figures in it are of the spelling that was left out)")
    p.add_argument("--reworded", action="store_true",
                   help="with --eval-only: the held-out and training 2-person cards with every question in the two "
                        "other wordings of REWORDED (never trained on), with the text baselines: are questions read, "
                        "or only the wordings trained on? Writes metrics-reworded.json and answers-reworded.json")
    p.add_argument("--skip-eval", action="store_true",
                   help="train and save only; run --eval-only after it, in a fresh process with all of the GPU")
    p.add_argument("--drill-answers", type=float, default=0.0,
                   help="with --drill: this share of the task's cards take their values from the drill strings, so "
                        "answers (and card repeats) cannot come from a memorized list: SmolLM2 has to copy the spelling")
    args = p.parse_args()
    global PAD_TO, ORDER, PAIR, RECEIVER
    PAD_TO, ORDER = args.pad_to, args.order
    run.PAD_MULTIPLE = args.pad_to
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:  # config.json describes the training run
        (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    log = open(out / "log.jsonl", "a")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    k = args.spell

    vals = vocab()
    sizes = {split: {kind: len(v) for kind, v in d.items()} for split, d in vals.items()}
    print(f"words per role: {sizes}", flush=True)
    (out / "vocab.json").write_text(json.dumps(vals, indent=0))
    KNOWN.update(w for ws in vals["train"].values() for w in ws)

    saved = torch.load(Path(args.init_hub) / "hub.pt", map_location=device)
    depth = saved["args"].get("depth", 0.67)
    trained = torch.load(out / ("spell.pt" if k else "hub.pt"), map_location=device) if args.eval_only else None
    if trained is not None and k:
        args.form_layer = trained.get("form_layer")  # build the writer the way it was trained
        args.snap_train = trained.get("snap_train", False)  # and evaluate it the way it was trained
        args.order = ORDER = trained.get("order", "names-first")
        args.sender, args.receiver = trained.get("sender", "Q"), trained.get("receiver", "S")
        if trained.get("speller") and not args.speller:  # trained with the separate speller: evaluated with it
            args.speller, args.speller_decode = trained["speller"], trained["speller_decode"]
            args.speller_readout = args.speller_readout or trained.get("speller_readout")
    args.speller_readout = args.speller_readout or "trained"
    PAIR, RECEIVER = f"{args.sender}>{args.receiver}", args.receiver
    # Q is the sender and S the receiver from here on, whichever models they are.
    Q, S = Party(args.sender, depth, torch.bfloat16), Party(args.receiver, depth, torch.bfloat16)
    W, R = Writer(Q.dim).to(device), Reader(S.dim, S.embed_norm).to(device)
    W.load_state_dict(saved["writers"][args.sender]); R.load_state_dict(saved["readers"][args.receiver])
    if k:
        W, R = WordWriter(W, k, args.form_layer).to(device), SpellReader(R, k, args.hidden).to(device)
        blank = S.tok.convert_tokens_to_ids("Ġ")
        print(f"spelling in {k} pieces; blank = {S.tok.convert_ids_to_tokens([blank])}; "
              f"form layer {args.form_layer}", flush=True)
        if args.init_spell and not args.eval_only:
            init = torch.load(args.init_spell, map_location=device)
            assert (init["spell"], init["hidden"]) == (k, args.hidden), "--init-spell has other --spell/--hidden"
            got = W.load_state_dict(init["writer"], strict=False)
            R.load_state_dict(init["reader"])
            print(f"started from {args.init_spell}; new and zeroed: {got.missing_keys}; "
                  f"not used: {got.unexpected_keys}", flush=True)
    total = args.align_steps + args.steps
    if trained is not None:
        if k:
            assert (trained["spell"], trained["hidden"]) == (k, args.hidden), "spell.pt has other --spell/--hidden"
            W.load_state_dict(trained["writer"]); R.load_state_dict(trained["reader"])
        else:
            W.load_state_dict(trained["writers"][args.sender]); R.load_state_dict(trained["readers"][args.receiver])
        total = 0  # no training steps
    speller = None
    if args.speller:  # the separate speller (speller.py)
        assert k and not args.drill, "--speller goes with --spell, and without --drill (nothing to drill)"
        import speller as speller_mod
        assert speller_mod.K == k
        # On the CPU: it is small, and its batches change shape every step. On the GPU each new shape
        # is another cached graph, and o6's first try ran out of GPU memory by step 50.
        speller_mod.device = torch.device("cpu")
        saved_sp = torch.load(args.speller, map_location="cpu")
        assert (saved_sp.get("src", "Q"), saved_sp.get("tgt", "S")) == (args.sender, args.receiver), \
            "the speller goes between other models"
        sp = speller_mod.Speller(Q.dim, S.dim, **saved_sp["shape"], allowed=saved_sp.get("allowed"))
        sp.load_state_dict(saved_sp["speller"]); sp.eval()
        if args.speller_readout == "latin":
            sp.allowed = torch.tensor(speller_mod.latin_pieces(S.tok), dtype=torch.long)
        tables = (Q.emb.weight.detach().float().cpu(), S.unit_emb.detach().float().cpu())
        # A run trained with it has no spelling of its own: it spells every word. Evaluating a run
        # that has one (o5 + sp1), only the values: names and numbers keep the run's own spelling.
        every = not args.eval_only or bool(trained.get("speller"))
        speller = (sp, S, args.speller_decode, every, tables)
        print(f"separate speller {args.speller} ({args.speller_decode}, {args.speller_readout} pieces), "
              f"{'every word' if every else 'the values'}", flush=True)
    drill = None
    if k and (args.drill or args.drill_answers) and not args.eval_only:
        pool = drill_words((Q, S))
        drill = {"city": [w.capitalize() for w in pool], "color": pool, "word": pool, "number": NUMBERS}
        print(f"spelling drill: {len(pool)} strings, e.g. {random.Random(1).sample(pool, 10)}", flush=True)
    params = list(W.parameters()) + list(R.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(total, 1))))))

    def save():
        if k:
            torch.save({"spell": k, "hidden": args.hidden, "form_layer": args.form_layer,
                        "snap_train": args.snap_train, "order": args.order, "sender": args.sender,
                        "receiver": args.receiver, "speller": args.speller, "speller_decode": args.speller_decode,
                        "speller_readout": args.speller_readout,
                        "writer": W.state_dict(),
                        "reader": R.state_dict(), "args": vars(args)}, out / "spell.pt")
            return
        new = {"writers": dict(saved["writers"]), "readers": dict(saved["readers"]), "codec": None,
               "args": dict(saved["args"], open_hub=vars(args))}
        new["writers"][args.sender], new["readers"][args.receiver] = W.state_dict(), R.state_dict()
        torch.save(new, out / "hub.pt")

    check = eval_set(vals["test"], 64, 2, seed=10_001)
    assert not args.spell_noise or speller is not None, "--spell-noise goes with --speller"
    noise_rng = random.Random(args.seed + 1)
    assert not args.spell_drop or k, "--spell-drop goes with --spell"
    drop_rng, check_known = random.Random(args.seed + 2), eval_set(vals["train"], 64, 2, seed=10_002)
    t0, running = time.time(), {}
    for step in range(1, total + 1):
        aligning = step <= args.align_steps
        # Which cards take their values from the drill's strings; sorted, so that most micro-batches hold
        # one kind and the answer loss can be logged for each kind (ce_real, ce_made_up).
        made_up = sorted(drill is not None and rng.random() < args.drill_answers for _ in range(args.batch))
        exs = [make_ex(rng, drill if m else vals["train"], rng.choice(args.entities),
                       0.0 if aligning else args.recon_frac) for m in made_up]
        split = {}
        # Micro-batches, gradients added up: repeating a 4-person card is ~200 tokens, and 8 at once
        # ran out of memory on the GPU.
        parts, finite = {}, True
        for i in range(0, len(exs), args.micro):
            sub = exs[i:i + args.micro]
            cards = [e.card for e in sub]
            msgs, vecs, wmask = encode(Q, W, R, cards, k, snap=S if args.snap_train and not aligning else None,
                                       speller=speller, noise=args.spell_noise, rng=noise_rng,
                                       shorten=(KNOWN, args.spell_drop, drop_rng) if args.spell_drop else None)
            sub_parts = {}
            if k and speller is None:
                al, st = align_loss(vecs.flatten(1, 2), wmask.repeat_interleave(k, 1),
                                    spell_targets(S, cards, wmask.shape[1], k, blank), S.unit_emb)
                sub_parts.update(align=al.item(), align_acc=st["align_acc"])
            elif aligning:
                al, st = align_loss(vecs, wmask, own_pieces(S, cards, vecs.shape[1]), S.unit_emb)
                sub_parts.update(align=al.item(), align_acc=st["align_acc"])
            if aligning:
                loss = al
            else:
                loss, lp = S.loss(sub, msgs)
                sub_parts["ce"] = lp["ce"]
                kinds = set(made_up[i:i + args.micro])
                if drill is not None and len(kinds) == 1:
                    key = "ce_made_up" if kinds.pop() else "ce_real"
                    tot, n = split.get(key, (0.0, 0))
                    split[key] = (tot + lp["ce"] * len(sub), n + len(sub))
                if k and speller is None:
                    loss = loss + args.align_weight * al
            if not math.isfinite(loss.item()):
                finite = False
                break
            (loss * len(sub) / len(exs)).backward()
            for name, v in sub_parts.items():
                parts[name] = parts.get(name, 0.0) + v * len(sub) / len(exs)
        for key, (tot, n) in split.items():
            parts[key] = tot / n
        if drill is not None and args.drill and finite:
            # The spelling drill: cards of extra strings, spelling loss only (no receiver passes).
            dex = [make_ex(rng, drill, rng.choice(args.entities)) for _ in range(args.drill)]
            for i in range(0, len(dex), args.drill_micro):
                cards = [e.card for e in dex[i:i + args.drill_micro]]
                _, vecs, wmask = encode(Q, W, R, cards, k)
                loss, st = align_loss(vecs.flatten(1, 2), wmask.repeat_interleave(k, 1),
                                      spell_targets(S, cards, wmask.shape[1], k, blank), S.unit_emb)
                if not math.isfinite(loss.item()):
                    finite = False
                    break
                (args.align_weight * loss * len(cards) / len(dex)).backward()
                parts["drill"] = parts.get("drill", 0.0) + loss.item() * len(cards) / len(dex)
                parts["drill_acc"] = parts.get("drill_acc", 0.0) + st["align_acc"] * len(cards) / len(dex)
            if device.type == "mps":
                # The drill's 49k-wide logits leave the GPU's block cache fragmented: o3 ran out of
                # memory at its first answer step (3.98 GiB in use, 4.31 GiB held elsewhere).
                torch.mps.empty_cache()
        if not finite:
            print(f"step {step}: loss {loss.item()}, skipped", flush=True)
            opt.zero_grad(set_to_none=True); sched.step()
            continue
        norms = [torch.nn.utils.clip_grad_norm_(list(m.parameters()), 1.0) for m in (W, R)]
        if not all(math.isfinite(n.item()) for n in norms):
            print(f"step {step}: gradient {[n.item() for n in norms]}, skipped", flush=True)
            opt.zero_grad(set_to_none=True); sched.step()
            continue
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        for name, v in parts.items():
            running[name] = v if name not in running else 0.95 * running[name] + 0.05 * v
        if step % 25 == 0 or step == 1:
            rate = (time.time() - t0) / step
            mem, gib = "", {}
            if device.type == "mps":
                # After emptying the cache, what Metal holds beyond live tensors is memory PyTorch does not
                # manage; it grew to 4.5 GiB in o3 and o4 and ran them out of memory.
                torch.mps.empty_cache()
                gib = {"gpu_gib": torch.mps.driver_allocated_memory() / 2**30,
                       "tensors_gib": torch.mps.current_allocated_memory() / 2**30}
                mem = f"  gpu {gib['gpu_gib']:.2f} GiB, tensors {gib['tensors_gib']:.2f}"
            print(f"step {step:5d}  " + "  ".join(f"{name} {v:.3f}" for name, v in running.items()) +
                  (f"  near misses {NOISE[0] / max(NOISE[1], 1):.2f}" if args.spell_noise else "") +
                  f"{mem}  {rate:.2f}s/step  eta {rate * (total - step) / 60:.0f} min", flush=True)
            noise = {"near_miss_share": NOISE[0] / max(NOISE[1], 1)} if args.spell_noise else {}
            log.write(json.dumps(dict(step=step, **running, **gib, **noise, lr=sched.get_last_lr()[0])) + "\n")
            log.flush()
        if step == args.align_steps:
            running = {}
        if aligning and k and step % args.eval_every == 0 and step < total:
            m = {}  # spelling only while there is no answer training
            evaluate(Q, S, W, R, check, "held-out words", m, [], spell=k, answers=False)
            print(f"  spell@{step}: " + "  ".join(f"{name}={v:.2f}" for name, v in m.items()), flush=True)
            log.write(json.dumps(dict(step=step, eval=m)) + "\n"); log.flush()
            save()  # o3 lost its whole spelling phase to a crash before the first answer check
        if step > args.align_steps and (step - args.align_steps) % args.eval_every == 0 and step < total:
            m, r = {}, []
            evaluate(Q, S, W, R, check, "held-out words", m, r, spell=k, snap=args.snap_train, speller=speller)
            if args.spell_drop:
                evaluate(Q, S, W, R, check_known, "known words as one vector", m, r, spell=k, speller=speller,
                         shorten=(KNOWN, 1.0, None))
            print(f"  eval@{step}: " + "  ".join(f"{name}={v:.2f}" for name, v in m.items() if isinstance(v, float)),
                  flush=True)
            log.write(json.dumps(dict(step=step, eval=m)) + "\n"); log.flush()
            save()
    if not args.eval_only:
        save()
        if args.skip_eval:
            print("saved; the final evaluation is left to a separate --eval-only run", flush=True)
            return

    minutes = (time.time() - t0) / 60
    if args.eval_only:  # the training's own figure: its console log's last "step N ... Xs/step" line
        f = Path(str(out) + ".log")
        last = re.findall(r"^step +(\d+) .* ([\d.]+)s/step", f.read_text(), re.M) if f.exists() else []
        minutes = int(last[-1][0]) * float(last[-1][1]) / 60 if last else None
    metrics, rows = {"train_minutes": minutes, "words per role": sizes}, []
    test, train = vals["test"], vals["train"]
    old = ("city", "color", "number")
    probe_words = {"city": NEW_CITIES, "color": NEW_COLORS, "number": NUMBERS}
    sets = [(eval_set(test, args.eval_n, 2, 10_000), "held-out words, 2 people",
             ((args.receiver, S), (args.sender, Q)), False),
            (eval_set(train, args.eval_n, 2, 10_000), "training words, 2 people", (), False),
            (eval_set(test, args.eval_n, 3, 10_000), "held-out words, 3 people", (), False),
            (eval_set(test, args.eval_n, 4, 10_000), "held-out words, 4 people", (), False),
            (eval_set(OLD, args.eval_n, 2, 10_000, kinds=old), "the old cards", (), False),
            (eval_set(probe_words, args.eval_n, 2, 10_000, kinds=old), "hub_probe's new cities and colors", (), False)]
    if k and args.snap_train:  # trained on snapped spelling: every set snapped, and one as sent
        sets = [(exs, tag, text, True) for exs, tag, text, _ in sets]
        sets.append((sets[0][0], "held-out words, 2 people, spelling as sent (not snapped)", (), False))
    elif k:  # the same held-out cards, each spelled slot snapped to SmolLM2's nearest piece
        sets.append((sets[0][0], "held-out words, 2 people, spelling snapped to SmolLM2's pieces", (), True))
    if speller is not None:  # the speller's pieces are exact: nothing to snap. The text baselines do not
        # depend on the messages (the same cards, the same models), so they are not run again.
        sets = [(exs, tag, (), False) for exs, tag, text, snap in sets if "as sent" not in tag and "snapped" not in tag]
    # the run's own result: without a speller, or with the one it was trained with, as it was trained
    own = speller is None or (speller[3] and trained is not None and
                              (args.speller, args.speller_decode, args.speller_readout) ==
                              (trained.get("speller"), trained.get("speller_decode"),
                               trained.get("speller_readout", "trained")))
    if not args.eval_only:
        own = True
    if args.oracle_spell:  # spelling's cost: the same held-out cards as sent, then spelled perfectly
        assert args.eval_only and k, "--oracle-spell goes with --eval-only and --spell"
        sets = [(sets[0][0], "held-out words, 2 people", (), args.snap_train, False),
                (sets[0][0], "held-out words, 2 people, spelled perfectly", (), False, True),
                (sets[3][0], "held-out words, 4 people, spelled perfectly", (), False, True)]
    elif args.blank_spelling:  # what the meaning slots carry alone: the same cards, nothing spelled
        assert args.eval_only and k, "--blank-spelling goes with --eval-only and --spell"
        sets = [(sets[i][0], sets[i][1] + ", meaning slots only", (), False, False) for i in (0, 1, 3)]
    elif args.short_known:  # the shared lexicon: every known value as its meaning slot alone
        assert args.eval_only and k, "--short-known goes with --eval-only and --spell"
        sets = [(sets[i][0], sets[i][1] + ", known words as one vector", (), False, False) for i in (0, 1, 3, 4)]
    elif args.reworded:  # the same cards, every question in two wordings never trained on
        assert args.eval_only, "--reworded goes with --eval-only"
        reword = lambda exs: [replace(e, question=REWORDED[e.kind][j].format(n=e.name)) for e in exs for j in (0, 1)]
        both = ((args.receiver, S), (args.sender, Q))
        sets = [(reword(sets[i][0]), sets[i][1] + ", reworded", both if i == 0 else (), False, False) for i in (0, 1)]
    else:
        sets = [(exs, tag, text, snap, False) for exs, tag, text, snap in sets]
    for exs, tag, text, snap, oracle in sets:
        evaluate(Q, S, W, R, exs, tag, metrics, rows, text=text, spell=k, snap=snap, oracle=oracle, speller=speller,
                 meaning_only=args.blank_spelling, shorten=(KNOWN, 1.0, None) if args.short_known else None)
    end = ("-oracle" if args.oracle_spell else "-blank" if args.blank_spelling else
           "-short" if args.short_known else "-reworded" if args.reworded else "" if own else
           "-speller" + ("-" + Path(args.speller).parent.name if trained.get("speller") else "")
           + ("" if args.speller_decode == "greedy" else "-" + args.speller_decode)
           + ("" if args.speller_readout == "trained" else "-" + args.speller_readout))
    (out / f"metrics{end}.json").write_text(json.dumps(metrics, indent=2))
    (out / f"answers{end}.json").write_text(json.dumps(rows, indent=1))
    if own and not args.oracle_spell and not args.blank_spelling and not args.short_known:  # the run's own result; the others stay out
        log.write(json.dumps(dict(final=metrics)) + "\n")
    log.close()
    for name, v in metrics.items():
        print(f"  {name}: {v if v is None or isinstance(v, (dict, str)) else round(v, 3)}", flush=True)


if __name__ == "__main__":
    main()
