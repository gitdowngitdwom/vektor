"""Does reading a spelling back catch its mistakes? The forward speller's beam candidates (sender ->
receiver pieces) are scored again by a speller of the other direction (receiver -> sender pieces):
how likely it spells each candidate back into the sender's own pieces of the word. Score = forward
+ lam * backward. lam is chosen on unseen words that are not test words, then the test.
speller_rerank.py <vektor dir> <forward.pt> <backward.pt> <beam> <lams...>"""
import random, re, sys
import torch
import torch.nn.functional as F
torch.backends.mps.is_available = lambda: False
sys.path.insert(0, sys.argv[1])
import speller as sp_mod
import open_hub
from cards import make_name

K, SCALE = sp_mod.K, sp_mod.SCALE
fw, snd, rcv = sp_mod.load(sys.argv[2])  # sender's pieces -> receiver's pieces
bw, rcv2, snd2 = sp_mod.load(sys.argv[3])  # receiver's pieces -> sender's pieces
assert rcv2.tok.name_or_path == rcv.tok.name_or_path and snd2.tok.name_or_path == snd.tok.name_or_path
beam = int(sys.argv[4])
if fw.allowed is not None:
    fw.allowed = torch.tensor(sp_mod.latin_pieces(rcv.tok), dtype=torch.long)
if bw.allowed is not None:
    bw.allowed = torch.tensor(sp_mod.latin_pieces(snd.tok), dtype=torch.long)
bw_table = bw.choices(snd.unit)
bw_index = torch.full((len(snd.unit),), -1, dtype=torch.long)
bw_index[bw.allowed if bw.allowed is not None else torch.arange(len(snd.unit))] = torch.arange(len(bw_table))
print(f"forward {sys.argv[2]} ({fw.align}), backward {sys.argv[3]} ({bw.align}), beam {beam}", flush=True)


@torch.no_grad()
def beam_with_scores(sp, src, mask, unit):
    """speller.Speller.spell_beam, also returning each candidate's log-probability."""
    n = len(src)
    mem, m = sp.encode(src, mask).repeat_interleave(beam, 0), mask.repeat_interleave(beam, 0)
    prev = torch.zeros(n * beam, 0, dtype=torch.long)
    score = torch.full((n, beam), float("-inf"))
    score[:, 0] = 0
    table = sp.choices(unit)
    for _ in range(K):
        out = F.normalize(sp.decode(mem, m, prev, unit)[:, -1].float(), dim=-1)
        logp = F.log_softmax(SCALE * out @ table.T, -1).view(n, beam, -1)
        score, idx = (score[:, :, None] + logp).view(n, -1).topk(beam, -1)
        keep = (idx // logp.shape[-1])[:, :, None].expand(-1, -1, prev.shape[1])
        prev = torch.cat([prev.view(n, beam, -1).gather(1, keep), sp.to_ids(idx % logp.shape[-1])[:, :, None]], 2)
        prev = prev.view(n * beam, -1)
    return prev.view(n, beam, K).tolist(), score.tolist()


@torch.no_grad()
def back_score(rows, own):
    """log P(the sender's own pieces | a candidate's receiver pieces), by the backward speller."""
    src, mask = sp_mod.source_rows([[t for t in r if t != rcv.blank] or [rcv.blank] for r in rows])
    tgt = sp_mod.target_rows(snd, own, bw.align)
    out = F.normalize(bw.decode(bw.encode(rcv.table[src], mask), mask, tgt[:, :-1], snd.unit).float(), dim=-1)
    logp = F.log_softmax(SCALE * out @ bw_table.T, -1)
    idx = bw_index[tgt]
    got = logp.gather(2, idx.clamp(min=0)[:, :, None]).squeeze(2)
    return torch.where(idx >= 0, got, torch.full_like(got, -1e4)).sum(1).tolist()


def spell(words, lams, chunk=64):
    """Each lam's spelling of every word: the receiver's K pieces, recut its own way."""
    fix = (lambda r: sp_mod.right_align(r, rcv.blank)) if fw.align == "left" else (lambda r: r)
    out = {lam: [] for lam in lams}
    for i in range(0, len(words), chunk):
        ws = words[i:i + chunk]
        own = [snd.pieces(w) for w in ws]
        src, mask = sp_mod.source_rows(own)
        cands, fwd = beam_with_scores(fw, snd.table[src], mask, rcv.unit)
        per_word = []
        for cs, fs in zip(cands, fwd):
            best = {}
            for c, f in zip(cs, fs):  # the same text cut two ways is one candidate
                c = tuple(sp_mod.canonical(rcv.tok, fix(c)))
                best[c] = max(best.get(c, float("-inf")), f)
            per_word.append(best)
        bwd = iter(back_score([r for b in per_word for r in b], [o for o, b in zip(own, per_word) for _ in b]))
        for best in per_word:
            scored = [(r, f, next(bwd)) for r, f in best.items()]
            for lam in lams:
                out[lam].append(list(max(scored, key=lambda x: x[1] + lam * x[2])[0]))
    return out


def accuracy(words, lams):
    want = sp_mod.target_rows(rcv, [rcv.pieces(w) for w in words]).tolist()
    got = spell(words, lams)
    return {lam: sum(g == t for g, t in zip(got[lam], want)) / len(words) for lam in lams}


v = open_hub.vocab()
task = {w.lower() for split in v.values() for kind, ws in split.items() if kind != "number" for w in ws}
names = {make_name(random.Random(10_000_000 + i)).lower() for i in range(30_000)}
skip = task | names
rows = [r.rstrip("\n").split("\t") for r in open(open_hub.DATA / "geonames/cities15000.txt", encoding="utf-8")]
towns = sorted({r[2] for r in rows if re.fullmatch(r"[A-Z][a-z]{2,11}", r[2]) and int(r[14]) < 100_000
                and open_hub.held_out(r[2]) and r[2].lower() not in skip})
words = sorted({w.strip() for w in open("/usr/share/dict/words") if re.fullmatch(r"[a-z]{4,10}", w.strip())
                and open_hub.held_out(w.strip()) and w.strip() not in skip})
val = {"towns": random.Random(0).sample(towns, 1000), "dictionary words": random.Random(0).sample(words, 1000)}
test = {f"held-out {k}": v["test"][k] for k in ("city", "color", "word")}
lams = [float(x) for x in sys.argv[5:]]
for name, ws in {**val, **test}.items():
    acc = accuracy(ws, lams)
    print(f"{name} ({len(ws)}): " + "  ".join(f"lam {lam}: {a:.4f}" for lam, a in acc.items()), flush=True)
