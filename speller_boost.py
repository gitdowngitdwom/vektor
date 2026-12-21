"""Does a speller trained on a restricted set of pieces (--restrict) favor them over the pieces it
never wrote? A boost b is added to the logits of the receiver's Latin pieces it never wrote in
training. b is chosen on unseen words that are not test words (held out by the same hash, so the
speller never saw them): GeoNames towns under 100,000 people and dictionary words. Then the test.
speller_boost.py <vektor dir> <speller.pt> <boosts...>"""
import random, re, sys
import torch
import torch.nn.functional as F
torch.backends.mps.is_available = lambda: False
sys.path.insert(0, sys.argv[1])
import speller as sp_mod
import open_hub
from cards import make_name

sp, snd, rcv = sp_mod.load(sys.argv[2])
saved = torch.load(sys.argv[2], map_location="cpu")
trained = set(saved["allowed"])
latin = sp_mod.latin_pieces(rcv.tok)
sp.allowed = torch.tensor(latin, dtype=torch.long)
novel = torch.tensor([i not in trained for i in latin], dtype=torch.float)
print(f"{len(latin)} Latin pieces, {int(novel.sum())} of them never written in training", flush=True)
BIAS = torch.zeros(len(latin))


@torch.no_grad()
def spell_beam(self, src, mask, unit, beam=4):  # speller.Speller.spell_beam, plus BIAS on the logits
    n = len(src)
    mem, m = self.encode(src, mask).repeat_interleave(beam, 0), mask.repeat_interleave(beam, 0)
    prev = torch.zeros(n * beam, 0, dtype=torch.long, device=src.device)
    score = torch.full((n, beam), float("-inf"), device=src.device)
    score[:, 0] = 0
    table = self.choices(unit)
    for _ in range(sp_mod.K):
        out = F.normalize(self.decode(mem, m, prev, unit)[:, -1].float(), dim=-1)
        logp = F.log_softmax(sp_mod.SCALE * out @ table.T + BIAS, -1).view(n, beam, -1)
        score, idx = (score[:, :, None] + logp).view(n, -1).topk(beam, -1)
        keep = (idx // logp.shape[-1])[:, :, None].expand(-1, -1, prev.shape[1])
        prev = torch.cat([prev.view(n, beam, -1).gather(1, keep), self.to_ids(idx % logp.shape[-1])[:, :, None]], 2)
        prev = prev.view(n * beam, -1)
    return prev.view(n, beam, sp_mod.K)


sp_mod.Speller.spell_beam = spell_beam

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
test = {k: v["test"][k] for k in ("city", "color", "word")}
print({k: len(x) for k, x in {**val, **test}.items()}, flush=True)


def report(sets, b):
    BIAS.copy_(b * novel)
    acc = {k: round(sp_mod.accuracy(sp, snd, rcv, ws, how="beam-recut"), 4) for k, ws in sets.items()}
    print(f"boost {b}: {acc}", flush=True)


# The misses at no boost: words longer than K pieces; a target piece never written in training; neither.
BIAS.zero_()
for kind, ws in test.items():
    got = sp_mod.spell_words(sp, snd.table, rcv.tok, rcv.unit, [snd.pieces(w) for w in ws], "beam-recut")
    want = sp_mod.target_rows(rcv, [rcv.pieces(w) for w in ws]).tolist()
    miss = [(w, g, t) for w, g, t in zip(ws, got, want) if g != t]
    long = [w for w, g, t in miss if len(rcv.pieces(w)) > sp_mod.K]
    new = [(w, g) for w, g, t in miss if len(rcv.pieces(w)) <= sp_mod.K and any(p not in trained for p in t)]
    known_only = sum(all(p in trained for p in g) for w, g in new)
    text = lambda r: rcv.tok.decode([i for i in r if i != rcv.blank])
    print(f"{kind}: {len(miss)} of {len(ws)} wrong: {len(long)} longer than {sp_mod.K} pieces; {len(new)} with a "
          f"target piece never written in training ({known_only} of them spelled with trained pieces only); "
          f"{len(miss) - len(long) - len(new)} other", flush=True)
    print("   e.g.", [(w, text(g)) for w, g in new[:12]], flush=True)
for b in map(float, sys.argv[3:]):
    report(val, b)
for b in map(float, sys.argv[3:]):
    report(test, b)
