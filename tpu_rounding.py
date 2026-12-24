"""Does the training of the learned protocol bear a TPU's rounding? A TPU rounds the factors of every matrix product, by default to 8 significant bits (TorchTPU's "medium"),
in its finer way to 16 ("high"); sums stay in 32 bits. Here the same texts, questions and noise go through own.py's loss with full products and with rounded ones, forwards and
backwards, on the processor, and the gradients are compared: how far apart, and whether they point the same way (1 = exactly).

    python3 -I tpu_rounding.py > runs/tpu-check/rounding.txt
"""
import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, torch.nn.functional as F
torch.backends.mps.is_available = lambda: False
from tpu_check import Round
from own import Whole, batch
from protocol import Line
from real import pieces
from sound import Code
from vote import PROMPTS, Reader, memories
def plain(q, k, v, attn_mask=None, is_causal=False, **more):
    z = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    if is_causal:
        attn_mask = torch.ones(z.shape[-2:], dtype=torch.bool).tril()
    return z.masked_fill(~attn_mask, -torch.inf).softmax(-1) @ v
reader = Reader("Q", torch.float32, "three"); reader.R.model.config._attn_implementation = "sdpa"
m, = memories("S:Q:runs/soup-book/maps-trained.pt", {"Q": reader}).values()
for q in (*reader.R.model.parameters(), *m.S.model.parameters()): q.requires_grad_(False)
code = Code(m, [], Path("runs/sound-code-Q.pt")); whole = Whole(m, code, PROMPTS["three"][0])
F.scaled_dot_product_attention = plain
sizes = {"squad": (256, 384), "abstracts": (512, 640)}
piles = {}
for f in ("runs/asks/squad-c.pt", "runs/asks/abstracts-c0.pt"):
    z = torch.load(f); piles[z["config"]["kind"]] = [e for e in z["items"] if len(pieces(m.S.tok, e["text"])[0]) <= sizes[z["config"]["kind"]][0]]
for start in ("", "runs/protocol/line.pt"):
    line = Line(code, 256, start or None); rng = random.Random(3); sums = {}
    for i in range(6):
        kind = ("squad", "abstracts")[i % 2]
        items = [(e, rng.sample(e["rows"], min(8, len(e["rows"])))) for e in rng.sample(piles[kind], 2)]
        b = batch(m, whole.H, items, [128, 256], [10.0, 10.0], [0.5, 0.5], *sizes[kind], 320, 288, 256) | {"power": line.power}
        noise = torch.randn(2, sizes[kind][0], 256, generator=torch.Generator().manual_seed(i))
        with torch.no_grad(): base = whole.send(b)
        got = {}
        for name, bits in (("full", 0), ("high", 16), ("medium", 8)):
            line.A.grad = line.B.grad = None
            if bits:
                with Round(bits) as r:
                    with torch.no_grad(): s = whole.send(b)
                    loss, _, _ = whole.loss(line.A, line.B, s, noise, b); loss.backward()
            else:
                loss, _, _ = whole.loss(line.A, line.B, base, noise, b); loss.backward()
            got[name] = (loss.item(), torch.cat([line.A.grad.flatten(), line.B.grad.flatten()]))
        g = got["full"][1]
        for name in ("high", "medium"):
            x = got[name][1]; sums.setdefault(name, []).append((got[name][0] - got["full"][0], ((x - g).norm() / g.norm()).item(), (x @ g / x.norm() / g.norm()).item()))
        print(start or "fresh", kind, "loss", round(got["full"][0], 4), {n: (round(v[-1][0], 5), f"{v[-1][1]:.1e}", round(v[-1][2], 5)) for n, v in sums.items()}, flush=True)
