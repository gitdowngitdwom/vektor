"""Bridge: Qwen packs a card, frozen SmolLM2 answers from the packet.

pack.py's trained packer (frozen Qwen with adapters at the card's and the slots' positions, and K learned
slots) puts a card into K positions of Qwen's memory, where frozen Qwen reads it. Here the reader is
another model. A bridge writes the packet into SmolLM2's memory: for each of SmolLM2's 32 layers, two
linear maps (keys, values) from the packer's slot states at the same relative depth of Qwen (its residual
stream, normalized) to K positions of SmolLM2's cache. SmolLM2 reads its prefix (its one-shot example and
"Message:"), then K positions whose keys and values in every layer are the bridge's (forward hooks on
k_proj and v_proj put them there; RoPE turns them after, at those positions), then each question, which
sees the prefix, the K positions and itself. SmolLM2 stays frozen. By default the packer is frozen too
(--packer-lr 0: Qwen packs as it learned to for Qwen), so only the bridge learns, from SmolLM2's answers.
--init names the pack run whose slots-k{K}.pt and lora-k{K}.pt the packer uses.

On pack.py's 64 held-out-word cards, every question in its own wording and in REWORDED's two:
  text S     SmolLM2 reads the card as text, in pack.py's layout
  blind S    SmolLM2 sees only its prefix
  bridge K   the packet, through the bridge
  other K    each card's questions read the next card's packet

--anchor swaps the bridge for AnchorBridge. A dictionary between the two vocabularies (one linear map, fitted on
the 39k pieces both tokenizers share, from Qwen's normalized embedding of a piece to SmolLM2's embedding of the
same piece) carries the slot states into SmolLM2's residual stream in every layer, a learned low-rank map per
layer adds the rest, and SmolLM2's own norm and key and value projections make the keys and values. bridge-a's
bridge (learned from nothing) carried numbers and one-piece words but almost none of the answers of two or more
pieces, all of them new words that no training card had; the dictionary already knows those pieces. Before
training, --anchor also scores
  dictionary K   the packet through the untrained AnchorBridge: the dictionary and SmolLM2's own statistics alone

--stitch maps.pt starts the plain bridge from stitch.py's maps (Qwen's residual stream at a chosen depth per layer
to SmolLM2's keys and values, fitted or trained on every position of whole cards) and scores "stitched K" first.

--packer-lr > 0 lets the packer learn too; --qwen-weight w then adds frozen Qwen's own answer loss from the same
packets (one pass of Qwen over each card, its slots and its questions gives both), so that one packet is trained
to serve both readers, and the scores add "Qwen K" (Qwen reading the packets of the changed packer).
--bridge-init starts the bridge from an earlier run's bridge-k{K}.pt. Bridges are saved with their depths.

    python3 gpu_lock.py -- python3 -I -u bridge.py --out runs/bridge-a --init runs/pack-b --k 8 --steps 1000
    python3 gpu_lock.py -- python3 -I -u bridge.py --out runs/bridge-b --init runs/pack-b --k 8 --steps 1000 --anchor --lr 5e-4 --clip 1
"""
import argparse, json, math, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import pack
from run import POST
from hub import Party
from open_hub import REWORDED, eval_set, make_ex, vocab
from cram import WORDINGS, card_questions

INJECT = {"kv": None, "at": 0, "measure": None}   # kv: per reader layer (keys, values) [B, K, d]; at: their first position


class Bridge(torch.nn.Module):
    """The packer's slot states (hidden_states, one per depth) -> the reader's keys and values in each layer."""

    def __init__(self, n_src, src_dim, kv_dims, stats):
        super().__init__()
        n = len(kv_dims)
        self.depth = [round(l * n_src / n) for l in range(n)]   # the input to the packer's layer at that depth
        self.norm = torch.nn.ModuleList(torch.nn.LayerNorm(src_dim) for _ in range(n))
        self.k = torch.nn.ModuleList(torch.nn.Linear(src_dim, d) for d in kv_dims)
        self.v = torch.nn.ModuleList(torch.nn.Linear(src_dim, d) for d in kv_dims)
        with torch.no_grad():   # start at the reader's own scale: its keys' and values' mean and spread
            for l, ((km, ks), (vm, vs)) in enumerate(stats):
                self.k[l].weight.normal_(0, ks / src_dim ** 0.5)
                self.k[l].bias.copy_(km)
                self.v[l].weight.normal_(0, vs / src_dim ** 0.5)
                self.v[l].bias.copy_(vm)

    def forward(self, hs):
        out = []
        for l, m in enumerate(self.depth):
            x = self.norm[l](hs[m].float())
            out.append((self.k[l](x), self.v[l](x)))
        return out


def anchor_map(RQ, RS, rel=1e-3):
    """The dictionary: one linear map from Qwen's normalized embedding of a piece to SmolLM2's embedding of the
    same piece (centered), fitted by ridge regression on the pieces both vocabularies share. No training data:
    on a fifth of the shared pieces held out of the fit, 90.9% land nearest to their own piece (95.1% in the
    nearest five). Returns the map, the number of shared pieces, the reader's embedding spread, and the
    fraction of shared pieces (all of them, fitted ones included) that land on their own piece."""
    vq, vs = RQ.tok.get_vocab(), RS.tok.get_vocab()
    shared = sorted(set(vq) & set(vs))
    X = F.layer_norm(RQ.emb.weight.detach()[torch.tensor([vq[w] for w in shared], device=RQ.device)].float().cpu(), (RQ.dim,))
    E = RS.emb.weight.detach().float().cpu()
    mean = E[[vs[w] for w in shared]].mean(0)
    Y = E[[vs[w] for w in shared]] - mean
    G = X.T @ X
    W = torch.linalg.solve(G + rel * G.trace() / RQ.dim * torch.eye(RQ.dim), X.T @ Y)
    unit, gold, hits = F.normalize(E - mean, dim=1), torch.tensor([vs[w] for w in shared]), 0
    for i in range(0, len(shared), 4096):
        hits += ((F.normalize(X[i:i + 4096] @ W, dim=1) @ unit.T).argmax(1) == gold[i:i + 4096]).sum().item()
    return W, len(shared), Y.pow(2).mean().sqrt().item(), hits / len(shared)


class AnchorBridge(torch.nn.Module):
    """The packer's slot states -> the reader's residual stream in each layer, through the dictionary (anchor_map,
    fixed) plus a learned low-rank map per layer; the reader's own norm and key and value projections then make
    that layer's keys and values. Each reader layer takes a learned mix of the packer's depths (starting near the
    same relative depth). The residual starts at the reader's own mean there, plus the dictionary's output at the
    reader's own spread around that mean: the dictionary carries which pieces, the learned part the rest."""

    def __init__(self, n_src, src_dim, RS, W, emb_rms, means, spreads, rank):
        super().__init__()
        layers = RS.model.model.layers
        n = len(layers)
        self.depth = [round(l * n_src / n) for l in range(n)]
        self.norm = torch.nn.ModuleList(torch.nn.LayerNorm(src_dim) for _ in range(n_src + 1))
        mix = torch.zeros(n, n_src + 1)
        for l, m in enumerate(self.depth):
            mix[l, m] = 4.0
        self.mix = torch.nn.Parameter(mix)
        self.register_buffer("W", W)
        self.U = torch.nn.Parameter(torch.randn(n, src_dim, rank) / src_dim ** 0.5)
        self.V = torch.nn.Parameter(torch.zeros(n, rank, W.shape[1]))
        self.mean = torch.nn.Parameter(means.clone())
        self.gain = torch.nn.Parameter(spreads / emb_rms)
        # a plain list, so the reader's weights are not this module's parameters
        self._reader = [(l.input_layernorm, l.self_attn.k_proj, l.self_attn.v_proj) for l in layers]

    def forward(self, hs):
        z = torch.stack([nm(h.float()) for nm, h in zip(self.norm, hs)])
        x = torch.einsum("lj,jbkd->lbkd", self.mix.softmax(-1), z)
        y = x @ self.W + (x.flatten(1, 2) @ self.U @ self.V).view(*x.shape[:3], -1)
        r = self.mean[:, None, None] + self.gain[:, None, None, None] * y
        lin = lambda a, m: F.linear(a, m.weight.float(), None if m.bias is None else m.bias.float())
        out = []
        for l, (norm, kp, vp) in enumerate(self._reader):
            a = norm(r[l]).float()
            out.append((lin(a, kp), lin(a, vp)))
        return out


@torch.no_grad()
def reader_residual_stats(RS, cards):
    """The reader's residual stream (each layer's input) on cards read as text, at the card's positions: per layer,
    the mean vector [layers, d] and the spread around it [layers]."""
    acc, P = [[] for _ in RS.model.model.layers], len(RS.demo_pre_ids)
    for c in cards:
        hs = RS.model.model(inputs_embeds=RS.embed(RS.demo_pre_ids + RS.ids(" " + c))[None], use_cache=False,
                            output_hidden_states=True).hidden_states
        for l in range(len(acc)):
            acc[l].append(hs[l][0, P:].float())
    xs = [torch.cat(a) for a in acc]
    means = torch.stack([x.mean(0) for x in xs])
    return means, torch.tensor([(x - m).pow(2).mean().sqrt().item() for x, m in zip(xs, means)], device=means.device)


def reader_hooks(RS):
    """At INJECT["at"] onward, the reader's keys and values in every layer become the bridge's."""
    def make(l, which):
        def hook(mod, inp, out):
            if INJECT["measure"] is not None:
                INJECT["measure"].setdefault((l, which), []).append(out.detach().float().reshape(-1, out.shape[-1]))
            kv = INJECT["kv"]
            if kv is None:
                return out
            a, new = INJECT["at"], kv[l][which].to(out.dtype)
            return torch.cat([out[:, :a], new, out[:, a + new.shape[1]:]], 1)
        return hook
    for l, layer in enumerate(RS.model.model.layers):
        layer.self_attn.k_proj.register_forward_hook(make(l, 0))
        layer.self_attn.v_proj.register_forward_hook(make(l, 1))


@torch.no_grad()
def reader_stats(RS, cards):
    """The reader's own keys and values on cards read as text: per layer, (mean vector, spread)."""
    INJECT["measure"] = {}
    for c in cards:
        RS.model.model(inputs_embeds=RS.embed(RS.demo_pre_ids + RS.ids(" " + c))[None], use_cache=False)
    got, INJECT["measure"] = INJECT["measure"], None
    stats = []
    for l in range(len(RS.model.model.layers)):
        pair = []
        for w in (0, 1):
            x = torch.cat(got[(l, w)])
            m = x.mean(0)
            pair.append((m, (x - m).std().item()))
        stats.append(pair)
    return stats


def packet(RQ, cards, slots, k):
    """The packer reads each card and its k slots (pack.batch, no questions): per depth, the slots' states [B, k, d]."""
    emb, mask, pos, _ = pack.batch(RQ, [(c, []) for c in cards], slots, "none")
    hs = RQ.model.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, output_hidden_states=True,
                        use_cache=False).hidden_states
    P = len(RQ.demo_pre_ids)
    idx = torch.tensor([[P + len(RQ.ids(" " + c)) + j for j in range(k)] for c in cards], device=RQ.device)
    return [h.gather(1, idx[..., None].expand(-1, -1, h.shape[-1])) for h in hs]


def reader_rows(RS, blocks_rows, k):
    """The reader's rows: its prefix, k positions (filled by the bridge), then the blocks, which see both."""
    pre = RS.demo_pre_ids
    P, dummy = len(pre), RS.embed([RS.eos] * k)
    INJECT["at"] = P
    return pack.rows_batch(RS, [([(RS.embed(pre), set(), 0), (dummy, set(), P)], [(b, {1}, P + k) for b in blocks])
                                for blocks in blocks_rows])


def answer_ce(R, h, starts, qa_rows):
    """qa_rows: per row [(question ids, answer ids)] -> mean over questions of the answer's mean cross-entropy."""
    rb, rt, tgt, which, n = [], [], [], [], 0
    for b, bl in enumerate(qa_rows):
        for j, (q, a) in enumerate(bl):
            s = starts[b][j] + len(q) - 1
            rb += [b] * len(a)
            rt += list(range(s, s + len(a)))
            tgt += a
            which += [n] * len(a)
            n += 1
    ce = F.cross_entropy(R.model.lm_head(h[rb, rt]).float(), torch.tensor(tgt, device=R.device), reduction="none")
    which = torch.tensor(which, device=R.device)
    return (torch.zeros(n, device=R.device).index_add_(0, which, ce) / torch.bincount(which, minlength=n)).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--init", required=True, help="the pack.py run whose packer (slots-k{K}.pt, lora-k{K}.pt) packs")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3, help="Adam, the bridge")
    p.add_argument("--packer-lr", type=float, default=0.0, help="the packer's adapters (0: frozen packer)")
    p.add_argument("--slot-lr", type=float, default=0.01, help="the packer's slots, in embedding standard deviations")
    p.add_argument("--anchor", action="store_true", help="AnchorBridge: through the dictionary between the vocabularies")
    p.add_argument("--rank", type=int, default=256, help="--anchor: the learned low-rank map's rank, per reader layer")
    p.add_argument("--clip", type=float, default=0.0, help="clip the gradient's norm (0: no clipping)")
    p.add_argument("--qwen-weight", type=float, default=0.0,
                   help="with --packer-lr: add frozen Qwen's own answer loss from the same packets, times this weight, "
                        "so that one packet serves both readers")
    p.add_argument("--bridge-init", help="a bridge-k{K}.pt to start the bridge from (same kind of bridge)")
    p.add_argument("--stitch", help="maps.pt from stitch.py: the bridge starts at those closed-form maps (a depth, "
                                    "W and b per reader layer), fitted on cards both models read as text")
    p.add_argument("--eval-cards", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16")
    args = p.parse_args()
    out, init, k = Path(args.out), Path(args.init), args.k
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    vals = vocab()
    test = eval_set(vals["test"], 300, 2, 10_000)[:args.eval_cards]
    watch = test[:16]
    dtype = getattr(torch, args.dtype)
    RQ, RS = Party("Q", 0.5, dtype), Party("S", 0.5, dtype)
    std = RQ.emb.weight.float().std().item()

    # the packer, as the pack run left it
    u = torch.nn.Parameter(torch.load(init / f"slots-k{k}.pt").float().to(RQ.device) / std)
    groups = []
    if (init / f"lora-k{k}.pt").exists():
        saved = torch.load(init / f"lora-k{k}.pt")
        adapters = pack.add_lora(RQ, next(iter(saved.values()))[0].shape[0])
        for name, (A, B) in saved.items():
            pack.LORA["mods"][name][0].data.copy_(A)
            pack.LORA["mods"][name][1].data.copy_(B)
        pack.LORA["on"] = True
        if args.packer_lr:
            groups.append({"params": adapters, "lr": args.packer_lr})
    if args.packer_lr:
        groups.append({"params": [u], "lr": args.slot_lr})
    packer_learns = bool(args.packer_lr)

    # the bridge, into the reader's keys and values
    reader_hooks(RS)
    stat_cards = [make_ex(random.Random(99), vals["train"], 2, 0.0).card for _ in range(8)]
    extra = {}
    if args.anchor:
        W, n_shared, emb_rms, exact = anchor_map(RQ, RS)
        means, spreads = reader_residual_stats(RS, stat_cards)
        bridge = AnchorBridge(len(RQ.model.model.layers), RQ.dim, RS, W, emb_rms, means, spreads, args.rank).to(RS.device)
        groups.insert(0, {"params": [w for n_, w in bridge.named_parameters() if n_ != "mix"], "lr": args.lr})
        groups.insert(1, {"params": [bridge.mix], "lr": 10 * args.lr})
        extra = {"bridge": "anchor", "shared pieces": n_shared, "dictionary exact": exact}
        print(f"dictionary: {n_shared} shared pieces, {100 * exact:.1f}% land on their own piece", flush=True)
    else:
        stats = reader_stats(RS, stat_cards)
        attn = [layer.self_attn for layer in RS.model.model.layers]
        bridge = Bridge(len(RQ.model.model.layers), RQ.dim, [a.k_proj.out_features for a in attn], stats).to(RS.device)
        if args.stitch:   # each layer's LayerNorm stays plain (weight 1, bias 0), as in the fit
            maps = torch.load(args.stitch)
            kd = maps["kd"]
            with torch.no_grad():
                for l, m in enumerate(maps["layers"]):
                    bridge.depth[l] = m["depth"]
                    W, b = m["W"].to(RS.device), m["b"].to(RS.device)
                    bridge.k[l].weight.copy_(W[:, :kd].T)
                    bridge.k[l].bias.copy_(b[:kd])
                    bridge.v[l].weight.copy_(W[:, kd:].T)
                    bridge.v[l].bias.copy_(b[kd:])
            extra = {"bridge": "stitched", "stitch": str(args.stitch)}
        groups.insert(0, {"params": list(bridge.parameters()), "lr": args.lr})
    metrics = {"done": False, "cards": len(test), "k": k, "init": init.name,
               "bridge numbers": sum(w.numel() for w in bridge.parameters()),
               "packer learns": packer_learns, **extra}
    if args.bridge_init:
        saved = torch.load(args.bridge_init)
        has_depth = isinstance(saved, dict) and "state" in saved
        bridge.load_state_dict(saved["state"] if has_depth else saved)
        if has_depth and saved.get("depth"):
            bridge.depth[:] = saved["depth"]
        metrics["bridge init"] = str(args.bridge_init)
    joint = packer_learns and args.qwen_weight > 0
    metrics["qwen weight"] = args.qwen_weight if joint else 0.0

    def run_loss(part, part_q=None):
        """part: (card, [(question ids, answer ids)]) in the reader's pieces -> the reader's answer loss from the
        cards' packets. With part_q (the same questions in Qwen's pieces): one pass of the packer over each card, its
        slots and Qwen's questions gives both the packets and frozen Qwen's own answer loss from them; returns
        (the reader's loss, Qwen's loss)."""
        cards = [c for c, _ in part]
        with torch.set_grad_enabled(packer_learns and torch.is_grad_enabled()):
            if part_q is None:
                hs = packet(RQ, cards, u * std, k)
            else:
                emb, mask, pos, starts = pack.batch(RQ, [(c, [q + a for q, a in bl]) for c, bl in part_q], u * std, "none")
                o = RQ.model.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, output_hidden_states=True,
                                   use_cache=False)
                P = len(RQ.demo_pre_ids)
                idx = torch.tensor([[P + len(RQ.ids(" " + c)) + j for j in range(k)] for c in cards], device=RQ.device)
                hs = [h.gather(1, idx[..., None].expand(-1, -1, h.shape[-1])) for h in o.hidden_states]
                q_loss = answer_ce(RQ, o.last_hidden_state, starts, [bl for _, bl in part_q])
        INJECT["kv"] = bridge(hs)
        emb, mask, pos, starts = reader_rows(RS, [[q + a for q, a in bl] for _, bl in part], k)
        h = pack.hidden(RS, emb, mask, pos)
        INJECT["kv"] = None
        s_loss = answer_ce(RS, h, starts, [bl for _, bl in part])
        return s_loss if part_q is None else (s_loss, q_loss)

    def watch_q():
        """Frozen Qwen's own held-out answer loss from its packets (the watch cards, their own wording)."""
        rows = [(e.card, [(RQ.ids(POST.format(q=q)), RQ.ids(" " + a) + [RQ.eos]) for q, a, _, _ in card_questions(e)])
                for e in watch]
        with torch.no_grad():
            got = sum(pack.answer_loss(RQ, rows[m:m + 4], u * std, "none").item() * len(rows[m:m + 4])
                      for m in range(0, len(rows), 4)) / len(rows)
        pack.free(RQ)
        return got

    def watch_loss():
        rows = [(e.card, [(RS.ids(POST.format(q=q)), RS.ids(" " + a) + [RS.eos]) for q, a, _, _ in card_questions(e)])
                for e in watch]
        rew = [(e.card, [(RS.ids(POST.format(q=w.format(n=n))), RS.ids(" " + a) + [RS.eos])
                         for _, a, kind, n in card_questions(e) for w in REWORDED[kind]]) for e in watch]
        with torch.no_grad():
            mean = lambda rs: sum(run_loss(rs[m:m + 4]).item() * len(rs[m:m + 4]) for m in range(0, len(rs), 4)) / len(rs)
            got = mean(rows), mean(rew)
        pack.free(RS)
        return got

    log, sink = open(out / "log.jsonl", "a"), open(out / "answers.jsonl", "w")

    def put(name, acc):
        metrics[f"{name}, original"], metrics[f"{name}, reworded"] = acc
        print(f"  {name}: original {acc[0]:.3f}, reworded {acc[1]:.3f}", flush=True)
        (out / "results.json").write_text(json.dumps(metrics, indent=1))

    def build_for(shift):
        """score's build: each row's card (or the card shift places later) packed, bridged, then the reader's rows."""
        later = {id(e): test[(i + shift) % len(test)] for i, e in enumerate(test)}
        memo = {}

        def build(rows):
            cards = tuple(later[id(key[0])].card for key, _ in rows)
            if cards not in memo:
                memo.clear()
                INJECT["kv"] = None
                with torch.no_grad():
                    memo[cards] = bridge(packet(RQ, list(cards), u * std, k))
            INJECT["kv"] = memo[cards]
            return reader_rows(RS, [blocks for _, blocks in rows], k)
        return build

    if args.anchor or args.stitch:   # before any training: the dictionary (or the stitched maps) alone
        row = {"step": 0}
        row[f"held-out answer loss, bridge {k}"], row[f"held-out answer loss reworded, bridge {k}"] = watch_loss()
        print(" ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items()), flush=True)
        log.write(json.dumps(row) + "\n")
        with torch.no_grad():
            first = f"{'dictionary' if args.anchor else 'stitched'} {k}"
            put(first, pack.score(RS, test, build_for(0), first, k, sink))
        INJECT["kv"] = None
        pack.free(RS)

    opt = torch.optim.Adam(groups)
    warm = min(50, args.steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))))
    rng = random.Random(args.seed + 1)
    t0, seen, q_seen = time.time(), [], []
    for step in range(1, args.steps + 1):
        rows, rows_q = [], []
        for _ in range(args.batch):
            ex = make_ex(rng, vals["train"], 2, 0.0)
            qa = [(rng.choice(WORDINGS[kind]).format(n=n), a) for _, a, kind, n in card_questions(ex)]
            rows.append((ex.card, [(RS.ids(POST.format(q=q)), RS.ids(" " + a) + [RS.eos]) for q, a in qa]))
            rows_q.append((ex.card, [(RQ.ids(POST.format(q=q)), RQ.ids(" " + a) + [RQ.eos]) for q, a in qa]))
        opt.zero_grad()
        total = 0.0
        for m in range(0, len(rows), args.micro):
            part, w = rows[m:m + args.micro], len(rows[m:m + args.micro]) / len(rows)
            if joint:
                s_loss, q_loss = run_loss(part, rows_q[m:m + args.micro])
                (w * (s_loss + args.qwen_weight * q_loss)).backward()
                total += w * s_loss.item()
                q_seen.append(w * q_loss.item())
            else:
                loss = run_loss(part) * w
                loss.backward()
                total += loss.item()
        if args.clip:
            torch.nn.utils.clip_grad_norm_([w for g in groups for w in g["params"]], args.clip)
        opt.step()
        sched.step()
        seen.append(total)
        if step % 25 == 0 or step == args.steps:
            row = {"step": step, f"answer loss, bridge {k}": sum(seen) / len(seen), "s_per_step": (time.time() - t0) / step}
            if joint:
                row[f"answer loss, Qwen reads {k}"] = sum(q_seen) / len(seen)
            if step % args.eval_every == 0 or step == args.steps:
                row[f"held-out answer loss, bridge {k}"], row[f"held-out answer loss reworded, bridge {k}"] = watch_loss()
                if joint:
                    row[f"held-out answer loss, Qwen reads {k}"] = watch_q()
            print(" ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items()), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            seen, q_seen = [], []
            pack.free(RS)
    torch.save({"state": bridge.state_dict(), "depth": list(bridge.depth)}, out / f"bridge-k{k}.pt")
    if packer_learns:
        torch.save(u.detach().cpu() * std, out / f"slots-k{k}.pt")
        torch.save({n: (A.detach().cpu(), B.detach().cpu()) for n, (A, B) in pack.LORA["mods"].items()}, out / f"lora-k{k}.pt")
    metrics["train minutes"] = (time.time() - t0) / 60
    pack.free(RS)

    with torch.no_grad():
        put(f"bridge {k}", pack.score(RS, test, build_for(0), f"bridge {k}", k, sink))
        if packer_learns:   # the packer changed: what frozen Qwen now reads from its packets
            INJECT["kv"] = None
            put(f"Qwen {k}", pack.score(RQ, test, pack.standard(RQ, u * std, "none"), f"Qwen {k}", k, sink))
        put(f"other {k}", pack.score(RS, test, build_for(1), f"other {k}", k, sink))
        INJECT["kv"] = None
        put("text S", pack.score(RS, test, pack.standard(RS, None, "card"), "text S", 0, sink))
        put("blind S", pack.score(RS, test, pack.standard(RS, None, "none"), "blind S", 0, sink))
    metrics["done"] = True
    (out / "results.json").write_text(json.dumps(metrics, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
