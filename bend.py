"""Would maps that bend do better than straight ones? A first look, before any training on answers.

real.py's maps are linear: from the sender's states at a few depths to the reader's keys and values of one layer. Here a second, bent path (one hidden
layer) learns what the straight one leaves over, on SQuAD's train paragraphs, and both are scored on paragraphs of other articles: how much of the
reader's own keys and values do they explain (R2)?

    python3 gpu_lock.py -- python3 -I -u bend.py --out runs/bend
"""
import argparse, json, random, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real import AHEAD, DEMO, load, seen_at, spread


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--sender", default="S")
    p.add_argument("--layers", default="3,8,13,18,23", help="the reader's layers to look at")
    p.add_argument("--texts", type=int, default=600)
    p.add_argument("--hidden", default="1024,4096")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--rel", type=float, default=1e-2)
    args = p.parse_args()
    from hub import Party
    from run import PRE
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    torch.manual_seed(0)
    S, Q = Party(args.sender, 0.5, torch.bfloat16), Party("Q", 0.5, torch.float32)
    dev, nS, nQ = Q.device, len(S.model.model.layers), len(Q.model.model.layers)
    before = {R.key: R.bos + R.ids(DEMO + PRE) for R in (S, Q)}
    cap = {}
    for l, layer in enumerate(Q.model.model.layers):
        for w, proj in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj)):
            proj.register_forward_hook(lambda mod, inp, o, at=(l, w): cap.__setitem__(at, o.detach()))
    arts = load("train", 1, 1000)
    away = set(random.Random(5).sample(sorted(arts), 12))   # real.py's watch articles
    train = random.Random(1).sample([e for t, ps in sorted(arts.items()) if t not in away for e in ps], args.texts)
    watch = spread({t: arts[t] for t in away}, 48, 1, random.Random(7))

    @torch.no_grad()
    def pairs(texts, l):
        """The sender's states side by side, and the reader's keys and values of layer l at the piece with each sender piece's last character."""
        near = round(l * nS / nQ)
        some = lambda o: max(0, min(nS, near + o))
        depths, X, Y = sorted({some(o) for o in (-5, 0, 5)} | {1} | {AHEAD + some(o) for o in (0, 5)}), [], []
        for e in texts:
            text = " " + e["text"]
            oq, os_ = ([R.tok(text, add_special_tokens=False, return_offsets_mapping=True)[k] for k in ("input_ids", "offset_mapping")] for R in (Q, S))
            owner = {c: j for j, (a, b) in enumerate(oq[1]) for c in range(a, b)}
            t = [owner.get(b - 1, 0) for a, b in os_[1]]
            ids, P = before[S.key] + os_[0], len(before[S.key])
            hidden = S.model.model(input_ids=torch.tensor([ids + [S.eos] * (-len(ids) % 32)], device=dev), use_cache=False, output_hidden_states=True).hidden_states
            x = seen_at(hidden, P, len(ids), depths, S.tok, e["text"])[0]
            ids = before[Q.key] + oq[0]
            Q.model.model(input_ids=torch.tensor([ids + [Q.eos] * (-len(ids) % 32)], device=dev), use_cache=False)
            at = torch.tensor(t, device=dev) + len(before[Q.key])
            X.append(torch.cat([x[d] for d in depths], 1).half().cpu())
            Y.append(torch.cat([cap[(l, w)][0, at] for w in (0, 1)], 1).float())
        return torch.cat(X).to(dev), torch.cat(Y), depths

    res, t0 = {}, time.time()
    for l in map(int, args.layers.split(",")):
        x, y, depths = pairs(train, l)
        vx, vy, _ = pairs(watch, l)
        my, n = y.mean(0), len(x)
        mx = sum(v.float().sum(0) for v in x.split(4096)) / n   # never all of it in single precision
        XtX, XtY = torch.zeros(x.shape[1], x.shape[1], device=dev), torch.zeros(x.shape[1], y.shape[1], device=dev)
        for a in range(0, n - n % 2048, 2048):
            z = x[a:a + 2048].float() - mx
            XtX += z.T @ z
            XtY += z.T @ (y[a:a + 2048] - my)
        C = XtX.cpu().double()
        W = torch.linalg.solve(C + args.rel * C.trace() / len(C) * torch.eye(len(C), dtype=C.dtype), XtY.cpu().double()).float().to(dev)
        del XtX, XtY, C
        size = y.std(0)
        straight = lambda v: (v.float() - mx) @ W + my
        kd = y.shape[1] // 2

        def r2(guess):
            """For keys and for values."""
            return [round(1 - ((guess[:, s] - vy[:, s]) ** 2).sum().item() / ((vy[:, s] - my[s]) ** 2).sum().item(), 4) for s in (slice(0, kd), slice(kd, None))]
        row = {"depths": depths, "positions": n, "straight": r2(straight(vx)), "bent": {}}
        for hidden in map(int, args.hidden.split(",")):
            net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, y.shape[1])).to(dev)
            torch.nn.init.zeros_(net[2].weight), torch.nn.init.zeros_(net[2].bias)
            opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.05)
            steps, best, k = args.epochs * (n // 1024), None, 0
            for epoch in range(args.epochs):
                order = torch.randperm(n, device=dev)
                for a in range(0, n - n % 1024, 1024):
                    at = order[a:a + 1024]
                    for g in opt.param_groups:
                        g["lr"] = 5e-4 * min(1, (k + 1) / 50) * (1 - k / steps)
                    z = x[at].float()
                    loss = (((straight(z) + net(z) * size - y[at]) / size) ** 2).mean()
                    opt.zero_grad(), loss.backward(), opt.step()
                    k += 1
                with torch.no_grad():
                    got = r2(torch.cat([straight(v) + net(v.float()) * size for v in vx.split(1024)]))
                best = got if best is None or sum(got) > sum(best) else best
            row["bent"][hidden] = {"last": got, "best": best, "loss": round(loss.item(), 3)}
        res[l] = row
        print(f"layer {l}: {json.dumps(row)}  ({time.time() - t0:.0f} s)", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))
        del x, y, vx, vy, net, opt, W
        if dev.type == "mps":
            torch.mps.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
