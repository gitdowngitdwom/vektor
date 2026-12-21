"""Bits and speed (v15a): how many bits the 8-vector message needs, and how fast it is next to words.

The channel is runs/v15a-last-pieces: Qwen2.5-0.5B reads a fact card; its layer-16 states at the last
piece of each name and each value (8 per card) go through a TokenTranslator of depth 0; SmolLM2-360M
answers from the 8 vectors (96.0% of the 300 held-out questions). With depth 0 the translator is, per vector,

    x = Linear_896->512(LayerNorm(h))          z = LayerNorm(x), no affine: the "hub code", 512 numbers
    message = tgt_norm * normalize(Linear_512->960(gamma * LayerNorm(z) + beta))

The output LayerNorm normalizes again, so out(z) = out(x): z is the whole message. This script replaces z by
a quantized copy z_hat (the receiver side runs the same out(...) on z_hat, LayerNorm included) and asks again.

    python3 gpu_lock.py --timeout 1800 -- python3 -u bits.py collect   # Qwen: z for 3,000 fit cards (seed 123), the 300 held-out ones
    python3 bits.py fit                                               # CPU, no models: PCA + scalar quantizers, product quantizers, a VQ
    python3 gpu_lock.py --timeout 1800 -- python3 -u bits.py eval      # SmolLM2 answers the 300 questions from each quantized message
    python3 bits.py text                                              # tokenizers only: the card in words, as tokens and bytes
    python3 gpu_lock.py --timeout 1800 -- python3 -u bits.py speed     # GPU timing: the vector route against the words route
    python3 bits.py report                                            # results.json and the tables

Everything goes to runs/bits-v15a (--out). eval keeps what it has done in eval.jsonl and skips it next time,
and stops starting new configurations after --max-minutes, so it can be run again to finish.
"""

import argparse
import fnmatch
import json
import math
import os
import random
import statistics
import sys
import time
import zlib
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # never download

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

RUN = HERE / "runs" / "v15a-last-pieces"
KEEP = "last-pieces"
D = 512                     # width of the hub code
SLOTS = 8                   # message vectors per card: the two names, then the six values in card order
FIT_SEED, EVAL_SEED = 123, 10_000
KINDS = ["city", "color", "number"]
R_LIST, B_LIST = (512, 128, 64, 32, 16, 8), (8, 4, 2, 1)
M_LIST = (64, 32, 16, 8, 4, 2, 1)
WRITE_PROMPT = "Repeat these facts exactly:\n"


# ----------------------------------------------------------------------------------------------- shared

def draw(seed, n, entities=2):
    """The examples run.evaluate draws (seed 10,000) or the fit set (seed 123), same procedure."""
    from cards import make_example
    rng = random.Random(seed)
    return [make_example(rng, entities) for _ in range(n)]


def slot_kinds(card):
    from cards import FACT, REL
    return ["name", "name"] + [REL[m.group("rel")] for m in FACT.finditer(card)]


def load_translator(device):
    import torch
    from translator import TokenTranslator
    ckpt = torch.load(RUN / "translator.pt", map_location="cpu")
    a = ckpt["args"]
    assert a["keep"] == KEEP and a["depth"] == 0 and a["slots"] == 0, a
    t = TokenTranslator(**{k: v for k, v in ckpt["config"].items() if k != "kind"})
    t.load_state_dict(ckpt["state"])
    return t.to(device).eval(), ckpt


def hub(translator, h):
    """z = LayerNorm(inp(h)) without affine, the code the quantizers see."""
    import torch.nn.functional as F
    return F.layer_norm(translator.inp(h), (D,))


def to_message(translator, z):
    """The receiver's input from a (possibly quantized) hub code: the translator's own out(...)."""
    import torch.nn.functional as F
    return F.normalize(translator.out(z), dim=-1) * translator.tgt_norm


def sync_fn(device):
    import torch
    if device.type == "mps":
        return torch.mps.synchronize
    if device.type == "cuda":
        return torch.cuda.synchronize
    return lambda: None


def other_gpu_jobs():
    """Other model jobs holding a GPU slot right now, as gpu_lock sees them (read-only)."""
    try:
        import gpu_lock
        mine = int(os.environ.get("GPU_SLOT", -1))
        return [info["cmd"][:120] if info else "starting up" for slot, info in gpu_lock.holders() if slot != mine]
    except Exception as e:  # the lock's layout changed: say so rather than guess
        return [f"unknown ({e})"]


def stats(ms):
    s = sorted(ms)
    q = lambda p: s[min(len(s) - 1, int(round(p * (len(s) - 1))))]
    return dict(median=statistics.median(s), p10=q(0.1), p90=q(0.9), mean=sum(s) / len(s), n=len(s))


# ----------------------------------------------------------------------------------------------- collect

def collect(args):
    """Qwen reads the fit cards and the held-out cards; keep z at the 8 message positions of each card."""
    import torch
    from cards import PREFIX
    from run import Sender, arrange, keep_positions, pick_device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    translator, ckpt = load_translator(device)
    a = ckpt["args"]
    sender = Sender(a["sender"], a["src_depth"], getattr(torch, a["sender_dtype"]), device)
    print(f"device={device} sender layer {sender.layer}/{sender.model.config.num_hidden_layers}", flush=True)

    @torch.no_grad()
    def codes(exs, check=False):
        zs, diffs, same = [], [], [0, 0]
        for i in range(0, len(exs), 16):          # batches of 16, in order, as run.evaluate encodes them
            cards = [e.card for e in exs[i:i + 16]]
            h, m, _ = sender.encode(cards)
            kept = keep_positions(m, cards, KEEP, sender.tok)
            z = arrange(hub(translator, h), kept, m, cards, KEEP, sender.tok)
            zs.extend(z)
            if check:  # the message as run.evaluate builds it, against out(z)
                msg, mask = translator(h, kept)
                direct = arrange(msg, mask, m, cards, KEEP, sender.tok)
                for d, zz in zip(direct, z):
                    via = to_message(translator, zz)
                    diffs.append((d - via).abs().max().item())
                    same[0] += (d.bfloat16() == via.bfloat16()).sum().item()
                    same[1] += d.numel()
        z = torch.stack(zs).float().cpu().numpy()
        assert z.shape[1:] == (SLOTS, D), z.shape
        return z, dict(max_abs_diff=max(diffs), bf16_equal=same[0] / same[1]) if check else None

    t0 = time.time()
    fit_exs, eval_exs = draw(FIT_SEED, args.n_fit, a["entities"]), draw(EVAL_SEED, args.n_eval, a["entities"])
    z_eval, check = codes(eval_exs, check=True)
    print(f"held-out: {z_eval.shape}, direct message vs out(z): {check}  ({time.time() - t0:.0f}s)", flush=True)
    z_fit, _ = codes(fit_exs)
    print(f"fit: {z_fit.shape}  ({time.time() - t0:.0f}s)", flush=True)
    overlap = len({e.card for e in fit_exs} & {e.card for e in eval_exs})

    # Qwen's own code length for the card text: -log2 p(card | "Facts:"), the bits an arithmetic coder
    # driven by Qwen would need to send the card in words.
    pre = sender.tok(PREFIX.rstrip(), add_special_tokens=False).input_ids
    nll, ntok = [], []
    with torch.no_grad():
        for e in eval_exs:
            ids = sender.tok(PREFIX + e.card, add_special_tokens=False).input_ids
            assert ids[:len(pre)] == pre
            x = torch.tensor([ids], device=device)
            logp = sender.model(input_ids=x).logits[0].float().log_softmax(-1)   # bf16 model, float32 log-softmax
            tgt = x[0, len(pre):]
            nll.append(-logp[len(pre) - 1:-1].gather(1, tgt[:, None]).sum().item() / math.log(2))
            ntok.append(len(tgt))

    np.savez(out / "z.npz", fit=z_fit, eval=z_eval)
    info = dict(
        run=str(RUN.relative_to(HERE)), sender=a["sender"], receiver=a["receiver"], sender_layer=sender.layer,
        n_fit_cards=len(fit_exs), n_eval_cards=len(eval_exs), fit_seed=FIT_SEED, eval_seed=EVAL_SEED,
        fit_eval_card_overlap=overlap, direct_vs_out_z=check, device=str(device),
        nll_context=PREFIX.rstrip(), qwen_nll_bits=nll, qwen_nll_tokens=ntok,
        eval=[dict(card=e.card, question=e.question, answer=e.answer, kind=e.kind, slots=slot_kinds(e.card))
              for e in eval_exs],
        fit_slots=[slot_kinds(e.card) for e in fit_exs],
        seconds=time.time() - t0)
    (out / "collect.json").write_text(json.dumps(info, indent=1))
    print(f"Qwen code length of the card: mean {np.mean(nll):.1f} bits; fit/eval cards in common: {overlap}")
    print(f"wrote {out / 'z.npz'} and collect.json in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------------- fit

def entropy_rate(fit_codes, eval_codes, levels):
    """Bits per vector of a static entropy coder, one code table per column, learned on the fit codes
    (add-1/2 smoothing): the mean over held-out vectors of sum_j -log2 p_j(code_j)."""
    total = np.zeros(len(eval_codes))
    for j in range(fit_codes.shape[1]):
        p = np.bincount(fit_codes[:, j], minlength=levels) + 0.5
        p = p / p.sum()
        total += -np.log2(p[eval_codes[:, j]])
    return float(total.mean())


def decode(name, qdir, z):
    """z_hat for the held-out vectors [N, 512]; z is the held-out z (for full, wrong and @names/@values)."""
    base, _, role = name.partition("@")
    if base in ("full", "wrong"):
        rec = z.astype(np.float64)
    else:
        q = np.load(qdir / f"{base}.npz")
        fam = str(q["family"])
        if fam == "pca":
            B = np.load(qdir / "pca.npz")
            r, L = int(q["r"]), int(q["L"])
            c = q["codes"].astype(np.float64)
            if L:
                c = q["lo"] + (c + 0.5) * (q["hi"] - q["lo"]) / L
            rec = B["mean"] + c @ B["U"][:, :r].T
        elif fam == "pq":
            books, perm, codes = q["books"].astype(np.float64), q["perm"], q["codes"].astype(np.int64)
            M, K, d = books.shape
            y = np.zeros((len(codes), D))
            for g in range(M):
                y[:, perm[g * d:(g + 1) * d]] = books[g][codes[:, g]]
            if bool(q["rotated"]):
                B = np.load(qdir / "pca.npz")
                rec = B["mean"] + y @ B["U"].T
            else:
                rec = y
        else:
            raise ValueError(fam)
    rec = rec.astype(np.float32)
    if role:
        slot = np.arange(len(rec)) % SLOTS
        keep_exact = slot >= 2 if role == "names" else slot < 2   # @names: only the names are quantized
        if role not in ("names", "values"):
            raise ValueError(role)
        rec[keep_exact] = z[keep_exact]
    return rec


def fit(args):
    import torch
    import torch.nn.functional as F
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    out = Path(args.out)
    qdir = out / "quant"
    qdir.mkdir(exist_ok=True)
    data = np.load(out / "z.npz")
    zf = data["fit"].reshape(-1, D).astype(np.float64)
    ze = data["eval"].reshape(-1, D).astype(np.float64)
    print(f"fit vectors {zf.shape}, held-out vectors {ze.shape}", flush=True)
    translator, _ = load_translator(torch.device("cpu"))
    with torch.no_grad():
        msg_e = to_message(translator, torch.tensor(ze, dtype=torch.float32))

    def distortion(rec_e, rec_f=None, zf_part=None):
        with torch.no_grad():
            m = to_message(translator, torch.tensor(rec_e, dtype=torch.float32))
        var = ((ze - zf.mean(0)) ** 2).sum(1).mean()
        d = dict(rel_mse=float(((rec_e - ze) ** 2).sum(1).mean() / var),
                 cos_z=float((F.cosine_similarity(torch.tensor(rec_e), torch.tensor(ze), dim=1)).mean()),
                 cos_msg=float(F.cosine_similarity(m, msg_e, dim=1).mean()))
        if rec_f is not None:
            d["rel_mse_fit"] = float(((rec_f - zf_part) ** 2).sum(1).mean() / ((zf_part - zf.mean(0)) ** 2).sum(1).mean())
        return d

    summary_path = qdir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    def save(name, meta, **arrays):
        np.savez(qdir / f"{name}.npz", **arrays)
        summary[name] = meta
        summary_path.write_text(json.dumps(summary, indent=1))
        print(f"  {name:14s} {meta['bits_per_vector']:6g} bits/vec  entropy {meta.get('entropy_bits_per_vector', float('nan')):7.1f}"
              f"  rel_mse {meta['rel_mse']:.3f}  cos_msg {meta['cos_msg']:.3f}  ({meta.get('seconds', 0):.0f}s)", flush=True)

    # PCA on the fit vectors (all 8 slots pooled)
    mean = zf.mean(0)
    evals, U = np.linalg.eigh(np.cov((zf - mean).T))
    order = np.argsort(evals)[::-1]
    evals, U = evals[order], U[:, order]
    np.savez(qdir / "pca.npz", mean=mean, U=U, evals=evals)
    cf, ce = (zf - mean) @ U, (ze - mean) @ U
    explained = np.cumsum(evals) / evals.sum()
    print("PCA variance explained: " + ", ".join(f"r={r}: {explained[r - 1]:.3f}" for r in R_LIST), flush=True)
    summary["_pca_explained"] = {str(r): float(explained[r - 1]) for r in R_LIST}

    # PCA to r dims, then uniform scalar quantization of each kept dim: 2^b equal cells over the dim's
    # [min, max] on the fit data, reconstructed at the cell's middle; held-out values outside are clipped.
    for r in R_LIST:
        lo, hi = cf[:, :r].min(0), cf[:, :r].max(0)
        for b in (None,) + B_LIST:
            name = f"pca{r}" if b is None else f"pca{r}-b{b}"
            if name in summary and not args.redo:
                continue
            if b is None:
                rec = mean + ce[:, :r] @ U[:, :r].T
                save(name, dict(family="pca", r=r, b=None, bits_per_vector=32 * r, nominal="float32",
                                **distortion(rec)),
                     family="pca", r=r, L=0, lo=lo, hi=hi, codes=ce[:, :r].astype(np.float64))
                continue
            L = 2 ** b
            step = (hi - lo) / L
            idx = lambda c: np.clip(np.floor((c[:, :r] - lo) / step), 0, L - 1).astype(np.int64)
            ie, i_f = idx(ce), idx(cf)
            rec_e = mean + (lo + (ie + 0.5) * step) @ U[:, :r].T
            rec_f = mean + (lo + (i_f + 0.5) * step) @ U[:, :r].T
            save(name, dict(family="pca", r=r, b=b, bits_per_vector=r * b,
                            entropy_bits_per_vector=entropy_rate(i_f, ie, L), **distortion(rec_e, rec_f, zf)),
                 family="pca", r=r, L=L, lo=lo, hi=hi, codes=ie.astype(np.uint16))

    # Product quantization: M groups of 512/M dims, k-means with 256 codes each (8M bits per vector).
    # raw: z's own dims in contiguous groups. pca: z rotated onto the PCA axes, axis j in group j mod M,
    # so that every group gets a share of the high-variance axes.
    def pq(name, M, K, rotated, seed=0):
        if name in summary and not args.redo:
            return
        t0 = time.time()
        if rotated:
            yf, ye = cf, ce
            perm = np.concatenate([np.arange(g, D, M) for g in range(M)])
        else:
            yf, ye = zf, ze
            perm = np.arange(D)
        d = D // M
        books, codes_f, codes_e = [], [], []
        for g in range(M):
            dims = perm[g * d:(g + 1) * d]
            km = KMeans(n_clusters=K, n_init=1, max_iter=args.kmeans_iter, random_state=seed + g)
            km.fit(yf[:, dims].astype(np.float32))
            books.append(km.cluster_centers_.astype(np.float32))
            codes_f.append(km.labels_)
            codes_e.append(km.predict(ye[:, dims].astype(np.float32)))
        books = np.stack(books)
        cf_, ce_ = np.stack(codes_f, 1), np.stack(codes_e, 1)
        dec = lambda codes: (lambda y: (mean + y @ U.T) if rotated else y)(
            np.concatenate([books[g][codes[:, g]] for g in range(M)], 1)[:, np.argsort(perm)])
        meta = dict(family="pq", M=M, K=K, rotated=rotated, bits_per_vector=M * math.log2(K),
                    entropy_bits_per_vector=entropy_rate(cf_, ce_, K),
                    **distortion(dec(ce_), dec(cf_), zf), seconds=time.time() - t0)
        save(name, meta, family="pq", rotated=rotated, perm=perm, books=books,
             codes=ce_.astype(np.uint8 if K <= 256 else np.uint16))

    with threadpool_limits(limits=args.threads):
        for M in M_LIST:
            pq(f"pq-pca-M{M}", M, 256, rotated=True)
        for M in M_LIST:
            pq(f"pq-raw-M{M}", M, 256, rotated=False)
        if args.vq_codes:
            pq(f"vq-{args.vq_codes}", 1, args.vq_codes, rotated=False)
    print(f"wrote {summary_path}")


# ----------------------------------------------------------------------------------------------- eval

def config_names(qdir):
    summary = json.loads((qdir / "summary.json").read_text())
    names = [n for n in summary if not n.startswith("_")]
    first = [n for n in names if n.startswith("pq-pca")] + [n for n in names if n.startswith("pq-raw")]
    first += [n for n in names if n.startswith("vq")]
    rest = sorted((n for n in names if n not in first), key=lambda n: summary[n]["bits_per_vector"])   # cheapest first
    return ["full", "wrong", "text", "text-nodemo"] + first + rest


def evaluate_configs(args):
    import torch
    from cards import PREFIX
    from run import POST, PRE, Receiver, is_correct, pick_device
    out = Path(args.out)
    qdir = out / "quant"
    device = pick_device()
    info = json.loads((out / "collect.json").read_text())
    exs = info["eval"][:args.n] if args.n else info["eval"]
    n = len(exs)
    z = np.load(out / "z.npz")["eval"][:n].reshape(-1, D)
    translator, ckpt = load_translator(device)
    receiver = Receiver(ckpt["args"]["receiver"], getattr(torch, ckpt["args"]["receiver_dtype"]), device)
    print(f"device={device}; tgt_norm {translator.tgt_norm:.6f} (checkpoint) vs receiver.embed_norm "
          f"{receiver.embed_norm:.6f}", flush=True)

    extra_path = out / "eval_extra.json"
    old = json.loads(extra_path.read_text()) if extra_path.exists() else {}
    if old.get("n") != n or old.get("nll_context") != PREFIX.rstrip():
        # SmolLM2's code length for the card text: -log2 p(card | "Facts:"), as for Qwen in collect
        pre = receiver.ids(PREFIX.rstrip())
        nll, ntok = [], []
        with torch.no_grad():
            for ex in exs:
                ids = receiver.ids(PREFIX + ex["card"])
                assert ids[:len(pre)] == pre
                x = torch.tensor([ids], device=device)
                logp = receiver.model(input_ids=x).logits[0].float().log_softmax(-1)   # bf16 model, float32 log-softmax
                nll.append(-logp[len(pre) - 1:-1].gather(1, x[0, len(pre):, None]).sum().item() / math.log(2))
                ntok.append(len(ids) - len(pre))
        extra_path.write_text(json.dumps(dict(n=n, nll_context=PREFIX.rstrip(), smol_nll_bits=nll, smol_nll_tokens=ntok,
                                              embed_norm=receiver.embed_norm, tgt_norm=translator.tgt_norm)))
        print(f"SmolLM2 code length of the card: mean {np.mean(nll):.1f} bits", flush=True)

    expected = ({f"pca{r}" for r in R_LIST} | {f"pca{r}-b{b}" for r in R_LIST for b in B_LIST}
                | {f"pq-{k}-M{M}" for k in ("pca", "raw") for M in M_LIST} | ({f"vq-{args.vq_codes}"} if args.vq_codes else set()))
    waited = 0
    while args.wait_fit and waited < args.wait_fit * 60 and not expected <= set(json.loads((qdir / "summary.json").read_text())):
        if not waited:
            print("waiting for bits.py fit to write every configuration ...", flush=True)
        time.sleep(15)
        waited += 15
    log_path = out / ("eval.jsonl" if n == len(info["eval"]) else f"eval-n{n}.jsonl")
    done = set()
    if log_path.exists():
        done = {json.loads(l)["name"] for l in log_path.read_text().splitlines() if l.strip()}
    names = config_names(qdir)
    if args.only:
        explicit = [p for p in args.only if "@" in p]
        names = explicit + [nm for nm in names if any(fnmatch.fnmatch(nm, p) for p in args.only)]
    todo = [nm for nm in names if nm not in done]
    print(f"{len(todo)} configurations to run ({len(done)} done before) on {n} questions -> {log_path}", flush=True)
    saved = {}
    ref = RUN / "answers.json"
    if ref.exists():
        saved = {i: r for i, r in enumerate(json.loads(ref.read_text()))}
    samples = RUN / "samples.json"    # v15a's first 40 rows, with the text condition's answers
    saved_text = {i: r for i, r in enumerate(json.loads(samples.read_text())["qa"])} if samples.exists() else {}

    t_start = time.time()
    for name in todo:
        if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
            print(f"stopping after {args.max_minutes} minutes; run again to continue", flush=True)
            break
        t0 = time.time()
        if name == "text":            # run.evaluate's text condition: a worked example, then the card in words
            answers = [receiver.answer_from_text(ex["card"], ex["question"]) for ex in exs]
        elif name == "text-nodemo":   # the vectors' own prompt, with the card's words in place of the vectors
            answers = [receiver.greedy(receiver.embed(receiver.ids(PRE + " " + ex["card"] + POST.format(q=ex["question"]))))
                       for ex in exs]
        else:
            zhat = decode(name, qdir, z).reshape(n, SLOTS, D)
            with torch.no_grad():
                msgs = to_message(translator, torch.tensor(zhat, device=device))
            if name == "wrong":   # run.evaluate's control: each question with the next card's message
                msgs = torch.roll(msgs, -1, 0)
            answers = [receiver.answer_from_message(msgs[i], ex["question"]) for i, ex in enumerate(exs)]
        right = [is_correct(a, ex["answer"], ex["question"]) for a, ex in zip(answers, exs)]
        by_kind = {k: [sum(r for r, ex in zip(right, exs) if ex["kind"] == k), sum(ex["kind"] == k for ex in exs)]
                   for k in KINDS}
        rec = dict(name=name, n=n, correct=sum(right), by_kind=by_kind, answers=answers,
                   seconds=time.time() - t0)
        if name in ("full", "wrong") and saved:
            key = "vektor" if name == "full" else "wrong_message"
            rec["same_answers_as_v15a"] = sum(a == saved[i][key] for i, a in enumerate(answers)
                                              if saved[i]["card"] == exs[i]["card"])
        if name == "text" and saved_text:   # only v15a's first 40 rows kept the text answers
            both = [i for i in range(min(n, len(saved_text))) if saved_text[i]["card"] == exs[i]["card"]]
            rec["same_answers_as_v15a"] = sum(answers[i] == saved_text[i]["text"] for i in both)
            rec["same_answers_of"] = len(both)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        kinds = "  ".join(f"{k} {c}/{t}" for k, (c, t) in by_kind.items())
        same = (f"  same answers as v15a: {rec['same_answers_as_v15a']}/{rec.get('same_answers_of', n)}"
                if "same_answers_as_v15a" in rec else "")
        print(f"{name:18s} {sum(right):3d}/{n}  {kinds}{same}  ({rec['seconds']:.0f}s)", flush=True)
    print(f"eval done in {(time.time() - t_start) / 60:.1f} min")


# ----------------------------------------------------------------------------------------------- text

def name_entropy():
    """The distribution of cards.make_name: 2 or 3 syllables (even odds), each uniform over 20."""
    from itertools import product
    from cards import SYLLABLES
    p = {}
    for L in (2, 3):
        for seq in product(SYLLABLES, repeat=L):
            s = "".join(seq).capitalize()
            p[s] = p.get(s, 0.0) + 0.5 * (1 / len(SYLLABLES)) ** L
    ps = np.array(list(p.values()))
    H = float(-(ps * np.log2(ps)).sum())
    # second name drawn again until it differs from the first: H(n2 | n1) = (H + p1 log p1) / (1 - p1) + log(1 - p1)
    h2 = float((ps * ((H + ps * np.log2(ps)) / (1 - ps) + np.log2(1 - ps))).sum())
    return dict(distinct_names=len(p), syllable_sequences=sum(len(SYLLABLES) ** L for L in (2, 3)),
                bits_per_name=H, bits_ordered_pair=H + h2)


def text_baselines(args):
    from transformers import AutoTokenizer
    from cards import ATTRIBUTES, CITIES, COLORS, NUMBERS, PREFIX
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_args = json.loads((RUN / "config.json").read_text())
    exs = draw(EVAL_SEED, args.n_eval)
    cards = [e.card for e in exs]
    res = dict(n_cards=len(cards))
    for who, name in (("qwen", ckpt_args["sender"]), ("smol", ckpt_args["receiver"])):
        tok = AutoTokenizer.from_pretrained(name)
        n = [len(tok(c, add_special_tokens=False).input_ids) for c in cards]
        V = len(tok)
        res[who] = dict(tokenizer=name, vocab=V, bits_per_token=math.log2(V),
                        tokens=stats(n), tokens_bits=stats([k * math.log2(V) for k in n]))
        if who == "qwen":
            res[who]["tokens_with_prefix"] = stats([len(tok(PREFIX + c, add_special_tokens=False).input_ids)
                                                    for c in cards])
    raw = [len(c.encode("utf-8")) for c in cards]
    deflate = []
    for c in cards:   # raw DEFLATE at level 9: no header, no checksum
        co = zlib.compressobj(9, zlib.DEFLATED, -15)
        deflate.append(len(co.compress(c.encode()) + co.flush()))
    res["utf8_bytes"] = stats(raw)
    res["utf8_bits"] = stats([8 * b for b in raw])
    res["deflate_bits"] = stats([8 * b for b in deflate])

    names = name_entropy()
    per_person = {k: math.log2(len(v[2])) for k, v in ATTRIBUTES.items()}
    values = 2 * sum(per_person.values())
    facts = names["bits_ordered_pair"] - 1 + values   # the text does not say which person was drawn first
    order = math.log2(math.factorial(6))
    res["information"] = dict(
        **names, bits_per_value=per_person, values_bits=values,
        facts_bits=facts, sentence_order_bits=order, card_text_bits=facts + order,
        lists=dict(cities=len(CITIES), colors=len(COLORS), numbers=len(NUMBERS)),
        note="facts_bits: both names and all six values with their owners (the pair of names unordered); "
             "card_text_bits adds the order of the six sentences (6! orders). Answering any question needs "
             "the six values (values_bits) plus enough of the names to tell the asked person from the other.")
    # The card's code length under each language model: sum over its tokens of -log2 p(token | "Facts:" and
    # the tokens before), what an arithmetic coder driven by that model would spend. Per fact: / 6 sentences.
    lm = {}
    for who, path, key in (("qwen", out / "collect.json", "qwen"), ("smol", out / "eval_extra.json", "smol")):
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        bits, toks = d[f"{key}_nll_bits"], d.get(f"{key}_nll_tokens")
        if d.get("nll_context") != PREFIX.rstrip():   # computed with another context: not comparable
            continue
        lm[who] = dict(model=res[who]["tokenizer"], context=PREFIX.rstrip(), n_cards=len(bits),
                       bits_per_card=stats(bits), bits_per_fact=stats([b / 6 for b in bits]),
                       **({"bits_per_token": stats([b / t for b, t in zip(bits, toks)])} if toks else {}))
    if lm:
        best = min(lm, key=lambda w: lm[w]["bits_per_card"]["mean"])
        lm["headline"] = dict(model=lm[best]["model"], bits_per_card=lm[best]["bits_per_card"]["mean"],
                              bits_per_fact=lm[best]["bits_per_fact"]["mean"],
                              note="the smaller of the two models' mean code lengths")
    res["lm_code_length"] = lm
    (out / "text.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- speed

def speed(args):
    import torch
    from cards import PREFIX
    from run import POST, PRE, Receiver, Sender, arrange, is_correct, keep_positions, pick_device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    sync = sync_fn(device)
    translator, ckpt = load_translator(device)
    a = ckpt["args"]
    sender = Sender(a["sender"], a["src_depth"], getattr(torch, a["sender_dtype"]), device)
    receiver = Receiver(a["receiver"], getattr(torch, a["receiver_dtype"]), device)
    exs = draw(EVAL_SEED, max(args.n, 16 * args.batches), a["entities"])
    one = exs[:args.n]
    stok = sender.tok
    res = dict(device=str(device), torch=torch.__version__, n_cards=len(one), batch16_batches=args.batches,
               sender=a["sender"], receiver=a["receiver"], sender_dtype=a["sender_dtype"],
               receiver_dtype=a["receiver_dtype"])

    @torch.no_grad()
    def vectors(cards):  # the vector route, sender side: Qwen reads the cards once, the translator, the 8 vectors
        h, m, _ = sender.encode(cards)
        kept = keep_positions(m, cards, KEEP, stok)
        msg, mask = translator(h, kept)
        return arrange(msg, mask, m, cards, KEEP, stok)

    @torch.no_grad()
    def qwen_forward(enc):  # Qwen's forward pass alone, on a card tokenized beforehand
        sender.model(**enc, output_hidden_states=True)

    def chat(card):
        return stok.apply_chat_template([{"role": "user", "content": WRITE_PROMPT + card}], tokenize=False,
                                        add_generation_prompt=True)

    @torch.no_grad()
    def write(card):
        """The words route, sender side: Qwen writes the card out, greedy, KV cache, as many tokens as the card."""
        t0 = time.perf_counter()
        ids = torch.tensor([stok(chat(card), add_special_tokens=False).input_ids], device=device)
        n_new = len(stok(card, add_special_tokens=False).input_ids)
        o = sender.model(input_ids=ids, use_cache=True)
        nxt = int(o.logits[0, -1].argmax())
        t_prefill = time.perf_counter() - t0
        toks = [nxt]
        while len(toks) < n_new:
            o = sender.model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=o.past_key_values,
                             use_cache=True)
            nxt = int(o.logits[0, -1].argmax())
            toks.append(nxt)
        sync()
        return toks, t_prefill * 1e3, (time.perf_counter() - t0) * 1e3, ids.shape[1], n_new

    @torch.no_grad()
    def write_batch(cards):
        """The same, 16 cards at once: left padding, one greedy step for all of them, as many steps as the longest card."""
        prompts = [chat(c) for c in cards]
        enc = stok(prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False).to(device)
        n_new = max(len(stok(c, add_special_tokens=False).input_ids) for c in cards)
        am = enc.attention_mask
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        o = sender.model(input_ids=enc.input_ids, attention_mask=am, position_ids=pos, use_cache=True)
        nxt = o.logits[:, -1].argmax(-1)
        toks = [nxt.cpu()]
        for _ in range(n_new - 1):
            am = torch.cat([am, am.new_ones(len(cards), 1)], 1)
            pos = pos[:, -1:] + 1
            o = sender.model(input_ids=nxt[:, None], attention_mask=am, position_ids=pos,
                             past_key_values=o.past_key_values, use_cache=True)
            nxt = o.logits[:, -1].argmax(-1)
            toks.append(nxt.cpu())   # a real writer looks at each token (end of text?) before the next step
        return torch.stack(toks, 1)

    def text_ids(card, q):
        return receiver.ids(PRE + " " + card + POST.format(q=q))

    @torch.no_grad()
    def read_vectors(msg, q):   # the receiver reads the 8 vectors and the question: one forward pass
        receiver.model(inputs_embeds=receiver.prompt(msg, q)[None], use_cache=True)

    @torch.no_grad()
    def read_text(card, q):     # the receiver reads the card in words and the question: one forward pass
        receiver.model(inputs_embeds=receiver.embed(text_ids(card, q))[None], use_cache=True)

    @torch.no_grad()
    def read_batch(embeds):
        L = max(len(e) for e in embeds)
        x = torch.zeros(len(embeds), L, receiver.dim, dtype=receiver.dtype, device=device)
        am = torch.zeros(len(embeds), L, dtype=torch.long, device=device)
        for i, e in enumerate(embeds):
            x[i, :len(e)], am[i, :len(e)] = e, 1
        receiver.model(inputs_embeds=x, attention_mask=am, use_cache=True)

    def timed(fn, *xs):
        sync()
        t = time.perf_counter()
        r = fn(*xs)
        sync()
        return (time.perf_counter() - t) * 1e3, r

    def show(label):
        r = res[label]
        print(f"{label:34s} median {r['median']:8.1f} ms  (p10 {r['p10']:.1f}, p90 {r['p90']:.1f}, n {r['n']})", flush=True)

    t_all = time.time()
    res["other_gpu_jobs"] = []   # timing is only clean while no other model job shares the GPU
    def note(phase):
        res["other_gpu_jobs"].append(dict(phase=phase, minute=round((time.time() - t_all) / 60, 1), others=other_gpu_jobs()))
        print(f"[{phase}] other GPU jobs: {res['other_gpu_jobs'][-1]['others'] or 'none'}", flush=True)
    note("start")
    eos = {stok.convert_tokens_to_ids("<|im_end|>"), stok.eos_token_id}
    def written(toks):
        cut = next((i for i, t in enumerate(toks) if t in eos), len(toks))
        return stok.decode(toks[:cut]).strip()

    msgs = [vectors([e.card])[0] for e in one]
    qwen_in = [stok([PREFIX + e.card], return_tensors="pt").to(device) for e in one]
    batches = [exs[i * 16:(i + 1) * 16] for i in range(args.batches)]
    bmsgs = [vectors([e.card for e in b]) for b in batches]
    res["mode"] = ("interleaved: every step runs on card 1, then every step on card 2, ...; so each route meets the "
                   "same background load if another job shares the GPU. A full warm-up pass of every step on every "
                   "card comes first.")

    # batch 1: the sender's two routes, then the receiver reading and answering, card by card
    steps = {
        "sender_vectors_b1": lambda i: vectors([one[i].card]),
        "sender_qwen_forward_only_b1": lambda i: qwen_forward(qwen_in[i]),
        "sender_write_text_b1": lambda i: write(one[i].card),
        "receiver_read_vectors_b1": lambda i: read_vectors(msgs[i], one[i].question),
        "receiver_read_text_b1": lambda i: read_text(one[i].card, one[i].question),
        "receiver_answer_vectors_b1": lambda i: receiver.answer_from_message(msgs[i], one[i].question),
        "receiver_answer_text_b1": lambda i: receiver.greedy(receiver.embed(text_ids(one[i].card, one[i].question))),
        "receiver_answer_text_demo_b1": lambda i: receiver.answer_from_text(one[i].card, one[i].question),
    }
    for i in range(len(one)):
        for fn in steps.values():
            fn(i)
    sync()
    note("warmed up (batch 1)")
    ms, w = {k: [] for k in steps}, []
    for i in range(len(one)):
        for k, fn in steps.items():
            t, r = timed(fn, i)
            ms[k].append(t)
            if k == "sender_write_text_b1":
                w.append(r)
    note("batch 1 timed")
    for k, v in ms.items():
        res[k] = stats(v)
        show(k)
    res["sender_write_text_b1_prefill"] = stats([x[1] for x in w])
    res["sender_write_text_b1_ms_per_new_token"] = stats([(x[2] - x[1]) / max(x[4] - 1, 1) for x in w])
    res["sender_write_text_prompt_tokens"] = stats([x[3] for x in w])
    res["sender_write_text_new_tokens"] = stats([x[4] for x in w])
    res["sender_write_text_forced_length_copied_exactly"] = sum(written(x[0]) == e.card for x, e in zip(w, one))

    @torch.no_grad()
    def write_free(card, cap):   # untimed: let Qwen write until its end of turn, to see what a full copy takes
        ids = torch.tensor([stok(chat(card), add_special_tokens=False).input_ids], device=device)
        o = sender.model(input_ids=ids, use_cache=True)
        toks = []
        while len(toks) < cap:
            nxt = int(o.logits[0, -1].argmax())
            if nxt in eos:
                break
            toks.append(nxt)
            o = sender.model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=o.past_key_values,
                             use_cache=True)
        return toks
    free = [write_free(e.card, 2 * x[4] + 10) for x, e in zip(w, one)]
    res["sender_write_text_free_tokens"] = stats([len(t) for t in free])
    res["sender_write_text_free_copied_exactly"] = sum(stok.decode(t).strip() == e.card for t, e in zip(free, one))
    res["sender_write_text_free_examples"] = [dict(card=e.card, written=stok.decode(t), tokens=len(t), card_tokens=x[4])
                                              for t, e, x in list(zip(free, one, w))[:3]]
    print(f"words route: prefill {res['sender_write_text_b1_prefill']['median']:.1f} ms, "
          f"{res['sender_write_text_b1_ms_per_new_token']['median']:.1f} ms per new token, "
          f"{res['sender_write_text_new_tokens']['median']:.0f} tokens; left to finish on its own, Qwen writes "
          f"{res['sender_write_text_free_tokens']['median']:.0f} tokens and copies the card exactly "
          f"{res['sender_write_text_free_copied_exactly']}/{len(one)} times", flush=True)
    res["receiver_text_tokens"] = stats([len(text_ids(e.card, e.question)) for e in one])
    res["receiver_vector_prompt_positions"] = stats([len(receiver.prompt(m, e.question)) for m, e in zip(msgs, one)])
    res["answers_right"] = dict(
        vectors=sum(is_correct(receiver.answer_from_message(m, e.question), e.answer, e.question) for m, e in zip(msgs, one)),
        text=sum(is_correct(receiver.greedy(receiver.embed(text_ids(e.card, e.question))), e.answer, e.question) for e in one),
        text_demo=sum(is_correct(receiver.answer_from_text(e.card, e.question), e.answer, e.question) for e in one),
        n=len(one))
    plus = lambda a, b: stats([x + y for x, y in zip(ms[a], ms[b])])
    res["end_to_end_vectors_b1"] = plus("sender_vectors_b1", "receiver_answer_vectors_b1")
    res["end_to_end_words_b1"] = plus("sender_write_text_b1", "receiver_answer_text_demo_b1")   # run.py's text prompt
    res["end_to_end_words_nodemo_b1"] = plus("sender_write_text_b1", "receiver_answer_text_b1")
    print(f"end to end, per card: vectors {res['end_to_end_vectors_b1']['median']:.1f} ms, "
          f"words {res['end_to_end_words_b1']['median']:.1f} ms; right {res['answers_right']}", flush=True)

    # batch 16, batch by batch in the same way
    bsteps = {
        "sender_vectors_b16": lambda j: vectors([e.card for e in batches[j]]),
        "sender_write_text_b16": lambda j: write_batch([e.card for e in batches[j]]),
        "receiver_read_vectors_b16": lambda j: read_batch([receiver.prompt(m, e.question) for m, e in zip(bmsgs[j], batches[j])]),
        "receiver_read_text_b16": lambda j: read_batch([receiver.embed(text_ids(e.card, e.question)) for e in batches[j]]),
    }
    for j in range(len(batches)):
        for fn in bsteps.values():
            fn(j)
    sync()
    bms, toks16 = {k: [] for k in bsteps}, None
    for j in range(len(batches)):
        for k, fn in bsteps.items():
            t, r = timed(fn, j)
            bms[k].append(t)
            if k == "sender_write_text_b16" and j == 0:
                toks16 = r
    note("batch 16 timed")
    for k, v in bms.items():
        res[k] = stats(v)
        show(k)
    # the left-padded batch against the batch-1 loop, same cards (the first 16)
    same = [t[:x[4]].tolist() == x[0] for t, x in zip(toks16, w)]
    res["sender_write_text_b16_same_tokens_as_b1"] = [sum(same), len(same)]
    res["seconds"] = time.time() - t_all
    (out / "speed.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out / 'speed.json'} in {res['seconds']:.0f}s")


# ----------------------------------------------------------------------------------------------- report

def label(name, q):
    base, _, role = name.partition("@")
    if base == "full":
        s = "full message (z in float32)"
    elif base == "wrong":
        s = "wrong card's message (control)"
    elif base == "text":
        s = "English: the card in words (run.py's text prompt, one worked example)"
    elif base == "text-nodemo":
        s = "English: the card in words, in the vectors' prompt"
    elif q["family"] == "pca":
        s = f"PCA {q['r']}" + (" (float32)" if q["b"] is None else f" x {q['b']} bit")
    elif base.startswith("vq"):
        s = f"VQ, one k-means of {q['K']} codes"
    else:
        s = f"PQ{' after PCA' if q['rotated'] else ''}, M={q['M']} x 256 codes"
    return s + (f", only the {role} quantized" if role else "")


def report(args):
    out = Path(args.out)
    qdir = out / "quant"
    info = json.loads((out / "collect.json").read_text())
    summary = json.loads((qdir / "summary.json").read_text())
    evals = [json.loads(l) for l in (out / "eval.jsonl").read_text().splitlines() if l.strip()]
    n_kind = {k: sum(e["kind"] == k for e in info["eval"]) for k in KINDS}
    text = json.loads((out / "text.json").read_text()) if (out / "text.json").exists() else {}
    english = text.get("lm_code_length", {}).get("headline", {}).get("bits_per_card")   # the English figure
    rows = []
    for e in evals:
        base, _, role = e["name"].partition("@")
        q = summary.get(base, {})
        words = base.startswith("text")
        vecs = None if words else SLOTS if not role else (2 if role == "names" else 6)
        ent = None
        if base == "full":
            bpv = 32 * D
        elif base == "wrong":
            bpv = 0
        elif words:
            bpv = None
        else:
            bpv, ent = q["bits_per_vector"], q.get("entropy_bits_per_vector")
        rows.append(dict(
            name=e["name"], label=label(e["name"], q), bits_per_vector=bpv, quantized_vectors=vecs,
            bits_per_card=english if words else bpv * vecs,
            entropy_bits_per_card=None if ent is None else ent * vecs,
            correct=e["correct"], n=e["n"], accuracy=e["correct"] / e["n"],
            by_kind={k: e["by_kind"][k] for k in KINDS},
            rel_mse=q.get("rel_mse"), rel_mse_fit=q.get("rel_mse_fit"), cos_msg=q.get("cos_msg"),
            **({"same_answers_as_v15a": e["same_answers_as_v15a"]} if "same_answers_as_v15a" in e else {})))
    res = dict(
        description="Rate-distortion of the v15a message (8 vectors per card), text baselines and timing. "
                    "Accuracy: run.is_correct on the 300 held-out questions of run.evaluate (random.Random(10_000)).",
        commands=COMMANDS,
        setup=dict(run=info["run"], sender=info["sender"], receiver=info["receiver"], sender_layer=info["sender_layer"],
                   fit_cards=info["n_fit_cards"], fit_vectors=info["n_fit_cards"] * SLOTS, fit_seed=info["fit_seed"],
                   eval_cards=info["n_eval_cards"], eval_seed=info["eval_seed"], questions_per_kind=n_kind,
                   fit_eval_card_overlap=info["fit_eval_card_overlap"], direct_vs_out_z=info["direct_vs_out_z"],
                   pca_variance_explained=summary.get("_pca_explained")),
        rate_distortion=rows)
    for name, key in (("text.json", "text_baselines"), ("speed.json", "speed")):
        if (out / name).exists():
            res[key] = json.loads((out / name).read_text())
    runs = {f.stem: json.loads(f.read_text()) for f in sorted(out.glob("speed*.json")) if f.name != "speed.json"}
    smoke = HERE / "runs" / "bits-smoke" / "speed.json"   # n=6, taken while the GPU lock still had one slot
    if smoke.exists():
        runs["smoke-exclusive-n6"] = json.loads(smoke.read_text())
    res["speed_other_runs"] = runs
    (out / "results.json").write_text(json.dumps(res, indent=1))

    def fmt(r):
        kinds = " | ".join(f"{r['by_kind'][k][0]}/{r['by_kind'][k][1]}" for k in KINDS)
        ent = "" if r["entropy_bits_per_card"] is None else f"{r['entropy_bits_per_card']:.0f}"
        cos = "" if r["cos_msg"] is None else f"{r['cos_msg']:.3f}"
        bpv = "-" if r["bits_per_vector"] is None else f"{r['bits_per_vector']:g}"
        bpc = "?" if r["bits_per_card"] is None else (f"{r['bits_per_card']:.0f} (LM code length)"
                                                       if r["bits_per_vector"] is None else f"{r['bits_per_card']:g}")
        return (f"| {r['label']} | {bpv} | {bpc} | {ent} | "
                f"**{r['correct']}/{r['n']}** ({100 * r['accuracy']:.1f}%) | {kinds} | {cos} |")
    print("| message | bits/vector | bits/card | entropy-coded bits/card | right | city / color / number | cos to full msg |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(fmt(r))
    timing = {"speed.json": res.get("speed", {}), **runs}
    keys = ["sender_vectors_b1", "sender_qwen_forward_only_b1", "sender_write_text_b1", "receiver_read_vectors_b1",
            "receiver_read_text_b1", "receiver_answer_vectors_b1", "receiver_answer_text_demo_b1", "receiver_answer_text_b1",
            "end_to_end_vectors_b1", "end_to_end_words_b1", "sender_vectors_b16", "sender_write_text_b16",
            "receiver_read_vectors_b16", "receiver_read_text_b16"]
    print("\n| median ms | " + " | ".join(f"{k} (n={v.get('n_cards')})" for k, v in timing.items()) + " |")
    print("|---|" + "---|" * len(timing))
    for k in keys:
        print(f"| {k} | " + " | ".join(f"{v[k]['median']:.1f}" if k in v else "" for v in timing.values()) + " |")
    print("| other GPU jobs | " + " | ".join(str(sorted({o for n in v.get('other_gpu_jobs', []) for o in n['others']}) or 'none')[:60]
                                       if 'other_gpu_jobs' in v else 'none (one-slot lock)' for v in timing.values()) + " |")
    print(f"\nwrote {out / 'results.json'}")


COMMANDS = [   # as run, in this order (the smoke chain ends with the full collect)
    "python3 gpu_lock.py --timeout 1800 -- sh -c 'python3 -u bits.py collect --out runs/bits-smoke --n-fit 200 --n-eval 32"
    " && python3 -u bits.py fit --out runs/bits-smoke --vq-codes 256 --kmeans-iter 20 && python3 -u bits.py eval --out runs/bits-smoke"
    " --only full wrong text text-nodemo pq-pca-M8 pca64-b2 pca512 vq-256 pq-pca-M4@names && python3 -u bits.py speed --out"
    " runs/bits-smoke --n 6 --batches 2 && python3 -u bits.py collect' > runs/bits-smoke/smoke2.log 2>&1",
    "python3 -u bits.py fit > runs/bits-v15a/fit.log 2>&1   # CPU only",
    "python3 gpu_lock.py --timeout 3600 -- sh -c 'python3 -u bits.py speed; python3 -u bits.py eval --wait-fit 15 --max-minutes 17"
    " --only \"*\" pq-pca-M1@names pq-pca-M1@values pq-pca-M2@names pq-pca-M2@values vq-4096@names vq-4096@values'"
    " > runs/bits-v15a/gpu1.log 2>&1   # its speed.json (shared GPU, sequential) kept as speed-run1-shared-sequential.json",
    "python3 gpu_lock.py -- sh -c 'python3 -u bits.py eval --max-minutes 15 --only \"*\" pq-pca-M1@names pq-pca-M1@values"
    " pq-pca-M2@names pq-pca-M2@values; python3 -u bits.py speed --n 3 --batches 1 --out runs/bits-smoke-interleave"
    " && python3 -u bits.py speed' > runs/bits-v15a/gpu2.log 2>&1",
    "python3 bits.py text",
    "python3 bits.py report",
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["collect", "fit", "eval", "text", "speed", "report"])
    p.add_argument("--out", default="runs/bits-v15a")
    p.add_argument("--n-fit", type=int, default=3000, help="collect: fit cards (8 vectors each)")
    p.add_argument("--n-eval", type=int, default=300, help="collect/text: held-out cards")
    p.add_argument("--n", type=int, default=0, help="eval: only the first n questions (0 = all); speed: cards timed at batch 1")
    p.add_argument("--only", nargs="*", default=None, help="eval: configuration names or patterns (name@names / name@values: "
                                                          "quantize only the two name vectors / the six value vectors)")
    p.add_argument("--max-minutes", type=float, default=20, help="eval: start no new configuration after this")
    p.add_argument("--kmeans-iter", type=int, default=100)
    p.add_argument("--vq-codes", type=int, default=4096, help="fit: codes of the one plain VQ (0 = none)")
    p.add_argument("--threads", type=int, default=4, help="fit: CPU threads for k-means")
    p.add_argument("--redo", action="store_true", help="fit: refit configurations already in quant/summary.json")
    p.add_argument("--batches", type=int, default=6, help="speed: batches of 16 timed")
    p.add_argument("--wait-fit", type=float, default=0, help="eval: wait up to this many minutes for fit to finish")
    args = p.parse_args()
    if args.stage == "speed" and not args.n:
        args.n = 50
    os.chdir(HERE)
    {"collect": collect, "fit": fit, "eval": evaluate_configs, "text": text_baselines, "speed": speed,
     "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
