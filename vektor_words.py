"""Vektor words: the hub's discrete codec (hub.py --fsq) as a language.

hub.py --fsq LEVELS puts a finite-scalar-quantization codec between any writer and any reader:
hub code (512) -> d numbers -> each rounded to one of L levels -> back to 512. Every message vector
becomes a word of d small integers, from a vocabulary of L^d words. This script measures that language.

    python3 vektor_words.py info                    # CPU, tokenizers only: the information on a card; the card in English
    python3 gpu_lock.py -- python3 -u vektor_words.py sweep   # part 1, one GPU job: every codec, reader adaptation,
                                                    # then `dict` with --surgery on the best mid-size codec
    python3 vektor_words.py table                   # CPU: bits per card against accuracy for every runs/fsq-* run
    python3 vektor_words.py dict runs/fsq-5x5 --from-answers               # CPU: Qwen's dictionary (300 held-out cards)
    python3 vektor_words.py dict runs/fsq-shared-5x8 --writers Q S --from-answers   # CPU: one alphabet, two speakers

dict loads RUN/hub.pt, runs each writer's model on the 300 held-out cards (random.Random(10_000), as
run.evaluate) and on --extra more cards (another seed, for steadier counts), takes the integers with
hub.Codec.words, and measures: how consistently one value gets one word, whether the word also says
whose value it is (owner) or where it stands (slot), how many distinct words are used, which of the d
integers track what, and, with two writers, how often SmolLM2 and Qwen write the same word.

Levels: hub.FSQ rounds tanh(x) * (L - 1) / 2 with no half-step offset, so an even L has only L - 1 levels in
normal use (L = 4 and 8 gain two extreme levels reached only when tanh saturates to exactly +-1 in float32),
and L = 2 has a single level. The sweep therefore uses odd L; effective_bits() counts the reachable levels.
"""
import argparse, json, math, os, random, re, subprocess, sys, time, zlib
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # never download
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

from cards import ATTRIBUTES, CITIES, COLORS, FACT, NUMBERS, PREFIX, REL, SYLLABLES, make_example

EVAL_SEED, EXTRA_SEED = 10_000, 4_242
KINDS = ["name", "city", "color", "number"]
VOWELS = {-2: "u", -1: "o", 0: "a", 1: "e", 2: "i"}        # odd integers of a word are spelled as vowels,
CONSONANTS = {-2: "m", -1: "n", 0: "t", 1: "r", 2: "l"}    # even ones as consonants (levels -2..2 only)


# ----------------------------------------------------------------------------------------------- helpers

def reachable(level):
    """Levels hub.FSQ reaches in normal use: L for odd L, L - 1 for even L."""
    return level if level % 2 else level - 1


def effective_bits(levels):
    return sum(math.log2(reachable(v)) for v in levels)


def entropy(counter):
    n = sum(counter.values())
    return -sum(c / n * math.log2(c / n) for c in counter.values() if c) if n else 0.0


def _groups(xs, ys):
    groups = defaultdict(Counter)
    for x, y in zip(xs, ys):
        groups[x][y] += 1
    return groups


def cond_entropy(xs, ys):
    """H(Y | X), plug-in, from paired lists."""
    n = len(xs)
    return sum(sum(g.values()) / n * entropy(g) for g in _groups(xs, ys).values())


def mutual_info(xs, ys):
    return entropy(Counter(ys)) - cond_entropy(xs, ys)


def shuffled_within(groups, labels, rng):
    """labels permuted among the items of each group (keeps each group's label counts): a bias baseline."""
    out = list(labels)
    idx = defaultdict(list)
    for i, g in enumerate(groups):
        idx[g].append(i)
    for members in idx.values():
        vals = [labels[i] for i in members]
        rng.shuffle(vals)
        for i, v in zip(members, vals):
            out[i] = v
    return out


def spell(word):
    """A word of integers as letters (consonant, vowel, consonant, ...), if every integer is in -2..2."""
    if any(abs(v) > 2 for v in word):
        return None
    return "".join((CONSONANTS if j % 2 == 0 else VOWELS)[v] for j, v in enumerate(word))


def show(word):
    if len(word) == 1:
        return f"#{word[0]}"
    s = spell(word)
    ints = "(" + ",".join(f"{v:+d}" if v else "0" for v in word) + ")"
    return f"{s} {ints}" if s else ints


def card_labels(card):
    """For the 8 message positions (cards.message_tokens 'last-pieces'): kind, value, owner and slot.

    owner_alpha: 0/1 = the alphabetically first/second name (the order of the name slots);
    owner_first: 0/1 = the person the card mentions first/second (Qwen's own binding tag, owner_probe.py)."""
    facts = list(FACT.finditer(card))
    names = sorted({m.group("name") for m in facts})
    first = []
    for m in facts:
        if m.group("name") not in first:
            first.append(m.group("name"))
    rows = [dict(slot=i, kind="name", value=n, owner_alpha=i, owner_first=first.index(n)) for i, n in enumerate(names)]
    for j, m in enumerate(facts):
        n = m.group("name")
        rows.append(dict(slot=2 + j, kind=REL[m.group("rel")], value=m.group("value"),
                         owner_alpha=names.index(n), owner_first=first.index(n)))
    return rows


def draw(seed, n):
    rng = random.Random(seed)
    return [make_example(rng, 2) for _ in range(n)]


# ----------------------------------------------------------------------------------------------- info

def name_distribution():
    """Every name cards.make_name can draw, with its probability (2 or 3 syllables, half and half)."""
    probs = Counter()
    for k in (2, 3):
        for combo in product(SYLLABLES, repeat=k):
            probs["".join(combo).capitalize()] += 0.5 / len(SYLLABLES) ** k
    return probs


def cmd_info(args):
    from transformers import AutoTokenizer
    from hub import MODELS
    names = name_distribution()
    n_names, h_name = len(names), -sum(p * math.log2(p) for p in names.values())
    per_value = {k: math.log2(len(v[2])) for k, v in ATTRIBUTES.items()}
    facts_per_person = math.prod(len(v[2]) for v in ATTRIBUTES.values())
    pair_count = math.log2(n_names * (n_names - 1) / 2)
    values_bits = 2 * math.log2(facts_per_person)
    order_bits = math.log2(math.factorial(6))
    info = dict(
        distinct_names=n_names, name_count_bits=math.log2(n_names), name_entropy_bits=h_name,
        bits_per_value=per_value, facts_per_person=facts_per_person,
        unordered_name_pair_count_bits=pair_count, unordered_name_pair_entropy_bits=2 * h_name - 1,
        values_bits=values_bits, sentence_order_bits=order_bits,
        facts_count_bits=pair_count + values_bits, card_text_count_bits=pair_count + values_bits + order_bits,
        facts_entropy_bits=2 * h_name - 1 + values_bits,
        card_text_entropy_bits=2 * h_name - 1 + values_bits + order_bits)
    # What a fixed-length code of one word per message vector needs: every value word must say which value
    # (16 cities + 12 colors + 90 numbers; the slot does not tell the kind, the card order is shuffled) and
    # whose (2 people).
    value_words = 2 * sum(len(v[2]) for v in ATTRIBUTES.values())
    info.update(value_words_needed=value_words, value_word_bits=math.log2(value_words),
                per_vector_card_bits=8 * math.log2(value_words),
                qa_bits_note="answering any question needs the six values with their owners (values_bits) plus "
                             "enough of the names to tell the asked person from the other: about 30 bits")

    exs = draw(EVAL_SEED, 300)
    cards = [e.card for e in exs]
    eng = dict(utf8_bytes=np.mean([len(c.encode()) for c in cards]))
    eng["utf8_bits"] = 8 * eng["utf8_bytes"]
    eng["deflate_each_bits"] = float(np.mean([8 * len(zlib.compress(c.encode(), 9)) for c in cards]))
    allc = "\n".join(cards).encode()
    eng["deflate_all_300_bits_per_card"] = 8 * len(zlib.compress(allc, 9)) / len(cards)
    for key in ("Q", "S"):
        tok = AutoTokenizer.from_pretrained(MODELS[key])
        n = [len(tok(c, add_special_tokens=False).input_ids) for c in cards]
        eng[f"{key}_tokens"] = float(np.mean(n))
        eng[f"{key}_vocab"] = len(tok)
        eng[f"{key}_tokens_x_log2V_bits"] = float(np.mean(n)) * math.log2(len(tok))
        if key == "Q":   # how many different last pieces Qwen gives the names (the name slots sit there)
            last = Counter()
            for name in names:
                last[tok.convert_ids_to_tokens(tok(" " + name, add_special_tokens=False).input_ids)[-1]] += names[name]
            eng["Q_distinct_name_last_pieces"] = len(last)
            eng["Q_name_last_piece_entropy_bits"] = entropy({k: v * 1e9 for k, v in last.items()})
    bits_file = HERE / "runs" / "bits-v15a" / "collect.json"
    if bits_file.exists():
        d = json.loads(bits_file.read_text())
        if d.get("eval_seed") == EVAL_SEED and "qwen_nll_bits" in d:
            eng["qwen_code_length_bits (runs/bits-v15a/collect.json)"] = float(np.mean(d["qwen_nll_bits"]))
    info["english"] = eng
    out = HERE / "runs" / "fsq-info.json"
    out.write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


# ----------------------------------------------------------------------------------------------- table

def run_rows():
    rows = []
    for d in sorted((HERE / "runs").glob("fsq-*")):
        mf, cf = d / "metrics.json", d / "config.json"
        if not (d.is_dir() and mf.exists() and cf.exists()):
            continue
        m, c = json.loads(mf.read_text()), json.loads(cf.read_text())
        if not c.get("fsq"):
            continue
        from hub import parse_levels
        levels = parse_levels(c["fsq"])
        row = dict(run=d.name, fsq=c["fsq"], learn=" ".join(c["learn"]), pairs=" ".join(c["pairs"]),
                   steps=c["steps"], align=c["align_steps"], nominal_bits_card=8 * sum(math.log2(v) for v in levels),
                   bits_vector=effective_bits(levels), bits_card=8 * effective_bits(levels),
                   vocab=math.prod(reachable(v) for v in levels), metrics=m)
        af = d / "answers.json"
        if af.exists():
            ans = json.loads(af.read_text())
            if ans and "words Q" in ans[0]:
                words, kinds, meaning = [], [], []
                for a in ans:
                    labels = card_labels(a["card"])
                    for lab, w in zip(labels, a["words Q"]):
                        words.append(tuple(w)); kinds.append(lab["kind"])
                        meaning.append((lab["kind"], lab["value"], lab["owner_first"]))
                row["word_entropy_Q"] = entropy(Counter(words))
                # how much of "which value, whose" a value word leaves open (plug-in, held-out cards)
                vw_ = [(w, m) for w, m in zip(words, meaning) if m[0] != "name"]
                row["value_ambiguity_Q"] = cond_entropy([w for w, _ in vw_], [m for _, m in vw_])
                row["distinct_Q"] = len(set(words))
                row["distinct_Q_by_kind"] = {k: len({w for w, kk in zip(words, kinds) if kk == k}) for k in KINDS}
        rows.append(row)
    return sorted(rows, key=lambda r: (r["pairs"], r["learn"], r["bits_card"]))


def cmd_table(args):
    rows = run_rows()
    pct = lambda v: f"{100 * v:.1f}" if v is not None else "-"
    for pairs in sorted({r["pairs"] for r in rows}):
        sub = [r for r in rows if r["pairs"] == pairs]
        ev = [p for p in ("Q>S", "S>S", "Q>Q", "S>Q") if f"{p} wrong" in sub[0]["metrics"]]
        print(f"\n### trained on {pairs}\n")
        head = ["run", "levels", "learns", "steps", "bits/vector", "bits/card", "vocab", "distinct words (Q)",
                "H(word) (Q)", "H(value,owner | word)"]
        for p in ev:
            head += [p, "wrong", "mean", "city", "color", "number"]
        print("| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for r in sub:
            m = r["metrics"]
            cells = [r["run"], r["fsq"], r["learn"], f"{r['align']}+{r['steps']}", f"{r['bits_vector']:.2f}",
                     f"{r['bits_card']:.1f}" + ("" if abs(r["bits_card"] - r["nominal_bits_card"]) < 0.05
                                                 else f" (nominal {r['nominal_bits_card']:.0f})"),
                     f"{r['vocab']:,}", str(r.get("distinct_Q", m.get("distinct words written by Q", "-"))),
                     f"{r['word_entropy_Q']:.2f}" if "word_entropy_Q" in r else "-",
                     f"{r['value_ambiguity_Q']:.2f}" if "value_ambiguity_Q" in r else "-"]
            for p in ev:
                cells += [pct(m.get(p)), pct(m.get(f"{p} wrong")), pct(m.get(f"{p} mean")),
                          pct(m.get(f"{p}: city")), pct(m.get(f"{p}: color")), pct(m.get(f"{p}: number"))]
            print("| " + " | ".join(cells) + " |")
        extra = [r for r in sub if "same word from S and Q, same card and position" in r["metrics"]]
        for r in extra:
            m = r["metrics"]
            print(f"\n{r['run']}: same word from S and Q (same card, position) "
                  f"{pct(m['same word from S and Q, same card and position'])}%; code cosine S vs Q same card "
                  f"{m.get('code cosine S vs Q, same card and position', float('nan')):.3f} vs another card "
                  f"{m.get('code cosine S vs Q, another card', float('nan')):.3f}")
    (HERE / "runs" / "fsq-table.json").write_text(json.dumps(rows, indent=1))


# ----------------------------------------------------------------------------------------------- sweep

SWEEP = ["5x8", "3x3", "3x4", "3x5", "3x6", "5x5", "7x11"]   # 5x8 first: if it does not learn, stop


def cmd_sweep(args):
    """Part 1 as one GPU job: hub.py for every codec in SWEEP (Qwen writes, SmolLM2 reads, only the codec
    learns), then reader adaptation (--learn C RS) walking down from the largest code that loses more than 5
    points to the best (at least two, more while the adapted reader still recovers, at most three), then
    `dict --surgery Q>S` on the best mid-size codec (60-160 bits per card). Runs with metrics.json are kept."""
    from hub import parse_levels
    runs = HERE / "runs"

    def train(levels, learn):
        out = runs / (f"fsq-{levels}" + ("-rs" if "RS" in learn else ""))
        mf = out / "metrics.json"
        if not mf.exists():
            cmd = [sys.executable, "-u", "hub.py", "--fsq", levels, "--learn", *learn, "--pairs", "Q>S",
                   "--eval-pairs", "Q>S", "--align-steps", "0", "--recon-frac", "0.25", "--steps", str(args.steps),
                   "--out", str(out.relative_to(HERE))]
            print(time.strftime("%H:%M:%S"), " ".join(cmd[2:]), flush=True)
            with open(f"{out}.log", "w") as f:
                subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
        if not mf.exists():
            print(f"  {out.name}: no metrics.json, see {out.name}.log", flush=True)
            return None
        m = json.loads(mf.read_text())
        print(f"  {out.name}: Q>S {m['Q>S']:.3f}  wrong {m['Q>S wrong']:.3f}  mean {m['Q>S mean']:.3f}", flush=True)
        return m["Q>S"]

    bits = lambda L: 8 * effective_bits(parse_levels(L))
    acc = {}
    for L in SWEEP:
        acc[L] = train(L, ["C"])
        if L == SWEEP[0] and (acc[L] is None or acc[L] < 0.5):
            print(f"sanity check failed: {L} reached {acc[L]}; stopping the sweep", flush=True)
            sys.exit(1)
    done = {L: v for L, v in acc.items() if v is not None}
    best = max(done.values())
    losing = sorted([L for L, v in done.items() if v < best - 0.05], key=lambda L: -bits(L))
    rs = {}
    for L in losing[:3]:
        rs[L] = train(L, ["C", "RS"])
        if len(rs) >= 2 and (rs[L] is None or rs[L] < best - 0.05):
            break
    mid = [L for L in done if 60 <= bits(L) <= 160]
    if mid:
        pick = max(mid, key=lambda L: (round(done[L], 2), -bits(L)))
        print(time.strftime("%H:%M:%S"), f"dictionary + word surgery on runs/fsq-{pick}", flush=True)
        with open(runs / f"fsq-{pick}.dict.log", "w") as f:
            subprocess.run([sys.executable, "-u", "vektor_words.py", "dict", f"runs/fsq-{pick}", "--surgery", "Q>S"],
                           cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    print(time.strftime("%H:%M:%S"), "sweep done", flush=True)


# ----------------------------------------------------------------------------------------------- warm start

BITS = HERE / "runs" / "bits-v15a"     # the bits agent's Qwen hub codes for v15a: 3,000 fit cards (seed 123), 300 held-out


def v15a_maps_cpu():
    """v15a's Qwen writer and SmolLM2 reader as hub modules on the CPU (as hub.load_v15a)."""
    import torch
    from hub import Reader, Writer
    st = torch.load(HERE / "runs" / "v15a-last-pieces" / "translator.pt", map_location="cpu")["state"]
    w, r = Writer(896), Reader(960, 1.0)
    w.inp[1].load_state_dict({"weight": st["inp.1.weight"], "bias": st["inp.1.bias"]})
    r.gamma.data.copy_(st["out.0.weight"]); r.beta.data.copy_(st["out.0.bias"])
    r.lin.load_state_dict({"weight": st["out.1.weight"], "bias": st["out.1.bias"]})
    return w.requires_grad_(False), r.requires_grad_(False)


def cmd_ae(args):
    """CPU, no model: warm up hub.Codec as an autoencoder of Qwen's frozen hub codes (v15a), scored where it
    matters, on SmolLM2's side: loss = 1 - cos(R_S(codec(z)), R_S(z)). Writes runs/fsq-ae-L/hub.pt for
    hub.py --init-hub (v15a's maps, the warm codec). Also the best continuous rank-d map (PCA of z) for reference."""
    import torch
    import torch.nn.functional as F
    from hub import Codec, Reader, Writer, parse_levels
    z = np.load(BITS / "z.npz")
    zf = torch.tensor(z["fit"]).reshape(-1, 512).float()
    ze = torch.tensor(z["eval"]).reshape(-1, 512).float()
    wq, rs = v15a_maps_cpu()
    with torch.no_grad():
        tf, te = F.normalize(rs(zf), dim=-1), F.normalize(rs(ze), dim=-1)
    m = tf.mean(0)        # the mean message: every message is mostly this; the card is in the rest
    ccos = lambda a, b: F.cosine_similarity(F.normalize(a, dim=-1) - m, b - m, dim=-1).mean()
    mu = zf.mean(0)
    evals, vecs = torch.linalg.eigh(torch.cov((zf - mu).T))
    summary = {}
    for spec in args.levels:
        levels = parse_levels(spec)
        dd = len(levels)
        top = vecs[:, -dd:]
        with torch.no_grad():
            pz = rs((ze - mu) @ top @ top.T + mu)
            pca_cos, pca_ccos = (F.normalize(pz, dim=-1) * te).sum(-1).mean().item(), ccos(pz, te).item()
        torch.manual_seed(0)
        codec = Codec(levels)
        opt = torch.optim.Adam(codec.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t / args.steps)))
        for step in range(args.steps):
            idx = torch.randint(len(zf), (args.batch,))
            loss = 1 - ccos(rs(codec(zf[idx])), tf[idx])     # centered cosine: the card-specific part
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            ze_hat = rs(codec(ze))
            cos_e, ccos_e = (F.normalize(ze_hat, dim=-1) * te).sum(-1).mean().item(), ccos(ze_hat, te).item()
            words = codec.words(ze)
        out = HERE / "runs" / f"fsq-ae-{spec}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"writers": {"Q": wq.state_dict(), "S": Writer(960).state_dict()},
                    "readers": {"S": rs.state_dict(), "Q": Reader(896, 1.0).state_dict()},
                    "codec": codec.state_dict(), "args": {"fsq": spec, "ae_steps": args.steps, "depth": 0.67}},
                   out / "hub.pt")
        summary[spec] = dict(bits_card=8 * effective_bits(levels), ae_centered_cos_eval=ccos_e,
                             pca_rank_d_centered_cos_eval=pca_ccos, ae_cos_eval=cos_e, pca_rank_d_cos_eval=pca_cos,
                             distinct_words_eval=len({tuple(w) for w in words.tolist()}), final_train_loss=loss.item())
        (out / "ae.json").write_text(json.dumps(summary[spec], indent=1))
        print(spec, json.dumps(summary[spec]), flush=True)


def cmd_aeeval(args):
    """GPU, SmolLM2 only: answer the 300 held-out questions from Qwen's saved codes (BITS/z.npz) passed
    through each warm codec (no task training), with both controls; hub-style metrics.json and answers.json."""
    import torch
    from hub import Codec, Party, Reader, device, parse_levels
    from run import is_correct
    from cards import CHANCE
    exs = draw(EVAL_SEED, 300)
    held = json.loads((BITS / "collect.json").read_text())["eval"]
    assert [e["card"] for e in held] == [e.card for e in exs], "z.npz is not the 300 held-out cards"
    z = torch.tensor(np.load(BITS / "z.npz")["eval"], device=device).float()
    party = Party("S", 0.67, torch.bfloat16)
    for spec in ["none"] + args.levels:
        run = HERE / "runs" / (f"fsq-ae-{spec}" if spec != "none" else "fsq-ae-continuous")
        saved = torch.load(HERE / "runs" / f"fsq-ae-{args.levels[0]}" / "hub.pt" if spec == "none" else run / "hub.pt",
                           map_location=device)
        reader = Reader(party.dim, party.embed_norm).to(device)
        reader.load_state_dict(saved["readers"]["S"]); reader.eval()
        codec = None
        if spec != "none":
            codec = Codec(parse_levels(spec)).to(device)
            codec.load_state_dict(saved["codec"]); codec.eval()
        with torch.no_grad():
            msgs = reader(codec(z) if codec is not None else z)
            words = codec.words(z).tolist() if codec is not None else None
        avg = msgs.mean(0)
        rows = []
        for i, ex in enumerate(exs):
            row = dict(card=ex.card, question=ex.question, answer=ex.answer, kind=ex.kind)
            row["Q>S"] = party.answer_from_message(msgs[i], ex.question)
            row["Q>S wrong"] = party.answer_from_message(msgs[(i + 1) % len(exs)], ex.question)
            row["Q>S mean"] = party.answer_from_message(avg, ex.question)
            if words is not None:
                row["words Q"] = words[i]
            rows.append(row)
        m = {c: sum(is_correct(r[c], r["answer"], r["question"]) for r in rows) / len(rows) for c in ("Q>S", "Q>S wrong", "Q>S mean")}
        for kind in CHANCE:
            sub = [r for r in rows if r["kind"] == kind]
            m[f"Q>S: {kind}"] = sum(is_correct(r["Q>S"], r["answer"], r["question"]) for r in sub) / len(sub)
        if words is not None:
            m["distinct words written by Q"] = len({tuple(w) for r in rows for w in r["words Q"]})
            m["bits per vector"] = effective_bits(parse_levels(spec))
        run.mkdir(parents=True, exist_ok=True)
        (run / "metrics.json").write_text(json.dumps(m, indent=1))
        (run / "answers.json").write_text(json.dumps(rows, indent=1))
        (run / "config.json").write_text(json.dumps(dict(fsq=spec if spec != "none" else None, learn=["AE"],
                                                         pairs=["Q>S"], steps=0, align_steps=0, init_hub=None)))
        print(spec, json.dumps(m), flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()


# ----------------------------------------------------------------------------------------------- VQ lexicon

def vq_book():
    v = np.load(BITS / "quant" / "vq-4096.npz")
    assert str(v["family"]) == "pq" and not bool(v["rotated"]) and (v["perm"] == np.arange(512)).all()
    return v["books"][0]                                     # [4096, 512]


def vq_words(z, book):
    """Index of the nearest codeword for every vector of z [..., 512]."""
    import torch
    zt, bt = torch.tensor(z).reshape(-1, 512).float(), torch.tensor(book).float()
    d2 = (zt.pow(2).sum(1, keepdim=True) - 2 * zt @ bt.T + bt.pow(2).sum(1)[None])
    return d2.argmin(1).reshape(z.shape[:-1]).numpy()


def pieces_for(cards, key):
    from transformers import AutoTokenizer
    from cards import message_tokens
    from hub import MODELS
    tok = AutoTokenizer.from_pretrained(MODELS[key])
    out = []
    for c in cards:
        ids = tok(PREFIX + c, add_special_tokens=False).input_ids
        out.append([tok.convert_ids_to_tokens(ids[i]) for i in message_tokens(tok, c, "last-pieces")])
    return out


def cmd_vqdict(args):
    """CPU: the bits agent's 4,096-word VQ codebook (k-means on Qwen's v15a hub codes, 96.3% at 96 bits per
    card) as a lexicon: each message vector is one word, the index of its nearest codeword. Dictionary from the
    300 held-out cards, with the 3,000 fit cards as the extra cards (the codebook was fit on them)."""
    z = np.load(BITS / "z.npz")
    book = vq_book()
    held = json.loads((BITS / "collect.json").read_text())
    eval_cards = [e["card"] for e in held["eval"]]
    fit_cards = [e.card for e in draw(123, 3000)]
    assert len(fit_cards) == z["fit"].shape[0]
    W = {"Q": np.concatenate([vq_words(z["eval"], book), vq_words(z["fit"], book)])[..., None]}
    P = {"Q": pieces_for(eval_cards + fit_cards, "Q")}
    out = HERE / "runs" / "fsq-vq4096"
    out.mkdir(exist_ok=True)
    report = dict(run=str(out), fsq="VQ 4096 (bits agent)", levels=[4096], vocab=4096, bits_per_vector=12.0,
                  n_eval_cards=len(eval_cards), n_extra_cards=len(fit_cards))
    analyze_words(report, ["Q"], eval_cards, fit_cards, W, P, 1)
    (out / "dictionary.json").write_text(json.dumps(report, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o)))
    print_report(report, ["Q"])


def cmd_fsqdict(args):
    """CPU: the dictionary of a trained FSQ codec. Qwen's writer is v15a's and frozen, so its words for the 300
    held-out and the 3,000 fit cards are the codec applied to the bits agent's saved codes (BITS/z.npz)."""
    import torch
    from hub import Codec, parse_levels
    run = HERE / args.run
    saved = torch.load(run / "hub.pt", map_location="cpu")
    spec = saved["args"]["fsq"]
    levels = parse_levels(spec)
    codec = Codec(levels)
    codec.load_state_dict(saved["codec"]); codec.eval()
    z = np.load(BITS / "z.npz")
    with torch.no_grad():
        we, wf = (codec.words(torch.tensor(z[k]).float()).numpy() for k in ("eval", "fit"))
    eval_cards = [e["card"] for e in json.loads((BITS / "collect.json").read_text())["eval"]]
    fit_cards = [e.card for e in draw(123, 3000)]
    agree = None
    af = run / "answers.json"
    if af.exists():
        ans = json.loads(af.read_text())
        if ans and "words Q" in ans[0]:
            assert [a["card"] for a in ans] == eval_cards
            agree = float((np.array([a["words Q"] for a in ans]) == we).all(-1).mean())
    report = dict(run=str(run), fsq=spec, levels=levels, vocab=math.prod(reachable(v) for v in levels),
                  bits_per_vector=effective_bits(levels), n_eval_cards=300, n_extra_cards=3000,
                  words_same_as_hub_evaluate=agree)
    print(f"words from z.npz equal hub.evaluate's saved words for {agree if agree is None else f'{100 * agree:.1f}%'} of held-out vectors")
    analyze_words(report, ["Q"], eval_cards, fit_cards, {"Q": np.concatenate([we, wf])},
                  {"Q": pieces_for(eval_cards + fit_cards, "Q")}, len(levels))
    (run / "dictionary.json").write_text(json.dumps(report, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o)))
    print_report(report, ["Q"])


def cmd_vqshare(args):
    """GPU: one alphabet for three speakers. The VQ codebook fitted on Qwen's codes; every writer's codes
    (t1-round-table: SmolLM2's and LFM2's writers fitted to Qwen's codes) snapped to their nearest codeword.
    Same word as Qwen for the same card and position, and each pair answered with continuous codes, with
    codewords, and with another card's codewords."""
    import torch
    from hub import Party, Reader, Writer, device
    from run import is_correct
    hp = HERE / args.hub / "hub.pt"
    if not hp.exists():
        raise SystemExit(f"{hp} does not exist yet")
    saved = torch.load(hp, map_location=device)
    keys = sorted(saved["writers"])
    parties = {k: Party(k, saved["args"].get("depth", 0.67), torch.bfloat16) for k in keys}
    writers, readers = {}, {}
    for k in keys:
        writers[k] = Writer(parties[k].dim).to(device); writers[k].load_state_dict(saved["writers"][k]); writers[k].eval()
        if k in saved["readers"]:
            readers[k] = Reader(parties[k].dim, parties[k].embed_norm).to(device)
            readers[k].load_state_dict(saved["readers"][k]); readers[k].eval()
    exs = draw(EVAL_SEED, 300)
    book = torch.tensor(vq_book(), device=device).float()
    codes, words = {}, {}
    with torch.no_grad():
        for k in keys:
            zs = [writers[k](parties[k].read_cards([e.card for e in exs[i:i + 16]])[0]) for i in range(0, 300, 16)]
            codes[k] = torch.cat(zs)
            flat = codes[k].reshape(-1, 512)
            words[k] = torch.cdist(flat, book).argmin(1).reshape(300, 8)
    zq = np.load(BITS / "z.npz")["eval"]
    res = dict(hub=args.hub, writers=keys, readers=sorted(readers),
               qwen_codes_match_bits_z=float(torch.nn.functional.cosine_similarity(
                   codes["Q"].reshape(-1, 512), torch.tensor(zq, device=device).reshape(-1, 512).float()).mean()))
    labels = [card_labels(e.card) for e in exs]
    for k in keys:
        if k == "Q":
            continue
        same = (words[k] == words["Q"]).float()
        cq, ck = Counter(words["Q"].flatten().tolist()), Counter(words[k].flatten().tolist())
        res[f"same word {k} and Q"] = same.mean().item()
        res[f"same word {k} and Q, chance"] = sum(cq[w] * ck[w] for w in cq) / 2400 ** 2
        for kind in KINDS:
            mask = torch.tensor([[lab["kind"] == kind for lab in labs] for labs in labels], device=device)
            res[f"same word {k} and Q: {kind}"] = same[mask].mean().item()
        res[f"code cosine {k} vs Q"] = torch.nn.functional.cosine_similarity(codes[k], codes["Q"], dim=-1).mean().item()
    pairs = [pr for pr in args.pairs if pr[0] in codes and pr[-1] in readers]
    rows = [dict(question=e.question, answer=e.answer, kind=e.kind) for e in exs]
    for pr in pairs:
        w, r = pr.split(">")
        snapped = book[words[w]]
        for cond, z in (("continuous", codes[w]), ("codeword", snapped)):
            with torch.no_grad():
                msgs = readers[r](z)
            for i, e in enumerate(exs):
                rows[i][f"{pr} {cond}"] = parties[r].answer_from_message(msgs[i], e.question)
                if cond == "codeword":
                    rows[i][f"{pr} codeword wrong"] = parties[r].answer_from_message(msgs[(i + 1) % 300], e.question)
        for cond in ("continuous", "codeword", "codeword wrong"):
            res[f"{pr} {cond}"] = sum(is_correct(x[f"{pr} {cond}"], x["answer"], x["question"]) for x in rows) / 300
        print(pr, {c: round(res[f"{pr} {c}"], 3) for c in ("continuous", "codeword", "codeword wrong")}, flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()
    out = HERE / "runs" / "fsq-vqshare"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    (out / "answers.json").write_text(json.dumps(rows, indent=1))
    np.savez(out / "words.npz", **{k: words[k].cpu().numpy() for k in keys})
    print(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- dict

def load_hub(run, keys, also=()):
    """The writers for `keys` and the codec from RUN/hub.pt; models for `keys` and `also` (readers' models)."""
    import torch
    from hub import Codec, Party, Writer, device, parse_levels
    saved = torch.load(Path(run) / "hub.pt", map_location=device)
    a = saved["args"]
    if saved.get("codec") is None:
        raise SystemExit(f"{run} has no codec (not an --fsq run)")
    parties = {k: Party(k, a["depth"], torch.bfloat16) for k in dict.fromkeys(list(keys) + list(also))}
    writers = {}
    for k in keys:
        w = Writer(parties[k].dim).to(device)
        w.load_state_dict(saved["writers"][k]); w.eval()
        writers[k] = w
    codec = Codec(parse_levels(a["fsq"])).to(device)
    codec.load_state_dict(saved["codec"]); codec.eval()
    return parties, writers, codec, a


def words_from_answers(run, keys):
    """The words hub.evaluate wrote with hub.Codec.words for the 300 held-out cards (answers.json), and each
    model's own piece at every message position (tokenizer only, as Party.read_cards picks them)."""
    from transformers import AutoTokenizer
    from cards import message_tokens
    from hub import MODELS
    ans = json.loads((Path(run) / "answers.json").read_text())
    W, P = {}, {}
    for k in keys:
        tok = AutoTokenizer.from_pretrained(MODELS[k])
        W[k] = np.array([a[f"words {k}"] for a in ans])
        P[k] = []
        for a in ans:
            ids = tok(PREFIX + a["card"], add_special_tokens=False).input_ids
            P[k].append([tok.convert_ids_to_tokens(ids[i]) for i in message_tokens(tok, a["card"], "last-pieces")])
    return [a["card"] for a in ans], W, P


def collect_words(parties, writers, codec, cards, batch=16):
    """Words [n, 8, d] (and Qwen's/SmolLM2's piece at each position) per writer, batched as hub.evaluate."""
    import torch
    out, pieces = {k: [] for k in writers}, {k: [] for k in writers}
    with torch.no_grad():
        for i in range(0, len(cards), batch):
            for k in writers:
                h, ids = parties[k].read_cards(cards[i:i + batch])
                out[k].append(codec.words(writers[k](h)).cpu())
                pieces[k].append(ids.cpu())
    import torch as _t
    return ({k: _t.cat(v).numpy() for k, v in out.items()},
            {k: [[parties[k].tok.convert_ids_to_tokens(int(t)) for t in row] for row in _t.cat(v).tolist()]
             for k, v in pieces.items()})


def flatten(cards, words, pieces):
    """One record per message position."""
    recs = []
    for i, card in enumerate(cards):
        for lab, w, pc in zip(card_labels(card), words[i], pieces[i]):
            r = dict(lab, card=i, word=tuple(int(v) for v in w), piece=pc)
            if r["kind"] == "number":
                r["tens"], r["ones"] = r["value"][0], r["value"][1]
            recs.append(r)
    return recs


def lookup_decoder(train, key, by=lambda r: r["word"]):
    """word -> the most frequent `key` among training records with that word."""
    table = defaultdict(Counter)
    for r in train:
        table[by(r)][r[key]] += 1
    return {w: c.most_common(1)[0][0] for w, c in table.items()}


def linear_probe(train, test, key, d):
    """Least-squares one-vs-rest probe on the d integers (plus one-hot of each integer), held-out accuracy."""
    def feats(rs):
        x = np.array([r["word"] for r in rs], dtype=float)
        return np.concatenate([x, np.ones((len(rs), 1))], 1)
    classes = sorted({r[key] for r in train})
    if len(classes) < 2:
        return None
    y = np.array([[r[key] == c for c in classes] for r in train], dtype=float)
    xt = feats(train)
    sol = np.linalg.lstsq(xt.T @ xt + 1e-3 * np.eye(xt.shape[1]), xt.T @ y, rcond=None)[0]
    pred = (feats(test) @ sol).argmax(1)
    return float(np.mean([classes[p] == r[key] for p, r in zip(pred, test)]))


def decoding(train, test, d):
    """Read the value (names: Qwen's last piece), the owner and the kind back from the word alone, with a
    lookup dictionary (word -> commonest label in `train`) or a linear probe on the d integers."""
    dec = {}
    for kind in KINDS:
        tr = [r for r in train if r["kind"] == kind]
        te = [r for r in test if r["kind"] == kind]
        key = "value" if kind != "name" else "piece"
        look = lookup_decoder(tr, key)
        dec[kind] = dict(value_from_word=float(np.mean([look.get(r["word"]) == r[key] for r in te])),
                         unseen_words=float(np.mean([r["word"] not in look for r in te])))
        for factor in ("owner_first", "owner_alpha"):
            look_o = lookup_decoder(tr, factor)
            dec[kind][f"{factor}_from_word_lookup"] = float(np.mean([look_o.get(r["word"], -1) == r[factor] for r in te]))
            dec[kind][f"{factor}_from_word_linear"] = linear_probe(tr, te, factor, d)
    dec["kind_from_word_linear"] = linear_probe(train, test, "kind", d)
    return dec


def two_folds(recs):
    a, b = [r for r in recs if r["card"] % 2 == 0], [r for r in recs if r["card"] % 2 == 1]
    return [(a, b), (b, a)]


def average(dicts):
    """Mean of matching numeric leaves of several nested dicts."""
    first = dicts[0]
    if isinstance(first, dict):
        return {k: average([x[k] for x in dicts]) for k in first}
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return float(np.mean(dicts))
    return first


def consistency(recs, kind, rng):
    """How one value maps to words: H(word | value), share of the value's commonest word, H(value | word), and
    whether the word also depends on the owner or the slot (conditional entropies against a shuffled baseline)."""
    sub = [r for r in recs if r["kind"] == kind]
    if not sub:
        return {}
    vals, words = [r["value"] if kind != "name" else r["piece"] for r in sub], [r["word"] for r in sub]
    by_val = defaultdict(Counter)
    for v, w in zip(vals, words):
        by_val[v][w] += 1
    res = dict(n=len(sub), distinct_values=len(by_val), distinct_words=len(set(words)),
               H_word=entropy(Counter(words)), H_word_given_value=cond_entropy(vals, words),
               modal_share=sum(c.most_common(1)[0][1] for c in by_val.values()) / len(sub),
               words_per_value=float(np.mean([len(c) for c in by_val.values()])),
               H_value=entropy(Counter(vals)), H_value_given_word=cond_entropy(words, vals))
    for factor in ("owner_first", "owner_alpha", "slot"):
        labels = [r[factor] for r in sub]
        joint = [(v, f) for v, f in zip(vals, labels)]
        real = res["H_word_given_value"] - cond_entropy(joint, words)
        base = []
        for _ in range(20):
            sh = shuffled_within(vals, labels, rng)
            base.append(res["H_word_given_value"] - cond_entropy(list(zip(vals, sh)), words))
        res[f"I_word_{factor}_given_value"] = real
        res[f"I_word_{factor}_given_value_shuffled"] = float(np.mean(base))
    # The slot beyond the owner: the first sentence always belongs to the first-mentioned person, so slot and
    # owner are correlated within a value. Condition on both and shuffle the slot within (value, owner).
    vo = [(v, r["owner_first"]) for v, r in zip(vals, sub)]
    h_vo = cond_entropy(vo, words)
    slots = [r["slot"] for r in sub]
    res["H_word_given_value_owner_first"] = h_vo
    res["modal_share_given_value_owner_first"] = sum(
        c.most_common(1)[0][1] for c in _groups(vo, words).values()) / len(sub)
    res["I_word_slot_given_value_owner_first"] = h_vo - cond_entropy([(a, b, s) for (a, b), s in zip(vo, slots)], words)
    res["I_word_slot_given_value_owner_first_shuffled"] = float(np.mean([
        h_vo - cond_entropy([(a, b, s) for (a, b), s in zip(vo, shuffled_within(vo, slots, rng))], words)
        for _ in range(20)]))
    # does a value's commonest word change with its owner? (values seen at least twice for each owner)
    for factor in ("owner_first", "owner_alpha"):
        per = defaultdict(lambda: defaultdict(Counter))
        for v, w, r in zip(vals, words, sub):
            per[v][r[factor]][w] += 1
        both = [v for v in per if all(sum(per[v][o].values()) >= 2 for o in (0, 1))]
        res[f"values_whose_modal_word_differs_by_{factor}"] = (
            sum(per[v][0].most_common(1)[0][0] != per[v][1].most_common(1)[0][0] for v in both), len(both))
    return res


def per_dimension(recs, d):
    """For each integer of the word: its entropy and the bits it shares with the kind, the value (within kind),
    the owner (two ways), the slot, and for numbers the tens and ones digits."""
    table = []
    for j in range(d):
        x = [r["word"][j] for r in recs]
        row = dict(dim=j, levels_used=dict(sorted(Counter(x).items())), H=entropy(Counter(x)),
                   I_kind=mutual_info([r["kind"] for r in recs], x),
                   I_owner_first=mutual_info([r["owner_first"] for r in recs], x),
                   I_owner_alpha=mutual_info([r["owner_alpha"] for r in recs], x),
                   I_slot=mutual_info([r["slot"] for r in recs], x))
        # value within kind: sum over kinds of p(kind) * I(x; value | kind); names by their last piece
        tot = 0.0
        for k in KINDS:
            sub = [r for r in recs if r["kind"] == k]
            if sub:
                tot += len(sub) / len(recs) * mutual_info([r["value"] if k != "name" else r["piece"] for r in sub],
                                                          [r["word"][j] for r in sub])
        row["I_value_within_kind"] = tot
        nums = [r for r in recs if r["kind"] == "number"]
        for dig in ("tens", "ones"):
            row[f"I_{dig}_digit (numbers)"] = mutual_info([r[dig] for r in nums], [r["word"][j] for r in nums])
        for k in KINDS:   # how this integer is used by each kind (mean level)
            row[f"mean_{k}"] = float(np.mean([r["word"][j] for r in recs if r["kind"] == k]))
        table.append(row)
    return table


def dictionary(recs, kind, values, factor="owner_first"):
    rows = []
    for v in values:
        sub = [r for r in recs if r["kind"] == kind and r["value"] == v]
        if not sub:
            continue
        c = Counter(r["word"] for r in sub)
        w, k = c.most_common(1)[0]
        own = {}
        for o in (0, 1):
            co = Counter(r["word"] for r in sub if r[factor] == o)
            own[o] = (co.most_common(1)[0][0], co.most_common(1)[0][1] / sum(co.values()), sum(co.values())) if co else None
        rows.append(dict(value=v, n=len(sub), word=w, share=k / len(sub), distinct=len(c), by_owner=own))
    return rows


def analyze_words(report, keys, eval_cards, extra_cards, W, P, d):
    """Everything part 2 measures, per writer, into report[writer]."""
    rng = random.Random(0)
    n_eval = len(eval_cards)
    for k in keys:
        recs = flatten(eval_cards + extra_cards, W[k], P[k])
        ev, ex = recs[:8 * n_eval], recs[8 * n_eval:]
        rep = dict(distinct_words_eval=len({r["word"] for r in ev}), distinct_words_all=len({r["word"] for r in recs}),
                   word_entropy_eval=entropy(Counter(r["word"] for r in ev)),
                   word_entropy_all=entropy(Counter(r["word"] for r in recs)))
        rep["by_kind_eval"] = {kind: consistency(ev, kind, rng) for kind in KINDS}
        if ex:
            rep["by_kind_all"] = {kind: consistency(recs, kind, rng) for kind in KINDS}
            # decoding with a dictionary built on the extra cards, tested on the 300 held-out cards
            rep["decoding"] = decoding(ex, ev, d)
        else:   # two folds of the held-out cards (odd/even), each decoded with the other's dictionary
            rep["decoding"] = average([decoding(tr, te, d) for tr, te in two_folds(ev)])
        rep["per_dimension"] = per_dimension(recs if ex else ev, d)
        cities, colors = CITIES, COLORS
        numbers = ["10", "17", "23", "31", "42", "49", "56", "64", "77", "88", "95"]
        pool = recs if ex else ev
        rep["dictionary"] = {"city": dictionary(pool, "city", cities), "color": dictionary(pool, "color", colors),
                             "number": dictionary(pool, "number", [str(n) for n in range(10, 100)]),
                             "number_sample": dictionary(pool, "number", numbers)}
        names_c = Counter(r["piece"] for r in pool if r["kind"] == "name")
        rep["dictionary"]["name_piece"] = [
            dict(value=p, n=c, word=Counter(r["word"] for r in pool if r["kind"] == "name" and r["piece"] == p).most_common(1)[0][0],
                 share=Counter(r["word"] for r in pool if r["kind"] == "name" and r["piece"] == p).most_common(1)[0][1] / c)
            for p, c in names_c.most_common(12)]
        report[k] = rep
    return report


def cmd_dict(args):
    import torch
    keys = args.writers
    run = Path(args.run)
    edits = [e.split(">") for e in args.surgery]          # e.g. Q>S: Qwen's words, read by SmolLM2
    eval_exs = draw(EVAL_SEED, 300)
    eval_cards = [e.card for e in eval_exs]
    if args.from_answers:   # CPU: the words hub.evaluate saved (hub.Codec.words), no model
        if edits:
            raise SystemExit("--surgery runs the reader model: leave out --from-answers")
        from hub import Codec, parse_levels
        saved = torch.load(run / "hub.pt", map_location="cpu")
        a = saved["args"]
        codec = Codec(parse_levels(a["fsq"]))
        codec.load_state_dict(saved["codec"])
        cards, W, P = words_from_answers(run, keys)
        assert cards == eval_cards, "answers.json does not hold the 300 held-out cards in order"
        extra_cards = []
    else:
        parties, writers, codec, a = load_hub(run, keys, also=[r for _, r in edits])
        extra_cards = [e.card for e in draw(EXTRA_SEED, args.extra)] if args.extra else []
        W, P = collect_words(parties, writers, codec, eval_cards + extra_cards)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    levels = [int(v) for v in codec.fsq.span.mul(2).add(1).round().tolist()]
    d = len(levels)
    report = dict(run=str(run), fsq=a["fsq"], levels=levels, vocab=math.prod(reachable(v) for v in levels),
                  bits_per_vector=effective_bits(levels), n_eval_cards=len(eval_cards), n_extra_cards=len(extra_cards))
    # check against the words hub.evaluate saved for the same 300 cards
    af = run / "answers.json"
    if af.exists():
        ans = json.loads(af.read_text())
        for k in keys:
            if f"words {k}" in ans[0]:
                saved = np.array([x[f"words {k}"] for x in ans])
                report[f"match_with_answers_json_{k}"] = float((saved == W[k][:300]).all(-1).mean())
    n_eval = len(eval_cards)
    analyze_words(report, keys, eval_cards, extra_cards, W, P, d)
    if len(keys) == 2:
        report["shared"] = shared_alphabet(eval_cards, extra_cards, W, P, d, levels)
    dump = lambda: (run / "dictionary.json").write_text(
        json.dumps(report, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o)))
    dump()
    np.savez(run / "words.npz", **{f"words_{k}": W[k] for k in keys}, n_eval=n_eval)
    for w, r in edits:
        print(f"word surgery: {w}'s words read by {r}", flush=True)
        recs = flatten(eval_cards + extra_cards, W[w], P[w])
        report[f"surgery {w}>{r}"] = surgery(run, parties, codec, r, w, eval_exs, recs[:8 * n_eval], recs[8 * n_eval:],
                                             W[w][:n_eval])
    dump()
    print_report(report, keys)


def asked_slots(card, question, kind):
    """The message slot holding the asked value and the slot holding the other person's value of that kind."""
    labels = card_labels(card)
    names = [lab["value"] for lab in labels[:2]]
    who = [n for n in names if re.search(r"\b" + n + r"\b", question)]
    assert len(who) == 1, (card, question)
    alpha = names.index(who[0])
    mine = [lab["slot"] for lab in labels[2:] if lab["kind"] == kind and lab["owner_alpha"] == alpha]
    other = [lab["slot"] for lab in labels[2:] if lab["kind"] == kind and lab["owner_alpha"] != alpha]
    return mine[0], other[0]


def surgery(run, parties, codec, reader_key, writer_key, eval_exs, recs_eval, recs_extra, W_eval, seed=0):
    """What the words mean to the reader: rewrite messages from the dictionary (built on the extra cards only)
    and ask the reader model again.

    written              the words as the writer wrote them (should match metrics.json)
    dict values          every value word replaced by its dictionary word for (value, owner)
    dict card            ... and every name word by the dictionary word for (Qwen's last piece, owner)
    dict values, no owner   value words from a dictionary that ignores the owner (commonest word of the value)
    dict owners swapped  value words from the dictionary with the owner flipped: scored as the other person's value
    asked value swapped  only the asked value's word replaced by the dictionary word of another value of its kind
                         (same owner): how often the reader answers that new value"""
    import torch
    from hub import Reader, device
    from run import is_correct
    saved = torch.load(Path(run) / "hub.pt", map_location=device)
    party = parties[reader_key]
    reader = Reader(party.dim, party.embed_norm).to(device)
    reader.load_state_dict(saved["readers"][reader_key]); reader.eval()
    rng = random.Random(seed)
    vkey = lambda r: r["value"] if r["kind"] != "name" else r["piece"]
    d_vo = lookup_decoder(recs_extra, "word", by=lambda r: (r["kind"], vkey(r), r["owner_first"]))
    d_v = lookup_decoder(recs_extra, "word", by=lambda r: (r["kind"], vkey(r)))
    word = lambda r, owner: d_vo.get((r["kind"], vkey(r), owner), d_v.get((r["kind"], vkey(r)), r["word"]))
    values = {k: sorted({vkey(r) for r in recs_extra if r["kind"] == k}) for k in KINDS}
    n = len(eval_exs)
    base = np.array(W_eval[:n])
    conds, targets = {}, {}
    conds["written"] = base.copy()
    for name in ("dict values", "dict card", "dict values, no owner", "dict owners swapped", "asked value swapped"):
        conds[name] = base.copy()
    for i, ex in enumerate(eval_exs):
        recs = recs_eval[8 * i: 8 * i + 8]
        mine, other = asked_slots(ex.card, ex.question, ex.kind)
        targets[i] = dict(other=recs[other]["value"])
        for s, r in enumerate(recs):
            if r["kind"] != "name":
                conds["dict values"][i, s] = word(r, r["owner_first"])
                conds["dict card"][i, s] = word(r, r["owner_first"])
                conds["dict values, no owner"][i, s] = d_v.get((r["kind"], vkey(r)), r["word"])
                conds["dict owners swapped"][i, s] = word(r, 1 - r["owner_first"])
            else:
                conds["dict card"][i, s] = word(r, r["owner_first"])
        r = recs[mine]
        new = rng.choice([v for v in values[r["kind"]] if v != r["value"]])
        conds["asked value swapped"][i, mine] = d_vo.get((r["kind"], new, r["owner_first"]), d_v.get((r["kind"], new)))
        targets[i]["new"] = new
    out, rows = {}, [dict(question=ex.question, answer=ex.answer, kind=ex.kind, **targets[i]) for i, ex in enumerate(eval_exs)]
    span = codec.fsq.span
    with torch.no_grad():
        for name, words in conds.items():
            msgs = reader(codec.up(torch.tensor(words, device=device).float() / span))
            for i, ex in enumerate(eval_exs):
                rows[i][name] = party.answer_from_message(msgs[i], ex.question)
            ok = lambda key, sub: float(np.mean([is_correct(rows[i][name], rows[i][key], rows[i]["question"]) for i in sub]))
            everyone = range(n)
            differ = [i for i in everyone if rows[i]["answer"] != rows[i]["other"]]
            out[name] = dict(answer=ok("answer", everyone), other_person=ok("other", differ),
                             answer_where_values_differ=ok("answer", differ), n_differ=len(differ))
            if name == "asked value swapped":
                out[name]["new_value"] = ok("new", everyone)
            for k in ("city", "color", "number"):
                out[name][f"answer_{k}"] = ok("answer", [i for i in everyone if rows[i]["kind"] == k])
            print(f"  {name:24s} " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                               for k, v in out[name].items()), flush=True)
            if device.type == "mps":
                torch.mps.empty_cache()
    (Path(run) / f"surgery_{writer_key}{reader_key}.json").write_text(json.dumps(dict(summary=out, rows=rows), indent=1))
    return out


def shared_alphabet(eval_cards, extra_cards, W, P, d, levels):
    """SmolLM2 and Qwen writing through one codec: same word for the same card and position, per kind and per
    integer, against chance (the two writers' word distributions, independent); and S's words read with
    Qwen's dictionary (lookup built on Qwen's words for the extra cards)."""
    n = len(eval_cards)
    rq = flatten(eval_cards + extra_cards, W["Q"], P["Q"])
    rs = flatten(eval_cards + extra_cards, W["S"], P["S"])
    evq, evs = rq[:8 * n], rs[:8 * n]
    res = dict(same_word=float(np.mean([a["word"] == b["word"] for a, b in zip(evq, evs)])))
    cq, cs = Counter(r["word"] for r in evq), Counter(r["word"] for r in evs)
    res["same_word_chance"] = sum(cq[w] * cs[w] for w in cq) / (len(evq) * len(evs))
    for kind in KINDS:
        pairs = [(a, b) for a, b in zip(evq, evs) if a["kind"] == kind]
        res[f"same_word_{kind}"] = float(np.mean([a["word"] == b["word"] for a, b in pairs]))
        cq_k, cs_k = Counter(a["word"] for a, _ in pairs), Counter(b["word"] for _, b in pairs)
        res[f"same_word_{kind}_chance"] = sum(cq_k[w] * cs_k[w] for w in cq_k) / len(pairs) ** 2
    res["same_integer_per_dim"] = [float(np.mean([a["word"][j] == b["word"][j] for a, b in zip(evq, evs)])) for j in range(d)]
    res["same_integer_per_dim_chance"] = []
    for j in range(d):
        a_, b_ = Counter(r["word"][j] for r in evq), Counter(r["word"][j] for r in evs)
        res["same_integer_per_dim_chance"].append(sum(a_[v] * b_[v] for v in a_) / len(evq) ** 2)
    res["mean_abs_integer_difference"] = float(np.mean([abs(a - b) for x, y in zip(evq, evs)
                                                        for a, b in zip(x["word"], y["word"])]))
    def read_with_q_dictionary(train_q, test_q, test_s):
        out = {}
        for kind in KINDS:
            key = "value" if kind != "name" else "piece"
            look = lookup_decoder([r for r in train_q if r["kind"] == kind], key)
            te_s = [r for r in test_s if r["kind"] == kind]
            te_q = [r for r in test_q if r["kind"] == kind]
            # SmolLM2's pieces differ from Qwen's: S's name words are scored against Qwen's piece of that name
            out[f"S_words_read_with_Q_dictionary_{kind}"] = float(np.mean(
                [look.get(s_["word"]) == q_[key] for s_, q_ in zip(te_s, te_q)]))
            out[f"Q_words_read_with_Q_dictionary_{kind}"] = float(np.mean([look.get(r["word"]) == r[key] for r in te_q]))
        return out

    if extra_cards:
        res.update(read_with_q_dictionary(rq[8 * n:], evq, evs))
    else:   # two folds of the held-out cards: Qwen's dictionary from one half, both writers' words from the other
        halves = [[r for r in recs if r["card"] % 2 == p] for recs in (evq, evs) for p in (0, 1)]
        q0, q1, s0, s1 = halves
        res.update(average([read_with_q_dictionary(q0, q1, s1), read_with_q_dictionary(q1, q0, s0)]))
    return res


def print_report(rep, keys):
    print(f"\n{rep['run']}: levels {rep['levels']}, vocabulary {rep['vocab']:,} words "
          f"({rep['bits_per_vector']:.2f} bits per vector)")
    for k in keys:
        if f"match_with_answers_json_{k}" in rep:
            print(f"words {k} equal to answers.json's for {100 * rep[f'match_with_answers_json_{k}']:.1f}% of cards")
    for k in keys:
        r = rep[k]
        print(f"\n== writer {k}: {r['distinct_words_eval']} distinct words in the 300 held-out cards "
              f"({r['distinct_words_all']} with the extra cards), word entropy {r['word_entropy_eval']:.2f} bits")
        print("kind   | n | values | words | H(word) | H(word|value) | commonest-word share | H(value|word) | "
              "I(word;owner1st|value) [shuffled] | I(word;owner_alpha|value) [shuffled] | I(word;slot|value) [shuffled]")
        for kind, c in r.get("by_kind_all", r["by_kind_eval"]).items():
            if not c:
                continue
            print(f"{kind:6s} | {c['n']} | {c['distinct_values']} | {c['distinct_words']} | {c['H_word']:.2f} | "
                  f"{c['H_word_given_value']:.2f} | {100 * c['modal_share']:.1f}% | {c['H_value_given_word']:.2f} | "
                  f"{c['I_word_owner_first_given_value']:.2f} [{c['I_word_owner_first_given_value_shuffled']:.2f}] | "
                  f"{c['I_word_owner_alpha_given_value']:.2f} [{c['I_word_owner_alpha_given_value_shuffled']:.2f}] | "
                  f"{c['I_word_slot_given_value']:.2f} [{c['I_word_slot_given_value_shuffled']:.2f}]")
        print("given value AND first-mentioned owner: H(word|value,owner), commonest-word share, "
              "I(word;slot|value,owner) [shuffled], modal word differs by owner (values)")
        for kind, c in r.get("by_kind_all", r["by_kind_eval"]).items():
            if c:
                print(f"{kind:6s} | {c['H_word_given_value_owner_first']:.2f} | "
                      f"{100 * c['modal_share_given_value_owner_first']:.1f}% | "
                      f"{c['I_word_slot_given_value_owner_first']:.2f} [{c['I_word_slot_given_value_owner_first_shuffled']:.2f}]"
                      f" | {c['values_whose_modal_word_differs_by_owner_first']}")
        if "decoding" in r:
            print("decoding (dictionary from the extra cards, tested on the 300 held-out):",
                  json.dumps(r["decoding"], indent=None))
        print("per integer: H, I(kind), I(value|kind), I(owner 1st), I(owner alpha), I(slot), I(tens), I(ones)")
        for row in r["per_dimension"]:
            print(f"  x{row['dim']}: {row['H']:.2f} | {row['I_kind']:.2f} | {row['I_value_within_kind']:.2f} | "
                  f"{row['I_owner_first']:.2f} | {row['I_owner_alpha']:.2f} | {row['I_slot']:.2f} | "
                  f"{row['I_tens_digit (numbers)']:.2f} | {row['I_ones_digit (numbers)']:.2f}"
                  + (f"   levels {row['levels_used']}" if len(row["levels_used"]) <= 9 else ""))
        for kind in ("city", "number_sample", "color", "name_piece"):
            print(f"-- {kind}")
            for e in r["dictionary"][kind]:
                own = e.get("by_owner")
                extra = ""
                if own:
                    extra = "  | 1st-mentioned owner: " + (show(own[0][0]) + f" {100 * own[0][1]:.0f}%" if own[0] else "-") + \
                            "  2nd: " + (show(own[1][0]) + f" {100 * own[1][1]:.0f}%" if own[1] else "-")
                print(f"  {e['value']:>8s}  {show(e['word'])}  {100 * e['share']:.0f}% of {e['n']}"
                      + (f", {e['distinct']} words" if "distinct" in e else "") + extra)
    if "shared" in rep:
        print("\n== one alphabet, two speakers:", json.dumps(rep["shared"], indent=1))
    for key in rep:
        if key.startswith("surgery"):
            print(f"\n== {key}:", json.dumps(rep[key], indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    sub.add_parser("table")
    sw = sub.add_parser("sweep")
    sw.add_argument("--steps", type=int, default=1000)
    ae = sub.add_parser("ae")
    ae.add_argument("levels", nargs="+")
    ae.add_argument("--steps", type=int, default=3000)
    ae.add_argument("--batch", type=int, default=1024)
    ae.add_argument("--lr", type=float, default=3e-3)
    aev = sub.add_parser("aeeval")
    aev.add_argument("levels", nargs="+")
    sub.add_parser("vqdict")
    fd = sub.add_parser("fsqdict")
    fd.add_argument("run")
    vs = sub.add_parser("vqshare")
    vs.add_argument("--hub", default="runs/t1-round-table")
    vs.add_argument("--pairs", nargs="+", default=["Q>S", "S>Q", "L>S", "L>Q"])
    d = sub.add_parser("dict")
    d.add_argument("run")
    d.add_argument("--writers", nargs="+", default=["Q"], choices=["Q", "S"])
    d.add_argument("--extra", type=int, default=2000, help="more cards (seed 4242) for steadier counts")
    d.add_argument("--from-answers", action="store_true",
                   help="CPU only: the words hub.evaluate saved in RUN/answers.json for the 300 held-out cards")
    d.add_argument("--surgery", nargs="*", default=[], help="e.g. Q>S: rewrite Qwen's words from the dictionary "
                                                             "and ask SmolLM2 (see surgery())")
    args = p.parse_args()
    {"info": cmd_info, "table": cmd_table, "sweep": cmd_sweep, "dict": cmd_dict, "ae": cmd_ae, "aeeval": cmd_aeeval,
     "vqdict": cmd_vqdict, "fsqdict": cmd_fsqdict, "vqshare": cmd_vqshare}[args.cmd](args)


if __name__ == "__main__":
    main()
