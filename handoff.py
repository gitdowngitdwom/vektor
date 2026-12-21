"""Handoff: does passing memory make two models' work cheaper and better than passing words?

Qwen has read a card; SmolLM2 must answer questions about it. Ways for the card to reach SmolLM2, on pack.py's
64 held-out-word cards (every question in its own wording and in REWORDED's two):
  card to S            SmolLM2 reads the card itself (the material is forwarded; no handoff from Qwen)
  card to S, trained   the same reading through stitch-ss's maps (SmolLM2's own states to its own keys and
                       values, trained on the task): the same trained reader the memory handoff has
  note to S            Qwen writes a note about the card (greedy, its chat template, NOTE_PROMPT); SmolLM2 reads it
  note to S, trained   the note through stitch-ss's maps
  memory to S          Qwen's states from its reading of the card, through stitch-c's maps, at Qwen's own
                       positions (SmolLM2's card positions hold plain " the" pieces whose keys and values are
                       all replaced: SmolLM2 never sees any text of the card)

Costs of a handoff, measured per card (median, milliseconds; this process alone on the device) and counted
(multiply-adds of the weights; attention's own products, small for these lengths, left out):
  Qwen reads the card   the sender's reading: every handoff from Qwen starts after it
  Qwen writes a note    the note, one piece at a time (generate, with its cache)
  S reads the text      one forward pass of SmolLM2 over the card or the note
  maps                  32 matrix products per position (plus, for "trained", SmolLM2's own pass)
and the payload: the note's bytes, or the states a memory handoff ships (bfloat16, the depths the maps read).
Here forward hooks put the mapped keys and values into SmolLM2's pass over the " the" pieces; a real receiver
would take them as its cache and skip that pass, so the receiver's cost of a memory handoff is the maps alone.

    python3 -I handoff.py --out runs/handoff-a --cpu
"""
import argparse, json, statistics, sys, time
from pathlib import Path

NOTE_PROMPT = ("Here is a card:\n{card}\n\nA colleague who has not seen the card will be asked about it. "
               "Write them a short note with every fact on it. Only the facts: no greeting, no comments.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--memory-maps", default="runs/stitch-c/maps-trained.pt", help="Qwen to SmolLM2 (stitch.py)")
    p.add_argument("--own-maps", default="runs/stitch-ss/maps-trained.pt", help="SmolLM2 to SmolLM2 (stitch.py)")
    p.add_argument("--test-cards", type=int, default=64)
    p.add_argument("--note-tokens", type=int, default=120)
    p.add_argument("--conds", default="card to S,card to S trained,note to S,note to S trained,memory to S")
    p.add_argument("--cpu", action="store_true", help="float32 on the CPU")
    args = p.parse_args()

    import torch
    if args.cpu:
        torch.backends.mps.is_available = lambda: False
        torch.cuda.is_available = lambda: False
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch.nn.functional as F
    import pack
    from hub import Party
    from open_hub import eval_set, vocab

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    vals = vocab()
    dtype = torch.float32 if args.cpu else torch.bfloat16
    RQ, RS = Party("Q", 0.5, dtype), Party("S", 0.5, dtype)
    test = eval_set(vals["test"], 300, 2, 10_000)[:args.test_cards]
    mem, own = torch.load(args.memory_maps), torch.load(args.own_maps)
    kd = mem["kd"]
    q_depths = sorted({m["depth"] for m in mem["layers"]})
    s_depths = sorted({m["depth"] for m in own["layers"]})
    sync = (lambda: torch.mps.synchronize()) if RQ.device.type == "mps" else (lambda: None)

    hook = {"rows": None, "at": None}

    def make(l, w):
        def f(mod, inp, o):
            if hook["rows"] is not None:
                o = o.clone()
                for b, kv in enumerate(hook["rows"]):
                    if kv is not None:
                        o[b, hook["at"]:hook["at"] + kv[l][w].shape[0]] = kv[l][w].to(o.dtype)
            return o
        return f
    for l, layer in enumerate(RS.model.model.layers):
        layer.self_attn.k_proj.register_forward_hook(make(l, 0))
        layer.self_attn.v_proj.register_forward_hook(make(l, 1))

    @torch.no_grad()
    def states(R, text, depths):
        hs = R.model.model(inputs_embeds=R.embed(R.demo_pre_ids + R.ids(" " + text))[None], use_cache=False,
                           output_hidden_states=True).hidden_states
        P = len(R.demo_pre_ids)
        return {d: hs[d][0, P:].float() for d in depths}

    @torch.no_grad()
    def kv_from(maps, st):
        kv = []
        for m in maps["layers"]:
            x = st[m["depth"]]
            y = F.layer_norm(x, (x.shape[-1],)) @ m["W"].to(x.device) + m["b"].to(x.device)
            kv.append((y[:, :kd], y[:, kd:]))
        return kv

    def fill(n):
        f = "the" + " the" * (n - 1)
        assert len(RS.ids(" " + f)) == n
        return f

    @torch.no_grad()
    def write_note(card):
        enc = RQ.tok.apply_chat_template([{"role": "user", "content": NOTE_PROMPT.format(card=card)}],
                                         add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids, mask = enc["input_ids"].to(RQ.device), enc["attention_mask"].to(RQ.device)
        got = RQ.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=args.note_tokens, do_sample=False,
                                pad_token_id=RQ.tok.eos_token_id)
        new = got[0, ids.shape[1]:]
        return RQ.tok.decode(new, skip_special_tokens=True).strip(), ids.shape[1], len(new)

    def timed(f, *a):
        sync()
        t = time.perf_counter()
        r = f(*a)
        sync()
        return r, 1000 * (time.perf_counter() - t)

    # warm up both models and the maps
    for e in test[:2]:
        kv_from(mem, states(RQ, e.card, q_depths))
        kv_from(own, states(RS, e.card, s_depths))
        write_note(e.card)

    # notes and timings, card by card
    ms = {k: [] for k in ("Qwen reads the card", "Qwen writes a note", "S reads the card", "S reads the note",
                          "maps, memory", "maps, own")}
    notes, sizes, kept = {}, {"note pieces": [], "prompt pieces": [], "card pieces, Qwen": [], "note bytes": [],
                              "card bytes": [], "memory bytes": []}, []
    nf = open(out / "notes.jsonl", "w")
    for i, e in enumerate(test):
        st_q, t = timed(states, RQ, e.card, q_depths)
        ms["Qwen reads the card"].append(t)
        (note, n_prompt, n_note), t = timed(write_note, e.card)
        ms["Qwen writes a note"].append(t)
        st_s, t = timed(states, RS, e.card, s_depths)
        ms["S reads the card"].append(t)
        _, t = timed(states, RS, note, s_depths)
        ms["S reads the note"].append(t)
        _, t = timed(kv_from, mem, st_q)
        ms["maps, memory"].append(t)
        _, t = timed(kv_from, own, st_s)
        ms["maps, own"].append(t)
        notes[e.card] = note
        n_q = len(RQ.ids(" " + e.card))
        sizes["note pieces"].append(n_note)
        sizes["prompt pieces"].append(n_prompt)
        sizes["card pieces, Qwen"].append(n_q)
        sizes["note bytes"].append(len(note.encode()))
        sizes["card bytes"].append(len(e.card.encode()))
        sizes["memory bytes"].append(n_q * len(q_depths) * RQ.dim * 2)
        values = [str(v) for facts in e.facts.values() for v in facts.values()]
        kept.append(sum(v.lower() in note.lower() for v in values) / len(values))
        nf.write(json.dumps({"card": e.card, "note": note, "note pieces": n_note, "facts kept": kept[-1]}) + "\n")
        nf.flush()
        if (i + 1) % 16 == 0:
            print(f"{i + 1} cards: note {statistics.median(ms['Qwen writes a note']):.0f} ms, "
                  f"facts kept {sum(kept) / len(kept):.2f}", flush=True)

    # multiply-adds of the weights per handoff (embedding lookups are free; the output layer counts once per
    # generated piece)
    body = lambda R: sum(p.numel() for p in R.model.model.layers.parameters())
    head_q = RQ.model.lm_head.weight.numel()
    med = {k: statistics.median(v) for k, v in sizes.items()}
    n_s_card = statistics.median([len(RS.ids(" " + e.card)) for e in test])
    n_s_note = statistics.median([len(RS.ids(" " + notes[e.card])) for e in test])
    map_macs = sum(m["W"].numel() for m in mem["layers"])
    macs = {"Qwen reads the card": body(RQ) * med["card pieces, Qwen"],
            "Qwen writes a note": body(RQ) * (med["prompt pieces"] + med["note pieces"]) + head_q * med["note pieces"],
            "S reads the card": body(RS) * n_s_card, "S reads the note": body(RS) * n_s_note,
            "maps, memory": map_macs * med["card pieces, Qwen"], "maps, own": map_macs * n_s_card}
    res = {"ms per card (median)": {k: round(statistics.median(v), 2) for k, v in ms.items()},
           "multiply-adds (median card)": {k: int(v) for k, v in macs.items()},
           "sizes (median)": med, "notes keep facts": sum(kept) / len(kept), "device": str(RQ.device)}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    for k, v in res["ms per card (median)"].items():
        print(f"  {k}: {v:.1f} ms, {macs[k] / 1e9:.2f} billion multiply-adds", flush=True)

    # accuracy
    cache = {}

    def source(name):
        """per condition: card -> (text in SmolLM2's card positions, keys and values there or None)"""
        def get(card):
            key = (name, card)
            if key not in cache:
                note = notes[card]
                if name == "card to S":
                    cache[key] = (card, None)
                elif name == "card to S trained":
                    cache[key] = (card, kv_from(own, states(RS, card, s_depths)))
                elif name == "note to S":
                    cache[key] = (note, None)
                elif name == "note to S trained":
                    cache[key] = (note, kv_from(own, states(RS, note, s_depths)))
                elif name == "memory to S":
                    kv = kv_from(mem, states(RQ, card, q_depths))
                    cache[key] = (fill(kv[0][0].shape[0]), kv)
            return cache[key]
        return get

    def build_with(get):
        def build(rows):
            hook["rows"] = None
            got = [get(key[0].card) for key, _ in rows]
            hook["rows"] = None if all(kv is None for _, kv in got) else [kv for _, kv in got]
            hook["at"] = len(RS.demo_pre_ids)
            return pack.batch(RS, [(text, blocks) for (text, _), (_, blocks) in zip(got, rows)], None, "card")
        return build

    sink = open(out / "answers.jsonl", "w")
    res["accuracy"] = {}
    t0 = time.time()
    for name in [c for c in args.conds.split(",") if c]:
        with torch.no_grad():
            acc = pack.score(RS, test, build_with(source(name)), name, 0, sink)
        hook["rows"] = None
        res["accuracy"][name] = {"original": acc[0], "reworded": acc[1]}
        print(f"  {name}: original {acc[0]:.3f}, reworded {acc[1]:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=1))
    res["done"] = True
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
