"""One thought to look at and listen to: page/thought.html filled with real paragraphs, sent over the learned line as sound, at several strengths of hiss.

    python3 -I thought_page.py --line runs/protocol/line.pt:256 --out page/thought-page.html
"""
import argparse, base64, json, random, sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from real import grade, load, pieces
from sound import RATE, Code, hear, read, save, sing

PICK = [("Amazon_rainforest", "The Amazon rainforest"), ("Oxygen", "Oxygen"), ("Steam_engine", "The steam engine"), ("Black_Death", "The Black Death"), ("Immune_system", "The immune system")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--line", required=True, help="protocol.py's line and how many tracks")
    p.add_argument("--memory", default="S:Q:runs/soup-book/maps-trained.pt")
    p.add_argument("--hiss", default="none,10,5,0")
    p.add_argument("--samples", type=int, default=1024)
    p.add_argument("--low", type=int, default=6)
    p.add_argument("--look", action="store_true", help="only show the paragraphs to choose from")
    args = p.parse_args()
    arts = load("dev", 4, 900)
    if args.look:
        for t, _ in PICK:
            for i, e in enumerate(arts.get(t, [])):
                print(f"[{t} {i}] {len(e['text'])}: {e['text'][:230]} ... {[q for _, q, _ in e['qs']][:4]}")
        return
    import torch
    from protocol import Line
    from vote import PROMPTS, Reader, memories, patch, write
    patch()
    about = json.loads((here / "page" / "thought.json").read_text())
    key, (path, k) = args.memory.split(":")[1], args.line.split(":")
    k, reader = int(k), Reader(key, torch.float32, "three")
    m, = memories(args.memory, {key: reader}).values()
    line, rng, out = Line(Code(m, [], Path(f"runs/sound-code-{key}.pt")), 0, path), np.random.default_rng(0), []
    c, head, wav = line.code, PROMPTS["one"][0], Path(args.out).with_suffix(".wav")
    for pick in about["paragraphs"]:
        e = arts[pick["article"]][pick["number"]]
        qs = [q for q in e["qs"] if q[1] in pick["questions"]] if pick.get("questions") else e["qs"][:5]
        with torch.no_grad():
            t = line.send(c.flat(m.translate(m.states(e["text"]))), k).cpu().numpy().astype(float)
        sound = sing(t, args.samples, args.low)
        peak = np.abs(sound).max() / 0.9
        save(wav, sound / peak)
        clean, answers = read(wav), {}
        for hiss in args.hiss.split(","):
            heard = clean if hiss == "none" else clean + rng.normal(0, np.sqrt((clean ** 2).mean() / 10 ** (float(hiss) / 10)), len(clean))
            y, power = hear(heard, args.samples, args.low, k) * peak, line.power[:k].cpu().numpy()
            if hiss != "none":
                n = ((heard - clean) ** 2).mean() * peak ** 2
                y = y * power / (power + n)
            with torch.no_grad():
                m.known = {("thought", 0): line.split(line.hear(torch.tensor(y, dtype=torch.float32, device=m.R.device), len(t)))}
            place = m.read([["thought"]], head)[0]
            jobs = write([{"q": q, "gold": g, "rule": "solo", "team": [(reader, (key, "thought"))]} for _, q, g in qs], {(key, "thought"): place}, {}, 60, 400)
            answers[hiss] = [[j["said"], bool(grade(j["said"], j["gold"])[0])] for j in jobs]
        place = reader.read([e["text"]])[0]
        jobs = write([{"q": q, "gold": g, "rule": "solo", "team": [(reader, (key, "text"))]} for _, q, g in qs], {(key, "text"): place}, {}, 60, 400)
        answers["text"] = [[j["said"], bool(grade(j["said"], j["gold"])[0])] for j in jobs]
        look = np.clip(t / np.sqrt(line.power[:k].cpu().numpy()) * 40 + 128, 0, 255).astype(np.uint8)
        covers = pieces(m.S.tok, e["text"])[1]
        out.append({"title": pick["title"], "text": e["text"], "words": [[max(0, a - 1), max(0, b - 1)] for a, b in covers], "tracks": base64.b64encode(look.tobytes()).decode(), "k": k, "n": len(t),
                    "wav": base64.b64encode(wav.read_bytes()).decode(), "questions": [{"q": q, "a": g[0]} for _, q, g in qs], "answers": answers, "aloud": round(len(e["text"].split()) / 150 * 60)})
        print(pick["title"], len(t), "pieces,", round(len(clean) / RATE, 2), "s;", {h: sum(r for _, r in a) for h, a in answers.items()}, "of", len(qs), flush=True)
    data = {**{x: about[x] for x in about if x != "paragraphs"}, "paragraphs": out, "step": args.samples / RATE, "low": args.low * RATE / 2 / args.samples, "high": (args.low + k) * RATE / 2 / args.samples}
    html = (here / "page" / "thought.html").read_text()
    assert html.count("/*DATA*/null") == 1
    Path(args.out).write_text(html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")))
    print(args.out, len(json.dumps(data)) // 1000, "kB of data")


if __name__ == "__main__":
    main()
