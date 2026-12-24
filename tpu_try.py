"""A first try on a TPU: does the training (own.py) run there at all, does it count the same as the processor beside it, and how fast is a step?

It needs nothing from our lab. The maps are random numbers of the right size, and the practice questions come from Wikipedia paragraphs (SQuAD) with the next piece as the
only right answer. What is learned this way is worth nothing, but the chip does exactly the work it would do in earnest. Four parts, each in a process of its own,
because only one process at a time may hold a TPU:
  files     the random maps and the questions
  numbers   loss and gradient of four texts on the processor, then on the TPU
  speed     75 steps of training with 4 texts per step, then with 8 and 16

    python3 tpu_try.py                                      # on a TPU machine; tpu.ipynb does this in a free Colab notebook
    python3 tpu_try.py --chip cpu --compile aot_eager       # the same without a TPU, to test this script
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPTHS = 7   # how many of the sender's depths a map reads side by side, as in our best maps


def files(out):
    import random
    import torch
    sys.path.insert(0, str(HERE))
    from transformers import AutoTokenizer
    from real import BOOK, load, spread
    Q, g = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct"), torch.Generator().manual_seed(0)
    maps = []
    for l in range(24):
        near = round(l * 32 / 24)
        depth = sorted({1, max(0, near - 5), near, min(32, near + 5), 1000 + near, 1000 + min(32, near + 5), BOOK})[:DEPTHS]
        maps.append({"depth": depth, "W": torch.randn(960 * len(depth), 256, generator=g) * 0.02, "b": torch.zeros(256)})
    torch.save({"sender": "S", "receiver": "Q", "kd": 128, "cuts": "sender", "layers": maps}, out / "maps.pt")
    axes = torch.nn.functional.normalize(torch.randn(6144, 1024, generator=g), dim=0)
    torch.save({"mean": torch.zeros(6144), "scale": torch.ones(6144), "axes": axes, "power": torch.linspace(4, 0.1, 1024)}, out / "code.pt")
    rng, ids = random.Random(0), lambda s: Q(s, add_special_tokens=False).input_ids
    paragraphs = spread(load("dev", 3, 1000), 160, 8, rng)

    def row(kind, q, a):
        ask, say = ids(f"\nQuestion: {q}\nAnswer:"), ids(" " + a) + [Q.eos_token_id]
        seq = (ask + say)[:64]
        top, p = torch.zeros(len(seq) - 1, 32, dtype=torch.int32), torch.zeros(len(seq) - 1, 32, dtype=torch.float16)
        top[:, 0], p[:, 0] = torch.tensor(seq[1:]), 1
        return {"kind": kind, "q": q, "a": a, "ids": seq, "cut": min(len(ask), len(seq) - 2), "top": top, "p": p}

    def item(ps):
        qs = [x for e in ps for x in e["qs"]]
        text = " ".join(e["text"] for e in ps)
        words = text.split()
        rows = [row(("own", "own", "own", "own", "foreign", "foreign")[i % 6], q, a[0]) for i, (_, q, a) in enumerate(qs[:12])]
        for _ in range(2):
            s = rng.randrange(0, max(1, len(words) - 30))
            rows.append(row("retell", f'What comes right after "{" ".join(words[s:s + 6])}"?', " ".join(words[s + 6:s + 24])))
        return {"text": text, "id": ps[0]["title"], "title": ps[0]["title"], "rows": rows}
    short, long = [item([e]) for e in paragraphs[:64]], [item(paragraphs[i:i + 2]) for i in range(64, 160, 2)]
    for name, items in (("squad", short), ("abstracts", long), ("watch", long[:16])):
        torch.save({"items": items, "config": {"kind": "squad" if name == "squad" else "abstracts"}}, out / f"{name}.pt")
    print(f"{len(short)} paragraphs and {len(long)} pairs of paragraphs with questions, and random maps", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/tpu-try")
    p.add_argument("--chip", default="tpu", choices=["tpu", "cpu", "other"], help="cpu: only to test this script; other: whatever own.py finds (an NVIDIA card, a Mac's GPU)")
    p.add_argument("--compile", default="tpu")
    p.add_argument("--texts", default="4,8,16")
    p.add_argument("--steps", type=int, default=75)
    p.add_argument("--part", default="")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.part == "files":
        return files(out)
    said, start = [], time.time()

    def run(name, command, **env):
        """One part; its output is shown, its last lines are kept if it fails."""
        print(f"\n--- {name}", flush=True)
        lines, t0 = [], time.time()
        job = subprocess.Popen([sys.executable, "-u", *command], cwd=HERE, env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in job.stdout:
            if "%|" not in line:   # no progress bars
                lines.append(line.rstrip())
                print(line, end="", flush=True)
        if job.wait():
            said.append(f"{name}: FAILED after {time.time() - t0:.0f} s\n    " + "\n    ".join(lines[-14:]))
        return "\n".join(lines), job.returncode, time.time() - t0
    asks = ["--memory", f"S:Q:{out / 'maps.pt'}", "--code", str(out / "code.pt"), "--asks", f"{out / 'squad.pt'},{out / 'abstracts.pt'}", "--watch", str(out / "watch.pt"), "--widths", "64,128,256"]
    chip = (["--compile", args.compile] if args.compile else []) + (["--cpu"] if args.chip == "cpu" else [])
    plain = {"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}   # these parts must not open the TPU
    if args.chip == "tpu":
        what, code, _ = run("chip", ["-c", "import torch; d = torch.accelerator.current_accelerator(); x = torch.ones(8, 8, device='tpu'); print('a sum on the chip:', (x @ x).sum().item()); "
                                     "p = torch.tpu.get_device_properties(); print(f'{p.name}, {p.hbm_bytes_per_device / 2 ** 30:.0f} GB, {torch.accelerator.device_count()} of them, torch {torch.__version__}')"])
        said.append("chip: " + what.splitlines()[-1] if not code else "")
    if not run("files", ["tpu_try.py", "--out", args.out, "--part", "files"], **plain)[1]:
        probe = out / "probe.pt"
        probe.unlink(missing_ok=True)
        if not run("numbers on the processor", ["own.py", "--out", str(out / "probe"), "--probe", str(probe), "--cpu", *asks], **plain)[1]:
            text, code, took = run("numbers on the chip", ["own.py", "--out", str(out / "probe"), "--probe", str(probe), *chip, *asks])
            said += [x for x in text.splitlines() if "the gradients point" in x]
        for n in filter(None, args.texts.split(",")):
            text, code, took = run(f"speed with {n} texts per step", ["own.py", "--out", str(out / f"speed-{n}-{int(start)}"), "--texts", n, "--steps", str(args.steps), "--look", "100000", *chip, *asks])
            steps, most = re.findall(r"s_per_step ([\d.]+)", text), re.findall(r"at most ([\d.]+) GB", text)
            if not code:
                said.append(f"{n} texts per step: {steps[-1]} s per step (the first {args.steps // 3} with compiling: {steps[0]}), {took:.0f} s in all" + (f", {most[-1]} GB" if most else ""))
    print("\n" + "=" * 30 + " copy from here " + "=" * 30 + "\n" + "\n".join(x for x in said if x) + f"\n{(time.time() - start) / 60:.0f} minutes in all\n" + "=" * 30 + " to here " + "=" * 37)


if __name__ == "__main__":
    main()
