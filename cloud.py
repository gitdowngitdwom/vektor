"""The lab's jobs on a rented GPU (https://modal.com), several side by side on one card. The lab itself never needs this.

Signing up, a payment method, the spend limit and `modal setup` are the owner's to do. What goes there: this folder's code, the public texts in
data/, and the maps a job starts from. A job file has one command per line, without python3: real.py --out runs/... (several joined by && run one after another). Everything stops after --hours.

    pip install modal && modal setup
    modal volume put vektor runs/real-sq6/maps-trained.pt runs/real-sq6/maps-trained.pt     # maps to start from
    modal run --detach cloud.py --jobs jobs.txt --at-once 2 --hours 2
    modal volume get vektor runs/real-sq7/maps-trained.pt runs/real-sq7/maps-trained.pt     # bring results home
"""
import hashlib, os, shutil, signal, subprocess, sys, time
from pathlib import Path

import modal

GPU = os.environ.get("VEKTOR_GPU", "A10")   # two trainings side by side on an A10 cost less per step than five on an A100, and each is faster
MODELS = ("Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct", "LiquidAI/LFM2-350M", "Qwen/Qwen2.5-1.5B-Instruct",
          "sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5", "Qwen/Qwen3-Embedding-0.6B")
image = modal.Image.debian_slim(python_version="3.13").uv_pip_install("torch==2.11.0", "transformers==5.5.4", "numpy==2.4.4", "scipy==1.17.1", "accelerate")   # (accelerate: a model of 65 GB goes straight onto the card, study.py)
if modal.is_local():   # what is sent along; runs/ stays at home
    here = Path(__file__).resolve().parent
    for f in sorted(here.glob("*.py")):
        image = image.add_local_file(f, f"/lab/{f.name}")
    for d in ("squad", "abstracts", "asks", "covid", "practice", "agents"):
        if (here / "data" / d).is_dir():
            image = image.add_local_dir(here / "data" / d, f"/lab/data/{d}")
app = modal.App("vektor", image=image)
keep = modal.Volume.from_name("vektor", create_if_missing=True)


@app.function(gpu=GPU, volumes={"/keep": keep}, timeout=24 * 3600, cpu=float(os.environ.get("VEKTOR_CPU", 2)), memory=int(os.environ.get("VEKTOR_GB", 16)) * 1024)
def work(commands, at_once, hours, batch, more=()):
    """Runs every command, at most at_once at a time; logs, maps and results land in the volume's runs/. After `hours` whatever still runs is stopped.
    Modal can take a card away at any moment and starts this function again on another one: commands of this batch that are done are then
    skipped, and trainings go on from their last saved step (real.py --resume-every)."""
    from huggingface_hub import snapshot_download
    os.environ["HF_HOME"] = "/keep/hf"
    for m in (*MODELS, *more):
        snapshot_download(m, cache_dir="/keep/hf/hub", ignore_patterns=["onnx/*", "*.onnx*", "openvino/*", "*.h5", "*.ot", "pytorch_model.bin", "*.gguf", "runs/*"])
    shutil.copytree("/lab", "/work")
    Path("/keep/runs").mkdir(exist_ok=True)
    Path("/work/runs").symlink_to("/keep/runs")
    keep.commit()
    done = Path("/keep/runs/.done") / batch
    done.mkdir(parents=True, exist_ok=True)
    mark = lambda c: done / hashlib.md5(c.encode()).hexdigest()
    env, todo, live, failed, end = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, list(commands), [], [], time.time() + 3600 * hours
    look = time.time() + 90
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(), flush=True)
    while todo or live:
        if time.time() > end:
            print(f"{hours} hours are over: {len(live)} jobs stopped, {len(todo)} not started", flush=True)
            for name, _, job in live:
                os.killpg(job.pid, signal.SIGTERM)
                job.wait()
            keep.commit()
            return failed + [name for name, _, _ in live] + todo
        while todo and len(live) < at_once:
            line = todo.pop(0)
            name = Path(line.split("--out ")[1].split()[0]).name
            log = open(f"/keep/runs/{name}.log", "a")
            steps = " && ".join(f"{{ [ -e {mark(c)} ] || {{ {sys.executable} -I -u {c} && touch {mark(c)}; }}; }}" for c in line.split(" && "))
            live.append((name, time.time(), subprocess.Popen(["bash", "-c", steps], cwd="/work", env=env,
                                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)))
            print(f"{name}: started", flush=True)
        time.sleep(5)
        if time.time() > look:
            look = time.time() + 300
            card = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            print(f"{time.strftime('%H:%M', time.gmtime())} UTC, card: {card}, load {os.getloadavg()[0]:.1f}; " + "; ".join(
                f"{n}: {(open(f'/keep/runs/{n}.log').readlines() or [''])[-1].strip()[:110]}" for n, _, _ in live), flush=True)
            keep.commit()
        for one in list(live):
            name, since, job = one
            if job.poll() is not None:
                live.remove(one)
                failed += [name] * bool(job.returncode)
                print(f"{name}: exit {job.returncode} after {(time.time() - since) / 60:.0f} minutes\n" + "".join(open(f"/keep/runs/{name}.log").readlines()[-6:]), flush=True)
                keep.commit()
    return failed


@app.local_entrypoint()
def main(jobs: str, at_once: int = 2, hours: float = 1.0, more: str = ""):   # more: further models, with commas between them
    commands = [c.strip() for c in Path(jobs).read_text().splitlines() if c.strip() and not c.startswith("#")]
    print(f"{len(commands)} jobs on one {GPU}, {at_once} at a time, {hours} hours at most")
    print("failed:", work.remote(commands, at_once, hours, time.strftime("%Y%m%d-%H%M%S"), [m for m in more.split(",") if m]) or "none")
