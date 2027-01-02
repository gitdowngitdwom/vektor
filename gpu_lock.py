"""Run model jobs on this Mac's GPU, a few at a time.

    python3 gpu_lock.py -- python3 -u run.py ...          # waits as long as it takes
    python3 gpu_lock.py --timeout 600 -- python3 -u ...   # gives up (exit 75) after 10 minutes of waiting
    python3 gpu_lock.py --status                          # who holds the GPU now
    python3 gpu_lock.py --slots 2                         # allow up to 2 jobs at once (kept in .gpu.slots)
    python3 gpu_lock.py --front -- python3 -u smoke.py    # jump the queue: only for jobs of a few minutes
    python3 gpu_lock.py --next -- python3 -u test.py ...  # before all of these, too (and --now: before those)
    python3 gpu_lock.py --now --behind runs/a -- python3 ...    # right behind the last waiting job in whose command these letters stand (if there is none: at the end, as always); --before: right in front of the first one
    python3 gpu_lock.py --after runs/a.log -- python3 -u test.py ...    # when its turn comes, it runs only if that log ends with "done" (exit 76 otherwise): no test of a practice that has stopped half way

The Mac has 16 GB shared between the CPU, the GPU and every open app. Too many model jobs at once
push it into swap and every job slows down tenfold, so every command that loads Qwen or SmolLM2 goes
through here. There are up to N slots (default 2). The first job always gets one; a further job only
starts while the system reports at least MIN_FREE percent of memory free and every running job has
had SETTLE seconds to load its models. Each slot is an flock on its own file (.gpu.lock, .gpu.lock.1,
...), which the system releases when the holder exits, even after a crash. Waiting jobs queue first
come, first served (a ticket each in .gpu.queue/), so a long job submitted right after another long
job cannot cut in front of short jobs that were already waiting.

Every job also gets PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 and PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 unless it
sets its own. PyTorch's Apple-GPU allocator keeps freed buffers cached and by default only starts
handing them back above 1.4x its 11.8 GiB budget, i.e. never before the Mac is full: two hub jobs grew
to 13 GB each and ran 14x slower in swap (2026-12-16). With 0.3 it trims its cache above ~3.5 GiB;
0.7 makes a runaway job fail at ~8.3 GiB instead of freezing the machine.
"""
import fcntl, json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUEUE, SLOTS_FILE = HERE / ".gpu.queue", HERE / ".gpu.slots"
MIN_FREE = int(os.environ.get("GPU_LOCK_MIN_FREE", 40))
SETTLE = float(os.environ.get("GPU_LOCK_SETTLE", 60))


def lock_path(i):
    return HERE / (".gpu.lock" if i == 0 else f".gpu.lock.{i}")


def holder_path(i):
    return HERE / (".gpu.holder" if i == 0 else f".gpu.holder.{i}")


def n_slots():
    try:
        return max(1, int(SLOTS_FILE.read_text().strip()))
    except (OSError, ValueError):
        return 2


def free_percent():
    """The system's own 'memory free percentage', or None if it can't be read."""
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout
        return int(re.search(r"free percentage: (\d+)%", out).group(1))
    except Exception:
        return None


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def waiting():
    """Live tickets in arrival order (stale ones, from killed waiters, are removed)."""
    QUEUE.mkdir(exist_ok=True)
    live = []
    for t in sorted(QUEUE.iterdir()):
        try:
            pid = int(t.name.split("-")[1])
        except (IndexError, ValueError):
            continue
        if alive(pid):
            live.append(t)
        else:
            t.unlink(missing_ok=True)
    return live


def slot_busy(i):
    with open(lock_path(i), "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True


def holders():
    """[(slot, info or None)] for every busy slot (also past the limit, in case it was lowered)."""
    busy = []
    for i in range(n_slots() + 2):
        if lock_path(i).exists() and slot_busy(i):
            try:
                info = json.loads(holder_path(i).read_text())
            except (OSError, ValueError):
                info = None
            busy.append((i, info))
    return busy


def status():
    busy = holders()
    lines = [f"slot {i}: " + ("starting up" if info is None else
             f"busy for {(time.time() - info['start']) / 60:.0f} min: pid {info['pid']}: {info['cmd']}")
             for i, info in busy]
    head = "\n".join(lines) if lines else "free"
    if busy and len(busy) < n_slots():
        free = free_percent()
        head += f"\n  {len(busy)} of {n_slots()} slots busy; memory free {free}% (a further job needs {MIN_FREE}%)"
    return head + "".join(f"\n  waiting: {t.read_text()[:120]}" for t in waiting())


def try_slot():
    """Take a free slot if allowed now: (slot, open lock file) or None."""
    busy = holders()
    if len(busy) >= n_slots():
        return None
    if busy:   # a further job: only with memory to spare, and once the others have loaded
        if not all(info is not None and time.time() - info["start"] > SETTLE for _, info in busy):
            return None
        free = free_percent()
        if free is None or free < MIN_FREE:
            return None
    taken = {i for i, _ in busy}
    for i in range(n_slots()):
        if i in taken:
            continue
        f = open(lock_path(i), "a+")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return i, f
        except BlockingIOError:
            f.close()
    return None


def main():
    args = sys.argv[1:]
    if args[:1] == ["--status"]:
        print(status())
        return 0
    if args[:1] == ["--slots"]:
        SLOTS_FILE.write_text(str(int(args[1])))
        print(f"up to {n_slots()} jobs at once")
        return 0
    timeout, front, after, beside = None, "", [], {}
    for where in ("--behind", "--before"):
        if where in args[:args.index("--") if "--" in args else 0]:
            i = args.index(where)
            beside[where], args = args[i + 1], args[:i] + args[i + 2:]
    while "--after" in args[:args.index("--") if "--" in args else 0]:
        i = args.index("--after")
        after, args = after + [Path(args[i + 1])], args[:i] + args[i + 2:]
    if args[:1] == ["--timeout"]:
        timeout, args = float(args[1]), args[2:]
    if args[:1] in (["--front"], ["--next"], ["--now"]):
        front, args = {"--front": "0", "--next": "00", "--now": "000"}[args[0]], args[1:]
    if args[:1] == ["--timeout"]:
        timeout, args = float(args[1]), args[2:]
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        print(__doc__)
        return 2
    t0, said, got = time.time(), False, None
    QUEUE.mkdir(exist_ok=True)
    when = f"{front}{time.time_ns()}"   # '0...' sorts before every normal ticket, '00...' before these, and so on
    for where, what in beside.items():
        those = [t.name.split("-")[0] for t in waiting() if what in t.read_text()]
        if those:
            at, step = (those[-1], 1) if where == "--behind" else (those[0], -1)
            when = str(int(at) + step).zfill(len(at))
    ticket = QUEUE / f"{when}-{os.getpid()}"
    ticket.write_text(" ".join(args)[:300])
    try:
        while True:
            queue = waiting()
            if queue and queue[0] == ticket:
                got = try_slot()
                if got:
                    break
            if timeout is not None and time.time() - t0 > timeout:
                print(f"gpu_lock: gave up after {timeout:.0f}s; {status()}", file=sys.stderr)
                return 75
            if not said:
                print(f"gpu_lock: waiting; {status()}", file=sys.stderr, flush=True)
                said = True
            time.sleep(2)
    finally:
        ticket.unlink(missing_ok=True)
    slot, f = got
    undone = [str(p) for p in after if not p.exists() or p.read_text(errors="replace").replace("\r", "\n").strip().split("\n")[-1].strip() != "done"]
    if undone:
        print(f"gpu_lock: not started, because this has not come to its end: {', '.join(undone)}", file=sys.stderr, flush=True)
        fcntl.flock(f, fcntl.LOCK_UN)
        return 76
    if said:
        print(f"gpu_lock: got GPU slot {slot} after {(time.time() - t0) / 60:.1f} min", file=sys.stderr, flush=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", GPU_SLOT=str(slot))
    env.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")
    env.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.7")
    child = subprocess.Popen(args, env=env)
    holder_path(slot).write_text(json.dumps(dict(pid=child.pid, cmd=" ".join(args)[:300], start=time.time())))
    try:
        return child.wait()
    except KeyboardInterrupt:
        child.terminate()
        return child.wait()
    finally:
        holder_path(slot).unlink(missing_ok=True)
        fcntl.flock(f, fcntl.LOCK_UN)


if __name__ == "__main__":
    sys.exit(main())
