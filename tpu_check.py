"""Would one of our trainings run on Google's TPUs? Its first steps run here, and every operation on the way is written down.

A TPU has every operation compiled into a small program first, once for every new combination of sizes. A training on texts of all lengths therefore keeps compiling.
And TorchTPU (https://github.com/google-pytorch/torch_tpu, the PyTorch for TPUs) stops at an operation it does not have. Both can be counted on any machine:
  missing     operations of the forward pass, the backward pass and the optimizer that are not in TorchTPU's list (--ops, read from its source code)
  programs    different combinations of an operation and its sizes, after every step: this number has to level off
  waits       how often the chip must finish everything and hand a number back
--round medium computes every matrix product the way a TPU does by default (factors rounded to 8 significant bits, sums in 32-bit numbers), --round high in the
finer way (16 bits): the training then shows whether it bears that. A simulation of the rounding only, not of a TPU.

    python3 -I tpu_check.py --count 40 -- protocol.py --out runs/try --steps 3000 --widest 256 --widths 64,128,256
"""
import argparse, json, runpy, sys, time
from collections import Counter
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

HERE = Path(__file__).resolve().parent
# taken apart into other operations before they reach a chip, or no work at all for it
HARMLESS = {"detach", "alias", "lift_fresh", "expand", "view", "_unsafe_view", "t", "transpose.int", "permute", "unsqueeze", "squeeze.dim", "squeeze.dims", "select.int", "slice.Tensor", "split.Tensor",
            "split_with_sizes", "unbind.int", "as_strided", "diagonal", "is_same_size", "_local_scalar_dense", "_to_copy", "clone", "empty_like", "rand_like", "randn_like", "new_empty", "new_empty_strided", "contiguous"}


def there(name, ops, base):
    """Whether TorchTPU has this operation: under its own name, as the version that writes into a given array (all others are built on that one), or because PyTorch
    puts it together from others on every chip."""
    if name in ops or name.split(".")[0].rstrip("_") in base or name.endswith("_for_mps"):   # the last: the Mac's own way to do attention; a TPU has its own
        return True
    return any(torch._C._dispatch_has_kernel_for_dispatch_key("aten::" + name, k) for k in ("CompositeImplicitAutograd", "CompositeExplicitAutograd"))


def shape(x):
    if isinstance(x, torch.Tensor):
        return tuple(x.shape), str(x.dtype)
    if isinstance(x, (list, tuple)):
        return tuple(shape(y) for y in x)
    return None if isinstance(x, float) else str(x)   # changing numbers (a learning rate) are handed over, not compiled in


class Watch(TorchDispatchMode):
    """Counts what reaches the chip."""

    def __init__(self, ops):
        super().__init__()
        self.ops, self.base = set(ops), {o.split(".")[0].rstrip("_") for o in ops}
        self.programs, self.missing, self.seen, self.waits = {}, Counter(), Counter(), 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        flat = [x for a in (*args, *kwargs.values()) for x in (a if isinstance(a, (list, tuple)) else [a]) if isinstance(x, torch.Tensor)]
        made = [x for x in (out if isinstance(out, (list, tuple)) else [out]) if isinstance(x, torch.Tensor)]
        name = str(func).removeprefix("aten.").removesuffix(".default")
        here = any(x.device.type != "cpu" for x in flat)
        if name == "_local_scalar_dense" or (here and made and all(x.device.type == "cpu" for x in made)):
            self.waits += here
        elif here or any(x.device.type != "cpu" for x in made):
            self.seen[name] += 1
            if not func.is_view and name not in HARMLESS:
                key = (name, shape(args), tuple((k, shape(v)) for k, v in kwargs.items()))
                self.programs[key] = self.programs.get(key, 0) + 1
                if not there(name, self.ops, self.base):
                    self.missing[name] += 1
        return out


def short(x, bits):
    """x rounded to so many significant bits, as bfloat16 (8) or two of them side by side (16) hold it."""
    top = x.bfloat16().float()
    return top if bits == 8 else top + (x - top).bfloat16().float()


PRODUCTS = {"mm", "bmm", "addmm", "baddbmm", "matmul", "linear", "_scaled_dot_product_attention_math_for_mps", "scaled_dot_product_attention", "convolution_overrideable"}


class Round(TorchDispatchMode):
    """Every matrix product with factors rounded like a TPU's, forwards and backwards; sums stay in 32 bits."""

    def __init__(self, bits):
        super().__init__()
        self.bits, self.count = bits, Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func).removeprefix("aten.").split(".")[0]
        if name in PRODUCTS:
            self.count[name] += 1
            first = 1 if name in ("addmm", "baddbmm") else 0
            args = tuple(short(a, self.bits) if isinstance(a, torch.Tensor) and a.dtype == torch.float32 and first <= i < first + 2 else a for i, a in enumerate(args))
        return func(*args, **(kwargs or {}))


def main():
    cut = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=40, help="so many training steps")
    p.add_argument("--ops", default=str(HERE / "data" / "tpu-ops.json"))
    p.add_argument("--round", choices=["none", "medium", "high"], default="none")
    p.add_argument("--save", default="", help="keep the results (json)")
    args = p.parse_args(sys.argv[1:cut])
    script, rest = sys.argv[cut + 1], sys.argv[cut + 2:]
    sys.path.insert(0, str(HERE))
    ops, rows, t0 = json.load(open(args.ops))["ops"], [], time.time()
    watch = Watch(ops) if args.round == "none" else Round(8 if args.round == "medium" else 16)
    plain = torch.optim.Adam.step

    def step(self, *a, **k):
        got = plain(self, *a, **k)
        if isinstance(watch, Watch):
            rows.append({"step": len(rows) + 1, "programs": len(watch.programs), "waits": watch.waits, "operations": sum(watch.seen.values())})
            if len(rows) in (1, 2, 5, 10, 20, 40, 80, 160, 320) or len(rows) == args.count:
                print(f"after step {len(rows)}: {len(watch.programs)} programs, {watch.waits} waits, {rows[-1]['operations']} operations, {time.time() - t0:.0f} s", flush=True)
        else:
            rows.append(dict(watch.count))
        if len(rows) >= args.count:
            raise StopIteration
        return got
    torch.optim.Adam.step = step
    sys.argv = [script, *rest]
    try:
        with watch:
            runpy.run_path(str(HERE / script), run_name="__main__")
    except StopIteration:
        pass
    if isinstance(watch, Watch):
        print("missing in TorchTPU:", dict(watch.missing) or "nothing")
        by = Counter(k[0] for k in watch.programs)
        print("most programs:", ", ".join(f"{n} {c}" for n, c in by.most_common(14)))
        if args.save:
            Path(args.save).write_text(json.dumps({"script": script, "arguments": rest, "steps": rows, "missing": dict(watch.missing), "programs by operation": dict(by.most_common()), "seen": dict(watch.seen.most_common())}, indent=1))
    else:
        print("rounded products so far:", rows[-1] if rows else None)


if __name__ == "__main__":
    main()
