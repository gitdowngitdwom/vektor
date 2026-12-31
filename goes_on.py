"""A long practice that can be taken away at any moment (a rented card, a power cut) goes on where it was. What a practice needs for that: what it has learned, how the optimizer stands, what chance deals next, and what still lies on the pile.

    from goes_on import keep_all, kept_all
    at = kept_all(out / "going.pt", vars(args))                       # None, or what keep_all has put there last, if it was the same practice
    keep_all(out / "going.pt", vars(args), step=step, rng=rng.getstate(), ...)     # every so many steps; the old one stays until the new one is complete
"""
import os
from pathlib import Path

FREE = ("resume_every",)   # (these may be different when it goes on)


def keep_all(path, args, **what):
    import torch
    new = Path(f"{path}.new")
    torch.save({"args": {k: v for k, v in args.items() if k not in FREE}, **what}, new)
    os.replace(new, path)


def kept_all(path, args):
    import torch
    if not Path(path).exists():
        return None
    got = torch.load(path, map_location="cpu", weights_only=False)
    if got.pop("args") != {k: v for k, v in args.items() if k not in FREE}:
        raise SystemExit(f"{path} belongs to a practice with other options; move it away to begin anew")
    return got


def put_back(tensors, kept):
    """What was learned goes back into the same places: the optimizer knows these."""
    for k, v in tensors.items():
        v.data.copy_(kept[k].to(v.device, v.dtype))
