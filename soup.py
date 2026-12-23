"""One set of maps from several: the mean of trainings that started from the same maps. Maps are linear, so their mean is a set of maps too.

    python3 -I soup.py --runs runs/calm-book-0,runs/calm-book-1,runs/long-book-fast --out runs/soup-book
"""
import argparse
from pathlib import Path

import torch

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--runs", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()
all_ = [torch.load(Path(r) / "maps-trained.pt", map_location="cpu") for r in args.runs.split(",")]
assert all(m["depth"] == first["depth"] for one in all_ for m, first in zip(one["layers"], all_[0]["layers"])), "maps that read different depths"
Path(args.out).mkdir(parents=True, exist_ok=True)
torch.save({**all_[0], "average of": args.runs.split(","), "layers": [{"depth": ms[0]["depth"], **{k: sum(m[k] for m in ms) / len(ms) for k in ("W", "b")}} for ms in zip(*(one["layers"] for one in all_))]},
           Path(args.out) / "maps-trained.pt")
print(args.out, "from", args.runs)
