"""Several of asks.py's files as one.

    python3 -I merge.py --files runs/asks/big-c0.pt,runs/asks/big-c1.pt --out runs/asks/big-all.pt
"""
import argparse

import torch

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--files", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()
all_ = [torch.load(f) for f in args.files.split(",")]
torch.save({"items": [e for one in all_ for e in one["items"]], "config": all_[0]["config"], "stats": [one["stats"] for one in all_]}, args.out)
print(args.out, sum(len(one["items"]) for one in all_), "texts")
