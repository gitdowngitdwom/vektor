"""The averaged maps of a training's last step, from its resume.pt: real.py keeps those with the lowest held-out loss, which need not be the last.

    python3 -I last.py --run runs/calm-big --out runs/calm-big-last
"""
import argparse
from pathlib import Path

import torch

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--run", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()
kept, state = torch.load(Path(args.run) / "maps-trained.pt", map_location="cpu"), torch.load(Path(args.run) / "resume.pt", map_location="cpu", weights_only=False)
Path(args.out).mkdir(parents=True, exist_ok=True)
torch.save({**kept, "kept step": state["step"], "layers": [{k: m[k] for k in ("depth", "W", "b")} for m in state["mean"] or state["maps"]]}, Path(args.out) / "maps-trained.pt")
print("kept step", kept.get("kept step"), "last step", state["step"])
