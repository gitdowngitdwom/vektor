"""Puts links to files of other runs into a run, as `links` does in the job lists for the Mac. For job files on a rented card (cloud.py), where every step is one of our scripts.

    python3 -I links.py --out runs/converse-seven converse/chains.pt converse/first.pt converse-2/composed.pt
"""
import argparse, os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("files", nargs="+", help="such as converse/chains.pt")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in args.files:
        if not (out.parent / f).exists():
            raise SystemExit(f"{out.parent / f} is not there")
        at = out / Path(f).name
        if not at.exists():
            if at.is_symlink():   # (it led to a file that is gone)
                at.unlink()
            os.symlink(Path("..") / f, at)
    print(f"{out}: {len(args.files)} files of other runs", flush=True)


if __name__ == "__main__":
    main()
