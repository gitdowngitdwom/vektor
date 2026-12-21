#!/bin/sh
# Vektor words, part 1: train the FSQ codec between v15a's Qwen writer and SmolLM2 reader (both frozen).
# Usage: sh runs/fsq-jobs/sweep.sh JOBNAME LEVELS...   (e.g. 3x3 3x4; a suffix "+RS" also lets SmolLM2's reader adapt)
# This file is read when the GPU job starts, so it can be edited until then. Runs that already have
# metrics.json are skipped. Without runs/fsq-jobs/GO it exits at once (nothing loaded).
cd "$(dirname "$0")/../.." || exit 2
[ -f runs/fsq-jobs/GO ] || { echo "fsq job $1: no GO file, exiting"; exit 3; }
STEPS=$(cat runs/fsq-jobs/STEPS 2>/dev/null || echo 1000)
job=$1; shift
# runs/fsq-jobs/$job.list, if present, replaces the levels given on the command line (one line, spaces)
[ -f runs/fsq-jobs/$job.list ] && set -- $(cat runs/fsq-jobs/$job.list)
for spec in "$@"; do
  case $spec in
    *+RS) L=${spec%+RS}; out=runs/fsq-$L-rs; learn="C RS" ;;
    *)    L=$spec;       out=runs/fsq-$L;    learn="C" ;;
  esac
  [ -f $out/metrics.json ] && { echo "skip $out"; continue; }
  echo "$(date +%H:%M:%S) job $job: $out ($learn, $STEPS steps)"
  python3 -u hub.py --fsq $L --learn $learn --pairs 'Q>S' --eval-pairs 'Q>S' --align-steps 0 \
      --recon-frac 0.25 --steps $STEPS --out $out > $out.log 2>&1
  echo "$(date +%H:%M:%S) job $job: $out exit $?"
done
