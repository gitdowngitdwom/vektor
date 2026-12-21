#!/bin/sh
# Vektor words, part 3: one FSQ codec shared by both models' self-loops, halves trained apart (SmolLM2 learns
# to write via S>S, Qwen to read via Q>Q, the codec learns in both), then S>Q on first contact.
# The h1c recipe (300 align + 3000 steps, recon 0.25) in two GPU jobs of 1500 steps each (each under ~30 min):
#   sh runs/fsq-jobs/shared.sh 1     # align 300 + 1500 steps          -> runs/fsq-shared-5x8-part1
#   sh runs/fsq-jobs/shared.sh 2     # 1500 more steps from part 1     -> runs/fsq-shared-5x8, then vektor_words.py dict
# Part 2 restarts hub.py's learning-rate schedule (warmup + cosine). Read at job start; needs runs/fsq-jobs/GO3.
cd "$(dirname "$0")/../.." || exit 2
[ -f runs/fsq-jobs/GO3 ] || { echo "fsq shared: no GO3 file, exiting"; exit 3; }
L=$(cat runs/fsq-jobs/SHARED_LEVELS 2>/dev/null || echo 5x8)
A=runs/fsq-shared-$L-part1; B=runs/fsq-shared-$L
if [ "$1" = 1 ]; then
  [ -f $A/metrics.json ] && { echo "skip $A"; exit 0; }
  echo "$(date +%H:%M:%S) shared part 1: $A"
  python3 -u hub.py --fsq $L --learn C WS RQ --pairs 'S>S' 'Q>Q' --align-steps 300 --recon-frac 0.25 \
      --steps 1500 --eval-n 100 --seed 24 --out $A > $A.log 2>&1
  echo "$(date +%H:%M:%S) exit $?"
else
  [ -f $A/metrics.json ] || { echo "part 1 not finished ($A)"; exit 4; }
  if [ ! -f $B/metrics.json ]; then
    echo "$(date +%H:%M:%S) shared part 2: $B"
    python3 -u hub.py --init-hub $A --fsq $L --learn C WS RQ --pairs 'S>S' 'Q>Q' --align-steps 0 \
        --recon-frac 0.25 --steps 1500 --seed 25 --out $B > $B.log 2>&1
    echo "$(date +%H:%M:%S) exit $?"
  fi
  [ -f $B/metrics.json ] && python3 -u vektor_words.py dict $B --writers Q S --surgery 'S>Q' 'Q>Q' > $B.dict.log 2>&1
  echo "$(date +%H:%M:%S) dict exit $?"
fi
