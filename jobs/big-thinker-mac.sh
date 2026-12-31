# (Not run like this: in the afternoon of 31 December it turned out that a finger is worth as much as a memory, see jobs/big-points-mac.sh)
# 31 December, for the night: does it pay when the one that thinks is bigger? Qwen2.5-1.5B is three times as big as the small one and four times as big as SmolLM2. It makes no plans (the small one's are as good), but it answers at every step:
# once from the passages that it reads itself, once from SmolLM2's memory of them. Both begin from nothing and practise the same, with the same passages in the same order (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
part=${1:-1}
BIG=S:R:runs/soup-big/maps-trained.pt STEPS=${STEPS:-2000}
NOTHING_YET='--who R --step --one-way --look 500'
tests() { gpu threads-$1 --after runs/$1-learn.log threads.py --out runs/threads-$1 --alone runs/$1 --step --with-words --modes plan --width 1 --ways "names and signs"
gpu threads-$1-other --after runs/$1-learn.log --after runs/threads-$1.log threads.py --out runs/threads-$1-other --run runs/converse-other --alone runs/$1 --step --with-words --modes plan --width 1 --ways "names and signs" --sure runs/threads-$1; }

if [ $part = 1 ]; then   # it never reads
gpu big-borrowed-try-learn alone.py --out runs/big-borrowed-try ${=NOTHING_YET} --start "" --steps 6 --watched 16 --memory $BIG --maps-learn 2e-4   # (does it fit?)
gpu big-borrowed-learn --after runs/big-borrowed-try-learn.log alone.py --out runs/big-borrowed ${=NOTHING_YET} --start "" --steps $STEPS --memory $BIG --maps-learn 2e-4
tests big-borrowed
fi
if [ $part = 2 ]; then   # it reads everything itself
gpu big-alone-learn alone.py --out runs/big-alone ${=NOTHING_YET} --start "" --steps $STEPS --plain 700
tests big-alone
fi
if [ $part = 3 ]; then   # by the stopwatch (nothing else may run on this Mac)
for r in big-borrowed big-alone; do gpu pace-$r --after runs/threads-$r.log pace_sure.py --out runs/pace-$r --alone runs/$r --step --with-words --ways "names and signs" --sure runs/threads-$r; done
fi
wait
echo "big-thinker-mac $part done"
