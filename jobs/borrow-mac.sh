# 31 December: one Qwen plans and answers, but it never reads. SmolLM2 has read all passages, and its memory of them stands in their place (borrow.py). Beside it the same Qwen that reads the passages itself, with the same further practice (Mac, one after the other)
# (A first run, in which the maps stayed as they were, had too little memory and stopped after 680 of 1,500 steps; its state after 500 steps is runs/borrowed-500. Since then the memory is lent in blocks of few sizes.)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
part=${1:-1}
MAPS=S:Q:runs/soup-book/maps-trained.pt
# both know at which step of their plan they are; whole plans about a folder, first the questions that were put together from single ones, then those that people wrote
tests() { gpu threads-$1 --after runs/$1-learn.log threads.py --out runs/threads-$1 --alone runs/$1 --step --with-words --modes plan --width 1 --ways "names and signs"
gpu threads-$1-other --after runs/$1-learn.log --after runs/threads-$1.log threads.py --out runs/threads-$1-other --run runs/converse-other --alone runs/$1 --step --with-words --modes plan --width 1 --ways "names and signs" --sure runs/threads-$1; }

if [ $part = 1 ]; then   # what was wrong with an answer goes back through the memory into small additions to the maps, too (all of their numbers at once, at 5e-5, did harm: runs/borrowed-all-of-the-maps-learn.log)
gpu borrowed-learn alone.py --out runs/borrowed --start runs/alone --step --one-way --steps ${STEPS:-1500} --plain 1100 --memory $MAPS --maps-learn 2e-4
tests borrowed
fi
if [ $part = 2 ]; then
gpu alone-step-learn alone.py --out runs/alone-step --start runs/alone --step --one-way --steps ${STEPS:-1500} --plain 1500
tests alone-step
fi
wait
echo "borrow-mac $part done"
