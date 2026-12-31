# 31 December: the rival for the bigger Qwen that asks: the same one does everything by itself, step by step, and practises it as the small one did (jobs/alone-mac.sh; Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
BIG="--run runs/converse-big-3 --alone runs/alone-big"
# it begins without the reader's practice that the small one had already; that one had learned nearly everything after 500 to 1,500 steps
gpu alone-big-learn alone.py --out runs/alone-big --who R --run runs/converse-big-3 --start "" --plain ${PLAIN:-700} --look 500 --steps ${STEPS:-3000}
for w in "names and signs" "a sentence"; do gpu "threads-alone-big-${w// /-}" threads.py --out "runs/threads-alone-big-${w// /-}" ${=BIG} --with-words --modes plan --width 1 --ways "$w"; done
# by the stopwatch (nothing else may run on this Mac)
gpu pace-sure-alone-big pace_sure.py --out runs/pace-sure-alone-big --converse runs/converse-big-3 --alone runs/alone-big --with-words --ways "a sentence;names and signs" --sure runs/threads-alone-big-a-sentence,runs/threads-alone-big-names-and-signs
wait
echo "alone-big-mac done"
