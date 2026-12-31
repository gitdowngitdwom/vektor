# 31 December: one Qwen that does everything by itself, and from its plan to its reading not only words are left over: it feels its own signs. And it is told at which step of its plan it is, with and without the signs (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
part=${1:-1}
P="--knows runs/self --step --with-words --modes plan --width 1"

if [ $part = 1 ]; then
gpu self-learn knows.py --out runs/self --learn --step --who Q --start runs/alone --says runs/knows --steps ${STEPS:-1500} --lr 1e-4 --plain 2000
for w in words "names and signs"; do gpu "threads-self-${w// /-}" threads.py --out "runs/threads-self-${w// /-}" ${=P} --ways "$w"; done
# the questions that people wrote
for w in words "names and signs"; do gpu "threads-self-other-${w// /-}" threads.py --out "runs/threads-self-other-${w// /-}" --run runs/converse-other ${=P} --ways "$w" --sure "runs/threads-self-${w// /-}"; done
fi

if [ $part = 2 ]; then
# with the signs of another question, and among all 21,100 passages; then by the stopwatch (nothing else may run on this Mac)
gpu threads-self-others threads.py --out runs/threads-self-others ${=P} --ways "names and signs" --sure runs/threads-self-names-and-signs --signs others
for w in "names and signs" words; do gpu "threads-self-library-${w// /-}" threads.py --out "runs/threads-self-library-${w// /-}" ${=P} --library --ways "$w"; done
fi
wait
echo "self-mac $part done"
