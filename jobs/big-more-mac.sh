# 31 December: the bigger Qwen asks (jobs/big-mac.sh), and what follows from this morning: the question is known to both, people's questions, and the small Qwen as the reader. Nothing is practised for it: the reader of knows.py has
# learned with the small Qwen's signs, and the bigger one speaks the same ones (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
links() { d=runs/$1; mkdir -p $d; shift; for f in "$@"; do [ -e $d/$(basename $f) ] || ln -sf ../$f $d/$(basename $f); done; }
[ -e runs/one-look-big/asker.pt ] || exit 1
links converse-other-big converse-other/chains.pt converse-other/places.pt converse-other/knower.pt converse-other/results.json one-look-big/asker.pt
PLAN="--with-words --modes plan --width 1"
part=${1:-1}

if [ $part = 1 ]; then
# about the folders of MuSiQue: SmolLM2 knows the question, too; and the small Qwen reads by itself, with the bigger one's plan
for w in "names and signs" words; do gpu "threads-big-knows-${w// /-}" threads.py --out "runs/threads-big-knows-${w// /-}" --run runs/converse-big-3 --knows runs/knows ${=PLAN} --ways "$w"; done
gpu threads-big-alone-small threads.py --out runs/threads-big-alone-small --run runs/converse-big-3 --alone runs/alone ${=PLAN} --ways "names and signs"
fi

if [ $part = 2 ]; then
# people's questions
for w in "names and signs" "a sentence" words; do gpu "threads-big-other-${w// /-}" threads.py --out "runs/threads-big-other-${w// /-}" --run runs/converse-other-big --speaks runs/one-look-big ${=PLAN} --sure "runs/threads-big-${w// /-}" --ways "$w"; done
for w in "names and signs" words; do gpu "threads-big-knows-other-${w// /-}" threads.py --out "runs/threads-big-knows-other-${w// /-}" --run runs/converse-other-big --knows runs/knows ${=PLAN} --sure "runs/threads-big-knows-${w// /-}" --ways "$w"; done
gpu threads-big-alone-small-other threads.py --out runs/threads-big-alone-small-other --run runs/converse-other-big --alone runs/alone ${=PLAN} --sure runs/threads-big-alone-small --ways "names and signs"
fi
wait
echo "big-more-mac $part done"
