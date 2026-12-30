# 30 December: SmolLM2 knows the whole question, too, as one Qwen alone does. It practises that with the words and signs, with the words alone and with an English sentence; Qwen and the search stay as they are (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
part=${1:-1}

if [ $part = 1 ]; then
[ -e runs/knows/says.pt ] || gpu knows-gather knows.py --out runs/knows --gather
# (30 December: with --plain 1800, and the row length only guessed, 27 of 800 steps had too little memory. So from step 1,000 on LEARN=knows-learn-2 STEPS="--go-on --steps 600 --lr 1e-4 --lr-ear 1e-4 --plain 1800", counted exactly)
gpu ${LEARN:-knows-learn} knows.py --out runs/knows --learn ${=STEPS}
for w in "names and signs" words; do gpu "threads-knows-${w// /-}" threads.py --out "runs/threads-knows-${w// /-}" --knows runs/knows --with-words --modes plan --width 1 --ways "$w"; done
fi

if [ $part = 2 ]; then
gpu threads-knows-a-sentence threads.py --out runs/threads-knows-a-sentence --knows runs/knows --with-words --modes plan --width 1 --ways "a sentence"
# with the signs of another question, and among all 21,100 passages
gpu threads-knows-others threads.py --out runs/threads-knows-others --knows runs/knows --with-words --modes plan --width 1 --ways "names and signs" --sure runs/threads-knows-names-and-signs --signs others
for w in "names and signs" words "a sentence"; do gpu "threads-knows-library-${w// /-}" threads.py --out "runs/threads-knows-library-${w// /-}" --knows runs/knows --with-words --library --modes plan --width 1 --ways "$w"; done
# by the stopwatch (nothing else may run on this Mac)
gpu pace-sure-knows pace_sure.py --out runs/pace-sure-knows --knows runs/knows --with-words --ways "a sentence;words;names and signs" --sure runs/threads-knows-names-and-signs,runs/threads-knows-words,runs/threads-knows-a-sentence
fi
wait
echo "knows-mac $part done"
