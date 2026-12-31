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
[ -e runs/threads-knows-a-sentence/results.json ] || gpu threads-knows-a-sentence threads.py --out runs/threads-knows-a-sentence --knows runs/knows --with-words --modes plan --width 1 --ways "a sentence"
# with the signs of another question, and among all 21,100 passages
gpu threads-knows-others threads.py --out runs/threads-knows-others --knows runs/knows --with-words --modes plan --width 1 --ways "names and signs" --sure runs/threads-knows-names-and-signs --signs others
for w in "names and signs" words "a sentence"; do gpu "threads-knows-library-${w// /-}" threads.py --out "runs/threads-knows-library-${w// /-}" --knows runs/knows --with-words --library --modes plan --width 1 --ways "$w"; done
# by the stopwatch (nothing else may run on this Mac)
gpu pace-sure-knows pace_sure.py --out runs/pace-sure-knows --knows runs/knows --with-words --ways "a sentence;words;names and signs" --sure runs/threads-knows-names-and-signs,runs/threads-knows-words,runs/threads-knows-a-sentence
fi
if [ $part = 3 ]; then
# 600 questions that people wrote (HotpotQA): they share no steps, so they can tell whether the signs still help when both know the question. And the lone Qwen on them
KNOWN=runs/threads-knows-names-and-signs,runs/threads-knows-words
for w in "names and signs" words; do gpu "threads-knows-other-${w// /-}" threads.py --out "runs/threads-knows-other-${w// /-}" --run runs/converse-other --knows runs/knows --with-words --modes plan --width 1 --sure $KNOWN --ways "$w"; done
gpu threads-alone-other-names-and-signs threads.py --out runs/threads-alone-other-names-and-signs --run runs/converse-other --alone runs/alone --with-words --modes plan --width 1 --sure runs/threads-alone-names-and-signs --ways "names and signs"
fi
if [ $part = 4 ]; then
# the rivals for that: both know the question, and Qwen writes an English sentence; and it gets the signs of another question
[ -e runs/threads-knows-a-sentence/results.json ] || gpu threads-knows-a-sentence threads.py --out runs/threads-knows-a-sentence --knows runs/knows --with-words --modes plan --width 1 --ways "a sentence"
gpu threads-knows-other-a-sentence threads.py --out runs/threads-knows-other-a-sentence --run runs/converse-other --knows runs/knows --with-words --modes plan --width 1 --sure runs/threads-knows-a-sentence --ways "a sentence"
gpu threads-knows-other-others threads.py --out runs/threads-knows-other-others --run runs/converse-other --knows runs/knows --with-words --modes plan --width 1 --sure runs/threads-knows-names-and-signs --ways "names and signs" --signs others
fi
if [ $part = 5 ]; then
# the same three passages for both ways: SmolLM2 looks for them with the words alone, and only for the answer it hears the signs as well. So all that is different in the first step are 16 bytes
gpu threads-knows-same-names-and-signs threads.py --out runs/threads-knows-same-names-and-signs --knows runs/knows --with-words --modes plan --width 1 --finds words --ways "names and signs"
gpu threads-knows-other-same-names-and-signs threads.py --out runs/threads-knows-other-same-names-and-signs --run runs/converse-other --knows runs/knows --with-words --modes plan --width 1 --finds words --sure runs/threads-knows-same-names-and-signs --ways "names and signs"
fi
wait
echo "knows-mac $part done"
