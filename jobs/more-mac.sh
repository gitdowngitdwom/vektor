# 31 December: the close comparisons once more, with the 1,817 questions of MuSiQue's dev set that no test has seen so far (more_questions.py). How sure it is of an answer everybody has learned before (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
[ -e runs/converse-more/chains.pt ] || python3 -I more_questions.py --out runs/converse-more
more() { name=$1; shift; gpu threads-more-$name threads.py --out runs/threads-more-$name --run runs/converse-more --with-words --modes plan --width 1 "$@"; }
more knows-names-and-signs --knows runs/knows --sure runs/threads-knows-names-and-signs --ways "names and signs"
more knows-words --knows runs/knows --sure runs/threads-knows-words --ways words
more names-and-signs --speaks runs/one-look --sure runs/threads-signs --ways "names and signs"
more alone-names-and-signs --alone runs/alone --sure runs/threads-alone-names-and-signs --ways "names and signs"
more a-sentence --speaks runs/one-look --sure runs/threads-plan --ways "a sentence"
more words --speaks runs/one-look --sure runs/threads-plan --ways words
wait
echo "more-mac done"
