# 31 December: a rival that costs nothing. Both know the question, and SmolLM2 is told at which step of the plan it is ("Step: 1 of 2"). Do the signs say more than that? It practises it in all three ways of being asked alike (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
part=${1:-1}

if [ $part = 1 ]; then
# from where it stands (knows.py), 1,000 steps more; the words alone without the step practise on beside them
gpu step-learn knows.py --out runs/step --learn --step --start runs/knows --says runs/knows --steps ${STEPS:-1000} --plain 1200
P="--knows runs/step --with-words --modes plan --width 1"
for w in words "names and signs" "a sentence"; do gpu "threads-step-${w// /-}" --after runs/step-learn.log threads.py --out "runs/threads-step-${w// /-}" ${=P} --step --ways "$w"; done
# the questions that people wrote
for w in words "names and signs" "a sentence"; do gpu "threads-step-other-${w// /-}" --after runs/step-learn.log --after "runs/threads-step-${w// /-}.log" threads.py --out "runs/threads-step-other-${w// /-}" --run runs/converse-other ${=P} --step --ways "$w" --sure "runs/threads-step-${w// /-}"; done
# and what the further practice alone is worth: the words, and nobody says which step it is
gpu threads-step-other-words-untold --after runs/step-learn.log threads.py --out runs/threads-step-other-words-untold --run runs/converse-other ${=P} --ways words --sure runs/threads-knows-words
fi
if [ $part = 2 ]; then   # (part 1 without its practice and without words and signs; on 31 December these three had to wait until the bigger Qwen had practised)
P="--knows runs/step --with-words --modes plan --width 1"
gpu threads-step-a-sentence --after runs/step-learn.log threads.py --out runs/threads-step-a-sentence ${=P} --step --ways "a sentence"
gpu threads-step-other-a-sentence --after runs/threads-step-a-sentence.log threads.py --out runs/threads-step-other-a-sentence --run runs/converse-other ${=P} --step --ways "a sentence" --sure runs/threads-step-a-sentence
gpu threads-step-other-words-untold --after runs/step-learn.log threads.py --out runs/threads-step-other-words-untold --run runs/converse-other ${=P} --ways words --sure runs/threads-knows-words
fi
wait
echo "step-mac $part done"
