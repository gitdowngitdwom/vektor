# 30 December: one Qwen does everything by itself, step by step. It plans, searches, reads its three best passages and answers, and practises that as SmolLM2 has practised it (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
gpu() { log=runs/$1.log; shift; python3 gpu_lock.py -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; }
gpu alone-learn alone.py --out runs/alone
[ -e runs/alone/answerer.pt ] || exit 1
# about a folder, and among all 21,100 passages: with the words and signs of one look for the search and its own question for the reading, and with sentences that it writes for itself
for w in "names and signs" "a sentence"; do gpu "threads-alone-${w// /-}" threads.py --out "runs/threads-alone-${w// /-}" --alone runs/alone --with-words --modes plan --width 1 --ways "$w"; done
for w in "names and signs" "a sentence"; do gpu "threads-alone-library-${w// /-}" threads.py --out "runs/threads-alone-library-${w// /-}" --alone runs/alone --with-words --library --modes plan --width 1 --ways "$w"; done
# by the stopwatch (nothing else may run on this Mac)
gpu pace-sure-alone pace_sure.py --out runs/pace-sure-alone --alone runs/alone --with-words --ways "a sentence;names and signs" --sure runs/threads-alone-a-sentence,runs/threads-alone-names-and-signs
gpu pace-library-alone pace_sure.py --out runs/pace-library-alone --alone runs/alone --with-words --library --ways "a sentence;names and signs" --sure runs/threads-alone-library-a-sentence,runs/threads-alone-library-names-and-signs
echo "alone-mac done"
