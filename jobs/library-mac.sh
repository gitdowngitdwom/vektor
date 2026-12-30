# 30 December: not a folder of some 20 passages but all 21,100 of the test. The two look for every step of a plan in all of them; Qwen alone reads the 20 that the same search finds with the whole question (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
gpu() { log=runs/$1.log; shift; python3 gpu_lock.py --front -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; }
library() { gpu "threads-library-${1// /-}" threads.py --out "runs/threads-library-${1// /-}" --run runs/converse-3 --speaks runs/one-look --with-words --library --modes plan --width 1 --ways "$1"; }
library "names and signs"
library "a sentence"
gpu solo-library solo.py --out runs/solo --test --library 20 --search runs/converse-3
library words
# by the stopwatch (nothing else may run on this Mac)
gpu pace-library pace_sure.py --out runs/pace-library --with-words --library --sure runs/threads-library-names-and-signs,runs/threads-library-a-sentence,runs/threads-library-words
gpu solo-pace-library solo.py --out runs/solo --pace --library 20 --search runs/converse-3
echo "library-mac done"
