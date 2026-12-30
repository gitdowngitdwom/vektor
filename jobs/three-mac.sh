# 30 December: SmolLM2 reads its three best passages together and answers once. It practises that; Qwen and the search stay as they are (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
gpu() { log=runs/$1.log; shift; python3 gpu_lock.py -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; }
# (before any practice: threads.py --out runs/threads-together-names-and-signs --together --with-words --modes plan --width 1 --ways "names and signs" --cpu)
gpu three-gather three.py --out runs/three --gather
[ -e runs/three/found.pt ] || exit 1
gpu three-learn three.py --out runs/three --learn
[ -e runs/three/answerer.pt ] || exit 1
for w in "names and signs" "a sentence" words; do gpu "threads-three-${w// /-}" threads.py --out "runs/threads-three-${w// /-}" --speaks runs/three --together --with-words --modes plan --width 1 --ways "$w"; done
for w in "names and signs" "a sentence"; do gpu "threads-three-library-${w// /-}" threads.py --out "runs/threads-three-library-${w// /-}" --speaks runs/three --together --with-words --library --modes plan --width 1 --ways "$w"; done
# by the stopwatch (nothing else may run on this Mac)
gpu pace-sure-three pace_sure.py --out runs/pace-sure-three --speaks runs/three --together --with-words --sure runs/threads-three-names-and-signs,runs/threads-three-a-sentence,runs/threads-three-words
echo "three-mac done"
