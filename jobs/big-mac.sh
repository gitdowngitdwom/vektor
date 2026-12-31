# 30 December: a bigger Qwen asks (1.5 instead of 0.5 billion numbers). It learns the signs that the two small ones have made; the knower stays the same (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
links() { d=runs/$1; mkdir -p $d; shift; for f in "$@"; do [ -e $d/$(basename $f) ] || ln -sf ../$f $d/$(basename $f); done; }
part=${1:-1}

if [ $part = 1 ]; then
# it practises to ask, for 1,000 steps without signs; then it practises together with SmolLM2, all the pointed words beside the signs
# (31 December: the first try of the second practice ran out of memory after 16 steps: the bigger Qwen kept every step of its reading, and one step without enough memory was never freed. Both are repaired in onelook.py and reply.py)
links converse-big converse/chains.pt converse/first.pt converse-2/composed.pt converse-2/further.pt converse-2/goals.pt
[ -e runs/converse-big/asker.pt ] || gpu converse-big-ask converse.py --out runs/converse-big --ask --who R --teach runs/together-three --signs-after 1000 --plans 0.5 --further --composed --longer --nothing 0.2 --point 3 --plain 1400 --parts-of 4 --look 565 ${=STEPS}
[ -e runs/converse-big/asker.pt ] || exit 1
links one-look-big one-look/sentences.pt one-look/whole.pt together-three/thinker.pt together-three/questions.pt together-three/found.pt
gpu one-look-big onelook.py --out runs/one-look-big --run runs/converse-big --speaks runs/one-look --many-whole 5000 --steps 1000 --look 250 --plain 800 --with-words
fi

WAYS="a sentence;words;names and signs"
links converse-big-3 converse/chains.pt converse/places.pt converse/knower.pt converse/results.json one-look-big/asker.pt
if [ $part = 2 ]; then
# whole plans, and SmolLM2 takes the answer that it is surest of (every way in a run of its own: the card runs out of memory otherwise)
for w in "names and signs" "a sentence" words; do gpu "threads-big-${w// /-}" threads.py --out "runs/threads-big-${w// /-}" --run runs/converse-big-3 --speaks runs/one-look-big --with-words --modes plan --width 1 --ways "$w"; done
# with the stopwatch (nothing else may run on this Mac)
gpu pace-sure-big pace_sure.py --out runs/pace-sure-big --converse runs/converse-big-3 --speaks runs/one-look-big --with-words --sure runs/threads-big-names-and-signs,runs/threads-big-a-sentence,runs/threads-big-words
fi

if [ $part = 3 ]; then
# with the first answers, at once and turn by turn; and where single turns go wrong
gpu converse-big-at-once converse.py --out runs/converse-big-3 --converse --folder --speaks runs/one-look-big --at-once --with-words --ways "$WAYS"
gpu converse-big-folder converse.py --out runs/converse-big-3 --converse --folder --speaks runs/one-look-big --with-words --ways "$WAYS"
gpu goes-wrong-big goes_wrong.py --out runs/goes-wrong-big --run runs/converse-big-3 --speaks runs/one-look-big --with-words
# the rival of the same size: it reads the whole folder alone, as it was downloaded
links reads-big converse/chains.pt
gpu reads-big converse.py --out runs/reads-big --reads --who R
fi
wait
echo "big-mac $part done"
