# 29 December: whole conversations, everything from one look (Mac, one after the other; part 1 in the afternoon, part 2 in the night)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
gpu() { log=runs/$1.log; shift; python3 gpu_lock.py -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; }
links() { d=runs/$1; mkdir -p $d; shift; for f in "$@"; do [ -e $d/$(basename $f) ] || ln -s ../$f $d/$(basename $f); done; }
part=${1:-2}

if [ $part = 1 ]; then
# longer questions from steps that are known, further questions of two steps, and Qwen practises on: names and both kinds of signs from one look
links converse-2 converse/chains.pt converse/first.pt converse/places.pt converse/knower.pt converse/results.json
python3 -I chains.py
python3 -I converse.py --out runs/converse-2 --further --alike 200
gpu converse-2-ask converse.py --out runs/converse-2 --ask --start runs/converse --teach runs/together-three --wider 64 --further --composed --longer --nothing 0.2 --rounds 1 --lr 2e-4 --point 3 --quick --seed 1 --look 565
gpu goes-wrong-2 goes_wrong.py --out runs/goes-wrong-2 --run runs/converse-2
gpu converse-2-folder converse.py --out runs/converse-2 --converse --folder --speaks runs/together-three
# both practise conversations together, with plans among them
gpu one-look-write onelook.py --out runs/one-look --run runs/converse-2 --write
gpu one-look onelook.py --out runs/one-look --run runs/converse-2 --speaks runs/together-three --many-whole 5000 --steps 4000 --look 500
fi

if [ $part = 2 ]; then
links converse-3 converse/chains.pt converse/places.pt converse/knower.pt converse/results.json one-look/asker.pt
links one-look together-three/thinker.pt together-three/questions.pt together-three/found.pt
WAYS="a sentence;words;names and signs"
# where do turns go wrong now; whole conversations about a folder, turn by turn, and with the whole plan said at once
gpu goes-wrong-3 goes_wrong.py --out runs/goes-wrong-3 --run runs/converse-3 --speaks runs/one-look
gpu converse-3-folder converse.py --out runs/converse-3 --converse --folder --speaks runs/one-look --ways "$WAYS"
gpu converse-3-at-once converse.py --out runs/converse-3 --converse --folder --speaks runs/one-look --at-once --ways "$WAYS"
# does it matter what the signs say? The signs of another question, and signs that say nothing, behind the same names
for s in others none; do gpu converse-3-at-once-$s converse.py --out runs/converse-3 --converse --folder --speaks runs/one-look --at-once --ways "names and signs" --signs $s; done
# all the words that Qwen points at, and the signs beside them
gpu converse-3-at-once-words converse.py --out runs/converse-3 --converse --folder --speaks runs/one-look --at-once --ways "names and signs" --with-words
# how long it takes (nothing else should run beside the stopwatch)
gpu pace-one-look pace.py --out runs/pace-one-look --converse runs/converse-3 --speaks runs/one-look --plan --with-words --ways "$WAYS"
# SmolLM2 takes the answer that it is surest of, for every way of asking (first how sure it is is learned from the watched questions)
gpu threads-signs threads.py --out runs/threads-signs --run runs/converse-3 --speaks runs/one-look --with-words --modes plan --width 1 --ways "names and signs"
gpu threads-plan threads.py --out runs/threads-plan --run runs/converse-3 --speaks runs/one-look --modes plan --width 1 --ways "a sentence;words"
gpu pace-sure pace_sure.py --out runs/pace-sure --converse runs/converse-3 --speaks runs/one-look --with-words --sure runs/threads-signs,runs/threads-plan --finish
# (more practice with words and signs: jobs/beside-mac.sh; what came after this: jobs/night-mac.sh)
gpu sure-gather sure.py --out runs/sure --gather --with-words
python3 -I sure.py --out runs/sure --learn
gpu reach reach.py --out runs/reach --run runs/converse-4 --speaks runs/one-look-words --reaches 0,1
gpu converse-other-make other_talks.py --out runs/converse-other --run runs/converse-3
fi
