# 30 December, in the night: words and signs together, both practise that (1,000 steps more, from runs/one-look). All of it under one lock: python3 gpu_lock.py -- zsh beside-mac.sh <where the programs are>
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
P=${1:-.}
links() { d=runs/$1; mkdir -p $d; shift; for f in "$@"; do [ -e $d/$(basename $f) ] || ln -s ../$f $d/$(basename $f); done; }
run() { log=runs/$1.log; shift; python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; }
links converse-3 converse/first.pt converse-2/composed.pt converse-2/further.pt converse-2/goals.pt
links one-look-words one-look/sentences.pt one-look/whole.pt together-three/thinker.pt together-three/questions.pt together-three/found.pt
links converse-4 converse/chains.pt converse/places.pt converse/knower.pt converse/results.json one-look-words/asker.pt
run one-look-words $P/onelook.py --out runs/one-look-words --run runs/converse-3 --speaks runs/one-look --many-whole 5000 --steps 1000 --look 250 --with-words
[ -e runs/one-look-words/asker.pt ] || exit 1
run converse-4-at-once $P/converse.py --out runs/converse-4 --converse --folder --speaks runs/one-look-words --at-once --with-words --ways "names and signs;a sentence;words"
run converse-4-folder $P/converse.py --out runs/converse-4 --converse --folder --speaks runs/one-look-words --with-words --ways "names and signs"
echo "words-mac done"
