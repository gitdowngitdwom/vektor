# the evening of 24 December: 16 of the tracks spell the word pieces exactly, the others carry the thought (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
gpu() { python3 gpu_lock.py -- python3 -I -u "$@"; }
papers() { gpu library.py --out runs/library-papers-small-given-$1 --memory S:Q:runs/soup-book/maps-trained.pt --folder data/papers --sizes 10 --ways "given: memory" ${@:2}; }
# untrained: does exact spelling help with names and numbers in the ten full papers?
papers fixed-256 --line fixed:256
papers fixed-240-words --line fixed:240 --words 16
papers fixed-128 --line fixed:128
papers fixed-112-words --line fixed:112 --words 16
# learned, in the new one-piece training
gpu own.py --out runs/own-words --words 16 --widths 48,112,240 --lr 8e-4 --steps 2800 --at-once 1 > runs/own-words.log 2>&1
gpu protocol.py --out runs/own-words --score --words 16 --widest 240 --tracks 48,112,240 --lines none,10,5,0 > runs/own-words-score.log 2>&1
papers own-240-words --line runs/own-words/line.pt:240 --words 16
papers own-112-words --line runs/own-words/line.pt:112 --words 16
# the fair control: the same new training without spelling
gpu own.py --out runs/own-plain --widths 64,128,256 --lr 8e-4 --steps 2800 --at-once 1 > runs/own-plain.log 2>&1
gpu protocol.py --out runs/own-plain --score --widest 256 --tracks 64,128,256 --lines none,10,5,0 > runs/own-plain-score.log 2>&1
papers own-256 --line runs/own-plain/line.pt:256
papers own-128 --line runs/own-plain/line.pt:128
echo "all done"
