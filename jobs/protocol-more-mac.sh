# afterwards: the fixed code on all 404 questions, the ten full papers with every memory sent over the learned line, and frames of four pieces with a gentler training
export HF_HUB_OFFLINE=1
python3 gpu_lock.py -- python3 -I -u library.py --out runs/library-papers-small-line-128 --memory S:Q:runs/soup-book/maps-trained.pt --folder data/papers --sizes 10 --ways "memories,given: memory" --line runs/protocol/line.pt:128 > runs/library-papers-small-line-128.log 2>&1
python3 gpu_lock.py -- python3 -I -u stream.py --out runs/stream-404 --test 96 --ways plain,noise:10,steps:3 > runs/stream-404.log 2>&1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
python3 gpu_lock.py -- python3 -I -u protocol.py --out runs/protocol-frames-gentle --start runs/protocol/line.pt --merge 4 --widest 256 --widths 256 --lr 1e-4 --steps 1000 > runs/protocol-frames-gentle.log 2>&1
python3 gpu_lock.py -- python3 -I -u protocol.py --out runs/protocol-frames-gentle --score --tracks 256 --lines none,10 > runs/protocol-frames-gentle-score.log 2>&1
# the fair control for the frames: the same extra training for the line with one frame per piece, 64 tracks
python3 gpu_lock.py -- python3 -I -u protocol.py --out runs/protocol-control-64 --start runs/protocol/line.pt --widest 64 --widths 64 --lr 1e-4 --steps 1000 > runs/protocol-control-64.log 2>&1
python3 gpu_lock.py -- python3 -I -u protocol.py --out runs/protocol-control-64 --score --tracks 64 --lines none,10 > runs/protocol-control-64-score.log 2>&1
