# the night of 24 December: two models learn a protocol of their own (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
run() { python3 gpu_lock.py -- python3 -I -u protocol.py "$@"; }
run --out runs/protocol --widest 256 --widths 64,128,256 --lr 8e-4 --steps 2800 > runs/protocol.log 2>&1
run --out runs/protocol --score --widest 256 --tracks 64,128,256 --lines none,10,5,0 > runs/protocol-score.log 2>&1
run --out runs/protocol --score --fixed --widest 512 --tracks 64,128,256,512 --lines none,10 > runs/protocol-score-fixed.log 2>&1
run --out runs/protocol-pulses --start runs/protocol/line.pt --pulses --widest 512 --widths 512 --lr 8e-4 --steps 1200 > runs/protocol-pulses.log 2>&1
run --out runs/protocol-pulses --score --tracks 512 --lines none,0.02,0.05,0.1 > runs/protocol-pulses-score.log 2>&1
run --out runs/protocol-frames --start runs/protocol/line.pt --merge 4 --widest 512 --widths 512 --lr 5e-4 --steps 1200 > runs/protocol-frames.log 2>&1
run --out runs/protocol-frames --score --tracks 512 --lines none,10,5 > runs/protocol-frames-score.log 2>&1
