# 30 December: how much is there to gain from asking better? In every step of its plan Qwen says exactly what is due there, and SmolLM2, or Qwen itself, reads and answers (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
gpu threads-due-a-sentence threads.py --out runs/threads-due-a-sentence --due --with-words --modes plan --width 1 --ways "a sentence"
gpu threads-due-alone-a-sentence threads.py --out runs/threads-due-alone-a-sentence --due --alone runs/alone --with-words --modes plan --width 1 --ways "a sentence"
wait
echo "due-mac done"
