# 31 December: skim many, read one. What does each of them offer from the ten best passages of every step, and how sure is it? Only the single steps of the watched questions; what follows from it is worked out afterwards (skim.py) (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; --next: before these, too; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
ten() { n=$1; shift; gpu ten-$n threads.py --out runs/ten-$n --only-watched --passages 10 --quotes --with-words --modes plan --width 1 --ways "names and signs" "$@"; }
ten borrowed --alone runs/borrowed --step   # Qwen remembers what SmolLM2 has read
ten reads --alone runs/alone                # Qwen reads
ten knows --knows runs/knows                # SmolLM2 has read them, hears the question and answers itself
wait
echo "skim-mac done"
