# 2 January: the really big one never reads (big_memory.py). SmolLM2 reads a text, and Qwen2.5-7B takes over what it has in mind. Nothing else should run beside it, not even on the processor: the 16 GB of the Mac are just enough
#   zsh jobs/memory-mac.sh 1      # the maps in closed form, from 600 texts, and with them the 404 questions of December
#   zsh jobs/memory-mac.sh 2      # they practise: Wikipedia's questions, and what SmolLM2 has found for the practice questions of several steps (STEPS=1000)
#   zsh jobs/memory-mac.sh 3      # the 404 questions again, and every fourth question of the big one's exam: what was found, as text and as memory
export HF_HUB_OFFLINE=1
FRONT=${FRONT:-} M=../mlx-env/bin part=${1:-1}
big() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} $after -- "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
if [ $part = 1 ]; then
big big-memory-fit zsh -c "$M/python -I -u big_memory.py --fit ${TEXTS:-600} --out runs/big-memory && $M/python -I -u big_memory.py --ask --out runs/big-memory"
fi
if [ $part = 2 ]; then
big big-memory-practise --after runs/big-memory-fit.log $M/python -I -u big_memory.py --practise ${STEPS:-1000} --study runs/scout-study-0,runs/scout-study-1,runs/scout-study-2,runs/scout-study-3,runs/scout-study-4 --out runs/big-memory
fi
if [ $part = 3 ]; then
big big-memory-asked --after runs/big-memory-practise.log zsh -c "$M/python -I -u big_memory.py --ask --maps practised --ways memory,other --out runs/big-memory && $M/python -I -u big_memory.py --exam runs/scout-fresh,runs/scout-fresh-other --every 4 --maps practised --ways text,memory --name memory --out runs/big-memory"
fi
wait
echo "memory-mac $part done"
