# 1 January: SmolLM2 follows four threads by itself, to the end of the plan, and Qwen nods only once, at the whole tree of answers (threads.py --at-end). Whole plans, first the 600 questions that were put together from single ones, then the 600 that people wrote
# (Mac, one after the other). And what a second opinion of the same Qwen is worth, when it asks itself in sentences: for the second set that was missing
#   zsh jobs/tree-mac.sh 1      # the small Qwen
#   zsh jobs/tree-mac.sh 2      # the bigger one
#   zsh jobs/tree-mac.sh 3      # the second opinion
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (as in points-mac.sh)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
part=${1:-1}
T="--passages 5 --quotes --with-words --modes plan --width 4 --knows runs/knows --trusts runs/ten-knows --nods 2 --around 2 --at-end 6"
if [ $part = 1 ]; then   # (the watched questions, too: from their trees it can be learned which end to believe)
gpu threads-tree threads.py --out runs/threads-tree ${=T} --ways "names and signs" --beside runs/alone --watched
gpu threads-tree-other --after runs/threads-tree.log threads.py --out runs/threads-tree-other --run runs/converse-other ${=T} --ways "names and signs" --beside runs/alone --sure runs/threads-tree
fi
if [ $part = 2 ]; then
gpu threads-big-tree threads.py --out runs/threads-big-tree --run runs/converse-big-3 ${=T} --ways "names and signs" --beside runs/big-alone --watched
gpu threads-big-tree-other --after runs/threads-big-tree.log threads.py --out runs/threads-big-tree-other --run runs/converse-big-other ${=T} --ways "names and signs" --beside runs/big-alone --sure runs/threads-big-tree
fi
if [ $part = 3 ]; then
gpu threads-alone-other-a-sentence threads.py --out runs/threads-alone-other-a-sentence --run runs/converse-other --alone runs/alone --with-words --modes plan --width 1 --ways "a sentence" --sure runs/threads-alone-a-sentence
fi
wait
echo "tree-mac $part done"
