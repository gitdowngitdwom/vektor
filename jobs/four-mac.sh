# 1 January: the tree (SmolLM2 follows four threads by itself, Qwen nods once at the end) got 54.0% of people's questions, 7.5 points more than a nod at every step of one thread. Is it the four threads? Then whoever works alone may have four threads, too:
# the lone Qwen reads its passages at every step of every thread itself. Three passages, as in its best run on these questions, and the odds from there (threads.py --width 4)
#   CPU=1 zsh jobs/four-mac.sh 1      # the questions that people wrote
#   CPU=1 zsh jobs/four-mac.sh 2      # the questions that were put together from single ones
#   zsh jobs/four-mac.sh 3            # and SmolLM2 with a nod at every step of every thread
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (as in points-mac.sh)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$CPU" ]; then nice -n 15 python3 -I -u "$@" --free --cpu > $log 2>&1
elif [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
part=${1:-1}
PLAN="--with-words --modes plan --width 4"
if [ $part = 1 ]; then
gpu threads-alone-four-other threads.py --out runs/threads-alone-four-other --run runs/converse-other --alone runs/alone ${=PLAN} --ways "names and signs" --sure runs/threads-alone-names-and-signs
fi
if [ $part = 2 ]; then
gpu threads-alone-four threads.py --out runs/threads-alone-four --run runs/converse-3 --alone runs/alone ${=PLAN} --ways "names and signs" --sure runs/threads-alone-names-and-signs
fi
if [ $part = 3 ]; then
NOD="--passages 5 --quotes --knows runs/knows --beside runs/alone --trusts runs/ten-knows --nods 2 --around 2 --sure runs/threads-nods"
gpu threads-nods-four-other threads.py --out runs/threads-nods-four-other --run runs/converse-other ${=PLAN} ${=NOD} --ways "names and signs"
gpu threads-nods-four threads.py --out runs/threads-nods-four --run runs/converse-3 ${=PLAN} ${=NOD} --ways "names and signs"
fi
wait
echo "four-mac $part done"
