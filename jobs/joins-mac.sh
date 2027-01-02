# The night to 2 January: Qwen2.5-7B joins the conversation, and nothing in it changes (joins.py). It looks at a question once; small maps read from its states which words it points at and which signs it sends; SmolLM2 goes through the folder with that, and the big one reads what was found (scout.py). Then only the big one and SmolLM2 are left
#   zsh jobs/joins-mac.sh 1      # the big one looks at 5,000 questions, and at those of the tests; the maps learn
#   zsh jobs/joins-mac.sh 2      # SmolLM2 follows its plans, people's questions and those that were put together (SET=other or SET=old: only one of them)
#   zsh jobs/joins-mac.sh 3      # the big one reads what was found
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-} EVERY=${EVERY:-1} M=../mlx-env/bin
big() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} $after -- "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
part=${1:-1} S="names and signs"
if [ $part = 1 ]; then
[ -e runs/joins/small.pt ] || big joins-prepare python3 -I -u joins.py --prepare --out runs/joins
[ -e runs/joins/where.json ] || big joins-look --after runs/joins-prepare.log $M/python -I -u joins.py --look --out runs/joins
big joins-learn --after runs/joins-look.log python3 -I -u joins.py --learn --out runs/joins
fi
for s in -other ""; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
if [ $part = 2 ]; then
big threads-seven-tree$s --after runs/joins-learn.log python3 -I -u threads.py --out runs/threads-seven-tree$s --run runs/converse-people$s --says runs/joins/said.pt --quotes --with-words --modes plan --passages 5 --width 4 --at-end 6 --nods 2 --around 2 \
  --knows runs/people-both --beside runs/people-alone --trusts runs/ten-people --sure runs/nods-people --ways "$S"
fi
if [ $part = 3 ]; then
big scout-seven$s --after runs/threads-seven-tree$s.log zsh -c "python3 -I scout.py --make runs/threads-seven-tree$s --out runs/scout-seven$s; $M/python -I -u scout.py --read runs/scout-seven$s --every $EVERY --with-shots runs/scout-shots.json --see 'finds'"
fi
done
wait
echo "joins-mac $part done"
