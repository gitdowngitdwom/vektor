# By the stopwatch, one question at a time (pace_sure.py): 30 questions that were put together from single ones, ten each of two, three and four steps, and 30 that people wrote. Nothing else may run on this Mac meanwhile, on the processor neither
#   FRONT=--next zsh jobs/pace-mac.sh small      # the two, with one nod at the end (the tree) or at every step; and the small Qwen that does everything by itself, with four threads and with one
#   FRONT=--next zsh jobs/pace-mac.sh big        # the same with the bigger Qwen; in the tree it has the last word
#   FRONT=--next zsh jobs/pace-mac.sh people     # the small one, on people's questions
#   FRONT=--next zsh jobs/pace-mac.sh exam       # of these only the tree and the lone one with four threads
#   FRONT=--next zsh jobs/pace-mac.sh seven      # a really big one: it reads what was found, or the whole folder
#   FRONT=--next zsh jobs/pace-mac.sh practised  # both small ones after the practice with people's questions (jobs/people-mac.sh), on both kinds of questions, with four threads
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (as in points-mac.sh)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
W=(--with-words --ways "names and signs") S="--quotes --knows runs/knows --trusts runs/ten-knows --passages 5 --nods 2 --around 2" FOUR="--width 4 --at-end 6"
case $1 in
small)
gpu pace-tree pace_sure.py --out runs/pace-tree $W ${=S} ${=FOUR} --beside runs/alone --sure runs/threads-tree
gpu pace-alone-four pace_sure.py --out runs/pace-alone-four $W --alone runs/alone --width 4 --sure runs/threads-alone-names-and-signs --same-as runs/threads-alone-four
gpu pace-nods pace_sure.py --out runs/pace-nods $W ${=S} --beside runs/alone --sure runs/threads-nods
gpu pace-alone-three pace_sure.py --out runs/pace-alone-three $W --alone runs/alone --sure runs/threads-alone-names-and-signs;;
big)
B="--converse runs/converse-big-3"
gpu pace-big-tree pace_sure.py --out runs/pace-big-tree ${=B} $W ${=S} ${=FOUR} --last-word --beside runs/big-alone --sure runs/threads-big-nods
gpu pace-big-alone-four pace_sure.py --out runs/pace-big-alone-four ${=B} $W --quotes --alone runs/big-alone --step --width 4 --sure runs/threads-big-alone --same-as runs/threads-big-alone-four
gpu pace-big-alone pace_sure.py --out runs/pace-big-alone ${=B} $W --quotes --alone runs/big-alone --step --sure runs/threads-big-alone;;
people)
O="--converse runs/converse-other --many 90"   # (all of them take two steps, so that makes 30)
gpu pace-tree-other pace_sure.py --out runs/pace-tree-other ${=O} $W ${=S} ${=FOUR} --beside runs/alone --sure runs/threads-tree --same-as runs/threads-tree-other
gpu pace-alone-four-other pace_sure.py --out runs/pace-alone-four-other ${=O} $W --alone runs/alone --width 4 --sure runs/threads-alone-names-and-signs --same-as runs/threads-alone-four-other;;
seven)   # (the really big one, every twentieth question: what was found, and the whole folder; scout.py)
for s in "" -other; do log=runs/pace-seven$s.log
C=(../mlx-env/bin/python -I -u scout.py --read runs/scout-people$s --every 20 --name clock-7B --with-shots runs/scout-shots.json --see "finds;all")
if [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} -- $C > $log 2>&1 & sleep 2; else python3 gpu_lock.py -- $C > $log 2>&1; fi
done;;
exam)   # (the two of the exam's seventh expectation, as they were before the practice)
gpu pace-tree pace_sure.py --out runs/pace-tree $W ${=S} ${=FOUR} --beside runs/alone --sure runs/threads-tree
gpu pace-alone-four pace_sure.py --out runs/pace-alone-four $W --alone runs/alone --width 4 --sure runs/threads-alone-names-and-signs --same-as runs/threads-alone-four;;
practised)
for s in "" -other; do
O="--converse runs/converse-people$s"; [ -n "$s" ] && O="$O --many 90"
gpu pace-people-tree$s pace_sure.py --out runs/pace-people-tree$s ${=O} $W --quotes --knows runs/people-both --trusts runs/ten-people --passages 5 --nods 2 --around 2 ${=FOUR} --beside runs/people-alone --sure runs/nods-people --same-as runs/threads-people-tree$s
gpu pace-people-alone-four$s pace_sure.py --out runs/pace-people-alone-four$s ${=O} $W --alone runs/people-alone --width 4 --sure runs/lone-people --same-as runs/threads-people-alone-four$s
done;;
esac
wait
echo "pace-mac $1 done"
