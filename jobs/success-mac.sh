# The night to 2 January: nobody tells Qwen any more what to point at. Before the practice the two try out what leads to the right answer (success.py), and that is what they practise, on steps that they know and on 12,000 new ones of questions that people wrote, for which
# nobody has written an English question. They go on from what they learned in the afternoon (jobs/people-mac.sh). Then the small Qwen that does everything by itself practises the same steps (Mac, one after the other)
#   zsh jobs/success-mac.sh 0      # the questions (people.py --make)
#   zsh jobs/success-mac.sh 1      # they practise
#   zsh jobs/success-mac.sh 2      # how sure they are then, and the tree, for both kinds of questions
#   zsh jobs/success-mac.sh 3      # the lone Qwen, three passages: four threads, and one
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (as in points-mac.sh)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$CPU" ]; then nice -n 15 python3 -I -u "$@" --free --cpu > $log 2>&1
elif [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
links() { d=runs/$1; mkdir -p $d; shift; for f in "$@"; do [ -e $d/$(basename $f) ] || ln -sf ../$f $d/$(basename $f); done; }
part=${1:-1} STEPS=${STEPS:-2000} FRESH=${FRESH:-6000}
links success-from converse-3/chains.pt converse-3/first.pt converse-3/goals.pt converse-3/composed.pt converse-3/further.pt; ln -sfn ../people-both/asker.pt runs/success-from/asker.pt
links converse-success converse/chains.pt converse/places.pt converse/knower.pt converse/results.json; ln -sfn ../success/asker.pt runs/converse-success/asker.pt
links converse-success-other converse-other/chains.pt converse-other/places.pt converse/knower.pt converse/results.json; ln -sfn ../success/asker.pt runs/converse-success-other/asker.pt
S="names and signs"
MORE="--people runs/people --fresh runs/people-more:6000:$FRESH --share 0.67"
if [ $part = 0 ]; then
[ -e runs/people-more/chains.pt ] || python3 -I people.py --out runs/people-more --make --many 40000
fi
if [ $part = 1 ]; then
BOTH="--run runs/success-from --speaks runs/people-both --questions runs/one-look --many-whole 5000 --knows --with-words --success 0.3 --hears two"
links success one-look/whole.pt one-look/sentences.pt; links success-try one-look/whole.pt one-look/sentences.pt
[ -n "$TRIED" ] || gpu success-try-learn onelook.py --out runs/success-try ${=BOTH} --people runs/people --fresh runs/people-more:6000:20 --share 0.67 --steps 8 --look 8 --watched 16      # (does it fit?)
gpu success-learn --after runs/success-try-learn.log onelook.py --out runs/success ${=BOTH} ${=MORE} --steps $STEPS --look 500
gpu success-alone-learn --after runs/success-learn.log alone.py --out runs/success-alone --run runs/converse-success --start runs/people-alone --success runs/success ${=MORE} --steps $STEPS --look 500
fi
WHO="--knows runs/success --beside runs/success-alone --trusts runs/ten-success"
if [ $part = 2 ]; then
PLAN="--quotes --with-words --modes plan --width 1" TREE="--quotes --with-words --modes plan --passages 5 --width 4 --at-end 6 --nods 2 --around 2"
gpu ten-success --after runs/success-alone-learn.log threads.py --out runs/ten-success --run runs/converse-success --only-watched --passages 10 ${=PLAN} --knows runs/success --ways "$S"
gpu nods-success --after runs/ten-success.log threads.py --out runs/nods-success --run runs/converse-success --only-watched ${=PLAN} --passages 5 --nods 2 --around 2 ${=WHO} --ways "$S"
gpu threads-success-tree-other --after runs/nods-success.log threads.py --out runs/threads-success-tree-other --run runs/converse-success-other ${=TREE} ${=WHO} --sure runs/nods-success --ways "$S"
gpu threads-success-tree --after runs/nods-success.log threads.py --out runs/threads-success-tree --run runs/converse-success ${=TREE} ${=WHO} --sure runs/nods-success --ways "$S"
fi
if [ $part = 3 ]; then
L="--with-words --modes plan --alone runs/success-alone"
gpu lone-success --after runs/success-alone-learn.log threads.py --out runs/lone-success --run runs/converse-success --only-watched ${=L} --ways "$S"
gpu threads-success-alone-four-other --after runs/lone-success.log threads.py --out runs/threads-success-alone-four-other --run runs/converse-success-other ${=L} --width 4 --sure runs/lone-success --ways "$S"
gpu threads-success-alone-four --after runs/lone-success.log threads.py --out runs/threads-success-alone-four --run runs/converse-success ${=L} --width 4 --sure runs/lone-success --ways "$S"
gpu threads-success-alone-other --after runs/lone-success.log threads.py --out runs/threads-success-alone-other --run runs/converse-success-other ${=L} --width 1 --sure runs/lone-success --ways "$S"
gpu threads-success-alone --after runs/lone-success.log threads.py --out runs/threads-success-alone --run runs/converse-success ${=L} --width 1 --sure runs/lone-success --ways "$S"
fi
wait
echo "success-mac $part done"
