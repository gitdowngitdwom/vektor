# 1 January: practice with questions that people wrote, and with both of their steps (people.py). Qwen and SmolLM2 go on practising together (onelook.py --people): what was wrong with SmolLM2's answer goes back into Qwen's signs, and the words and the sentences of Qwen have good
# examples of their own. Then the small Qwen that does everything by itself, and that looks where SmolLM2 points, gets the same number of steps with the same questions, and the same new plans (Mac, one after the other)
#   zsh jobs/people-mac.sh 1      # the questions: the bigger Qwen puts their steps into words, the small one checks them
#   zsh jobs/people-mac.sh 2      # they practise
#   zsh jobs/people-mac.sh 3      # whole plans: SmolLM2 points and Qwen answers; Qwen by itself
#   zsh jobs/people-mac.sh 4      # Qwen only nods
#   zsh jobs/people-mac.sh 5      # SmolLM2 answers by itself: words and signs, the words alone, an English sentence (CPU=1: on the processor)
#   zsh jobs/people-mac.sh 6      # what belongs to Qwen's new plans alone: the new plans, and both readers as they were
# and since the tree is the best way for these questions (threads.py --at-end, found at 7:00 on the same day):
#   zsh jobs/people-mac.sh 7      # how sure they are after the practice, then the tree for people's questions, and for the other 600
#   zsh jobs/people-mac.sh 8      # the lone Qwen, three passages: one thread, and four
#   zsh jobs/people-mac.sh 9      # the tree with the new plans, and both readers as they were
#   CPU=1 zsh jobs/people-mac.sh 11     # do the signs still matter after the practice? The tree with the pointed words alone (how sure both are then has to be learned anew)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (as in points-mac.sh)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$CPU" ]; then nice -n 15 python3 -I -u "$@" --free --cpu > $log 2>&1
elif [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
links() { d=runs/$1; mkdir -p $d; shift; for f in "$@"; do [ -e $d/$(basename $f) ] || ln -sf ../$f $d/$(basename $f); done; }
part=${1:-1} STEPS=${STEPS:-1000}
PLAN="--with-words --modes plan --width 1" S="names and signs"
# both NAME AFTER (and who answers): the 600 questions that were put together from single ones, where it is learned how sure an answer is; then the 600 that people wrote
both() { n=$1 a=$2; shift 2
gpu threads-people-$n --after $a threads.py --out runs/threads-people-$n --run runs/converse-people ${=PLAN} "$@"
gpu threads-people-$n-other --after runs/threads-people-$n.log threads.py --out runs/threads-people-$n-other --run runs/converse-people-other ${=PLAN} --sure runs/threads-people-$n "$@"; }
# who asks in the new plans (the links wait for it)
links converse-people converse/chains.pt converse/places.pt converse/knower.pt converse/results.json; ln -sfn ../people-both/asker.pt runs/converse-people/asker.pt
links converse-people-other converse-other/chains.pt converse-other/places.pt converse/knower.pt converse/results.json; ln -sfn ../people-both/asker.pt runs/converse-people-other/asker.pt

if [ $part = 1 ]; then
python3 -I people.py --out runs/people --make --many 12000
gpu people-steps people.py --out runs/people --asks --checks --says
fi
if [ $part = 2 ]; then
links people-both one-look/whole.pt one-look/sentences.pt
BOTH="--run runs/converse-3 --speaks runs/knows --questions runs/one-look --many-whole 5000 --knows --with-words --people runs/people"
links people-both-try one-look/whole.pt one-look/sentences.pt
[ -n "$TRIED" ] || gpu people-both-try --after runs/people-steps.log onelook.py --out runs/people-both-try ${=BOTH} --steps 8 --look 8 --watched 16      # (does it fit?)
gpu people-both-learn --after runs/people-both-try.log onelook.py --out runs/people-both ${=BOTH} --steps $STEPS --look 250
gpu people-alone-learn --after runs/people-both-learn.log alone.py --out runs/people-alone --run runs/converse-people --start runs/alone --people runs/people --steps $STEPS --look 500
fi
if [ $part = 3 ]; then
gpu ten-people --after runs/people-both-learn.log threads.py --out runs/ten-people --run runs/converse-people --only-watched --passages 10 --quotes ${=PLAN} --knows runs/people-both --ways "$S"
both points runs/people-alone-learn.log --quotes --passages 5 --ways "$S" --knows runs/people-both --beside runs/people-alone --trusts runs/ten-people --looks-up 2 --around 2
both alone-five runs/people-alone-learn.log --quotes --passages 5 --ways "$S" --alone runs/people-alone
fi
if [ $part = 4 ]; then
both nods runs/people-alone-learn.log --quotes --passages 5 --ways "$S" --knows runs/people-both --beside runs/people-alone --trusts runs/ten-people --nods 2 --around 2
fi
if [ $part = 5 ]; then
for way in "$S" words "a sentence"; do both knows-${way// /-} runs/people-both-learn.log --ways "$way" --knows runs/people-both; done
fi
if [ $part = 6 ]; then
both asks-points runs/people-both-learn.log --quotes --passages 5 --ways "$S" --knows runs/knows --beside runs/alone --trusts runs/ten-knows --looks-up 2 --around 2
both asks-alone-five runs/people-both-learn.log --quotes --passages 5 --ways "$S" --alone runs/alone
fi
TREE="--quotes --with-words --modes plan --passages 5 --width 4 --at-end 6 --nods 2 --around 2"
if [ $part = 7 ]; then
WHO="--knows runs/people-both --beside runs/people-alone --trusts runs/ten-people"
gpu ten-people --after runs/people-both-learn.log threads.py --out runs/ten-people --run runs/converse-people --only-watched --passages 10 --quotes ${=PLAN} --knows runs/people-both --ways "$S"
gpu nods-people --after runs/people-alone-learn.log --after runs/ten-people.log threads.py --out runs/nods-people --run runs/converse-people --only-watched --quotes ${=PLAN} --passages 5 --nods 2 --around 2 ${=WHO} --ways "$S"
gpu threads-people-tree-other --after runs/nods-people.log threads.py --out runs/threads-people-tree-other --run runs/converse-people-other ${=TREE} ${=WHO} --sure runs/nods-people --ways "$S"
gpu threads-people-tree --after runs/nods-people.log threads.py --out runs/threads-people-tree --run runs/converse-people ${=TREE} ${=WHO} --sure runs/nods-people --ways "$S"
fi
if [ $part = 8 ]; then
L="--with-words --modes plan --alone runs/people-alone"
gpu lone-people --after runs/people-alone-learn.log threads.py --out runs/lone-people --run runs/converse-people --only-watched ${=L} --ways "$S"
gpu threads-people-alone-other --after runs/lone-people.log threads.py --out runs/threads-people-alone-other --run runs/converse-people-other ${=L} --width 1 --sure runs/lone-people --ways "$S"
gpu threads-people-alone-four-other --after runs/lone-people.log threads.py --out runs/threads-people-alone-four-other --run runs/converse-people-other ${=L} --width 4 --sure runs/lone-people --ways "$S"
gpu threads-people-alone --after runs/lone-people.log threads.py --out runs/threads-people-alone --run runs/converse-people ${=L} --width 1 --sure runs/lone-people --ways "$S"
gpu threads-people-alone-four --after runs/lone-people.log threads.py --out runs/threads-people-alone-four --run runs/converse-people ${=L} --width 4 --sure runs/lone-people --ways "$S"
fi
if [ $part = 9 ]; then
OLD="--knows runs/knows --beside runs/alone --trusts runs/ten-knows --sure runs/threads-nods"
gpu threads-people-asks-tree-other --after runs/people-both-learn.log threads.py --out runs/threads-people-asks-tree-other --run runs/converse-people-other ${=TREE} ${=OLD} --ways "$S"
gpu threads-people-asks-tree --after runs/people-both-learn.log threads.py --out runs/threads-people-asks-tree --run runs/converse-people ${=TREE} ${=OLD} --ways "$S"
fi
if [ $part = 11 ]; then
WHO="--knows runs/people-both --beside runs/people-alone --trusts runs/ten-people-words"
gpu ten-people-words threads.py --out runs/ten-people-words --run runs/converse-people --only-watched --passages 10 --quotes ${=PLAN} --knows runs/people-both --ways words
gpu nods-people-words --after runs/ten-people-words.log threads.py --out runs/nods-people-words --run runs/converse-people --only-watched --quotes ${=PLAN} --passages 5 --nods 2 --around 2 ${=WHO} --ways words
gpu threads-people-tree-words-other --after runs/nods-people-words.log threads.py --out runs/threads-people-tree-words-other --run runs/converse-people-other ${=TREE} ${=WHO} --sure runs/nods-people-words --ways words
gpu threads-people-tree-words --after runs/nods-people-words.log threads.py --out runs/threads-people-tree-words --run runs/converse-people ${=TREE} ${=WHO} --sure runs/nods-people-words --ways words
fi
if [ $part = 12 ]; then   # (the same with the 1,200 new questions: what we expect stands in the notebook)
WHO="--knows runs/people-both --beside runs/people-alone --trusts runs/ten-people-words"
for s in -other ""; do gpu threads-fresh-people-tree-words$s --after runs/nods-people-words.log threads.py --out runs/threads-fresh-people-tree-words$s --run runs/converse-fresh$s-people ${=TREE} ${=WHO} --sure runs/nods-people-words --ways words; done
fi
wait
echo "people-mac $part done"
