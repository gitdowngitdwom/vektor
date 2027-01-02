# 1 January: SmolLM2 follows four threads by itself, to the end of the plan, and Qwen nods only once, at the whole tree of answers (threads.py --at-end). Whole plans, first the 600 questions that were put together from single ones, then the 600 that people wrote
# (Mac, one after the other). And what a second opinion of the same Qwen is worth, when it asks itself in sentences: for the second set that was missing
#   zsh jobs/tree-mac.sh 1      # the small Qwen
#   zsh jobs/tree-mac.sh 2      # the bigger one
#   zsh jobs/tree-mac.sh 3      # the second opinion
#   zsh jobs/tree-mac.sh 4      # do the signs still matter in a tree? The plan in English sentences that Qwen writes (CPU=1: on the processor; SET=other or SET=old: only one of the two kinds of questions)
#   zsh jobs/tree-mac.sh 5      # and the pointed words alone
#   zsh jobs/tree-mac.sh 6      # who thinks has the last word: it reads the one passage where the best way ends, and says the last answer itself (last_word.py)
#   zsh jobs/tree-mac.sh 7      # and the fair rival for the bigger one: it does everything by itself, with four threads
#   zsh jobs/tree-mac.sh 8      # the small Qwen makes the plan, and the bigger one only nods at the trees and has the last word (who_nods.py); first the small one once more: the same answers have to come out
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 ROWS=${ROWS:-32}   # (ROWS: so many rows side by side, see threads.py; the asker goes before anybody reads, --free)
FRONT=${FRONT:-}   # (as in points-mac.sh)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
case "$*" in *--at-end*) set -- "$@" --free;; esac
if [ -n "$CPU" ]; then nice -n 15 python3 -I -u "$@" --free --cpu > $log 2>&1; return; fi
if [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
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
if [ $part = 4 -o $part = 5 ]; then   # (first how sure SmolLM2 is of its answers when it hears this, and what Qwen's nod is worth then; both from the watched questions)
[ $part = 4 ] && way="a sentence" n=sentence || { way=words n=words; }
M="--quotes --with-words --modes plan --knows runs/knows"
[ -e runs/ten-knows-$n/results.json ] || gpu ten-knows-$n threads.py --out runs/ten-knows-$n --only-watched --passages 10 --width 1 ${=M} --ways "$way"
NOD="--passages 5 --beside runs/alone --trusts runs/ten-knows-$n --nods 2 --around 2"
[ -e runs/nods-$n/results.json ] || gpu nods-$n --after runs/ten-knows-$n.log threads.py --out runs/nods-$n --only-watched --width 1 ${=M} ${=NOD} --ways "$way"
[ "$SET" = old ] || gpu threads-tree-$n-other --after runs/nods-$n.log threads.py --out runs/threads-tree-$n-other --run runs/converse-other ${=M} ${=NOD} --width 4 --at-end 6 --sure runs/nods-$n --ways "$way"
[ "$SET" = other ] || gpu threads-tree-$n --after runs/nods-$n.log threads.py --out runs/threads-tree-$n ${=M} ${=NOD} --width 4 --at-end 6 --sure runs/nods-$n --ways "$way"
fi
if [ $part = 6 ]; then
[ "$SET" = old ] || gpu last-word-other last_word.py runs/threads-tree-other --reads runs/alone --out runs/last-word-other
[ "$SET" = old ] || gpu last-word-big-other last_word.py runs/threads-big-tree-other --reads runs/big-alone --out runs/last-word-big-other
[ "$SET" = old ] || gpu last-word-mixed-other last_word.py runs/threads-tree-other --reads runs/big-alone --out runs/last-word-mixed-other      # (the small one plans and nods, the bigger one has the last word)
[ "$SET" = other ] || gpu last-word last_word.py runs/threads-tree --reads runs/alone --out runs/last-word
[ "$SET" = other ] || gpu last-word-big last_word.py runs/threads-big-tree --reads runs/big-alone --out runs/last-word-big
[ "$SET" = other ] || gpu last-word-mixed last_word.py runs/threads-tree --reads runs/big-alone --out runs/last-word-mixed
fi
if [ $part = 7 ]; then
A="--passages 3 --quotes --with-words --modes plan --width 4 --alone runs/big-alone --step --free"
[ "$SET" = old ] || gpu threads-big-alone-four-other threads.py --out runs/threads-big-alone-four-other --run runs/converse-big-other ${=A} --ways "names and signs" --sure runs/threads-big-alone
[ "$SET" = other ] || gpu threads-big-alone-four threads.py --out runs/threads-big-alone-four --run runs/converse-big-3 ${=A} --ways "names and signs" --sure runs/threads-big-alone
fi
if [ $part = 8 ]; then
for s in -other ""; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
gpu who-nods-same$s who_nods.py runs/threads-tree$s --nods runs/alone --sure runs/threads-nods --out runs/who-nods-same$s
gpu who-nods-big$s who_nods.py runs/threads-tree$s --nods runs/big-alone --sure runs/threads-big-nods --out runs/who-nods-big$s
done
fi
wait
echo "tree-mac $part done"
