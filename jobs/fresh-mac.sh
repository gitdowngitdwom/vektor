# January: the exam. 600 new questions of each kind, which no test has used and nobody has looked at (fresh.py). Everything is fixed beforehand, and so is what we expect (NOTEBOOK.md, "The exam"). Nothing is learned from them: how sure an answer is comes from what
# was learned for the old questions (Mac, one after the other)
#   zsh jobs/fresh-mac.sh 0      # the questions
#   zsh jobs/fresh-mac.sh 1      # both know the question, and SmolLM2 hears it again at the last step: do the signs still help?
#   zsh jobs/fresh-mac.sh 2      # SmolLM2 points and Qwen answers; Qwen nods; Qwen does everything by itself
#   zsh jobs/fresh-mac.sh 3      # a second opinion of the same Qwen: it asks itself in sentences
#   zsh jobs/fresh-mac.sh 4      # 2 with the bigger Qwen
# and added on 1 January in the morning, before any of these questions had met it: the tree (threads.py --at-end), which was found on the old ones
#   zsh jobs/fresh-mac.sh 5      # SmolLM2 follows four threads by itself, Qwen nods once at the end
#   zsh jobs/fresh-mac.sh 6      # the lone Qwen with as many threads
#   zsh jobs/fresh-mac.sh 7      # both of these after the practice with people's questions (jobs/people-mac.sh); what we expected stands in the notebook, 1 January, 18:05
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (as in points-mac.sh)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$CPU" ]; then nice -n 15 python3 -I -u "$@" --free --cpu > $log 2>&1   # (CPU=1: on the processor)
elif [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
links() { d=runs/$1; mkdir -p $d; shift; for f in "$@"; do [ -e $d/$(basename $f) ] || ln -sf ../$f $d/$(basename $f); done; }
part=${1:-1}
# new NAME (what the old test was called) BIG (nothing, or -big) ...      (SET=old: only those that were put together; SET=other: only those that people wrote)
new() { n=$1 old=$2 big=$3; shift 3
[ "$SET" = other ] || gpu threads-fresh-$n threads.py --out runs/threads-fresh-$n --run runs/converse-fresh$big --with-words --modes plan --width 1 --sure runs/$old "$@"
[ "$SET" = old ] || gpu threads-fresh-$n-other threads.py --out runs/threads-fresh-$n-other --run runs/converse-fresh-other$big --with-words --modes plan --width 1 --sure runs/$old "$@"; }
S="names and signs"
if [ $part = 0 ]; then
[ -e runs/converse-more/chains.pt ] || python3 -I more_questions.py --out runs/converse-more
[ -e runs/converse-fresh/chains.pt ] || python3 -I fresh.py --out runs/converse-fresh
[ -e runs/converse-fresh-other/places.pt ] || python3 -I fresh.py --out runs/converse-fresh-other --other --cpu
fi
if [ $part = 1 ]; then
new last-words threads-knows-words "" --knows runs/knows --last question --ways words
new last-names-and-signs threads-knows-names-and-signs "" --knows runs/knows --last question --ways "$S"
fi
if [ $part = 2 ]; then
new points threads-points "" --quotes --passages 5 --ways "$S" --knows runs/knows --beside runs/alone --trusts runs/ten-knows --looks-up 2 --around 2
new alone-five threads-alone-five "" --quotes --passages 5 --ways "$S" --alone runs/alone
new nods threads-nods "" --quotes --passages 5 --ways "$S" --knows runs/knows --beside runs/alone --trusts runs/ten-knows --nods 2 --around 2
fi
if [ $part = 3 ]; then
new alone-a-sentence threads-alone-a-sentence "" --ways "a sentence" --alone runs/alone
fi
if [ $part = 4 ]; then
links converse-fresh-big converse-fresh/chains.pt converse-fresh/places.pt converse/knower.pt converse/results.json one-look-big/asker.pt
links converse-fresh-other-big converse-fresh-other/chains.pt converse-fresh-other/places.pt converse/knower.pt converse/results.json one-look-big/asker.pt
new big-points threads-big-points -big --quotes --passages 5 --ways "$S" --knows runs/knows --beside runs/big-alone --trusts runs/ten-knows --looks-up 2 --around 2
new big-alone threads-big-alone -big --quotes --passages 3 --ways "$S" --alone runs/big-alone --step
new big-nods threads-big-nods -big --quotes --passages 5 --ways "$S" --knows runs/knows --beside runs/big-alone --trusts runs/ten-knows --nods 2 --around 2
fi
if [ $part = 5 ]; then
new tree threads-nods "" --quotes --passages 5 --width 4 --at-end 6 --ways "$S" --knows runs/knows --beside runs/alone --trusts runs/ten-knows --nods 2 --around 2
fi
if [ $part = 6 ]; then
new alone-four threads-alone-names-and-signs "" --passages 3 --width 4 --ways "$S" --alone runs/alone
fi
if [ $part = 7 ]; then
for s in "" -other; do links converse-fresh$s-people converse-fresh$s/chains.pt converse-fresh$s/places.pt converse/knower.pt converse/results.json people-both/asker.pt; done
new people-tree nods-people -people --quotes --passages 5 --width 4 --at-end 6 --ways "$S" --knows runs/people-both --beside runs/people-alone --trusts runs/ten-people --nods 2 --around 2
new people-alone-four lone-people -people --passages 3 --width 4 --ways "$S" --alone runs/people-alone
fi
wait
echo "fresh-mac $part done"
