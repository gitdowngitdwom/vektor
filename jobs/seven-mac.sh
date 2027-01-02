# 1 January, evening: a really big thinker on the Mac. Qwen2.5-7B, as it comes from its makers, only its numbers are rounded to four bits (then it fits), has practised nothing of ours. SmolLM2 goes through the folder for it, and it reads only what was found; its rival is the same one that reads the whole folder (scout.py)
#   zsh jobs/seven-mac.sh 0      # the big one: from Qwen's own page (15 GB), then rounded
#   zsh jobs/seven-mac.sh 1      # a first look: every fourth question of both old sets, with the SmolLM2 that has practised people's questions (jobs/people-mac.sh 7)
#   zsh jobs/seven-mac.sh 2      # what belongs to it: what a practised ranker as big as SmolLM2 finds with the whole question (its eight best sentences, its five best passages), whole passages where SmolLM2 has found something, only the right ones, no text at all
#   zsh jobs/seven-mac.sh 5      # the same with six worked examples in front of every question, which it reads once and keeps in mind: without them it often says that the texts do not say it, or answers in sentences
#   EVERY=1 zsh jobs/seven-mac.sh 6      # it reads what was found, and says in the same look how likely it finds each of SmolLM2's answers
#   zsh jobs/seven-mac.sh 7      # it may think aloud: first it writes down step by step which text helps and what it says (so do the worked examples then)
#   zsh jobs/seven-mac.sh 8      # the usual way: it searches itself, step by step, with the same practised ranker, and takes notes (steps.py)
#   zsh jobs/seven-mac.sh 12     # and then it reads everything that it has seen on the way once more, in one view, before it answers
#   zsh jobs/seven-mac.sh 9      # SmolLM2's trees once more, and now everything that it would have said on the way is written down, too
#   EVERY=2 zsh jobs/seven-mac.sh 10     # what was found, and that with one sentence from every other passage that SmolLM2 has read for it; and how likely it finds SmolLM2's answers
#   EVERY=2 zsh jobs/seven-mac.sh 11     # the big one's exam: every second of the 1,200 new questions (jobs/fresh-mac.sh 7 has to have run), with everything that it has to beat; what we expected stands in the notebook
#   SEE5=nothing zsh jobs/seven-mac.sh 5      # no text at all: what does it know by heart?
#   EVERY=1 zsh jobs/seven-mac.sh 1      # all questions
#   zsh jobs/seven-mac.sh 3      # a library instead of a folder: SmolLM2 looks through all passages that there are (21,100 and 5,921) at every step
#   zsh jobs/seven-mac.sh 4      # and the big one reads what it has found there, or the twenty passages that the same search finds with the whole question
#   zsh jobs/seven-mac.sh 13     # the exam in a library: every second of the 1,200 new questions (the same as in part 11), and SmolLM2 looks through all passages that there are at every step (part 3 has to have run: how sure they are in a library)
#   zsh jobs/seven-mac.sh 14     # the big one reads what it has found there; its rivals: the twenty passages that the same search brings with the whole question, the five or twenty that the practised ranker likes best among a hundred, and its own search, step by step
#   CPU=1 zsh jobs/seven-mac.sh 15     # another scout: the small Qwen that does everything by itself goes through the folders of the big one's exam, four threads, and writes down where it has found something (CPU=1: on the processor)
#   zsh jobs/seven-mac.sh 16     # and the big one reads what that one has found
#   EVERY=2 zsh jobs/seven-mac.sh 17     # the whole folder as fair as we can make it: the six worked examples have whole folders, too, and every folder stands in chance order (until then the right passages of people's questions always stood first)
# mlx_lm needs a Python of its own: python3 -m venv ../mlx-env; ../mlx-env/bin/python -m pip install mlx-lm
export HF_HUB_OFFLINE=1
FRONT=${FRONT:-} EVERY=${EVERY:-4} M=../mlx-env/bin
part=${1:-1}
big() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} $after -- "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
if [ $part = 0 ]; then
[ -e ../qwen7b/original/model.safetensors.index.json ] || HF_HUB_OFFLINE=0 $M/hf download Qwen/Qwen2.5-7B-Instruct --local-dir ../qwen7b/original
[ -e ../qwen7b/four-bit/config.json ] || big seven-rounds $M/python -m mlx_lm convert --hf-path ../qwen7b/original --mlx-path ../qwen7b/four-bit -q --q-bits 4
fi
SEE="finds;said;all"; [ $part = 2 ] && SEE="sentences-8;ranked-5;places;gold;nothing" RANK=1
if [ $part = 5 ]; then
[ -e runs/scout-shots.json ] || python3 -I scout.py --shots runs/scout-shots.json
for s in "" -other; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
big scout-people$s-5${SEE5:+-$SEE5} --after runs/threads-people-tree$s.log $M/python -I -u scout.py --read runs/scout-people$s --every $EVERY --with-shots runs/scout-shots.json --see "${SEE5:-finds;all;sentences-8;ranked-5;gold}"
done
fi
if [ $part = 6 ]; then
for s in "" -other; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
big scout-people$s-6 --after runs/threads-people-tree$s.log $M/python -I -u scout.py --read runs/scout-people$s --every $EVERY --with-shots runs/scout-shots.json --see "${SEE6:-finds}" --nods
done
fi
if [ $part = 7 ]; then
for s in "" -other; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
big scout-people$s-7 --after runs/threads-people-tree$s.log $M/python -I -u scout.py --read runs/scout-people$s --every $EVERY --with-shots runs/scout-shots.json --think --see "${SEE7:-finds;all}"
done
fi
if [ $part = 8 ]; then
[ -e runs/steps-shots.json ] || python3 -I steps.py --examples runs/steps-shots.json
for s in "" -other; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
big scout-people$s-8 --after runs/threads-people-tree$s.log zsh -c "for r in 1 2 3 4; do python3 -I -u steps.py --ranks runs/scout-people$s --every $EVERY && $M/python -I -u steps.py --reads runs/scout-people$s --every $EVERY || exit 1; done"
done
fi
if [ $part = 12 ]; then
for s in "" -other; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
big scout-people$s-12 --after runs/scout-people$s-8.log $M/python -I -u scout.py --read runs/scout-people$s --every $EVERY --with-shots runs/scout-shots.json --see seen
done
fi
if [ $part = 9 -o $part = 10 ]; then
for s in "" -other; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
if [ $part = 9 ]; then
big threads-people-tree-offers$s env PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 python3 -I -u threads.py --out runs/threads-people-tree-offers$s --run runs/converse-people$s --quotes --with-words --modes plan --passages 5 --width 4 --at-end 6 --nods 2 --around 2 \
  --knows runs/people-both --beside runs/people-alone --trusts runs/ten-people --sure runs/nods-people --ways "names and signs"
else
big scout-wide$s --after runs/threads-people-tree-offers$s.log zsh -c "python3 -I scout.py --make runs/threads-people-tree-offers$s --out runs/scout-wide$s; $M/python -I -u scout.py --read runs/scout-wide$s --every $EVERY --with-shots runs/scout-shots.json --see 'finds;wide' --nods"
fi
done
fi
if [ $part = 11 ]; then   # (what the ranker likes does not depend on SmolLM2: it was asked before, with the trees from before the practice)
for s in "" -other; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
big scout-fresh$s --after runs/threads-fresh-people-tree$s.log zsh -c "python3 -I scout.py --make runs/threads-fresh-people-tree$s --out runs/scout-fresh$s --ranked runs/scout-fresh-before$s; \
$M/python -I -u scout.py --read runs/scout-fresh$s --every $EVERY --with-shots runs/scout-shots.json --see '${SEE11:-finds;all}'"
big scout-fresh$s-itself --after runs/scout-fresh$s.log zsh -c "for r in 1 2 3 4; do python3 -I -u steps.py --ranks runs/scout-fresh$s --every $EVERY && $M/python -I -u steps.py --reads runs/scout-fresh$s --every $EVERY || exit 1; done; \
$M/python -I -u scout.py --read runs/scout-fresh$s --every $EVERY --with-shots runs/scout-shots.json --see seen"
done
fi
if [ $part = 1 -o $part = 2 ]; then
for s in "" -other; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
big scout-people$s-$part --after runs/threads-people-tree$s.log zsh -c "[ -e runs/scout-people$s/see.jsonl ] || python3 -I scout.py --make runs/threads-people-tree$s --out runs/scout-people$s; [ -z '$RANK' ] || grep -q '\"ranked\"' runs/scout-people$s/see.jsonl || python3 -I scout.py --ranks runs/scout-people$s; $M/python -I -u scout.py --read runs/scout-people$s --every $EVERY --see '$SEE'"
done
fi
S="names and signs" P="--quotes --with-words --modes plan --knows runs/people-both --library"
WHO="--passages 5 --beside runs/people-alone --trusts runs/ten-people-library --nods 2 --around 2"
small() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done; export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
if [ -n "$CPU" ]; then nice -n 15 python3 -I -u "$@" --free --cpu > $log 2>&1   # (CPU=1: on the processor)
elif [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
if [ $part = 3 ]; then   # (how sure they are in a library has to be learned anew; SET=none: only that, and no trees for the old questions)
small ten-people-library threads.py --out runs/ten-people-library --run runs/converse-people --only-watched --passages 10 --width 1 ${=P} --ways "$S"
small nods-people-library --after runs/ten-people-library.log threads.py --out runs/nods-people-library --run runs/converse-people --only-watched --width 1 ${=P} ${=WHO} --ways "$S"
[ "$SET" = none ] || small threads-people-tree-library-other --after runs/nods-people-library.log threads.py --out runs/threads-people-tree-library-other --run runs/converse-people-other --width 4 --at-end 6 ${=P} ${=WHO} --sure runs/nods-people-library --ways "$S"
[ "$SET" = none ] || small threads-people-tree-library --after runs/nods-people-library.log threads.py --out runs/threads-people-tree-library --run runs/converse-people --width 4 --at-end 6 ${=P} ${=WHO} --sure runs/nods-people-library --ways "$S"
fi
if [ $part = 13 ]; then
for s in -other ""; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
small threads-fresh-library$s --after runs/nods-people-library.log threads.py --out runs/threads-fresh-library$s --run runs/converse-fresh$s-people --every 2 --width 4 --at-end 6 ${=P} ${=WHO} --sure runs/nods-people-library --ways "$S"
done
fi
if [ $part = 14 ]; then   # (every second of these again, so every fourth of all: EVERY14=1 for all of part 13)
for s in -other ""; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
E="--every ${EVERY14:-2}"
big scout-fresh-library$s --after runs/threads-fresh-library$s.log zsh -c "python3 -I scout.py --make runs/threads-fresh-library$s --out runs/scout-fresh-library$s && python3 -I -u scout.py --ranks runs/scout-fresh-library$s && \
$M/python -I -u scout.py --read runs/scout-fresh-library$s $E --with-shots runs/scout-shots.json --see '${SEE14:-finds;ranked-5;all}'"
big scout-fresh-library$s-itself --after runs/scout-fresh-library$s.log zsh -c "for r in 1 2 3 4; do python3 -I -u steps.py --ranks runs/scout-fresh-library$s $E && $M/python -I -u steps.py --reads runs/scout-fresh-library$s $E || exit 1; done; \
$M/python -I -u scout.py --read runs/scout-fresh-library$s $E --with-shots runs/scout-shots.json --see seen"
done
fi
if [ $part = 17 ]; then
[ -e runs/scout-shots-folders.json ] || python3 -I scout.py --shots runs/scout-shots-folders.json --folders
for s in -other ""; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
big scout-fresh$s-long $M/python -I -u scout.py --read runs/scout-fresh$s --every $EVERY --name 7B-long --with-shots runs/scout-shots-folders.json --see mixed
done
fi
if [ $part = 15 ]; then
for s in -other ""; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
L=(threads.py --out runs/threads-lone-scout$s --run runs/converse-fresh$s-people --every 2 --with-words --modes plan --passages 3 --width 4 --ways "$S" --alone runs/people-alone --sure runs/lone-people --keep-ways 6)
if [ -n "$CPU" ]; then nice -n 15 python3 -I -u $L --cpu --free > runs/threads-lone-scout$s.log 2>&1; else small threads-lone-scout$s $L; fi
done
fi
if [ $part = 16 ]; then
for s in -other ""; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
big scout-lone$s --after runs/threads-lone-scout$s.log zsh -c "python3 -I scout.py --make runs/threads-lone-scout$s --out runs/scout-lone$s && $M/python -I -u scout.py --read runs/scout-lone$s --every 1 --with-shots runs/scout-shots.json --see finds"
done
fi
if [ $part = 4 ]; then
for s in "" -other; do [ "$SET" = old -a -n "$s" ] && continue; [ "$SET" = other -a -z "$s" ] && continue
big scout-library$s --after runs/threads-people-tree-library$s.log zsh -c "[ -e runs/scout-library$s/see.jsonl ] || python3 -I scout.py --make runs/threads-people-tree-library$s --out runs/scout-library$s; $M/python -I -u scout.py --read runs/scout-library$s --every $EVERY --see 'finds;said;all'"
done
fi
wait
echo "seven-mac $part done"
