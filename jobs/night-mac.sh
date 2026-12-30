# The night to 30 December: whole plans from the pair that has practised conversations together (runs/one-look, tested in runs/converse-3), all the pointed words beside the signs, and SmolLM2 takes the answer that it is surest of. Mac, one after the other
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
gpu() { log=runs/$1.log; shift; python3 gpu_lock.py -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; }
SURE=runs/threads-signs,runs/threads-plan
# (before: threads.py --modes plan --width 1, with words and signs into runs/threads-signs, in English and with words alone into runs/threads-plan)
# (and with the stopwatch: pace_sure.py --out runs/pace-sure --with-words --sure $SURE)
# the rival: Qwen alone practises reading whole folders
gpu solo-learn solo.py --out runs/solo --learn
gpu solo-test solo.py --out runs/solo --test
gpu solo-pace solo.py --out runs/solo --pace
# the pointed words alone, with the surest answer, too (every way in a run of its own: the card runs out of memory otherwise)
gpu threads-words threads.py --out runs/threads-words --run runs/converse-3 --speaks runs/one-look --modes plan --width 1 --ways words --sure runs/threads-plan
# does it matter what the signs say? The signs of another question, and signs that say nothing, beside the same words
for s in others none; do gpu threads-$s threads.py --out runs/threads-$s --run runs/converse-3 --speaks runs/one-look --with-words --modes plan --width 1 --ways "names and signs" --sure runs/threads-signs --signs $s; done
# questions of another origin (other_talks.py): written by people, never practised by the asker
for w in "names and signs" "a sentence" words; do gpu "threads-other-${w// /-}" threads.py --out "runs/threads-other-${w// /-}" --run runs/converse-other --speaks runs/one-look --with-words --modes plan --width 1 --sure $SURE --ways "$w"; done
# is anything forgotten? The questions from home, and those of other kinds
gpu one-look-home reply.py --out runs/one-look --test --only-test --right-only --into 20,22,24 --ways "the name;the name and signs;names and six English words;the name and the question"
gpu one-look-elsewhere elsewhere.py --out runs/elsewhere-one-look --reply runs/one-look --names both --must
# four threads side by side; words and signs turn by turn
for w in "names and signs" "a sentence"; do gpu "threads-four-${w// /-}" threads.py --out "runs/threads-four-${w// /-}" --run runs/converse-3 --speaks runs/one-look --with-words --modes plan --width 4 --sure $SURE --ways "$w"; done
gpu converse-3-folder-words converse.py --out runs/converse-3 --converse --folder --speaks runs/one-look --with-words --ways "names and signs"
echo "night-mac done"
