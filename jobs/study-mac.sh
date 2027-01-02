# 2 January: what the really big one practises with (study.py). 3,000 questions in five parts, half of them put together from single ones and half written by people; the small Qwen looks at each once, and SmolLM2 follows its four threads, exactly as in the tests (jobs/fresh-mac.sh 7)
#   zsh jobs/study-mac.sh 1      # the questions, and the places of their 45,000 passages
#   zsh jobs/study-mac.sh 2      # the threads (PARTS="0 1": only these), and what there is to see for the big one
#   zsh jobs/study-mac.sh 3      # our small ones have practised with half of these questions and find too much there: as much is taken away again as is missing in the tests
#   zsh jobs/study-mac.sh 4      # only if there is no rented card: the rounded one practises here, a night long (STEPS=1300 questions for each of the two), and reads every fourth of the new questions
# What comes then happens on a rented card: jobs/study.txt, jobs/study-put.sh
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}
part=${1:-1} S="names and signs"
# (BEHIND=TEXT: right behind the waiting job in whose command these letters stand, and then each behind the one before)
gpu() { name=$1 log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$CPU" ]; then nice -n 15 "$@" > $log 2>&1   # (CPU=1: on the processor, one after the other)
elif [ -n "$BEHIND" ]; then python3 gpu_lock.py --now --behind $BEHIND $after -- "$@" > $log 2>&1 & sleep 3; BEHIND=$own
elif [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} $after -- "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
if [ $part = 1 ]; then
own=runs/converse-study gpu study-questions python3 -I -u study.py --questions --out runs/converse-study
fi
if [ $part = 2 ]; then
for n in ${=PARTS:-0 1 2 3 4}; do
own=runs/threads-study-$n gpu threads-study-$n --after runs/study-questions.log zsh -c "python3 -I -u threads.py --out runs/threads-study-$n --run runs/converse-study-$n ${CPU:+--cpu --free} --quotes --with-words --modes plan --passages 5 --width 4 --at-end 6 --nods 2 --around 2 \
  --knows runs/people-both --beside runs/people-alone --trusts runs/ten-people --sure runs/nods-people --ways '$S' && python3 -I scout.py --make runs/threads-study-$n --out runs/scout-study-$n"
done
fi
if [ $part = 3 ]; then   # (no model: takes places away until as much is missing as in the tests)
python3 -I study.py --as-in-tests runs/scout-study-0,runs/scout-study-1,runs/scout-study-2,runs/scout-study-3,runs/scout-study-4
fi
if [ $part = 4 ]; then
for see in ${=SEE:-finds mixed}; do
python3 -I study.py --learn runs/scout-study-0,runs/scout-study-1,runs/scout-study-2 --mlx --see $see --out runs/study-mac-$see --watch 20 --steps ${STEPS:-1300} --short
own=runs/study-mac-$see gpu study-mac-$see zsh -c "../mlx-env/bin/python -m mlx_lm lora -c runs/study-mac-$see/lora.yaml && echo done"
own=practised.runs/study-mac-$see gpu study-mac-$see-reads --after runs/study-mac-$see.log zsh -c "for s in '' -other; do ../mlx-env/bin/python -I -u scout.py --read runs/scout-fresh\$s --every 4 --practised runs/study-mac-$see/adapter --see $see --short --name 7B || exit 1; done"
done
fi
wait
echo "study-mac $part done"
