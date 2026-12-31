# 31 December, afternoon: SmolLM2 skims and points, Qwen looks there (threads.py --looks-up). Whole plans, first the 600 questions that were put together from single ones, then the 600 that people wrote (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; --next: before these, too, and --now before those; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
part=${1:-1} N=${N:-5} LOOK=${LOOK:---looks-up 1}
# both NAME (and who answers): the first run learns how sure an answer is, the second one takes that over
both() { n=$1; shift
gpu threads-$n threads.py --out runs/threads-$n --passages $N --quotes --with-words --modes plan --width 1 --ways "names and signs" "$@"
gpu threads-$n-other --after runs/threads-$n.log threads.py --out runs/threads-$n-other --run runs/converse-other --passages $N --quotes --with-words --modes plan --width 1 --ways "names and signs" --sure runs/threads-$n "$@"; }

if [ $part = 1 ]; then   # SmolLM2 has skimmed them, knows the question, and points; Qwen looks there
both ${NAME:-points} --knows runs/knows --beside runs/alone --trusts runs/ten-knows ${=LOOK}
fi
if [ $part = 2 ]; then   # the rivals, from as many passages: Qwen reads them all itself
both alone-five --alone runs/alone
fi
if [ $part = 3 ]; then   # and SmolLM2 answers by itself
both knows-five --knows runs/knows
fi
if [ $part = 4 ]; then   # Qwen writes nothing any more: it looks once at the places of SmolLM2's two surest answers, and nods or shakes its head (nods.py)
both nods --knows runs/knows --beside runs/alone --trusts runs/ten-knows --nods 2 --around 2
fi
if [ $part = 5 ]; then   # do the signs still matter when Qwen nods in the end? The same with the pointed words alone
W="--quotes --with-words --modes plan --width 1 --ways words --knows runs/knows"
gpu ten-knows-words threads.py --out runs/ten-knows-words --only-watched --passages 10 ${=W}
gpu threads-nods-words --after runs/ten-knows-words.log threads.py --out runs/threads-nods-words --passages $N ${=W} --beside runs/alone --trusts runs/ten-knows-words --nods 2 --around 2
gpu threads-nods-words-other --after runs/threads-nods-words.log threads.py --out runs/threads-nods-words-other --run runs/converse-other --passages $N ${=W} --beside runs/alone --trusts runs/ten-knows-words --nods 2 --around 2 --sure runs/threads-nods-words
fi
if [ $part = 6 ]; then   # by the stopwatch (nothing else may run on this Mac)
P="--quotes --with-words"
gpu pace-nods --after runs/threads-nods.log pace_sure.py --out runs/pace-nods ${=P} --ways "names and signs" --knows runs/knows --beside runs/alone --trusts runs/ten-knows --passages $N --nods 2 --around 2 --sure runs/threads-nods
gpu pace-alone-quotes pace_sure.py --out runs/pace-alone-quotes ${=P} --ways "names and signs" --alone runs/alone --sure runs/threads-alone-quotes
fi
if [ $part = 7 ]; then   # and the text rival: Qwen writes its plan in English, SmolLM2 skims with that, and Qwen nods
E="--quotes --with-words --modes plan --width 1 --knows runs/knows"
gpu ten-knows-sentence threads.py --out runs/ten-knows-sentence --only-watched --passages 10 ${=E} --ways "a sentence"
gpu threads-nods-sentence --after runs/ten-knows-sentence.log threads.py --out runs/threads-nods-sentence --passages $N ${=E} --ways "a sentence" --beside runs/alone --trusts runs/ten-knows-sentence --nods 2 --around 2
gpu threads-nods-sentence-other --after runs/threads-nods-sentence.log threads.py --out runs/threads-nods-sentence-other --run runs/converse-other --passages $N ${=E} --ways "a sentence" --beside runs/alone --trusts runs/ten-knows-sentence --nods 2 --around 2 --sure runs/threads-nods-sentence
fi
wait
echo "points-mac $part done"
