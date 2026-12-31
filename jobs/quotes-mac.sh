# 31 December: an answer has to stand in the passage, word for word (quote.py). The one that never reads knows where the answer is, but cannot spell it; the text is at hand (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; --next: before these, too; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
part=${1:-1}
MAPS=S:Q:runs/soup-book/maps-trained.pt
# whole plans about a folder, first the questions that were put together from single ones, then those that people wrote: tests NAME RUN (and what else the reader needs)
tests() { n=$1 r=$2; shift 2
gpu threads-$n --after runs/$r-learn.log threads.py --out runs/threads-$n --alone runs/$r --quotes --with-words --modes plan --width 1 --ways "names and signs" "$@"
gpu threads-$n-other --after runs/$r-learn.log --after runs/threads-$n.log threads.py --out runs/threads-$n-other --run runs/converse-other --alone runs/$r --quotes --with-words --modes plan --width 1 --ways "names and signs" --sure runs/threads-$n "$@"; }

if [ $part = 1 ]; then   # nothing new is practised: the one that never reads
tests borrowed-quotes borrowed --step
fi
if [ $part = 2 ]; then   # and the one that reads
tests alone-quotes alone
fi
if [ $part = 3 ]; then   # now it practises to choose and not to spell: from where runs/borrowed began, and with as many steps
gpu borrowed-choose-learn alone.py --out runs/borrowed-choose --start runs/alone --step --one-way --quotes --steps ${STEPS:-1500} --plain 1100 --memory $MAPS --maps-learn 2e-4
tests borrowed-choose borrowed-choose --step
fi
wait
echo "quotes-mac $part done"
