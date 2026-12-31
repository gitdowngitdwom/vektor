# 31 December: a whole folder of 20 passages in mind at once, and the thinker has never read it: SmolLM2 has read every passage by itself (solo.py --memory). The same questions in the same order and the same folders as the Qwen that read them itself (runs/solo) (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
part=${1:-1}
SMALL=S:Q:runs/soup-book/maps-trained.pt BIG=S:R:runs/soup-big/maps-trained.pt
# the 600 questions that were put together from single ones, then the 600 that people wrote
tests() { gpu $1-test --after runs/$1-learn.log solo.py --out runs/$1 --test; gpu $1-test-other --after runs/$1-learn.log solo.py --out runs/$1 --test --converse runs/converse-other --name other; }

if [ $part = 1 ]; then   # SmolLM2 has read everything long before
gpu folder-learn solo.py --out runs/folder --learn --memory $SMALL --maps-learn 2e-4 --steps ${STEPS:-1000} --look 250
tests folder
fi
if [ $part = 2 ]; then   # SmolLM2 knows the question while it reads
gpu folder-asked-learn solo.py --out runs/folder-asked --learn --asked --memory $SMALL --maps-learn 2e-4 --steps ${STEPS:-1000} --look 250
tests folder-asked
fi
if [ $part = 3 ]; then   # and the one that reads everything itself, on the questions that people wrote
gpu solo-test-other solo.py --out runs/solo --test --converse runs/converse-other --name other
fi
if [ $part = 4 ]; then   # a Qwen three times as big thinks
gpu folder-big-learn solo.py --out runs/folder-big --learn --who R --memory $BIG --maps-learn 2e-4 --steps ${STEPS:-1000} --look 250
tests folder-big
fi
wait
echo "folder-mac $part done"
