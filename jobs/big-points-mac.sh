# For the night to 1 January: does it pay when the one that thinks is bigger? Qwen2.5-1.5B is three times as big as the small one and four times as big as SmolLM2. It makes its own plan from one look. Then it reads three passages at every step by itself;
# or SmolLM2 has skimmed five, says its two surest answers and points at them, and it looks there and nods (nods.py). It is the same Qwen both times: in practice every second view is a whole passage, the other ones are two sentences at one place, mostly such places at which
# SmolLM2 has really pointed, right or wrong (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
FRONT=${FRONT:-}   # (FRONT=--front: before all that waits already; --next: before these, too, and --now before those; then all of them queue up at once)
gpu() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py $FRONT $after -- python3 -I -u "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- python3 -I -u "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
links() { d=runs/$1; mkdir -p $d; shift; for f in "$@"; do [ -e $d/$(basename $f) ] || ln -sf ../$f $d/$(basename $f); done; }
part=${1:-1}
PRACTICE="--who R --step --one-way --plain 700 --places 1:0,1:2 --pointed runs/pointed"   # (pointed.py has to be done)
links converse-big-other converse-other/chains.pt converse-other/places.pt converse/knower.pt converse/results.json one-look-big/asker.pt
PLAN="--quotes --with-words --modes plan --width 1"
# both NAME (and who answers): the 600 questions that were put together from single ones, then the 600 that people wrote
both() { n=$1; shift
gpu threads-$n --after runs/big-alone-learn.log threads.py --out runs/threads-$n --run runs/converse-big-3 ${=PLAN} --ways "names and signs" "$@"
gpu threads-$n-other --after runs/threads-$n.log threads.py --out runs/threads-$n-other --run runs/converse-big-other ${=PLAN} --ways "names and signs" --sure runs/threads-$n "$@"; }

if [ $part = 1 ]; then   # it begins from nothing
gpu big-alone-try-learn alone.py --out runs/big-alone-try ${=PRACTICE} --start "" --steps 6 --look 500 --watched 16   # (does it fit?)
gpu big-alone-learn --after runs/big-alone-try-learn.log alone.py --out runs/big-alone ${=PRACTICE} --start "" --steps ${STEPS:-2000} --look 500
fi
if [ $part = 2 ]; then
both big-nods --knows runs/knows --beside runs/big-alone --trusts runs/ten-knows --passages 5 --nods 2 --around 2   # it writes nothing
both big-alone --alone runs/big-alone --step --passages 3
fi
if [ $part = 3 ]; then   # by the stopwatch (nothing else may run on this Mac)
P="--converse runs/converse-big-3 --quotes --with-words"
gpu pace-big-nods --after runs/threads-big-nods.log pace_sure.py --out runs/pace-big-nods ${=P} --ways "names and signs" --knows runs/knows --beside runs/big-alone --trusts runs/ten-knows --passages 5 --nods 2 --around 2 --sure runs/threads-big-nods
gpu pace-big-alone --after runs/threads-big-alone.log pace_sure.py --out runs/pace-big-alone ${=P} --ways "names and signs" --alone runs/big-alone --step --sure runs/threads-big-alone
fi
if [ $part = 4 ]; then   # and when it writes answers of its own from the places that SmolLM2 points at
both big-points --knows runs/knows --beside runs/big-alone --trusts runs/ten-knows --passages 5 --looks-up 2 --around 2
fi
wait
echo "big-points-mac $part done"
