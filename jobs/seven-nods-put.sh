# January: a Qwen twenty times as big as SmolLM2 thinks (7 instead of 0.36 billion numbers), and SmolLM2 skims for it (jobs/seven-nods.txt). It does not fit on the Mac. This brings to the rented card's storage what the jobs start from: our maps, and
# questions and passages of public collections. MODAL is the owner's own command, signed in by the owner
#   zsh jobs/seven-nods-put.sh
#   VEKTOR_GPU=H100 VEKTOR_GB=48 modal run --detach cloud.py --jobs jobs/seven-nods-smoke.txt --at-once 1 --hours 0.5 --more Qwen/Qwen2.5-7B-Instruct      # does every step run, does it fit, how long does a step take?
#   VEKTOR_GPU=H100 VEKTOR_GB=48 modal run --detach cloud.py --jobs jobs/seven-nods.txt --at-once 1 --hours 4 --more Qwen/Qwen2.5-7B-Instruct
MODAL=${MODAL:-modal}
light=runs/cloud-light   # the same questions without the states that belong to them: these make up most of the two largest files, and nobody needs them there
[ -e $light/questions.pt ] || python3 -I - <<'PY'
from pathlib import Path
import torch
out = Path("runs/cloud-light")
out.mkdir(exist_ok=True)
x = torch.load("runs/converse/thoughts.pt")
torch.save({k: {n: v[n] for n in ("names", "words")} for k, v in x.items()}, out / "thoughts.pt")
z = torch.load("runs/together-three/questions.pt", weights_only=False)
torch.save({"practice": [{k: v for k, v in x.items() if k not in ("mind", "place")} for x in z["practice"]], "texts": z["texts"]}, out / "questions.pt")
PY
# what is there, and where it goes
those() { print -l "$light/thoughts.pt runs/converse/thoughts.pt" "$light/questions.pt runs/together-three/questions.pt"
for f in converse/{chains,first,places,knower}.pt converse/{config,results}.json converse-2/{composed,further,goals}.pt one-look/sentences.pt converse-other/{chains,places}.pt knows/answerer.pt pointed/pointed.pt ten-knows/results.json ten-knows-sentence/results.json; do print "runs/$f runs/$f"; done; }
if [ "$1" = list ]; then those; exit; fi
those | while read -r a b; do $MODAL volume put --force vektor "$(readlink -f $a)" $b || exit 1; done
