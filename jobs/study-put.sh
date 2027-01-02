# January: the really big one practises on a rented card (jobs/study.txt). This brings there what it reads: questions and passages of public collections (MuSiQue, HotpotQA), and what SmolLM2 has found in them. MODAL is the owner's own command, signed in by the owner
#   zsh jobs/study-put.sh           # (zsh jobs/study-put.sh list: only say what would go)
#   VEKTOR_GPU=H100 VEKTOR_GB=32 modal run --detach cloud.py --jobs jobs/study-smoke.txt --at-once 1 --hours 0.4 --more Qwen/Qwen2.5-7B-Instruct
#   VEKTOR_GPU=H100 VEKTOR_GB=32 modal run --detach cloud.py --jobs jobs/study.txt --at-once 1 --hours 2 --more Qwen/Qwen2.5-7B-Instruct
#   VEKTOR_GPU=H100 VEKTOR_GB=32 modal run --detach cloud.py --jobs jobs/study-bigger.txt --at-once 1 --hours 1.5 --more Qwen/Qwen2.5-14B-Instruct,Qwen/Qwen2.5-32B-Instruct
#   for d in scout-fresh scout-fresh-other scout-people scout-people-other scout-lone scout-lone-other; do modal volume get --force vektor runs/$d runs/; done      # the answers come home
MODAL=${MODAL:-modal}
those() { for d in scout-study-{0,1,2,3,4} scout-fresh scout-fresh-other scout-people scout-people-other scout-lone scout-lone-other; do print "runs/$d/see.jsonl runs/$d/see.jsonl"; done; print "runs/scout-shots.json runs/scout-shots.json"; print "runs/scout-shots-folders.json runs/scout-shots-folders.json"; }
if [ "$1" = list ]; then those | while read -r a b; do [ -e $a ] && du -h $a || print "not there yet: $a"; done; exit; fi
those | while read -r a b; do $MODAL volume put --force vektor "$(readlink -f $a)" $b || exit 1; done
