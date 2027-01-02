# 2 January: the really big one never reads (big_memory.py). SmolLM2 reads a text, and Qwen2.5-7B takes over what it has in mind. Nothing else should run beside it, not even on the processor: the 16 GB of the Mac are just enough
#   zsh jobs/memory-mac.sh 1      # the maps in closed form, from 600 texts, and with them the 404 questions of December
#   zsh jobs/memory-mac.sh 2      # they practise: Wikipedia's questions, and what SmolLM2 has found for the practice questions of several steps (STEPS=800; they also say parts of the text again)
#   zsh jobs/memory-mac.sh 4      # (after 3) the memory of the whole folder: nothing else, or around what it reads, or to choose what it reads
#   zsh jobs/memory-mac.sh 3      # the 404 questions again, and every fourth question of the big one's exam: what was found, as text and as memory
#   zsh jobs/memory-mac.sh 5      # the same, and it may only say what stands in the text (--spelled): the 404 questions and old ones, to find the rule; then 6: the exam
export HF_HUB_OFFLINE=1
FRONT=${FRONT:-} M=../mlx-env/bin part=${1:-1}
STUDY=runs/scout-study-0,runs/scout-study-1,runs/scout-study-2,runs/scout-study-3,runs/scout-study-4
big() { log=runs/$1.log; shift; after=(); while [ "$1" = --after ]; do after+=(--after $2); shift 2; done
if [ -n "$FRONT" ]; then python3 gpu_lock.py ${=FRONT} $after -- "$@" > $log 2>&1 & sleep 2; else python3 gpu_lock.py $after -- "$@" > $log 2>&1 || echo "$log: stopped"; fi; }
if [ $part = 1 ]; then
big big-memory-fit zsh -c "$M/python -I -u big_memory.py --fit ${TEXTS:-600} --out runs/big-memory && $M/python -I -u big_memory.py --ask --out runs/big-memory"
fi
if [ $part = 2 ]; then
big big-memory-practise --after runs/big-memory-fit.log $M/python -I -u big_memory.py --practise ${STEPS:-800} --again 1 --window 32 --watch 16 --watch-found 40 --answers 1000 --study runs/scout-study-0,runs/scout-study-1,runs/scout-study-2,runs/scout-study-3,runs/scout-study-4 --out runs/big-memory
fi
if [ $part = 3 ]; then
big big-memory-asked --after runs/big-memory-practise.log zsh -c "$M/python -I -u big_memory.py --ask --maps practised --ways memory,other --out runs/big-memory && $M/python -I -u big_memory.py --exam runs/scout-fresh,runs/scout-fresh-other --every 4 --maps practised --ways ${WAYS:-text,memory} --name memory --out runs/big-memory"
fi
if [ $part = 4 ]; then   # the memory of the whole folder around what it reads (eye), and to choose what it reads (glance): the same 300 questions as in 10
big big-memory-eye --after runs/big-memory-own-tests.log zsh -c "$M/python -I -u big_memory.py --heads $STUDY --first 30 --maps practised --shots short --out runs/big-memory-own && $M/python -I -u big_memory.py --exam runs/scout-fresh,runs/scout-fresh-other --every 4 --offset 2 --maps practised --shots short --ways text,eye,glance --spelled 4 --name own --out runs/big-memory-own"
fi
if [ $part = 5 ]; then   # SmolLM2 sees to the spelling: first where the rule is found (the 404 questions, every fourth old question), then the exam
big big-memory-spelled --after runs/big-memory-asked.log zsh -c "$M/python -I -u big_memory.py --ask --maps practised --ways text,memory --spelled 4 --out runs/big-memory && $M/python -I -u big_memory.py --exam runs/scout-people,runs/scout-people-other --every 4 --maps practised --ways text,memory --spelled 4 --name spelled --out runs/big-memory"
fi
if [ $part = 6 ]; then
big big-memory-spelled-exam --after runs/big-memory-spelled.log $M/python -I -u big_memory.py --exam runs/scout-fresh,runs/scout-fresh-other --every 4 --maps practised --ways ${WAYS:-text,memory} --spelled 4 --name spelled --out runs/big-memory
fi
if [ $part = 7 ]; then   # six worked examples in front, word for word as for the one that reads (scout.py --with-shots): old questions (SET=runs/scout-people), or the exam (SET=runs/scout-fresh)
SET=${SET:-runs/scout-people}
big big-memory-shots-${SET:t} --after runs/big-memory-${AFTER:-spelled}.log $M/python -I -u big_memory.py --exam $SET,$SET-other --every 4 --maps ${MAPS:-practised} --ways ${WAYS:-memory} --spelled 4 --shots runs/scout-shots.json --name ${NAME:-shots} --out runs/big-memory
fi
if [ $part = 8 ]; then   # the memory in the big one's own pieces (--cuts big): the maps anew in closed form, and the 404 questions with them
big big-memory-own-fit zsh -c "$M/python -I -u big_memory.py --fit ${TEXTS:-600} --cuts big --out runs/big-memory-own && $M/python -I -u big_memory.py --ask --ways memory,other --out runs/big-memory-own"
fi
if [ $part = 9 ]; then   # the second practice: own pieces, a short chat, longer texts, whole folders, new questions (made.py)
big big-memory-own-practise --after runs/big-memory-own-fit.log $M/python -I -u big_memory.py --practise ${STEPS:-540} --again 1 --window 32 --join 4 --texts 2 --finds 2 --folders 1 --watch 16 --watch-found 40 --watch-folders 16 --tell 135 --answers 1000 --shots short --study $STUDY,runs/scout-made --out runs/big-memory-own
fi
if [ $part = 10 ]; then   # its tests: 300 questions of the exam that no memory has seen before, from the memory of what was found and from that of the whole folder; then the 404 of December
big big-memory-own-tests --after runs/big-memory-own-practise.log zsh -c "$M/python -I -u big_memory.py --exam runs/scout-fresh,runs/scout-fresh-other --every 4 --offset 2 --maps practised --shots short --ways memory,folder --spelled 4 --name own --out runs/big-memory-own && $M/python -I -u big_memory.py --ask --maps practised --shots short --ways text,memory,other --spelled 4 --out runs/big-memory-own"
fi
if [ $part = 11 ]; then   # it says 40 paragraphs again, word for word, that it has never read
big big-memory-own-says --after runs/big-memory-own-practise.log $M/python -I -u big_memory.py --say 40 --maps practised --shots short --out runs/big-memory-own
fi
wait
echo "memory-mac $part done"
