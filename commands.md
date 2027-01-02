# Section 8: real text (fetch_data.sh gets SQuAD 2.0 and HotpotQA; runs without --cpu went through gpu_lock.py, one at a time)
python3 -I real.py --out runs/real-a --maps runs/stitch-dc/maps-trained.pt,runs/stitch-dn/maps-trained.pt   # the maps of section 4
python3 -I real.py --out runs/real-sq-fit --sender S --receiver Q --fit 1500 --train-steps 1000 --routes "none,text,text sender,note,memory,other" --float32
python3 -I real.py --out runs/real-qs --fit 1500 --train-steps 1000 --routes none,text,memory,other --cpu
python3 -I real.py --out runs/real-sq-200 --sender S --receiver Q --maps runs/real-sq-fit/maps.pt --train-steps 1000 --micro 1 --float32
python3 -I real.py --out runs/real-qq --receiver Q --fit 1500 --train-steps 1000 --micro 1 --routes memory --float32
python3 -I real.py --out runs/real-ss --sender S --fit 1500 --train-steps 1000 --routes memory --cpu
python3 -I real.py --out runs/real-sq --sender S --receiver Q --maps runs/real-sq-200/maps-trained.pt --train-steps 800 --micro 1 --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-lq --sender L --receiver Q --fit 1500 --train-steps 1000 --micro 1 --routes "text sender,memory,other" --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-lq-eval --sender L --receiver Q --maps runs/real-lq/maps-trained.pt --routes memory,other,sibling --float32 --sender-bf16
python3 -I vote.py --out runs/vote-prompts-Q2 --team Q --try-prompts chat,chat3
python3 -I vote.py --out runs/vote-prompts-L --team L --try-prompts one,three,chat,chat3
python3 -I vote.py --out runs/vote-prompts-S --team S --try-prompts one,three,chat,chat3
python3 -I vote.py --out runs/vote-one-q --team Q --memory Q:Q:runs/real-qq/maps-trained.pt --rules "" --prompt Q=three,S=three,L=three --split test
python3 -I vote.py --out runs/vote-mixed --all Q --memory Q:Q:runs/real-qq/maps-trained.pt --rules trust:1:0,mean,evidence,effect --prompt Q=three,S=three,L=three --split test
python3 -I vote.py --out runs/vote-same --all Q --memory Q:Q:runs/real-qq/maps-trained.pt --rules trust:1:0,mean,evidence,effect --prompt Q=three,S=three,L=three --split test --topic same
python3 -I vote.py --out runs/vote-ten --team QQQQQQQQQQ --all Q --memory Q:Q:runs/real-qq/maps-trained.pt --rules trust:1:0,mean --prompt Q=three,S=three,L=three --split test --topic same --batch 2
python3 -I two.py --out runs/two-prompts-Q --team QQ --try-prompts plain,chat --batch 10 --fact-bytes 240
python3 -I two.py --out runs/two-prompts-L --team LL --try-prompts plain,chat --batch 10 --fact-bytes 240
python3 -I two.py --out runs/two-ql --memory Q:Q:runs/real-qq/maps-trained.pt --rules mean,evidence,trust:1:0 --style Q=chat,S=chat,L=chat --split test --kinds bridge --batch 5 --fact-bytes 0
python3 -I two.py --out runs/two-qq --team QQ --memory Q:Q:runs/real-qq/maps-trained.pt --rules mean,evidence,effect,trust:0:0,trust:1:0 --style Q=chat,S=chat,L=chat --split test --kinds bridge --batch 5 --fact-bytes 0
python3 -I two.py --out runs/two-people-qq --team QQ --memory Q:Q:runs/real-qq/maps-trained.pt,S:Q:runs/real-sq/maps-trained.pt --rules mean,trust:0:0,evidence,effect --fact-rules mean --style Q=chat,S=chat,L=chat --split test --data people --batch 5
python3 -I two.py --out runs/two-people-ql --memory Q:Q:runs/real-qq/maps-trained.pt --rules mean,trust:0:0,evidence,effect --fact-rules mean --style Q=chat,S=chat,L=chat --split test --data people --batch 5
python3 -I two.py --out runs/two-ql-facts --memory Q:Q:runs/real-qq/maps-trained.pt --rules mean --fact-rules mean --style Q=chat,S=chat,L=chat --split test --kinds bridge --n 150 --batch 3
python3 -I two.py --out runs/two-people-one --team QQ --memory Q:Q:runs/real-qq/maps-trained.pt,S:Q:runs/real-sq/maps-trained.pt,L:Q:runs/real-lq/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --batch 5 --fact-bytes 0
python3 -I two.py --out runs/two-people-one-s2 --team QQ --memory S:Q:runs/real-sq2/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --batch 5 --fact-bytes 0
python3 -I real.py --out runs/real-qq2 --receiver Q --maps runs/real-qq/maps-trained.pt --train-steps 1000 --lr 5e-05 --mix 4,2,2 --routes memory --cpu
python3 -I real.py --out runs/real-sq2 --sender S --receiver Q --maps runs/real-sq/maps-trained.pt --train-steps 1000 --lr 5e-05 --mix 4,2,2 --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-lq2 --sender L --receiver Q --maps runs/real-lq/maps-trained.pt --train-steps 1000 --lr 5e-05 --mix 4,2,2 --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I two.py --out runs/people-one-exact --team QQ --all SL --memory Q:Q:runs/real-qq/maps.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --batch 5 --fact-bytes 0
python3 -I two.py --out runs/people-one-qq2 --team QQ --all SL --memory Q:Q:runs/real-qq2/maps-so-far.pt,S:Q:runs/real-sq2/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --batch 5 --fact-bytes 0
python3 -I two.py --out runs/people-one-count --team QQ --memory Q:Q:runs/real-qq/maps.pt,S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --batch 5 --fact-bytes 0
python3 -I two.py --out runs/people-two-plan --team QQ --memory Q:Q:runs/real-qq/maps.pt,S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --plan --batch 5 --fact-bytes 0
python3 -I two.py --out runs/hotpot-plan --team QQ --memory Q:Q:runs/real-qq/maps-trained.pt,S:Q:runs/real-sq2/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --kinds bridge --plan --batch 4 --fact-bytes 0
python3 -I vote.py --out runs/vote-ten-team --team SLSLSLSLSL --memory S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --only-memory --prompt Q=three,S=three,L=three --split test --rotations 2 --topic same --batch 2
python3 -I vote.py --out runs/vote-level --team SLSLSLSLSL --memory S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --only-memory --prompt Q=three,S=three,L=three --rotations 2 --topic same --groups 20 --batch 2
python3 -I real.py --out runs/real-sq3-fit --sender S --receiver Q --fit 1500 --wide 1,near-5,near,near+5 --routes "" --cpu
python3 -I real.py --out runs/real-lq3-fit --sender L --receiver Q --fit 1000 --wide 1,near-5,near,near+5 --fit-abstracts 1000 --routes "" --cpu
python3 -I real.py --out runs/real-sq3 --sender S --receiver Q --maps runs/real-sq3-fit/maps.pt --train-steps 1000 --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-lq3 --sender L --receiver Q --maps runs/real-lq3-fit/maps.pt --train-steps 1000 --mix 4,0,0,4 --micro 1 --routes memory,sibling --cpu
python3 -I real.py --out runs/real-sq5 --sender S --receiver Q --maps runs/real-sq3/maps-trained.pt --train-steps 1000 --mix 4,0,0,4 --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I review.py --out runs/review-practice --folder data/practice --memory S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --level S=-10.5,L=-29.7
python3 -I review.py --out runs/review-practice-whole --folder data/practice --memory S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --level S=-10.5,L=-29.7 --chars 4000 --routes texts,memories
python3 -I review.py --out runs/review-practice-s --folder data/practice --team S --memory S:Q:runs/real-sq2/maps-trained.pt --routes memories
python3 -I review.py --out runs/review-practice-s-whole --folder data/practice --team S --memory S:Q:runs/real-sq2/maps-trained.pt --chars 4000 --routes memories
python3 -I two.py --out runs/people-two-final --team QQ --memory Q:Q:runs/real-qq2/maps-trained.pt,S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --n 400 --plan --batch 5 --fact-bytes 0 --seed 1
python3 -I two.py --out runs/people-one-final --team QQ --all SL --memory Q:Q:runs/real-qq2/maps-trained.pt,S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --n 400 --batch 5 --fact-bytes 0 --seed 1
python3 -I review.py --out runs/review-practice-sq3 --folder data/practice --team S --memory S:Q:runs/real-sq3/maps-trained.pt --chars 4000 --routes memories
python3 -I review.py --out runs/review-practice-sq5 --folder data/practice --team S --memory S:Q:runs/real-sq5/maps-trained.pt --chars 4000 --routes memories
python3 -I vote.py --out runs/both-read --team S --memory S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --only-memory --together mean,product,trust:1:0 --prompt Q=three,S=three,L=three --split test
python3 -I real.py --out runs/numbers-sq --sender S --receiver Q --maps runs/real-sq2/maps-trained.pt,runs/real-sq3/maps-trained.pt,runs/real-sq5/maps-trained.pt --test-on numbers --routes none,text,memory --test 150 --float32 --sender-bf16
python3 -I real.py --out runs/echo-start-sq3 --sender S --receiver Q --maps runs/real-sq3/maps-trained.pt --train-steps 3 --lr 1e-06 --mix 4 --echo data/asks/abstracts-a.pt:4 --echo-watch data/asks/abstracts-watch.pt --micro 1 --eval-every 3 --routes "" --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/echo-start-sq5 --sender S --receiver Q --maps runs/real-sq5/maps-trained.pt --train-steps 3 --lr 1e-06 --mix 4 --echo data/asks/abstracts-a.pt:4 --echo-watch data/asks/abstracts-watch.pt --micro 1 --eval-every 3 --routes "" --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-sq6-fit --sender S --receiver Q --fit 1500 --wide 1,near-5,near,near+5,wnear,wnear+5 --routes "" --float32
python3 -I real.py --out runs/real-sq6 --sender S --receiver Q --maps runs/real-sq3/maps-trained.pt --graft runs/real-sq6-fit/maps.pt,runs/real-sq3-fit/maps.pt --train-steps 1000 --mix 4 --echo data/asks/abstracts-a.pt:4 --echo-watch data/asks/abstracts-watch.pt --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-lq6-fit --sender L --receiver Q --fit 1500 --wide 1,near-5,near,near+5,wnear --cuts reader --fit-abstracts 500 --routes "" --cpu
python3 -I real.py --out runs/real-lq6 --sender L --receiver Q --maps runs/real-lq3/maps-trained.pt --cuts reader --graft runs/real-lq6-fit/maps.pt,runs/real-lq3-fit/maps.pt --train-steps 1000 --mix 4 --echo data/asks/abstracts-a.pt:4 --echo-watch data/asks/abstracts-watch.pt --micro 1 --routes memory,sibling --cpu
# after 22 December, 17:00 (the runs on rented cards: one line each in jobs/*.txt, started with `modal run --detach cloud.py --jobs jobs/<file>.txt`)
python3 -I asks.py --kind abstracts --texts 640 --out data/asks/abstracts-a.pt
python3 -I asks.py --kind abstracts --texts 32 --held-out --out data/asks/abstracts-watch.pt
python3 -I wordless.py --out runs/wordless
python3 -I teach.py --out runs/teach-matrix --what matrix --k 4 --steps 600 --lr 3e-4   # teach-matrix-slow: --lr 1e-4
python3 -I teach.py --out runs/teach-steps --what steps --k 4 --steps 600 --lr 0.03     # teach-steps-slow: --lr 0.01
python3 -I bend.py --out runs/bend
python3 -I real.py --out runs/real-shallow-fit --sender S --receiver Q --fit 1500 --wide 0,1,w1 --routes "" --float32
python3 -I real.py --out runs/real-shallow --sender S --receiver Q --maps runs/real-shallow-fit/maps.pt --train-steps 1000 --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-sq7-fit --sender S --receiver Q --fit 1500 --wide 1,near-5,near,near+5,wnear,wnear+5,book --routes "" --float32
python3 -I soup.py --runs runs/calm-book-0,runs/calm-book-1,runs/long-book-fast --out runs/soup-book
python3 -I real.py --out runs/covid-test --sender S --receiver Q --maps runs/soup-book/maps-trained.pt,runs/real-sq6/maps-trained.pt --test-on covid-test --test 300 --per 99 --routes memory,text --float32 --sender-bf16
python3 -I review.py --out runs/review-practice-final --folder data/practice --team S --memory S:Q:runs/soup-book/maps-trained.pt --chars 4000
python3 -I review.py --out runs/review-agents --folder data/agents --team S --memory S:Q:runs/soup-book/maps-trained.pt --chars 4000
python3 -I point.py --run runs/review-agents
python3 -I page.py --folder data/agents --memories runs/review-agents --out page/agents.html
# 23 December, from 03:30 (review.py chose the old way until 06:20: add --letters 0 to the review commands above for the same numbers)
python3 -I real.py --out runs/length-4 --float32 --sender-bf16 --sender S --receiver Q --maps runs/soup-book/maps-trained.pt --routes memory,text --join 4   # length-1, length-2: --join 1, 2
python3 -I late.py --out runs/late-4 --memory S:Q:runs/soup-book/maps-trained.pt --join 4
python3 -I review.py --out runs/pieces-practice-small-early --folder data/practice --chars 800 --routes memories,texts --team S --memory S:Q:runs/soup-book/maps-trained.pt
#   pieces-covid-small-whole, -early: --folder data/covid/dev --chars 4000, 800; pieces-covidtest-small: data/covid/test, 800; pieces-agents-small: data/agents, 800
python3 -I library.py --out runs/library-small-test --memory S:Q:runs/soup-book/maps-trained.pt --folder data/covid/test   # library-small-dev: data/covid/dev
# 24 December: a thought as a stream (on the Mac)
python3 -I sound.py --out runs/sound-tracks --tracks 6144,1024,512,256,128,64,32,16 --test 48
python3 -I stream.py --out runs/stream --test 48
sh jobs/protocol-mac.sh        # the learned protocol, its tests, pulses, frames (needs the exam: asks.py --kind squad / abstracts, see jobs/)
sh jobs/protocol-more-mac.sh   # the ten papers over the learned line, gentler frames and their control
python3 -I coarse.py --line runs/protocol/line.pt --out runs/protocol-coarse
python3 -I voice.py --line runs/protocol/line.pt:128
python3 -I thought_page.py --line runs/protocol/line.pt:256 --out page/thought-page.html
# 25 December: a glance, a question as a thought, a second thought (on the Mac)
sh jobs/words-mac.sh           # tracks for the word pieces themselves, and their control
sh jobs/glance-mac.sh          # everything about asking: one command after the other, about two days
python3 -I glance_page.py --out page/glance-page.html
# 29 and 30 December: conversations practised together, whole plans, the surest answers (on the Mac)
zsh jobs/talks-mac.sh 1; zsh jobs/talks-mac.sh 2   # practice, tests, stopwatch, one after the other
zsh jobs/beside-mac.sh         # a thousand steps more with words and signs side by side
zsh jobs/night-mac.sh          # Qwen alone with whole folders, controls, questions of another origin
zsh jobs/library-mac.sh        # the same among all 21,100 passages; Qwen alone reads the 20 best of them
zsh jobs/alone-mac.sh          # one Qwen does everything by itself, step by step
zsh jobs/knows-mac.sh 1        # SmolLM2 gets to know the whole question, too
zsh jobs/due-mac.sh            # the ceiling for every asker: it says exactly what is due
python3 -I ranges.py           # how sure the differences over whole conversations are
zsh jobs/big-mac.sh 1; zsh jobs/big-mac.sh 2       # a Qwen three times as big asks
# 31 December: do the signs still help when both know the question, where, and what do they say (on the Mac)
zsh jobs/knows-mac.sh 3; zsh jobs/knows-mac.sh 4   # questions that people wrote; the rivals: an English sentence, a stranger's signs
python3 -I where_signs_help.py --out runs/where-signs-help
python3 -I swap.py --out runs/swap --cpu
python3 -I more_questions.py --out runs/converse-more; zsh jobs/more-mac.sh    # the close comparisons with 1,815 further questions
zsh jobs/self-mac.sh 1         # one Qwen that does everything by itself feels its own signs
zsh jobs/big-more-mac.sh 1; zsh jobs/big-more-mac.sh 2      # the bigger Qwen asks, and SmolLM2 knows the question; people's questions
zsh jobs/alone-big-mac.sh      # its rival: the bigger Qwen does everything by itself
zsh jobs/step-mac.sh 1         # a rival that costs nothing: SmolLM2 is told at which step of the plan it is
for w in words "names and signs"; do python3 -I threads.py --out "runs/threads-knows-last-${w// /-}" --knows runs/knows --with-words --modes plan --width 1 --last question --sure "runs/threads-knows-${w// /-}" --ways "$w" --free --cpu; done      # another one: at the last step it hears the question itself again (and with --run runs/converse-other)
zsh jobs/borrow-mac.sh 1; zsh jobs/borrow-mac.sh 2      # Qwen never reads, it answers from SmolLM2's memory of the passages; the same practice for the one that reads
zsh jobs/quotes-mac.sh 1; zsh jobs/quotes-mac.sh 2; zsh jobs/quotes-mac.sh 3      # an answer has to stand in the passage, word for word: the one that never reads, the one that reads, and practice with it
zsh jobs/skim-mac.sh; python3 -I skim.py --reads runs/ten-reads --others "Qwen remembers=runs/ten-borrowed;SmolLM2 answers=runs/ten-knows" --out runs/skim      # skim ten passages, read one
python3 -I reranks.py --reads runs/ten-reads --finger runs/ten-knows --out runs/reranks      # could a ready-made model that ranks passages point just as well?
python3 -I nods.py runs/ten-knows --reads runs/ten-reads --out runs/nods      # Qwen only nods at SmolLM2's surest answers
python3 -I fingers.py runs/ten-knows --out runs/fingers      # SmolLM2 points at the places where it is surest, Qwen looks there: how much does it have to see?
NAME=points LOOK="--looks-up 2 --around 2" zsh jobs/points-mac.sh 1; NAME=points-one LOOK="--looks-up 1 --around 2" zsh jobs/points-mac.sh 1; zsh jobs/points-mac.sh 2; zsh jobs/points-mac.sh 4; zsh jobs/points-mac.sh 5      # the same in whole plans, with a nod, and without signs; the rival reads all five passages itself
python3 -I pointed.py --out runs/pointed --cpu      # places at which SmolLM2 really points, right or wrong, for practice
for n in 1 4 2 3; do zsh jobs/big-points-mac.sh $n; done      # a Qwen three times as big thinks: practice, whole plans, the stopwatch
zsh jobs/folder-mac.sh 1; zsh jobs/folder-mac.sh 2; zsh jobs/folder-mac.sh 3      # a whole folder in mind that it has never read; SmolLM2 knows the question while it reads; the one that reads, on people's questions
zsh jobs/big-thinker-mac.sh 1; zsh jobs/big-thinker-mac.sh 2; zsh jobs/big-thinker-mac.sh 3      # a Qwen three times as big thinks, with a borrowed memory and as the one that reads; the stopwatch
# 1 January: a tree of answers and one nod at the end, second opinions, controls (on the Mac)
for n in tree english second sentence words big-tree pace; do zsh jobs/new-year-mac.sh $n; done
python3 -I which_end.py --out runs/which-end runs/threads-tree runs/threads-tree-other
python3 -I which_end.py --out runs/which-end-big runs/threads-big-tree runs/threads-big-tree-other
# the exam: 600 new questions of each kind, which no test had used; what we expected is in the notebook
for n in 0 1 2 3 4; do zsh jobs/fresh-mac.sh $n; done
python3 -I exam.py            # which of these expectations hold, by rules that were written down before most of it had run (--old: the same sums with the old questions)
python3 -I first_steps.py --out runs/first-steps; python3 -I plan_ends.py --gather; python3 -I plan_ends.py      # where plans for people's questions fail, and whether Qwen knows where its plan ends
# practice with questions that people wrote, and with both of their steps
for n in 1 2 3 4 5; do zsh jobs/people-mac.sh $n; done
zsh jobs/four-mac.sh 1; zsh jobs/four-mac.sh 2      # the lone Qwen follows four threads, too
for n in 1 2 3 4 5 6 7 8; do zsh jobs/tree-mac.sh $n; done      # the tree: the small Qwen and the bigger one, without signs, the last word, the bigger one's fair rival, and who has to plan
zsh jobs/fresh-mac.sh 5; zsh jobs/fresh-mac.sh 6      # the exam for the tree and for the lone Qwen with four threads
for n in 7 8 9; do zsh jobs/people-mac.sh $n; done      # the tree after the practice, and the lone Qwen after the same practice
for s in small people big; do zsh jobs/pace-mac.sh $s; done      # by the stopwatch; nothing else may run
zsh jobs/pace-mac.sh practised; zsh jobs/pace-mac.sh seven
zsh jobs/fresh-mac.sh 7      # the exam after the practice: the tree, and the lone Qwen with four threads
CPU=1 zsh jobs/people-mac.sh 11; CPU=1 zsh jobs/people-mac.sh 12      # do the signs still matter after the practice? The tree with the pointed words alone, old and new questions
# 1 and 2 January: a really big thinker on the Mac (Qwen2.5-7B in four bits, mlx_lm in an environment of its own, see jobs/seven-mac.sh)
zsh jobs/seven-mac.sh 0; zsh jobs/seven-mac.sh 1; zsh jobs/seven-mac.sh 2      # it is rounded; a first look, without examples
for n in 5 7 8 12; do zsh jobs/seven-mac.sh $n; done      # with six worked examples; it may think aloud; it searches itself, step by step, and reads once more what it has seen
EVERY=2 zsh jobs/seven-mac.sh 11      # its exam: every second of the 1,200 new questions, with what it has to beat
zsh jobs/seven-mac.sh 17      # the same for the whole folder in chance order, with examples of its own kind
zsh jobs/seven-mac.sh 15; zsh jobs/seven-mac.sh 16      # the small Qwen that does everything by itself goes through the folder for it, in place of the two
python3 exam_big.py; python3 exam_big.py --lone      # does what was written down beforehand hold?
zsh jobs/joins-mac.sh 1; zsh jobs/joins-mac.sh 2; EVERY=2 zsh jobs/joins-mac.sh 3      # it sends the signs itself (joins.py)
SET=none zsh jobs/seven-mac.sh 3; zsh jobs/seven-mac.sh 13; zsh jobs/seven-mac.sh 14      # a library of 21,100 passages instead of a folder
zsh jobs/seven-mac.sh 9; EVERY=2 zsh jobs/seven-mac.sh 10      # a sentence from everything else that SmolLM2 has read; and how likely it finds SmolLM2's answers
for n in 1 2 3; do zsh jobs/study-mac.sh $n; done      # 3,000 questions for the big one to practise with (study.py)
zsh jobs/study-mac.sh 4      # it practises on the Mac, a night long (or on a rented card: jobs/study-put.sh, jobs/study.txt)
zsh jobs/study-put.sh list      # and what goes to a rented card for that; the commands stand in there
for n in 1 2 3; do zsh jobs/memory-mac.sh $n; done      # it never reads: SmolLM2 reads, and it takes over what SmolLM2 has in mind (big_memory.py)
zsh jobs/memory-mac.sh 5; zsh jobs/memory-mac.sh 6      # and SmolLM2, who has the text in front of it, sees to the spelling (--spelled)
zsh jobs/memory-mac.sh 7      # the same with six worked examples in front that the maps have not practised with: worse
zsh jobs/memory-mac.sh 8      # the maps anew, for a memory in the pieces that the big one would make of the text itself (--cuts big)
python3 -I made.py --many 8000 --out runs/scout-made      # 8,000 questions of several steps, and what somebody could have found for them (no model)
for n in 9 10 11 4; do zsh jobs/memory-mac.sh $n; done      # the second practice, with longer texts and whole folders; its tests; it says pages again that it has never read; and the memory of a whole folder around what it reads, or to choose what it reads
python3 -I exam_big.py --memory; python3 -I exam_big.py --spelled; python3 -I exam_big.py --second; python3 -I exam_big.py --eye own      # does what was written down hold?
