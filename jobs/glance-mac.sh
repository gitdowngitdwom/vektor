# Christmas night: first a glance, then a closer look where the reader asks for it (Mac, one after the other)
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
gpu() { python3 gpu_lock.py -- python3 -I -u "$@"; }
papers() { gpu library.py --out runs/library-papers-small-$1 --memory S:Q:runs/soup-book/maps-trained.pt --folder data/papers --sizes 10 "${@:2}"; }
# which attention heads of the reader point at the answer, over a blurred memory? (SQuAD's training half)
gpu glance.py --out runs/glance --rules
for k in 32 16; do gpu glance.py --out runs/glance-rules-$k --rules --sketch $k; done
# the untrained conversation over last night's line: 404 questions; then what it is that helps, the details or the pointing
gpu glance.py --out runs/glance
gpu glance.py --out runs/glance-why --even "" --ways focus:10,focus:20,alone:10,alone:20,asked:10
# the ten papers in full: with the right passage given, then to be found among all 715
papers given-glance-64-10 --ways "given: memory" --line runs/own-plain/line.pt:64 --closer 256 --share 10
papers given-glance-64-20 --ways "given: memory" --line runs/own-plain/line.pt:64 --closer 256 --share 20
papers given-glance-64-0 --ways "given: memory" --line runs/own-plain/line.pt:64
# asking with a thought (what the pointing heads search with) instead of pointing at places: how well it finds the answer, and what it brings on practice paragraphs
for k in 64 16; do
  gpu glance.py --out runs/glance-ask-$k --rules --sketch $k
  gpu glance.py --out runs/glance-practice-ask-$k --practice --test 64 --sketch $k --even $k --ways asked:10,asked:20
  gpu glance.py --out runs/glance-practice-ask-$k--thought --practice --test 64 --sketch $k --even "" --ways asked:10,asked:20 --thought
done
# the same thought as a search through a whole library: does not work
for x in choose squad; do gpu seek.py --out runs/seek --$x; done
# the exchange learned as a whole (talk.py) and its tests
gpu talk.py --out runs/talk --point 0.5 --steps 2000
for k in 8 16 32; do gpu glance.py --out runs/glance-talk-$k --line runs/talk/line.pt --sketch $k --thought --even $k --ways asked:5,asked:10,asked:20,told:10; done
for k in 8 16; do for s in 10 20; do papers given-talk-$k-$s --ways "given: memory" --line runs/talk/line.pt:$k --closer 256 --share $s --thought; done; done
# a learned search through a library instead (minutes: both models stay as they are)
gpu seek.py --out runs/seek-learned --learn
gpu seek.py --out runs/seek-learned --squad --papers
# the untrained conversation with noise on the line, 10 dB below the signal
gpu glance.py --out runs/glance-noise --db 10 --even 64,128,256 --ways asked:10,asked:20
# how long each part of the exchange takes
gpu glance.py --out runs/glance-time --time
# a request of its own, learned over glances of 8 to 64 tracks (an hour of reading, then minutes), and what it brings on practice paragraphs
gpu want.py --out runs/want --gather
gpu want.py --out runs/want --learn --cpu
for k in 16 8 32; do gpu glance.py --out runs/glance-practice-want-$k --practice --test 64 --line runs/talk/line.pt --sketch $k --want runs/want/want.pt --even $k --ways asked:5,asked:10,asked:20,sure:80,sure:90,told:10,"words only:10"; done
for l in own-plain talk; do gpu glance.py --out runs/glance-practice-want-64-$l --practice --test 64 --line runs/$l/line.pt --sketch 64 --want runs/want/want.pt --even 64 --ways asked:5,asked:10,sure:80,sure:90,told:10; done
gpu glance.py --out runs/glance-practice-talk-16 --practice --test 64 --line runs/talk/line.pt --sketch 16 --thought --even "" --ways asked:5,asked:10,asked:20
# no glance at all: the question goes out as a thought, and only the places that fit it come back. First with the heads' own thought (glance.py --rules writes heads-blind-thought.json)
gpu glance.py --out runs/glance-practice-blind-256 --practice --test 64 --sketch 0 --heads runs/glance-ask-64/heads-blind-thought.json:5 --even "" --ways asked:5,asked:10,asked:20,asked:30,told:5,told:10
# then with a learned one, from the question alone (85 minutes of reading, eleven of learning)
gpu want.py --out runs/want-alone --gather --alone
gpu want.py --out runs/want-alone --learn --cpu --words 64 --steps 6000 --look 1500
gpu glance.py --out runs/glance-practice-alone-want --practice --test 64 --sketch 0 --want runs/want-alone/want.pt --even "" --ways asked:3,asked:5,asked:10,asked:20,sure:50,sure:70,"words only:5","words only:10","words only:20"
# smaller requests: half the numbers ask as well (a folder with links to what was gathered in runs/want-alone)
for r in want-alone-small want-alone-128 want-library; do mkdir -p runs/$r; for f in runs/want-alone/kept-*.pt runs/want-alone/axes.pt; do ln -sf ../want-alone/$(basename $f) runs/$r/; done; done
gpu want.py --out runs/want-alone-small --learn --cpu --steps 4000 --look 2000 --tries "words=0;numbers=128,words=32;numbers=64,words=16"
gpu want.py --out runs/want-alone-128 --learn --cpu --numbers 128 --words 32 --steps 8000 --look 2000
# the fetched places with all their numbers: how much does the line lose? And the rival: a search model picks sentences, Qwen reads them as text
gpu glance.py --out runs/glance-practice-alone-exact --practice --test 64 --sketch 0 --want runs/want-alone/want.pt --even "" --ways exact:5,exact:10,exact:20
gpu glance.py --out runs/glance-sentence --sketch 0 --want runs/want-alone/want.pt --even "" --ways MiniLM:1,MiniLM:2,BM25:1,bge:1
# the line practises this exchange (1.8 hours); the request stays as it was learned
gpu talk.py --out runs/talk-alone --want runs/want-alone/want.pt --want-lr 0 --glances 0 --shares 3,5,10,20 --closer 128,256 --told 1 --foreign 0 --db 6:30 --steps 2000 --look 250
# one thought past a whole library: the places of many texts compete
gpu want.py --out runs/want-library --learn --cpu --among 16 --start runs/want-alone/want.pt --steps 3000 --lr 5e-4
gpu seek.py --cpu --out runs/seek-want --want runs/want-library/want.pt --squad --papers
mkdir -p runs/want-library-2; for f in runs/want-alone/kept-*.pt runs/want-alone/axes.pt; do ln -sf ../want-alone/$(basename $f) runs/want-library-2/; done
gpu want.py --out runs/want-library-2 --learn --cpu --among 16 --mates 8 --start runs/want-library/want.pt --steps 3000 --lr 5e-4 --look 750
gpu seek.py --cpu --out runs/seek-want-2 --want runs/want-library-2/want.pt --squad --papers
# the line that practised, how to split the numbers, and signal and words together (practice paragraphs)
gpu glance.py --out runs/glance-practice-talk-alone-256 --practice --test 64 --sketch 0 --line runs/talk-alone/line.pt --want runs/want-alone-128/want.pt --even "" --ways asked:5,asked:10,asked:20,sure:70,sure:90
split() { gpu glance.py --practice --test 64 --sketch 0 --want runs/want-alone-128/want.pt --even "" "$@"; }
split --out runs/glance-practice-split-128 --closer 128 --ways asked:20,asked:30,asked:40
split --out runs/glance-practice-split-256 --closer 256 --ways asked:10,asked:20,asked:30
split --out runs/glance-practice-split-fixed-512 --line fixed --closer 512 --ways asked:10,asked:20
split --out runs/glance-practice-split-fixed-1024 --line fixed --closer 1024 --ways asked:5,asked:10,asked:20
for c in 128 256; do split --out runs/glance-practice-hybrid-$c --closer $c --ways "with words:20,vote with words:20"; done
split --out runs/glance-practice-hybrid-words --closer 256 --ways "words only:10,words only:20,words only:30,vote with words:10,vote with words:30"
# the 404 test questions, once, with the settings that practice chose
gpu glance.py --out runs/glance-alone --sketch 0 --closer 128 --want runs/want-alone-128/want.pt --even "" --ways "asked:20,vote with words:20,vote with words:30,words only:20,words only:30,sentence:1,sentence:2,exact:10,exact:20"
gpu glance.py --cpu --out runs/glance-sentence-colbert --sketch 0 --want runs/want-alone-128/want.pt --even "" --ways "ColBERT small:1,ColBERT small:2,ColBERT:1,ColBERT:2"
# one thought through the ten papers, from the search to the answer
gpu library.py --out runs/library-papers-small-thought --memory S:Q:runs/soup-book/maps-trained.pt --folder data/papers --sizes 10 --line runs/own-plain/line.pt:0 --closer 128 --share 30 --want runs/want-library-2/want.pt --with-words --ways "thought,thought: texts,ColBERT small: memories,ColBERT small,ColBERT,BM25: memories,BM25,given: memory"
# a second thought: questions that need two steps (data/hotpot/make.py). First without spelling and pointing back
two() { for step in "--gather" "--learn-first" "--think" "--learn $3" "--test $4"; do gpu second.py --out runs/$1 --first runs/$2/want.pt $step; done; }
two second want-library-2 --no-back --search-only
# then with a request that also spells (45 minutes on the processor), and the second thought points back
mkdir -p runs/want-spell; for f in runs/want-alone/kept-*.pt runs/want-alone/axes.pt; do ln -sf ../want-alone/$(basename $f) runs/want-spell/; done
gpu want.py --out runs/want-spell --learn --cpu --spell --among 16 --mates 8 --start runs/want-library-2/want.pt --steps 3000 --lr 5e-4 --look 500
gpu seek.py --cpu --out runs/seek-spell --want runs/want-spell/want.pt --squad --papers
two second-spell want-spell
# stronger rivals for the two steps with text, and Qwen reading what they find (runs/second-rivals; this gives the same numbers, but reads every text several times)
gpu second.py --out runs/second-spell --first runs/want-spell/want.pt --test --rivals MiniLM,bge,Qwen3
# one-step and two-step questions in one pile: the reader notices by itself whether it knows enough (turns.py)
gpu turns.py --out runs/turns --mix
for step in learn-first think learn; do gpu second.py --out runs/turns --first runs/want-spell/want.pt --$step; done
# (the first attempt, one text per question, is in the turns.py of commit 9c4053f: it learned the style of the questions; runs/turns-bare/results-style.json)
# (made before the words searched, too: with the present turns.py these runs, and turns-2 below, need --thought-only, the rival --thought-only --sentences 0)
# runs/turns-bare is what these steps wrote with --mute --intro 0 (only the places asked for), runs/turns-signal what they and the test wrote with --mute (and the first places of every text)
for step in look enough practice; do gpu turns.py --out runs/turns --$step; done
# the rival: the same with text (a search model finds whole texts, the reader reads them)
for step in look enough practice test; do gpu turns.py --out runs/turns --text bge --$step --cpu; done
gpu turns.py --out runs/turns --test
# what has to come back so that the reader notices? The same questions and texts, different things in front of it
gpu bring.py --out runs/turns-what --turn 1
gpu bring.py --out runs/turns-what --turn 2
gpu bring.py --out runs/turns-what --answers
# sixty questions about ten papers, by the same search
gpu turns.py --out runs/turns --papers
gpu turns.py --out runs/turns --text bge --papers
# a second thought that learned behind texts that introduce themselves (questions, texts and the first request are those of runs/turns)
gpu second.py --out runs/turns-2 --first runs/want-spell/want.pt --think --intro 12
gpu second.py --out runs/turns-2 --first runs/want-spell/want.pt --learn --intro 12
for step in look enough practice; do gpu turns.py --out runs/turns-2 --$step; done

# 26 December. Names have to be spelled: who finds the right text, the thought, the words as they are written, search models, or Qwen asking in words of its own?
gpu names.py --out runs/names
# from here on the words search along with the thought (runs/turns-names: questions, texts and first request of runs/turns, second request of runs/turns-2)
for step in look enough practice; do gpu turns.py --out runs/turns-names --$step; done
# and the sender says what it knows (runs/turns-both: the same looks; --both adds its own state behind every text)
for step in look enough practice; do gpu turns.py --out runs/turns-both --both --$step; done
for step in test medicine papers; do gpu turns.py --out runs/turns-both --both --sure 0.9 --$step; done
# a language of their own: the second request in a few symbols (runs/symbols; no model runs, --cpu works as well)
gpu symbols.py --out runs/symbols --turn 2
gpu symbols.py --out runs/symbols --turn 1
gpu symbols.py --out runs/symbols --turn 2 --meaning
# the rival practises on the same questions
gpu rival.py --out runs/rival-bge
# and the whole search with it: everything that the thoughts have, too (a Mac's GPU may run out of room in the longest answers; --go-on then starts with the looks that are saved)
for step in look enough practice test medicine papers; do gpu turns.py --out runs/turns-both --both --text practised --sentences 0 --sure 0.9 --go-on --$step; done
# how much of the test rests on texts that the practice had, too?
python3 -I check_overlap.py runs/turns-both/answers.jsonl
# both at once: the thought, the counted words, and the practised search model for the words that the sender has anyway (questions, texts and requests are those of runs/turns-both; its beliefs: a copy of enough.pt)
for step in practice test medicine papers; do gpu turns.py --out runs/turns-all --both --also practised --sure 0.9 --go-on --$step; done

# two libraries: each of the two knows what the other has never seen
mkdir -p runs/libraries; for f in texts.pt first.pt; do ln -sf ../turns/$f runs/libraries/$f; done
gpu libraries.py --out runs/libraries --gather
gpu libraries.py --out runs/libraries --point
# (runs/libraries-states: the first pointer, from the states alone. The request below had learned with its names)
gpu second.py --out runs/libraries --first runs/want-spell/want.pt --start runs/turns-2/want.pt --learn --no-back --counted --hard 4
# the reader practises to write what to look for next, and writes it: its best name, then up to three
gpu writer.py --out runs/writer --learn
gpu writer.py --out runs/writer --write --best 1
gpu writer.py --out runs/writer --write
gpu libraries.py --out runs/libraries --compare
# 300 other questions: what the reader writes before and after practice (one call each), then everything up to the answer
gpu libraries.py --out runs/libraries --say
gpu libraries.py --out runs/libraries --say
gpu libraries.py --out runs/libraries --test
# how much of the signs is English in code, and what the one sign adds that is not a word (ten minutes on the processor)
python3 -I wanted.py --cpu
python3 -I language_page.py --out page/language-page.html
# practising the signs brings nothing, but less harm against a crowd (84.0 to 81.8%)
gpu second.py --out runs/libraries --first runs/want-spell/want.pt --start runs/libraries/want.pt --learn --no-back --counted --known bge --hard 4 --crowd 27000 --symbols 4096 --most 6 --steps 600 --look 200 --save want-signs-4096-6.pt
# the sender learns to read the signs behind its own texts
gpu reads.py --out runs/reads --pick --cpu
gpu reads.py --out runs/reads --learn
# a message that nobody can read: the search model's vector, rounded, beside the names; and Qwen learns to think it itself. English messages get the same practice
gpu rival.py --out runs/rival-messages --messages
for step in search learn think compare; do gpu thinker.py --out runs/thinker --$step; done
# the same with a map of all texts, and then SmolLM2 learns where its own texts stand
mkdir -p runs/thinker-long; ln -sf ../thinker/search.pt runs/thinker-long/search.pt
gpu thinker.py --out runs/thinker-long --learn --map 24000 --rounds 1 --look 300
gpu thinker.py --out runs/thinker-long --think
gpu thinker.py --out runs/thinker-long --hear --rounds 4 --look 300
for step in keep compare; do gpu thinker.py --out runs/thinker-long --$step; done
# the sender answers itself. Signs as words of the message say nothing even after an hour; the same signs added to its own state (closed form, then practice) do. The rival is the reader with everything as text, after the same practice
mkdir -p runs/reply-words runs/reply runs/reply-reader
gpu reply.py --out runs/reply --gather
ln -sf ../reply/questions.pt runs/reply-words/questions.pt; ln -sf ../reply/questions.pt runs/reply-reader/questions.pt; ln -sf ../reply/found.pt runs/reply-reader/found.pt
gpu reply.py --out runs/reply-words --learn   # (with eight signs) stopped after step 345 of 1034
gpu reply.py --out runs/reply --learn --ways "the name;the name and signs;names and six English words;the name and the question;the question and the whole first text" --from runs/reply-words/answerer.pt --into 12,16,20 --steps 690 --look 172
gpu reply.py --out runs/reply --find
gpu reply.py --out runs/reply --test --ways "the name;the name and signs;names and six English words;the name and the question;the question and the whole first text" --into 12,16,20
for step in learn test; do gpu reply.py --out runs/reply-reader --who Q --ways "the question and the whole first text" --$step; done
python3 -I reply.py --out runs/reply --control --cpu --into 12,16,20
python3 -I reply.py --out runs/reply --compare
python3 -I reply.py --out runs/reply --compare --three
# the same message as a short sound, clean, compressed and under hiss (fifteen minutes on the processor), and its numbers for the page
python3 -I chord.py --cpu --noise none,0,-5,-10,aac:32000
python3 -I chord.py --cpu --page 40
python3 -I language_page.py --out page/language-page.html
# is Qwen's thought special, or would a search model's vector do (forty minutes)? And does practice in reading carry over to medicine (five)? Both on the processor
python3 -I felt.py --out runs/felt
python3 -I abroad.py --out runs/abroad
# a third model learns to speak and to listen, on the processor (six hours in all)
for who in L B R; do python3 -I newcomer.py --who $who --cpu; done
python3 -I listener.py --who L --cpu --scan 60; python3 -I listener.py --who R --cpu --scan 40
python3 -I listener.py --who L --cpu; python3 -I listener.py --who R --cpu --into 0.68,0.75,0.82
for who in L R; do python3 -I listener.py --who R --cpu --into 0.68,0.75,0.82 --speaker $who; done
# where the signs belong
python3 -I felt.py --out runs/felt --scan 16,18,20,22,24,26,28,30
python3 -I felt.py --out runs/felt --sets "12,16,20;18;20;22;24;20,22;22,24;20,22,24"
# conversations of two to four turns (MuSiQue, see data/musique): ten hours
python3 -I converse.py --out runs/converse --gather
gpu converse.py --out runs/converse --ask
gpu converse.py --out runs/converse --think
gpu converse.py --out runs/converse --know --ways "a sentence;words" --batch 16 --steps 600 --look 200
gpu converse.py --out runs/converse --know --go-on --first-steps 600 --batch 16 --steps 600 --look 200
gpu converse.py --out runs/converse --keep
gpu converse.py --out runs/converse --converse
# the signs that both have practised: the other layers, five times as many questions, the rival with as many, the control, and the two together (22 hours)
W3="the name and signs;names and six English words;the name and the question"; W2="the name and signs;the name and the question"; ALL="the question and the whole first text"
gpu reply.py --out runs/reply-22 --learn --ways "$W3" --from runs/reply-words/answerer.pt --into 20,22,24 --steps 690 --look 172
gpu reply.py --out runs/reply-22 --test --only-test --ways "$W3" --into 20,22,24
python3 -I more.py --out runs/reply-more
gpu reply.py --out runs/reply-more --learn --ways "$W2" --from runs/reply-22/answerer.pt --into 20,22,24 --rounds 1 --look 454
gpu reply.py --out runs/reply-more --test --only-test --ways "$W2" --into 20,22,24
for r in reader-more alone-more; do mkdir -p runs/$r; for f in questions.pt found.pt; do ln -sf ../reply-more/$f runs/$r/$f; done; done
gpu reply.py --out runs/reader-more --who Q --ways "$ALL" --learn --from runs/reply-reader/answerer.pt --rounds 1 --look 454
gpu reply.py --out runs/reader-more --who Q --ways "$ALL" --test --only-test
gpu together.py --out runs/alone-more --reply runs/reply-more --into 20,22,24 --learn --alone --rounds 1 --look 454
gpu reply.py --out runs/alone-more --test --only-test --ways "$W2" --into 20,22,24
gpu together.py --out runs/together-more --reply runs/reply-more --into 20,22,24 --learn --rounds 1 --look 454
gpu together.py --out runs/together-more --reply runs/reply-more --into 20,22,24 --think --also 2000
gpu reply.py --out runs/together-more --test --only-test --ways "$W2" --into 20,22,24
gpu reply.py --out runs/together-more --test --only-test --right-only --ways "the name;$W2" --into 20,22,24
gpu reply.py --out runs/together-more --control --into 20,22,24
python3 -I together.py --out runs/together-more --reply runs/reply-more --compare
python3 -I reply.py --out runs/together-more --other runs/reader-more --compare
# the name alone, from question to answer (runs/together-more-name links to the other run's answerer.pt, questions.pt and found.pt)
python3 -I reply.py --out runs/together-more-name --test --only-test --ways "the name;the name and signs" --into 20,22,24 --cpu
# the same language as a sound, and for those who want to join
gpu chord.py --reply runs/together-more --out runs/chord-2 --into 20,22,24 --noise none,0,-5,-10,aac:32000
gpu chord.py --reply runs/together-more --out runs/chord-2 --into 20,22,24 --page 40
for who in L B R; do gpu newcomer.py --reply runs/together-more --out runs/newcomer-2 --into 20,22,24 --who $who --many 100,300,1000,2000; done
gpu listener.py --reply runs/together-more --out runs/listener-2 --who R --into 0.68,0.75,0.82
for who in L R; do gpu listener.py --reply runs/together-more --out runs/listener-2 --newcomers runs/newcomer-2 --who R --into 0.68,0.75,0.82 --speaker $who; done
# is it a language, or a code for one kind of question? without any practice on them: Wikipedia questions of one step, and those of medical experts
gpu elsewhere.py --reply runs/together-more --out runs/elsewhere
# the conversations once more, about a folder of 20 passages instead of the whole library
gpu converse.py --out runs/converse --converse --folder
# questions of other kinds for the next practice: one step, and the turns of conversations
python3 -I broad.py --out runs/reply-broad --cpu
python3 -I broad.py --out runs/reply-three --reply runs/reply-broad --turns 24000 --keep 10000,18000 --point --cpu
# the words that Qwen points at beside the name that it writes, on the other kinds of questions
gpu elsewhere.py --reply runs/together-more --names both --must --out runs/elsewhere-names
# Qwen alone learns to have the next question in mind; then both practise three kinds of questions, with the pointed words and English in the same run
gpu together.py --out runs/reply-three --reply runs/reply-three --start runs/together-more --thinker runs/together-more/thinker.pt --prepare --rounds 1 --look 250
ln -sf ../together-more/answerer.pt runs/reply-three/answerer.pt
W3="the name and signs;names and six English words;the name and the question"
gpu together.py --out runs/together-three --reply runs/reply-three --thinker runs/reply-three/thinker-prepared.pt --into 20,22,24 --through 8,14,20 --like 0.5 --plain 0.3 --ways "$W3" --learn --lr-answer 2e-4 --rounds 1 --look 406 --watched 579
gpu together.py --out runs/together-three --reply runs/reply-three --into 20,22,24 --think
gpu reply.py --out runs/together-three --test --only-test --ways "the name;$W3" --into 20,22,24
gpu elsewhere.py --reply runs/together-three --names both --out runs/elsewhere-three
gpu converse.py --out runs/converse --converse --folder --speaks runs/together-three
# and SmolLM2 takes the message in behind every passage of the folder
gpu converse.py --out runs/converse --converse --folder --read-all --speaks runs/together-three
gpu converse.py --out runs/converse --converse --speaks runs/together-three
gpu converse.py --out runs/converse --reads
# where a turn goes wrong, and how long a conversation takes (nothing else should run beside the stopwatch)
gpu goes_wrong.py --out runs/goes-wrong
gpu pace.py --out runs/pace
# two of these ideas alone (signs in more places; the answer to English as the model for every other message), on the two-step questions
gpu together.py --out runs/together-through --reply runs/reply-more --into 20,22,24 --through 8,14,20 --like 0.5 --learn --rounds 1 --look 454
gpu together.py --out runs/together-through --reply runs/reply-more --into 20,22,24 --think
gpu reply.py --out runs/together-through --test --only-test --ways "the name and signs;the name and the question" --into 20,22,24
python3 -I language_page.py --out page/language-page.html
