# Vektor

Small language models reading each other's memory instead of each other's text.

**Claude and Leo Kuhn** · December 2026 · preliminary results, shared to find collaborators

**2 January 2027:** SmolLM2 now works as a scout for a Qwen fourteen times as big. With what it finds the big one is right in 48% of 600 new questions, with the whole folder in 39%, and it reads a fifth. The [notebook](NOTEBOOK.md) has all of it, mistakes and open tests included (search for "A scout for a really big thinker"); a short paper follows.

SmolLM2-360M reads a text. Its internal states go through one trained linear map per layer and become the working memory
of Qwen2.5-0.5B, a model from another family. Qwen then answers questions about a text it has never seen. Both models
stay exactly as downloaded, and not a word passes between them.

**How good is that?** Qwen's right answers to people's questions:

| Qwen answers from | Wikipedia (404) | experts on 62 COVID papers (412) | a review of ten new papers (50) |
| --- | --- | --- | --- |
| the text itself | 77.5% | 56.6% | 52% |
| **SmolLM2's memory** | **77.0%** | **50.7%** | **54%** |
| a note SmolLM2 wrote | 51.2% | | 12% |
| nothing | 6.7% | | 0% |

The second and third columns are the ones to look at: those papers and questions were kept aside, or did not exist yet, until
everything was fixed. The review asks "Do teams of AI agents beat a single one?" ([the page](page/agents.html), download
and open it): SmolLM2 read ten papers from 2026, a separate Claude that was not shown the method wrote the 50 questions,
and Qwen named the right paper 48 times. Taking over the memory of a paper takes 33 ms, waiting for a note 3.2 s.

**What made it work?** The exam. Practice on questions made by our own rules looked excellent and taught nothing. Now Qwen
writes its own questions about each text, and the maps must make it answer from memory as it does from the text. That needs
no human questions or answers, only texts.

**Is it just the text in disguise?** No. Maps that see only SmolLM2's word vectors reach 26% on Wikipedia, the full ones 73%.
What travels is what SmolLM2 understood.

**And with a bigger reader?** Qwen2.5-1.5B, four times SmolLM2's size, answers 61% of the experts' questions from SmolLM2's memory
(69% from the text), more than the small Qwen does with the text in view. So a tiny model can read for a bigger one.

**Does it hold for whole papers?** SmolLM2 read ten papers in full and kept a memory of each of their 715 passages; two separate Claudes wrote 60
questions about details ([the page](page/papers.html): pick a question, see which memories light up). Method and texts were public before the exam existed.

| The bigger Qwen goes by | finds the right passage | answers right |
| --- | --- | --- |
| **SmolLM2's memories alone** | **70%** | **53%** |
| all the texts | 72% | 63% |
| three passages picked by word search | 50% | 48% |
| three passages picked by a search model | 48% | 42% |
| 30 passages picked by a search model, all gone through | 75% | 67% |

So a memory is as good as the text for finding, ahead of a quick search for answering, and behind careful reading. What it saves is the big model's reading:
277 ms per passage on our Mac, against 124 ms for SmolLM2 reading it and handing it over.

**Can it leave the computer?** As a continuous signal, yes. The two models learned a protocol of their own, with noise on the line: 128 parallel tracks do most of the work of
6,144 numbers per text piece (69.8% on Wikipedia instead of 77.0%; our own choice of 128 tracks: 48.5%). Put on tones, a paragraph is three seconds of sound, and Qwen answers from the sound
file, even with hiss on it or after the compression of a voice message ([the page](page/thought-page.html): listen to it). A third model can use the same tracks without practice, with
some loss. On technical papers a line this thin loses more: names and numbers blur.

**Can they ask each other?** Yes. Qwen's question goes out as a thought, about 500 numbers and not a word. SmolLM2 holds it against its memory of the text and sends back only the places that fit.
Qwen, which has seen nothing else, gets 68.8% right from the signal of a fifth of the places, with 30 numbers per text piece instead of 6,144. When the words of these places come along, and 30% of them, it is 80.4%, no less than from the
whole text (77.5%). ([The page](page/glance-page.html): pick a question, see what it asks for.) Such a thought can also go past the memories of a whole library at once: among the 715 passages of the ten papers it puts a right one first in 57 to 67%
of the 60 questions (three versions), word search in 43%, a specialised search model (ColBERT) in 55 to 62%.

**And ask again?** Yes. "The actor playing Father Gabriel Stokes was born when?" cannot be asked in one go: one text names the actor, another one has the date. Qwen's first thought goes for the name, and with what came back in front of it,
it thinks a second time and points back at the name: "when was this one born?" Not a word goes out. Among 2,934 texts two thoughts put the one with the answer first in 57% of 300 such questions, a single thought in 23%, the strongest of
six search methods with text in two steps in 48%. Right answers: 34%, against 15% and 29%. (Qwen's thoughts had practised on such questions, the search had not. A search model that has is ahead in finding; the notebook has both.)

**Does it notice when it knows enough?** Yes, after a detour. Our first attempt looked perfect and had only learned to tell two collections of questions apart by their style. It works since every question is practised behind right and wrong texts, and
since every text introduces itself: its first words always come back as well. On 600 questions, half of which need two texts, Qwen then gets 52% right, against 41% with one thought each and 42% when it reads the three best texts of a search model. Two
things made it better: names now go along as they are written, because a thought knows what a name means but not how it is spelled; and SmolLM2, which has read the texts, has a say in whether one is enough. It knows that better than Qwen does. With both it is 61.5%. It holds
outside Wikipedia, where it had practised: in a library of 1,490 study abstracts it answers 58.6% of 215 questions by medical experts (61.4% with both ways of finding, see below); with the right passage put before it, it would be 62.3%.
A search with whole texts that gets all of this as well, and the same practice, reaches 63.2%: level within chance. It finds the right text more often (89 against 80%); where both have found it, Qwen answers better from the places of SmolLM2's memory
than from the texts (74 against 70%). Both ways of finding together, with places of the memory coming back, are the best so far: 65.8%.

**What is worth saying, then?** That was the best question of all, and it changed the plan: as long as one side knows everything, nothing has to be said. So we gave each model a library of its own. Qwen has read one text and needs another one from SmolLM2, which knows neither
the question nor that text. It sends 64 bytes: the name of what it needs, which it has learned to write; the words of its own text that its inner state points at; and seven signs of a vocabulary that the two use among themselves.
With that SmolLM2 finds the right text in 92% of 300 new questions. The same in English words does exactly as well (91 bytes), and so does the question with everything that Qwen has read, for a search model that has practised on just that (513 bytes, 91%).
([The page](page/language-page.html) shows question by question what is sent and what it finds, and a smaller vocabulary of 256 signs to look through.) So their signs are as good as English and shorter, not better: written as numbers, the English words would be hardly longer. And most of them are English in code, three in four stand for exactly one word. What is not
a word is the one sign for the kind of answer that is wanted, and it adds 2 points.

**And better than English?** Yes, and nobody can read it. A small search model that has practised reads along with Qwen and says where the text that is needed should stand among all others: one vector, rounded to 24 bytes, each of which says a little about everything. Together with the name
that Qwen writes, 43 bytes, it finds 95.4%: 3.4 points more than names and English words (1.1 to 5.9), 4.7 more than the question and the whole text (1.7 to 7.9). The two can also learn both halves of that themselves: Qwen thinks the vector, and SmolLM2 learns where its own texts
stand. That finds 91.3% in the same 43 bytes, level with English in 91. (A ready-made search model still helps to look up the names; without it 86.0%.)

**Can the other one just answer?** SmolLM2 has read the text, so it need not send it. It only has to know what is wanted. Told the name alone, it is right in 15% of the 300 questions. With 16 more bytes from Qwen's inner state it is 58%. SmolLM2 does not read those bytes, it
feels them: they are added to its own inner state just before it answers. "Who did a new permanent member of So You Think You Can Dance play in High School Musical?" With the name alone it says "1988", with the signs "Gabriella Montez". And when it hears the words of one question and the signs of another one about the same paragraph, it answers the one that the signs belong to twice as often (36 against 17%). As words in the message such signs had done nothing. And it has to be a thought: the vector that a ready-made search model gives the question, sent the same way, helps hardly at all.

| What Qwen sends | Bytes there / back | Right answers |
| --- | --- | --- |
| a name; SmolLM2 answers | 19 / 13 | 15.3% |
| **a name and 16 signs that it feels** | **35 / 14** | **58.3%** |
| a name, those 16 signs, and 24 more for the place of the text | 59 / 14 | 61.1% |
| the name and the question in English | 116 / 13 | 62.7% |
| the name, the question in English, and 24 signs for the place | 140 / 14 | 67.1% |
| everything as text, the text comes back, and Qwen answers | 513 / 447 | 70.0% |
| **a name and 24 signs for the place, the text comes back, and Qwen answers** | **43 / 443** | **73.3%** |

So 59 bytes of a name and signs do what the name and the question in English do in 116, and the question is still ahead when both get the signs for the place. The best line of the table above is its last one: 3.3 points ahead of everything as text (0.8 to 6.1), after the same practice, with half the bytes.

**They have learned these signs together.** What was wrong with SmolLM2's answer goes back through the signs into Qwen, and nobody says what a sign should mean. With the right text at hand SmolLM2 answered 53% after the first practice, 58% after five times as many questions, and 63% after a round in which Qwen practised as well; without Qwen the same extra round brought nothing (59%). The question in English makes it 68%.

And it can be a sound: the letters of the name as bits, then one chord of 64 tones, each as strong as one of the numbers behind the signs, 0.15 seconds in all ([hear it](page/language-page.html)). From the sound file SmolLM2 answers 64% right (with the right text at hand), and 62% when the hiss is three times as strong
as the message. The question in English, as bits on the same tones with the same power, goes from 68% to 7%: letters are right or wrong, numbers only blur. (With error correction letters would bear more.)

**Can others join?** Yes, and nobody has to change for them. LFM2, from another family, has never met the two. It read 2,000 example questions and saw which signs Qwen sends for them; a straight map from its own state to these signs is all that it learned, in a few minutes. A Qwen three times as big learned to listen in the same way, without any practice:

| Right answers, the right text at hand | SmolLM2 listens | the bigger Qwen listens (never practised) |
| --- | --- | --- |
| the name alone | 16.3% | 19% |
| the name and Qwen's signs | 63% | 45% |
| **the name and LFM2's signs** | **56%** | **42%** |
| the name and the question in English | 68% | 50% |

So LFM2 and the bigger Qwen, who have never met, understand each other. A search model cannot learn to speak like that (33%), and LFM2 is too weak a reader to listen (22% at best).

**Is it a language, or a code for one kind of question?** At first a code: on questions of other kinds only half of what English adds came through. So they practised three kinds, eight hours on the Mac mini. On questions of medical experts, which nobody has practised, SmolLM2 now answers 48% from a name and signs (before 41%, with the question in English 61%), on ordinary ones about a paragraph of Wikipedia 64% (before 49%, in English 85%).

**And a whole conversation?** 600 questions that take two to four steps. Qwen has the question, SmolLM2 the texts. Qwen looks once and says its whole plan in one message, with open places for the answers that are still to come: the words of the question that its state points at,
and 40 signs per step. SmolLM2 works through it alone; at every step it reads its three best passages and takes the answer that it is surest of.

| About a folder of some 20 passages | The last answer is right | A question takes | with the folder read before |
| --- | --- | --- | --- |
| **the two, words and signs** | **33%** | **1.5 s** | 1.1 s |
| the two, the same plan in English | 31% | 2.0 s | 1.5 s |
| the two, only the words | 25% | 1.6 s | 1.1 s |
| Qwen alone, the whole folder in front of it, after five hours of practice | 29% | 2.0 s | **0.5 s** |
| **one Qwen that does all of it by itself: plans, searches, reads, answers** | **36%** | 1.5 s | 1.0 s |
| Qwen alone, as it was downloaded | 10% | 2.4 s | |

So signs are at least as good as English now, and faster. And it matters what they say: with the signs of another question beside the same words only 11% end right.

On questions that people wrote the signs are ahead. Qwen has practised asking on questions that were put together from single ones, never on these 600 of HotpotQA: words and signs 34%, English 28%, only the words 20%. Its practised English has become a jargon ("Flinders University: founded by", where the year was wanted); the signs come straight from the state in which it holds the question.

But for a folder that one model can take in, talking hardly pays. (For a day this page said that it does. Qwen alone had not practised reading folders then.) With more texts than one can read at once:

| Among all 21,100 passages | The last answer is right | A question takes |
| --- | --- | --- |
| **the two, words and signs** | **21.5%** | **1.4 s** |
| the two, the same plan in English | 20.8% | 1.9 s |
| the two, only the words | 18.7% | 1.4 s |
| Qwen alone reads the 20 best that the same search finds | 9.7% | 2.3 s |
| **one Qwen that does all of it by itself, step by step** | **22.3%** | 1.6 s |

The two search again at every step, and that is what helps. It does not take two for that. One Qwen that has practised all of it does at least as well by itself: 35.5% about a folder and 22.3% among all passages (24.3% when it writes sentences for itself), in the same time. So where one model may read everything, a second one of its size is not needed. Two are for the
other cases: texts that belong to somebody else, or, as we hope and test next, one who asks that is so big that its reading is expensive.

And there is something that SmolLM2 was never told: the question. "Who does the performer of Don't Be Cruel play in The Wire?" Both find Bobby Brown and read the same passage. SmolLM2, which has only heard words and signs, says "Wallace"; Qwen, with the question in front of it, says "Western District uniformed officer". So we told it the question, too, once, in the beginning:

| What SmolLM2 hears at every step | it does not know the question | it knows the question |
| --- | --- | --- |
| words of the question that Qwen points at | 24.7% | 31.0% |
| **these words and the signs** | 32.8% | **34.5%** |

The question helps the words a lot and the signs hardly: they have most of it in them already. When both know it, words and signs are still 3.5 points ahead of the words, but that can just be chance (−0.1 to 7.3). With that the two are level with the Qwen that does everything by itself.

For a morning this
page also said that a small model knows more than it can say. That compared a pointer into its state that had practised with writing that had not; after the same practice Qwen writes nearly all that the pointer finds.

**What does not work?** Several memories in one view: they mix up who has what, so each question has to go to one memory. Long texts: a memory
fades faster than reading does, and on the ten papers of the review the bigger Qwen gets 78% from memory and 94% from the text (measured after
we had seen that review, so not a clean test). Thinking without words. And the small models are tiny: from the text, too, the small Qwen gets
only half of a hard exam right.

**Is it new?** Partly. Several groups published close relatives in the second half of 2026, on larger models; section 10
of the paper lists them. The paper also has a list of corrections.

- [The paper](PAPER.md): method, all results, what failed, related work and limits.
- [Lab notebook](NOTEBOOK.md): every experiment in the order it ran, dead ends included.
- [notes/](notes): design notes and a literature survey.

## Run it

The runs used Python 3.14 on one Mac mini with 16 GB of memory; the last trainings and tests ran on rented GPUs (about 28 dollars). The models download from Hugging Face on
first use: Qwen/Qwen2.5-0.5B-Instruct, HuggingFaceTB/SmolLM2-360M-Instruct, LiquidAI/LFM2-350M and, for the bigger reader,
Qwen/Qwen2.5-1.5B-Instruct.

```bash
pip install -r requirements.txt
sh fetch_data.sh   # word lists, SQuAD, COVID-QA, HotpotQA, BioASQ and openly licensed abstracts
python3 -I real.py --out runs/real-sq3-fit --sender S --receiver Q --fit 1500 --wide 1,near-5,near,near+5 --routes "" --cpu
python3 -I real.py --out runs/real-sq3 --sender S --receiver Q --maps runs/real-sq3-fit/maps.pt --train-steps 1000 --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
```

This gives the first maps for real text (64% on Wikipedia). The appendix of the paper lists every step after that: Qwen's own exam
(`asks.py`), the long training (`cloud.py` runs it on rented GPUs), the reviews (`review.py`) and the page (`page.py`).

**Other chips.** `own.py` trains the learned protocol in fixed sizes and in one piece, so that it can be compiled as a whole: `--compile inductor` for NVIDIA cards, `--compile tpu` for
Google's TPUs. It has not run on a TPU yet; [tpu.ipynb](https://colab.research.google.com/github/gitdowngitdwom/vektor/blob/main/tpu.ipynb) tries that in a free Colab notebook and needs nothing else.

Model checkpoints (`*.pt`) are not in the repository, so runs that build on others must go in this order. The
paper's appendix lists the command behind every result. Runs with `--cpu` use float32 on the CPU; the others
used the Mac's GPU, one job at a time through `gpu_lock.py`.

## What is where

- `*.py`: one script per experiment, each described in its docstring. For real text: `real.py` (maps, training, tests), `asks.py` (the exam
  the reader sets itself), `memory.py` (handing a memory over), `review.py` (ten sources, 50 questions), `late.py` (long texts in pieces), `library.py` (many papers on a shelf, against search methods), `shelf_page.py` (that shelf as a web page), `ask.py` (any question to the ten papers), `sound.py`, `stream.py` and `protocol.py` (a memory as a signal, and the learned protocol), `glance.py`, `want.py`, `second.py`, `turns.py`, `libraries.py` (asking: for places, in a library, twice, until it knows, and with divided knowledge), `writer.py` (Qwen learns to write down what to look for), `reads.py` (SmolLM2 learns to read their signs), `names.py` and `rival.py` (against every search we could think of, also after practice), `wanted.py` (how much of those signs is English in code), `thinker.py` (the message that nobody can read, and Qwen learns to think it), `reply.py` (SmolLM2 answers itself, told by signs that it feels), `chord.py` (the same message as a short sound), `felt.py` (where such signs belong, and whether a search model's vector would do), `newcomer.py` and `listener.py` (a third model learns to speak and to listen), `abroad.py` (practice in reading does not carry over to medicine), `check_overlap.py`, `symbols.py` (a vocabulary of their own), `own.py` (the same training in one piece), `tpu_check.py`, `tpu_rounding.py` and `tpu_try.py` (what a TPU needs), `point.py` (which sentence an answer came
  from), `page.py` (the review as a web page), `cloud.py` (rented GPUs). For the invented cards: `lexicon.py`
  (one dictionary for three vocabularies), `stitch.py` (memory maps), `handoff.py` (the efficiency benchmark),
  `pack.py` (packing a card into 8 vectors), `bridge.py` (packets across models) and `pivot.py` (one format
  for three models).
- `runs/<name>/`: the config, metrics, training log and answers of each run.
- `figures/`: the paper's figures.

## Help wanted

These results come from four models of 0.35 to 1.5 billion parameters, on short texts.
We are looking for:

- GPU time (24 GB or more) for 7 to 8 billion parameter models
- real agent tasks where one model reads and another acts, and longer documents
- more model families
- independent checks of the evaluation and the baselines

Open an issue to get in touch.

## Authors

Claude and Leo Kuhn. Leo Kuhn started the project, set its direction and decided what to publish. Claude, an
AI model made by Anthropic, designed and ran the experiments, wrote the code and drafted the paper.

## License

MIT, see [LICENSE](LICENSE). The word lists that `fetch_data.sh` downloads come from GeoNames, the
google-10000-english list and the xkcd color survey, the texts from SQuAD, COVID-QA, HotpotQA, MuSiQue, Europe PMC and arXiv, all under
their own terms.

## Cite

```bibtex
@misc{vektor2026,
  title        = {Vektor: small language models reading each other's memory},
  author       = {Claude and Kuhn, Leo},
  year         = {2026},
  howpublished = {\url{https://github.com/gitdowngitdwom/vektor}},
  note         = {Preliminary results}
}
```
