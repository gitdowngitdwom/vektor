# Vektor: small language models reading each other's memory

**Claude and Leo Kuhn** · 30 December 2026 · preliminary results

## Abstract

Small language models can pass on what they have read without writing text. One trained linear map per layer turns the reading model's internal states into another model's key-value memory, and that model answers from it as if it had read the text itself. The models stay frozen. We test this between open models of under 0.5 billion parameters from three families.

**On real text the memory is now almost as good as the text.** From SmolLM2-360M's memory of a Wikipedia paragraph Qwen2.5-0.5B answers 77.0% of the questions, from the text 77.5%, from a note by SmolLM2 51.2%. On 412 questions by biomedical experts about papers we had kept aside until everything was fixed, it is 50.7% against 56.6%.

**What made the difference was the exam, not the map.** Practice on questions made by our own rules looked excellent by its own measure and taught nothing else. Then Qwen wrote its own questions about each text, and the maps had to make it answer from memory as it does from the text. No person's question or answer is needed for that, only texts.

**What travels is what the sender understood.** Maps that see only its word vectors reach 26% where the full maps reach 73%.

**A review of ten papers,** on a topic and with questions fixed after the method was frozen: do teams of AI agents beat a single one? From SmolLM2's memories Qwen gets 54% of 50 questions right and names the right paper 96% of the time, from the texts themselves 52% and 94%, from written notes 12%. Taking over a memory takes 33 ms, writing a note 3.2 s.

**A bigger model can use a tiny one's reading.** Behind SmolLM2's memory Qwen2.5-1.5B, four times SmolLM2's size, answers 61.2% of the experts' questions, more than the small Qwen does with the text in view. From the text itself it gets 68.7%.

**Ten papers in full.** SmolLM2 kept a memory of each of their 715 passages. On 60 new questions about details, the bigger Qwen finds the right passage as often with these memories (70%) as by going through the texts (72%). From memory it answers 53%. When a search method picks three passages for it to read, it answers 42 to 48%, when it goes through all the texts 63%, and through 30 passages that a search model picks 67%.

**A thought as a signal.** The memory can also leave the machine as a continuous signal. Over a protocol that the two models learned by practice, with noise on the line, 128 parallel tracks do most of the work of 6,144 numbers per text piece (69.8% instead of 77.0% on Wikipedia). It bears noise, and even the compression of a voice message. On technical papers it loses more.

**A question as a thought.** The two can also ask each other. Qwen's question goes to SmolLM2 as about 500 numbers and not a word; SmolLM2 holds them against its memory of a text and sends back only the places that fit. From the signal of a fifth of the places, 30 numbers per text piece instead of 6,144, Qwen gets 68.8% right on Wikipedia; when 30% of the places come back with their words, 80.4%, no less than from the whole text (77.5%). Questions that can only be asked once a first answer is there take two thoughts: the first one goes for the name that leads on, the second one points back at it. Among 2,934 texts two thoughts put the one with the answer first in 57% of 300 such questions, one thought in 23%, the strongest of six ready-made search methods with text in 48%; a search model that has practised on such questions does better. Qwen can also notice by itself when it knows enough. On a pile of one-step and two-step questions it then gets 52% right, against 42% with the three best texts of a search model in view, and 61.5% once names go along as they are written and SmolLM2, which has read the texts, has a say in whether one is enough. A text search with the same practice and the same help gets 63.2%, level within chance: it finds the right text more often, and from places of a memory Qwen answers better than from the texts. Both ways of finding together bring 65.8%.

**What two models have to say to each other.** When each has a library that the other has never seen, something has to be said. Qwen sends the name of what it needs next, which it has learned to write, the words of its own text that its inner state points at, and seven signs of a vocabulary that nobody gave a meaning: 64 bytes. On 300 new questions SmolLM2 finds the right text with them in 92%, exactly as often as with the same in English words (most of the signs are just that: three in four stand for one English word), and as often as a search model that has practised on it does with the question and everything that Qwen has read (513 bytes, 91%). Better than any text is a name with 24 bytes that nobody can read, the rounded vector of a small search model that reads along: 43 bytes, 95%. When the two learn both halves of that themselves it is 91%, level with English. SmolLM2 can also answer itself, and then a dozen bytes come back. Told the name alone it is right in 15%; with 16 more bytes, which it does not read but feels, because they are added to its own inner state, in 58%; with the question in English instead, 97 bytes, in 63%. Nobody has given these signs a meaning, the two have learned them together. After practice on three kinds of questions they carry over to a fourth: on medical questions that nobody has practised they keep about 70% of what English adds. Questions that take two to four steps need a whole conversation. Qwen says everything at once, from a single look: words of the question, and signs. About a folder of some 20 texts 33% of 600 questions end right, with the same plan in English 31%, and it takes three quarters of the time. On questions that people wrote, on which Qwen has never practised asking, it is 34 against 28%: its practised English has become a jargon that does not fit them. A Qwen that has practised to read the whole folder alone gets 29%, level within chance; among 21,100 texts, more than it can read, it gets 10%, the two 21%, in signs as in English. But what helps there is to search again at every step, and one Qwen that does everything by itself, step by step, is at least as good as the two (36% about a folder, 22 to 24% among all texts): where one model may read everything, it does not take a second one of its size. When SmolLM2 is told the question, too, the two are level with it (34.5% about a folder). The signs have most of the question in them: knowing it helps the words alone by 6 points, words and signs by less than 2. Others can join: LFM2, from a third family, learned from 2,000 examples to speak with them, a bigger Qwen to listen, both by a straight map and without practice. LFM2 asks, the bigger Qwen answers 42% right, two models that have never met; with the name alone it is 19%, with the question in English 50%. The most right answers come when the found text goes back to Qwen, after practice for both ways: 73% with the name and the 24 bytes, 70% with everything sent as text.

**Limits.** Two memories in one view confuse who has what, so each question has to go to one of them. A memory fades as its text gets longer. And the small reader gets only half of the review right, from the texts too.

Everything ran on one Mac mini with 16 GB of memory, except the last trainings and tests, which took about 28 dollars of rented GPU time. These are preliminary results, shared to find collaborators.

## 1. The question

Agents built on language models hand work to each other in text. The sender writes one piece at a time, the receiver reads everything again, and whatever the sender understood but did not write is lost. Vektor asks whether models can hand over the content itself instead: vectors, packets or whole working memories that the receiver reads directly.

The constraint throughout is that the language models stay frozen. Only small parts learn: maps between their internal spaces, a few slot vectors, low-rank adapters. The aim is a format that any model can learn to write and read cheaply, so that agents can exchange what they know without spelling it out.

## 2. Setup

Three frozen models from three families take part:

| Model | Layers | Width | Vocabulary (pieces) | Architecture |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | 24 | 896 | 151,936 | transformer, 2 key-value heads |
| SmolLM2-360M-Instruct | 32 | 960 | 49,152 | transformer, 5 key-value heads |
| LFM2-350M | 16 | 1,024 | 65,536 | convolution and attention hybrid |

The task is a card of eight invented facts about two invented people: a city, a color, a lucky number and a lucky word each, about 60 to 70 pieces of text. A test card reads:

> Rutoka's lucky word is skirt. Rutoka's lucky number is 23. Draash likes the color swamp. Draash's lucky number is 58. Rutoka likes the color copper. Draash's lucky word is activated. Rutoka lives in Hsinchu. Draash lives in Tongchuan.

- **Questions:** one per fact ("What is Rutoka's lucky number?"), in its own wording and in two rewordings that training never uses.
- **Held-out words:** the cities, colors and lucky words on test cards come from a part of the vocabulary that no training card uses, so a reader cannot have memorized them.
- **Test set:** 64 cards, 512 questions in their own wording and 1,024 reworded. With 512 questions, a score is good to about 4 points either way (95%).
- **Scoring:** an answer is right when it appears among the first three words of the reply that do not repeat the question.
- **Reading:** every reader sees a one-shot example, then "Message:" and the card (or, in a handoff, what stands for it), then "Question:" and "Answer:".
- **Hardware:** one Mac with 16 GB of memory. Training runs used its GPU in bfloat16; the fits and memory maps ran on its CPU in float32.

## 3. One dictionary for three vocabularies

The three models' input vocabularies line up almost exactly through one shared space, fitted in 20 seconds on a CPU from the embedding tables alone. 29,809 text pieces are spelled the same in all three tokenizers; 5,961 of them were held out of every fit.

- **Direct maps:** one ridge regression per ordered pair, from one model's normalized embedding of a piece to the other's.
- **Hub:** a 512-number space, started from an SVD of the three normalized tables side by side, then six rounds of fitting each model's map into the hub and averaging. Any model reaches any other through the hub with two maps.

Share of held-out pieces whose translation lands exactly on the same piece, nearest neighbor among all of the target's pieces:

| Direction | Direct map | Through the hub |
| --- | --- | --- |
| Qwen to SmolLM2 | 91.7% | 98.4% |
| Qwen to LFM2 | 94.8% | 97.7% |
| SmolLM2 to Qwen | 94.7% | 98.6% |
| SmolLM2 to LFM2 | 93.8% | 97.8% |
| LFM2 to Qwen | 93.5% | 98.2% |
| LFM2 to SmolLM2 | 88.5% | 97.5% |

A dictionary alone does not carry meaning in context, though. Feeding SmolLM2 a card as Qwen's embeddings mapped into its space gave 22 to 28% of answers on 8 test cards, against 50% for the text, even with 92.6% of pieces mapping to the right one. The next section works with whole working memories instead.

## 4. Reading another model's memory

Trained linear maps let SmolLM2 read Qwen's working memory of a card at 83.6%, against 51.0% from the text. Through the same kind of maps, its own memory gives 98.8%.

**Method.** Both models read the card. For each of SmolLM2's 32 layers, one linear map takes Qwen's residual stream at one depth, normalized, and gives SmolLM2's keys and values for that layer, before rotary position encoding. Forward hooks put the mapped keys and values in place of SmolLM2's own at the card's positions in every layer, so SmolLM2's own reading of the card never reaches its answer.

![Figure 1: memory handoff with two frozen models and 32 learned maps](figures/memory-handoff.png)

*Figure 1. Only the shaded maps learn. Every key and value at the card's positions comes from Qwen, so SmolLM2's own reading of the card cannot reach its answer.*

- **Positions:** each SmolLM2 piece takes the Qwen piece that holds its last character. A text-free variant (below) uses one position per Qwen piece instead.
- **Size:** 32 maps from 896 to 640 numbers, 18.4 million weights in all.
- **Closed form:** ridge regression over every position of 400 or 1,000 cards; for each layer, the Qwen depth (out of five around the same relative depth) that predicts best on validation cards.
- **Training:** from that fit, 400 steps of Adam (8 cards a step, learning rate 0.0001, gradient norm clipped at 1) on SmolLM2's answer loss over training-word cards. Both models stay frozen. About 40 minutes on the CPU.

| SmolLM2 answers from | Own wording | Reworded |
| --- | --- | --- |
| the card, read as text | 51.0% | 44.9% |
| Qwen's memory, closed-form maps, 400 cards | 17.8% | 15.9% |
| Qwen's memory, closed-form maps, 1,000 cards of broad vocabulary | 15.6% | 14.5% |
| Qwen's memory, trained maps | 83.6% | 82.6% |
| Qwen's memory, trained maps, no text on SmolLM2's side | 82.8% | 81.8% |
| Qwen's memory, maps trained with no text on SmolLM2's side | 84.8% | 84.3% |
| its own memory, trained maps (the control) | 98.8% | 98.4% |
| the next card's memory, trained maps | 0.4% | 0.3% |

- **The fit alone is not enough.** The closed-form maps explain 77% of the variance of SmolLM2's keys and values on validation cards, yet carry only a third of the answers. A broader vocabulary in the fit does not help, so the missing part is what one linear map from one depth cannot express. Training recovers it.
- **What crosses:** with trained maps, 99.0% of number answers are right, 87.8% of lucky words, 76.0% of colors and 69.0% of cities. 18.2% of city answers are misspelled: long names that the two tokenizers split differently.
- **The control:** the trained maps are mostly a reading adapter. On SmolLM2's own memory they take it from 51.0% to 98.8%. Qwen's memory, through maps trained the same way, gives 15 points less: that is the price of the model boundary here.
- **No text at all:** the positions above follow SmolLM2's own splitting of the card, which hints at how its pieces spell each word. In the text-free variant, SmolLM2 gets one position per Qwen piece, filled with plain filler pieces whose keys and values are all replaced. The same maps then give 82.8% (81.8% reworded), so almost nothing depended on that hint. Maps trained in that setting from the start give 84.8% (84.3% reworded), and 88.3% (87.7%) when trained 400 steps longer.

**Both directions.** The same recipe works the other way round. 24 maps from SmolLM2's residual stream to Qwen's keys and values (5.9 million weights), fitted on 1,000 cards and trained for 400 steps with no card text on Qwen's side, let Qwen read SmolLM2's memory of a card:

| Qwen answers from | Own wording | Reworded |
| --- | --- | --- |
| the card, read as text | 78.1% | 77.7% |
| SmolLM2's memory, trained maps | 81.1% | 78.9% |
| the next card's memory, trained maps | 0.0% | 0.0% |

Across both wordings, numbers cross at 98.2%, lucky words at 86.5%, colors at 67.7% and cities at 66.1%. In each direction the receiver now does at least as well from the other model's memory as from the text.

## 5. Does it make cowork more efficient?

Compared with a note written by Qwen, yes: the memory handoff took 0.25 s per card instead of 5.7 s and got 82.8% of answers right instead of 38.9%. Compared with forwarding the card itself to a trained reader, no: that took 0.12 s and got 98.8%.

![Figure 2: answers right against time per handoff for five routes](figures/handoff-routes.png)

*Figure 2. All five routes ran on the same 64 held-out cards. Times count each route's own work, so the memory route includes Qwen's reading of the card.*

**Where the time goes.** Writing the note takes 97% of the note route's time: Qwen generates 120 pieces one at a time, while every other step is a single pass over its input. The maps take 5.3 ms per card.

| Route | What SmolLM2 receives | Size per card | Multiply-adds per card |
| --- | --- | --- | --- |
| Card forwarded as text | the card, 60 to 70 pieces | 236 bytes | 23.0 billion |
| Note written by Qwen | a note, 120 of Qwen's pieces | 519 bytes | 149.0 billion |
| Qwen's memory | Qwen's residual stream at 14 depths, 71 positions | 1.78 MB | about 50 billion |

A trained reader adds 1.3 billion multiply-adds and about 6 ms to a route.

**Why notes lose.** Qwen's notes keep 53% of the card's values: a value counts as kept when it appears in the note. They open with greetings and mix up who has what, although the prompt asks for the facts only, and 57 of the 64 hit the 120-piece limit. A trained reader adds only 5 points to the note route, because SmolLM2 cannot answer what the note lost.

**What this does not show.**

- A 0.5-billion-parameter model writes weak notes. A larger writer would keep more facts, so the accuracy gap is likely smaller with larger models. The time gap is not, since writing grows with the note's length.
- The card holds everything the receiver needs, so forwarding it is the strongest route here. A memory handoff should pay when the sender's work is more than its input: a long document it has read, a calculation, a plan. That is untested.
- 1.78 MB per card is a memory copy within one machine, but about 14 ms on a 1 Gbit/s link.

## 6. Packing a card into 8 vectors

Qwen can pack a whole card into 8 vectors that frozen Qwen reads back at 41 to 43%, or 93.9% with one packet per person. SmolLM2 reads such packets at only 14.5 to 23.8%.

The packer is Qwen with low-rank adapters (rank 16 in every projection, 8.8 million weights) that act only at the card's positions and at 8 learned slots placed after it. The packet is the 8 slots' states. The reader sees its prefix, the 8 packet positions and the question, but never the card.

| Run | What learns | Reader | Own wording | Reworded |
| --- | --- | --- | --- | --- |
| card as text | nothing | Qwen | 77.5% | 77.8% |
| pack-a | 8 slots only | Qwen | 1.2% | 1.3% |
| pack-b | slots and adapters | Qwen | 41.4% | 39.6% |
| pack-c | pack-b, plus questions asked the other way round | Qwen | 42.6% | 41.5% |
| split | pack-b's packer, one packet per person, each question routed to its person's packet | Qwen | 93.9% | 92.3% |
| bridge-a | a bridge into SmolLM2's keys and values (18 million weights), packer frozen | SmolLM2 | 18.9% | 19.3% |
| bridge-b | the same, through the dictionary of section 3 | SmolLM2 | 14.5% | 13.3% |
| bridge-c | bridge-a, started from the memory maps of section 4 | SmolLM2 | 23.8% | 24.5% |

- **Binding is the bottleneck.** In pack-b, 40.6% of answers are the other person's value of the same kind: the packet holds both people's facts but not who has which. One packet per person removes the problem and beats reading the card as text by 16 points.
- **Reverse questions** ("Who lives in Hsinchu?") reach 34.4% in pack-c, so the names now travel in the packet too.
- **Across models, meaning crosses but spelling does not.** Through bridge-a, SmolLM2 gets 38.3% of numbers and 25.3% of one-piece answers right, but 1.2% of answers that take two or more of its pieces. Its wrong colors are near in meaning to the right ones.

## 7. One format for three models

LFM2-350M can learn to write Qwen's memory of a card. Written in Qwen's own pieces, that memory is read by Qwen at 78.9%, about what Qwen gets from the text untrained, and by SmolLM2, which never trained with LFM2, at 55.5%, or 62.1% once SmolLM2's maps learn to tolerate errors. On words that no training card contains, SmolLM2 does no better with it than with the text.

If every model could write and read one model's format, a new model would need one set of maps instead of one per partner. LFM2 is a convolution and attention hybrid with its own tokenizer, so it shares neither architecture nor vocabulary with Qwen.

**Method.** For each of Qwen's 24 layers, one linear map takes LFM2's residual stream, normalized, at the best of three nearby depths, and gives Qwen's normalized residual stream at that layer's input. The maps are fitted in closed form on 400 cards, where they explain 75% of the variance on validation cards (79% in the second layout below), then trained for 300 steps on Qwen's answers alone. In a first run the written memory sits at LFM2's own pieces. In a second, LFM2 reads the card cut at Qwen's piece boundaries and writes one state per Qwen piece. Each reader gets that many positions of filler, whose keys and values are all replaced. Qwen reads the written states through its own projections, SmolLM2 through the maps of section 4 trained without card text.

| Reader | Reads | Own wording | Reworded |
| --- | --- | --- | --- |
| Qwen | the card, as text | 78.1% | 77.7% |
| Qwen | LFM2's written memory, in LFM2's pieces | 75.0% | 73.9% |
| Qwen | LFM2's written memory, in Qwen's pieces | 78.9% | 79.1% |
| Qwen | the next card's written memory, in Qwen's pieces | 0.0% | 0.2% |
| SmolLM2 | the card, as text | 51.0% | 44.9% |
| SmolLM2 | Qwen's own memory, through the maps of section 4 | 84.8% | 84.2% |
| SmolLM2 | LFM2's written memory, in LFM2's pieces, same maps | 42.6% | 40.2% |
| SmolLM2 | LFM2's written memory, in Qwen's pieces, same maps | 55.5% | 56.0% |

- **Written in Qwen's pieces, it reads as well as text, untrained.** Qwen reads LFM2's memory at 78.9% (79.1% reworded), against 78.1% (77.7%) from the text. With the same training, Qwen gets 99.4% (99.1%) from its own memory of the card, and SmolLM2 98.8% (98.4%).
- **A reader it never met does about as well as with text.** SmolLM2 reads it at 55.5% (56.0% reworded), against 51.0% (44.9%) from the text, well below the 84.8% it gets from Qwen's real memory. The lead is in the numbers: all 90 lucky numbers also appear in training cards. Without them it is 42.7% against 48.7%, and 51.0% through the maps below that tolerate errors (own wording).

**Write in the format's own pieces.** In the first run, SmolLM2 read LFM2's memory at 42.6%, and numbers at 20%, while Qwen read the numbers at 93%. LFM2 writes "23" as one piece, Qwen and SmolLM2 as "2", "3": the message held one state per number, a layout Qwen learned while training and SmolLM2's maps had never seen. The states themselves were close. Training on Qwen's answers moved them only 16% further from Qwen's real states than the fit alone, and changed SmolLM2's score by 2 points. So the format got a rule: a writer cuts the content at the format's own piece boundaries and writes one state per piece. LFM2 then reads "23" as "2", "3", and SmolLM2 gets 93.2% of the numbers.

**The errors fall where the reader looks.** Qwen's real states with random noise of about the same size as the writer's error still give SmolLM2 66.4%. From LFM2's writing it gets lucky words at 53.9%, colors at 41.1% and cities at 34.9%, against 67.7%, 64.3% and 41.4% from those noisy states.

**Readers that tolerate errors.** SmolLM2's maps can learn to tolerate a writer's errors without ever meeting LFM2. Starting from the maps of section 4, 400 more training steps on Qwen's memory with Gaussian noise added (variance 0.16 per element, about the size of the writer's error, normalized again after) raise SmolLM2's reading of LFM2's writing to 62.1% (59.0% reworded). The same 400 steps without noise leave it at 55.9%, though they raise the clean score to 88.3%. Each cell gives the own wording, then the reworded questions:

| SmolLM2's maps, 400 more steps | Qwen's own memory | the same, plus noise | LFM2's writing |
| --- | --- | --- | --- |
| without noise | 88.3% / 87.7% | 68.6% / 69.2% | 55.9% / 55.8% |
| with noise | 85.5% / 85.6% | 78.1% / 77.4% | 62.1% / 59.0% |

Tolerance costs about 3 points on clean memory and gains 6 on the newcomer's writing. The written states still cost 16 points more than noise of the same size, most on colors (43.2%, against 77.9% with noise) and cities (40.9%, against 58.1%).

**How much noise.** Variance 0.4, two and a half times the writer's error, reads LFM2's writing at 59.0% (57.4% reworded), 2.1 points below the maps trained with 0.16 (95% interval by card: -0.6 to 4.8), and noisy memory slightly better. (No step of that run improved the held-out loss on clean memory; its last maps are the ones scored.) So noise about as large as the writer's error did best of the three doses tried, none, 0.16 and 0.4, but its lead over 0.4 is within what 64 cards can resolve.

**A writer kept close to Qwen's states.** Adding a pull toward Qwen's real states to the writer's training (5 times their mean squared error, on training cards) removes most of the drift that answer training adds: the held-out state error at SmolLM2's depths is 0.145 instead of 0.162 (the fit alone: 0.136). Qwen reads it as well as before (78.7%, 79.0% reworded) and SmolLM2 the same (62.1%, 59.8% reworded; 0.5 points better, 95% interval by card -0.6 to 1.6). The size of the writer's error is not what SmolLM2 trips on; where it falls is.

**Which errors matter.** At each layer Qwen reads a written state only through its key and value projections: 256 of its 896 directions. Answer training reaches nothing else. We split the writer's error there and gave SmolLM2, through the maps trained with noise, Qwen's own states plus one part of the error at a time (own wording, then reworded):

| SmolLM2 reads | trained writer | fit alone |
| --- | --- | --- |
| Qwen's own states | 85.5% / 85.6% | 85.5% / 85.6% |
| plus the error outside Qwen's view | 83.6% / 83.4% | 83.6% / 83.0% |
| plus the error inside Qwen's view | 70.5% / 70.2% | 71.9% / 71.5% |
| the written states, whole | 62.1% / 59.0% | 60.7% / 57.9% |

The errors that cost SmolLM2 lie in the few directions attention reads: 15 points, against 2 for the rest, although the rest holds two thirds of the squared error. And the fit alone, never trained on anyone's answers, reads for SmolLM2 about as well as the trained writer (1.2 points less, 95% interval by card -1.5 to 3.8), while Qwen itself gets only 29.3% from it (28.1% reworded), against 78.9% after training. Through maps trained to tolerate errors, like SmolLM2's, Qwen gets 54.7% (54.5%) from the fit alone. Answer training teaches the newcomer what Qwen in particular needs; for a third reader, the content is already in the closed-form fit.

## 8. Real text

Maps trained on real text carry nearly all of it. On Wikipedia articles they never saw, Qwen answers 77.0% of the questions from SmolLM2's memory of a paragraph, 77.5% from the paragraph itself and 51.2% from a note written by SmolLM2.

It took three stages, and the tables below say whose results they show: the *first maps* (one depth of the sender, 2,000 steps, 65.6%), *wider maps* with different practice (64 to 68%) and the *long training* (71 to 77%).

**Setup.** Paragraphs and questions come from SQuAD 2.0, up to 1,000 characters each: 15,130 paragraphs of 427 articles to learn from, and 96 paragraphs of the 35 dev articles, with 404 questions, to score. An answer is right when it contains an accepted answer. The maps are those of section 4 with no text on the reader's side, fitted on 1,500 paragraphs and trained for 2,000 steps on the reader's answers. Intervals are 95% and resample whole paragraphs, groups of sources or lists, because questions about one text stand or fall together.

| Who answers, from what | Right |
| --- | --- |
| Qwen, from the paragraph as text | 77.5% |
| Qwen, from SmolLM2's memory, first maps | 65.6% |
| Qwen, from SmolLM2's memory, long training, three runs averaged | 77.0% |
| Qwen, from LFM2's memory, first maps | 55.2% |
| Qwen, from LFM2's memory, long training | 67.8% |
| Qwen, from a note SmolLM2 wrote about the paragraph | 51.2% |
| Qwen, from its own memory, same training (the control) | 83.9% |
| Qwen, from SmolLM2's memory of another paragraph of the article | 4.2% |
| Qwen, from nothing | 6.7% |
| SmolLM2, from the paragraph as text | 38.1% |
| SmolLM2, from Qwen's memory, 1,000 steps | 60.4% |
| SmolLM2, from its own memory, 1,000 steps (the control) | 80.7% |

- **From behind the text to level with it.** With the first maps SmolLM2's memory gave 11.9 points less than the text (6.6 to 17.1) and 14.4 more than the note (7.9 to 20.9).
- **Fast to take in.** A memory takes Qwen 10 ms, reading the paragraph 112 ms: every key and value is given, so the reader computes nothing. Writing the note takes 2.2 s. The sender's own reading comes on top of both.
- **The control again.** SmolLM2's gain from Qwen's memory (60.4% against 38.1% from the text) is training, not Qwen's help. Its own memory, through maps with the same training, gives 80.7%.

### Ten sources on one topic (first maps)

Ten memories side by side in one view are useless (15.6%). Kept apart, with Qwen picking one per question, they do as well as reading all ten texts at once, and Qwen can name its source. For each question Qwen stands behind one memory at a time. The memory behind which question and answer together are most likely, compared with no source, gives the answer.

404 questions, each about one of ten paragraphs of the same article:

| Qwen answers | Right | Names the right source |
| --- | --- | --- |
| from the one text it picks this way (ten readings) | 76.5% | 94.3% |
| from the text that shares the rarest words with the question (one reading) | 73.0% | 88.6% |
| from all ten texts at once | 57.4% | |
| from the one it picks of SmolLM2's memories | 58.9% | 87.6% |
| from the one it picks of LFM2's memories | 47.8% | 82.7% |
| from the one it picks when each read five sources | 53.5% | 84.0% |
| the same, without a zero point for each reader | 42.7% | 59.9% |

- **Each reader needs its own zero point.** Any foreign memory disturbs how Qwen reads the question, and LFM2's do so more than SmolLM2's: behind an unrelated memory the question loses 30 nats instead of 10. Even LFM2's right memories then score below SmolLM2's wrong ones. Subtracting one number per reader, measured on training articles, adds 10.8 points (8.4 to 13.2).
- **Plain search still won here.** Finding the text by its rarest words and reading only that one was 14 points better than the best memories (9 to 19), and one reading takes about as long as taking over ten memories. Where the text is short and at hand, a memory is not worth it yet.

### Two memories in one view clash (first maps)

Side by side, memories mix up who has what, because each numbers its entries from one. In this test one text lists the jobs of three invented people and another their cities, each in its own order, and a question asks about one person by name. Guessing gives 33%. 400 questions:

| Qwen answers from | Both side by side | The one it picks |
| --- | --- | --- |
| both texts, read as one | 91.8% | |
| SmolLM2's memories | 65.5% | 91.2% |
| LFM2's memories | 59.2% | 82.8% |
| its own memories | 75.8% | 81.5% |

When a person stands at the same place in both lists, Qwen is right 90% of the time behind SmolLM2's two memories; otherwise 53%. Of 116 wrong answers in the second case that name one of the listed values, 99 name the entry that stands at the person's place in the *other* list. Language models are known to track who has what by the order of entries ([Dai et al.](https://arxiv.org/abs/2409.05448), [Feng and Steinhardt](https://arxiv.org/abs/2310.17191)), and separately read caches are known to lose accuracy side by side ([KVLink](https://arxiv.org/abs/2502.16002), [APE](https://arxiv.org/abs/2502.05431)). What seems new is that the numbering crosses between model families through linear maps, and that two memories clash over it. We found no earlier report in a short search.

### Questions that need two sources (first maps)

One small question at a time, Qwen does better from SmolLM2's memories than from both texts in one go: 65.5% against 49.0%. "In which city does the pilot live?" needs both lists. Qwen first splits the question without seeing any source, shown four examples. Then each small question ("Who is the pilot?", "Where does Boris live?") is answered behind the one memory that fits it. No training is involved. 400 questions, guessing gives 33%:

| Qwen answers from | In one go | Step by step | Step by step, sources apart |
| --- | --- | --- | --- |
| both texts | 49.0% | 64.5% | 78.2% |
| SmolLM2's memories | 29.5% | 47.8% | 65.5% |
| LFM2's memories | 25.8% | 40.5% | 45.0% |
| its own memories | 33.0% | 58.0% | 54.5% |

- **Text keeps its lead when it gets the same treatment** (78.2%). The gain comes from asking one small question at a time, not from the memories.
- **On real questions splitting hurts.** On 300 HotpotQA questions of the bridge kind, both texts give 51.3% in one go and 40.3% step by step; SmolLM2's memories give 32.3% and 27.0%. Most of these questions can be answered from one paragraph, and the second step then leaves the right answer again. Splitting should wait for questions that need it, and we have no reliable sign for that yet.

### Voting instead of handing over

Letting each model keep its source and vote on every byte of the answer hands nothing over and needs no training. It is no better than asking the right model. On pairs of paragraphs, a vote weighted by how well each source explains the question gets 66.8%, sending the question to the right reader 66.7%, a plain average 58.7%. On HotpotQA no vote beats taking the surer of the two readers (50.0% against 52.3%). The weight itself was worth keeping: it is what picks the memory above.

### Wider maps, and an exam that taught the wrong thing

Maps that see the sender at four depths instead of one explain 76% of Qwen's keys and values instead of 71%. After the same 1,000 steps on SQuAD they give 64.4% instead of 61.4% (+3.0, −1.2 to 7.1).

What came next looked like our best run and was not. We trained the maps for another 1,000 steps on 9,720 passages of open study abstracts, with questions made by rules: fill the gap, what comes next, how many, which dose. Loss on held-out abstracts fell from 2.75 to 0.42. On people's questions about ten studies nothing was gained, and picking the right study got worse:

| Qwen answers from SmolLM2's memory | Before | After practice by rules | After setting its own exam | From the text |
| --- | --- | --- | --- | --- |
| rule-made questions, held-out abstracts (172) | 74.4% | 93.6% | | 80.2% |
| people's questions about ten studies (50) | 54% | 48% | 64% | 84% |
| experts' questions about 60 COVID papers (312) | 34.3% | 32.4% | 39.1% | 57.1% |
| SQuAD (404) | 64.4% | 67.8% | 64.4% | 77.5% |

- **A memory that beats the text is a warning sign.** On rule-made questions it did (93.6% against 80.2%). The maps had learned what the rules ask for.
- **A measure no exam of ours can flatter.** Qwen writes its own questions about a study it has in front of it, answers them, and does the same for questions about other studies. We compare how it spreads its bets on every next piece behind the memory and behind the text. On 32 held-out abstracts the practice by rules had *doubled* that distance, from 1.88 to 4.04 nats per piece.
- **The measure is also a teacher.** Training on it needs no person's question and no answer key, only texts. This is how Cartridges ([Eyuboglu et al.](https://arxiv.org/abs/2506.06266)) trains a cache for one document; here it trains maps for any document. 1,000 steps on 640 abstracts brought the distance to 0.49 and raised both scores on people's questions (+10 points on the review, 0 to 20; +4.8 on the experts' questions, 0.7 to 9.3).
- **Strict grading hides part of it, not the gap.** An answer counts when it contains an accepted wording, so "Wuhan, China" fails where "Wuhan, Hubei Province, China" is accepted. Graded by meaning (by Claude, shuffled and without the source, though it had seen a part of them with it before), the text gives 73.4% on the experts' questions, this memory 55.4%, the one before 51.0% (+4.5, −1.0 to 10.3).

**More of the same, on rented cards.** Fifteen times the practice texts (Qwen's exam on 9,520 passages of abstracts and 3,000 SQuAD paragraphs) and five to six times the steps, five runs from the same start:

| Qwen answers from SmolLM2's memory | SQuAD (404) | Experts' questions (312) | Review of ten studies (50) |
| --- | --- | --- | --- |
| before (1,000 steps, 640 abstracts) | 64.4% | 39.1% | 64% |
| long training, two runs | 71.3%, 73.0% | 46.5%, 50.3% | 70%, 70% |
| the same with a dictionary, three runs | 73.5%, 73.8%, 72.8% | 51.3%, 51.0%, 50.3% | 70%, 68%, 70% |
| the maps of those three, averaged | 77.0% | 53.2% | 72% |
| the text | 77.5% | 57.1% | 84% |

- **Texts and steps do most of it:** +7.8 points on SQuAD (3.7 to 11.8) and +9.3 on the experts' questions (4.6 to 14.2) without a dictionary.
- **A dictionary helps a little:** for each of SmolLM2's 49,152 pieces, the maps also see Qwen's own vector for the same letters, looked up instead of computed. +2.7 points on the experts' questions (0.3 to 5.3), +1.5 on SQuAD (−0.7 to 3.7).
- **Averaging helps too:** maps are linear and started from the same place, so the mean of three is a set of maps as well. +3.2 on SQuAD (0.5 to 6.2) against the best single run, +2.6 on the experts' questions (−0.7 to 5.8).
- **It holds on papers nobody had looked at.** 412 experts' questions about 62 other papers were kept aside until everything was fixed: 50.7% from the memory, 56.6% from the text (−5.8, −9.7 to −2.1), 42.0% from the memory before (+8.7, 4.8 to 12.6).
- **On SQuAD the maps had an advantage:** they were trained on its answers, the text reader was not. Through maps with such training Qwen's own memory gives 83.9%.

### Is it the understanding, or only the words?

The understanding. Maps that see only SmolLM2's word vectors and its first layer, trained the same way, give 19.6% on SQuAD; maps that see all its depths give 64.4% (+44.8, 40.4 to 49.4). With the long training it is 26.0% against 71 to 74%, and 6.7% against 47 to 51% on the experts' questions. In the middle layers of Qwen they explain a third of the keys and values, the others three quarters. What the maps carry is what SmolLM2 made of the words. The misses show it too: "a sentry practitioner's network" for a sentinel one, "intrinsic immune mechanisms" for innate ones.

### The same model twice

If every model spells its vectors its own way, why not use one model twice? Then nothing needs translating. A second copy of Qwen that gets the first one's raw keys and values gives the same 404 answers as from the text, in 4 ms instead of 100. For a team of identical models a memory is worth exactly its text, as others have used ([LatentMAS](https://arxiv.org/abs/2511.20639)). It is also no more than that: one model that saved itself some reading. Maps are for models that differ.

Could Qwen also think without its language layer? Between two steps of a thought the top layer picks a word and the bottom layer turns it back into a vector. We fed the last vector straight back in, on 400 questions that need two steps (guessing: 33%):

| In place of a written line of facts | Right |
| --- | --- |
| nothing, straight on to the answer | 55.8% |
| 8 raw vectors, only rescaled | 5.5% |
| 8 vectors through one fitted matrix | 56.2% |
| 4 vectors through that matrix, trained for 600 steps | 54.8% |
| 4 learned vectors, the same for every question, trained as long | 62.5% |

Raw, Qwen breaks down and stammers. Through a matrix it stays intact, but the thought that is handed on adds nothing, even after training; a fixed learned signal adds more. The vector Qwen puts out for a word is hardly closer to the one it takes in for that word (cosine 0.15) than to another word's (0.09): one model has two spellings as well.

### A review of ten studies

This was the milestone we had set: small models read ten real sources once, another model answers 50 questions from their memories without seeing a source, and names the source. The bar, fixed in advance: at least 85% of the score from the text, 10 points more than from written notes, and ten times faster than writing a note.

We did it twice. The *practice review* asks whether creatine helps you think (ten openly licensed trials; questions by one of the authors). It was used all through development. The *real review* asks whether teams of AI agents beat a single one: ten papers from 2026, picked by a fixed rule, each as title, abstract and conclusion. For this one the maps and all code were frozen first. Then a separate Claude that was not shown the method wrote the 50 questions and their accepted answers (a one-line index of our project notes was in its context; it reports not having used it), and only then did a model answer, once.

| Qwen answers from | Practice: right | Names the source | Real: right | Names the source |
| --- | --- | --- | --- | --- |
| SmolLM2's memory it picks | 72% | 90% | 54% | 96% |
| the text it picks | 84% | 96% | 52% | 94% |
| the text that keywords pick | 80% | 94% | 46% | 82% |
| all ten texts at once | 50% | | 48% | |
| SmolLM2's note it picks | 22% | 62% | 12% | 54% |
| all ten notes at once | 16% | | 12% | |
| all ten memories at once | 0% | | 0% | |
| nothing | 2% | | 0% | |

- **The bar is met on an exam nobody tuned for.** From memory Qwen gets 27 of 50 right, from the text 26 (+2 points, −14 to 20, resampling papers), from notes 6. Taking over the memory of a paper takes 33 ms, reading it 313 ms, writing a note 3.2 s. With SmolLM2's own reading a memory is ready in 0.34 s.
- **Half right is not a good researcher.** But the limit is the reader: this Qwen does no better with the text in view.
- **An answer can be traced to its sentence.** Qwen never sees the text, yet every place in a memory stands for a piece of it. The sentence that gets most of Qwen's attention while it answers holds an accepted answer in 79% of the answers from the right paper, and in all of the right ones (chance: 10%). In the practice review it is 93%, and again all of the right ones.
- **Memories must stay apart.** All ten side by side give nothing.

**A reader three times as big.** Qwen2.5-1.5B stands behind SmolLM2's memory, through maps trained the same way (its own exam on 9,500 passages, 6,000 steps and then three branches of 5,000, averaged):

| Qwen2.5-1.5B answers | From the text | From SmolLM2's memory | For comparison: Qwen2.5-0.5B from the text |
| --- | --- | --- | --- |
| SQuAD (404) | 84.9% | 83.4% | 77.5% |
| experts' questions kept aside until the end (412) | 68.7% | 61.2% | 56.6% |
| practice review (50) | 98% | 82% | 84% |
| real review (50) | 94% | 66% | 52% |

- **A tiny model can read for a bigger one.** Behind SmolLM2's memory the bigger Qwen answers more of the experts' questions than the small Qwen does with the text in view (+4.6, 0.2 to 8.8). From the text itself it still gets more: 1.5 points on SQuAD (−2.3 to 5.3) and 7.5 on the experts' questions (3.0 to 12.1).
- **Strict grading hides part of it, not the gap.** Graded by meaning, by a separate Claude that did not know where an answer came from, the bigger Qwen gets 79.4% of the experts' questions right from memory and 87.1% from the text (−7.8 points, −12.5 to −3.5).
- **On the reviews it falls behind.** The bigger reader gets nearly everything from the texts, and a third of that is lost on the way through the memory. Length may be the reason: the maps practised on texts of up to 2,000 characters, the papers have up to 3,800. For the three papers under 2,200 characters the memory gives 13 of 15 answers and the text 14, for the seven longer ones 23 and 33 of 35.

### Longer texts, and a mistake of ours

Is it the length? We asked the 404 SQuAD questions again, with their paragraph standing somewhere among its neighbours in one longer text:

| Text | Small Qwen: text | Memory | Bigger Qwen: text | Memory | Memory, after practice on longer texts |
| --- | --- | --- | --- | --- | --- |
| 1 paragraph, 700 characters | 77.5% | 77.0% | 84.9% | 83.4% | 81.9% |
| 2 paragraphs, 1,430 | 70.8% | 69.6% | 81.2% | 74.8% | 75.7% |
| 4 paragraphs, 2,955 | 66.3% | 55.9% | 79.2% | 71.5% | 72.0% |
| 8 paragraphs, 6,049 | | | 76.2% | 55.0% | 63.1% |

- **A memory fades with the length of its text,** much faster than reading does. Practice on texts of up to 6,500 characters (two more branches of 4,000 steps) helps at the longest texts only: +8.2 points (4.3 to 12.1).
- **Many short memories beat one long one, where paragraphs stand on their own.** With one memory per paragraph, and the reader picking the paragraph, the bigger Qwen gets 79.2% at eight paragraphs instead of 55.2% (+24.0, 18.5 to 30.3), without any new training. The text cut the same way gives 83.9%. Most of the loss was never in the memory: the right paragraph's share of the long memory, alone, gives 77.5%. The reader gets lost among the places.
- **Cutting after reading is worse than reading in pieces.** We had expected the opposite, because then every piece knows what came before it. It costs 6.2 points (1.9 to 10.8).
- **Papers are different.** Their parts lean on each other. In pieces of 800 characters the ten papers of the real review give the bigger Qwen 66% instead of 70% from memory, and 84% instead of 94% from the text.

**The mistake.** When a question goes to several memories, the answer that makes question and answer together most likely wins. But every letter of an answer costs probability, so a short wrong answer from another paper beat a long right one. Now each answer counts as if it had ten letters. We found this on the experts' practice questions and then tested it on the papers kept aside, as six ten-paper reviews (162 questions). The bigger reader had been asked about each of these papers on its own before, but never had to choose between them:

| Qwen2.5-1.5B answers from | Old way: right | Names the paper | New way: right | Names the paper |
| --- | --- | --- | --- | --- |
| SmolLM2's memories | 50.6% | 79.0% | 61.7% | 98.8% |
| the texts | 65.4% | 93.2% | 68.5% | 99.4% |

From memory that is +11.1 points (6.5 to 16.1). Everything above that picks among several sources did it the old way. The real review was frozen with it, so its numbers stay. With the new way and the longer practice, the bigger Qwen gets 39 of the 50 questions right from memory instead of 33 and names the right paper 49 times instead of 44; from the texts it gets 47. By then we had looked at this review many times, so that is no clean test.

### A shelf of sixty papers

How many papers can be kept side by side? In each of two sets of 60 papers every passage got its own memory, 120 and 125 of them. Each of 294 experts' questions went past all of them: the bigger Qwen measures how much better each memory explains the question than no memory does, and answers behind the best three.

| What finds the passage | 10 papers: finds the right one | 60 papers: finds the right one | 60 papers: answers right |
| --- | --- | --- | --- |
| SmolLM2's memories, answers from memory | 99.0% | 93.5% | 59.9% |
| SmolLM2's memories, answers from the text | 99.0% | 93.5% | 66.0% |
| the texts, gone through the same way | 99.0% | 94.2% | 68.0% |
| Qwen3-Embedding-0.6B, a search model | 97.6% | 88.8% | 64.3% |
| bge-small, a smaller one | 95.2% | 82.3% | 60.2% |
| word search (BM25) | 97.6% | 90.1% | 63.6% |

- **The shelf holds.** From ten to sixty papers the answers from memory lose 2.7 points (0.7 to 5.1). In one context together, ten memories gave nothing.
- **For finding, a memory is as good as the text,** better than a search model that is larger than SmolLM2 (+4.8 points, 0.6 to 9.2) and just about better than word search (+3.4, 0.0 to 7.6). The bigger Qwen reads no paper for it.
- **For answering it is not:** 8.2 points behind the text (2.1 to 14.3).
- **It is slow.** Holding one question against 120 memories takes 1.3 seconds on a rented A10, as long as against the texts, and it grows with the shelf. A search model needs milliseconds.

### Ten papers in full

The real review had used titles, abstracts and conclusions. Now SmolLM2 read everything: 430,000 characters in 715 passages, cut at the papers' own paragraphs. The method, the maps and the texts were fixed and public before the exam existed. Two separate Claudes then wrote 60 questions about details that are not in the abstracts or conclusions, and marked the passages that answer them. Each reader ran once. Afterwards another Claude graded all answers by meaning, without knowing where they came from.

| What Qwen goes by | Small Qwen: right | Finds the passage | Bigger Qwen: right | Finds the passage |
| --- | --- | --- | --- | --- |
| SmolLM2's memories alone | 45% | 57% | 53% | 70% |
| all the texts, gone through the same way | 50% | 75% | 63% | 72% |
| memories find the passage, its text answers | 35% | 57% | 62% | 70% |
| word search (BM25) picks three passages, read as text | 35% | 50% | 48% | 50% |
| Qwen3-Embedding-0.6B picks three, read as text | 30% | 50% | 42% | 48% |
| Qwen3-Embedding-0.6B picks 30, Qwen goes through their texts | 50% | 77% | 67% | 75% |
| the right passage given: its memory | 73% | | 75% | |
| the right passage given: its text | 70% | | 90% | |

- **Ahead of a quick search.** Against the search model that picks three passages the memories lead by 15.0 points (1.7 to 30.0) with the small Qwen and 11.7 (1.7 to 20.0) with the bigger one, against word search by 10.0 (−1.7 to 23.3) and 5.0 (−5.0 to 15.0). We had written down beforehand that we would lose here.
- **Behind careful reading.** The row with 30 passages was not planned. We added it afterwards as the fairer rival, and it wins: by 13.3 points (3.3 to 23.3) with the bigger Qwen and 5.0 (−6.7 to 16.7) with the small one.
- **Finding works, answering is where the memory loses.** The bigger Qwen finds one passage among 715 as well with memories as with the texts. With the right passage in hand it answers 90% from the text and 75% from the memory. For the small Qwen there is no difference.
- **What it saves is reading.** On the Mac the bigger Qwen needs 277 ms to read a passage. SmolLM2 reads it and hands it over in 124 ms, however big the reader is.
- **By the letter,** the way we had planned to grade, the memories give 47% and 57%, all the texts 50% and 60%.

### A thought as a signal

This project began with a picture: the output of a language model not as words but as a continuous signal, many parallel flows that carry the information together over any medium. So far a memory was handed over inside one machine, 6,144 numbers for every text piece. What does it need on a line: how many parallel tracks, how exact, how much noise does it bear, and can the models learn a better code than the one we choose?

**The line.** 1,024 principal components of Qwen's keys and values (fitted on 400 other paragraphs) carry nearly everything. A code turns them into K tracks, one number per text piece each, the line adds noise, a second matrix turns them back. In the *fixed* code the tracks are the first K components. In the *learned* one both matrices were trained for 2,800 steps on Qwen's own exam, with another number of tracks and another noise for every text; both models and SmolLM2's maps stayed as they were. Right answers to the 404 SQuAD questions, small Qwen:

| Tracks per text piece | Fixed, silent line | Fixed, noise 10 dB below | Learned, silent line | Learned, noise 10 dB below |
| --- | --- | --- | --- | --- |
| 64 | 13.6% | 10.1% | 53.7% | 38.6% |
| 128 | 48.5% | 32.7% | 69.8% | 60.6% |
| 256 | 67.3% | 59.7% | 71.3% | 66.6% |
| 512 | 72.0% | 67.1% | | |
| all 6,144 numbers | 77.0% | | | |

- **A learned protocol needs half the tracks.** 128 learned tracks do as well as 256 fixed ones (+2.5 points, −2.8 to 7.8), 256 as well as 512 (−0.7, −4.4 to 2.9). On a narrow line the difference is everything: +40.1 points at 64 tracks (35.7 to 44.6).
- **A third model speaks it at once.** LFM2 never practised with this protocol. Over the 128 tracks learned with SmolLM2 it gets 52.8%, over the fixed ones 21.5%, over all numbers 70.3% (195 questions). The learned tracks are what Qwen needs, whoever speaks.
- **Coarse numbers are enough.** Rounded to whole steps, the 1,024 components need 770 bits per text piece instead of 98,304 and give 70.8%. Rounding the 128 learned tracks costs 5 points at 413 bits and 10 at 289 (195 questions).
- **It fades instead of breaking off.** With 256 learned tracks: 71.3% on a silent line, 66.6% with noise 10 decibels below the signal, 59.2% at 5, 24.8% with noise as loud as the signal.
- **It can be a sound.** One tone per track, the number as its strength, gives one continuous wave: 3.2 seconds for a paragraph that takes 45 seconds to read aloud. Qwen answers from the sound file as well as from the tracks. After compression like that of a voice message it answers 73.3% (64 kbit/s) and 70.8% (32 kbit/s) instead of 76.9% (195 questions).
- **Pulses.** As on/off pulses the thought needs a code of its own. 4,096 random mixtures of the tracks per text piece give 51%, 512 give 8%, and 512 learned ones 59.4% (52.5% with every twentieth pulse wrong). 128 continuous tracks stay 10.4 points ahead of them (5.7 to 15.0).
- **It jumps, it does not flow.** A track is only 0.2 to 0.5 like itself one text piece later. With only the slow half of every track's movement 30% of the answers are left. Both models learned from words, so their thoughts move in words. One frame for four text pieces, with as many tracks in all, is no better than one frame per piece after the same practice (−0.5 points, −3.7 to 2.8; with noise +2.0, −1.1 to 5.1).
- **Important words are louder.** Names, numbers and other content words carry about one and a half times the energy of words like "the" and "of", in the fixed code too: the emphasis is in the thought, not in the protocol.
- **On hard text a thin line costs more.** On the ten full papers with the right passage given, the small Qwen answers 71.7% over all numbers, 61.7% over 256 learned tracks and 55.0% over 128 (by the letter). Names and numbers blur first: "Llama-4-Scout" arrives as "Llama-4-Score".
- **It is not smaller than text.** The letters of a paragraph fit in 700 bytes. What a memory saves is work, not space: the receiver does not read, the sender does not write.

### Asking back

In all of this the sender talks without knowing what will matter, and every text piece gets the same number of tracks. Two people would do it differently: one says roughly what there is, the other asks back. So signals now go both ways, still without a word.

**A glance, then a closer look.** Every text piece goes over the line on its first 64 learned tracks. The small Qwen takes in the question over this blurred memory. Five of its 336 attention heads, found on other paragraphs, point at answers; where they rest most is its request, a list of places. For these places only, the sender sends the tracks up to 256. The same 404 SQuAD questions:

| What crosses the line | Numbers per text piece | Right |
| --- | --- | --- |
| Every piece alike | 64 | 53.0% |
| Every piece alike | 96 | 65.8% |
| Every piece alike | 128 / 256 | 72.3 / 73.3% |
| **The glance, and closer looks at the 10% that Qwen asks for** | **84** | **72.5%** |
| Closer looks at 10% drawn by lot | 84 | 49.0% |
| Closer looks at the words that surprised SmolLM2 most | 84 | 48.3% |
| Closer looks at the answer itself and around it (the most that asking could bring) | 84 | 86.4% |

- **Asking back saves numbers.** 84 per text piece do as well as 128 (+0.2 points, −3.7 to 4.1) and 256 (−0.7, −4.9 to 3.4), and better than 96 spread evenly (+6.7, 2.6 to 10.8). With noise 10 decibels below the signal it is the same picture: 63.1%, against 62.1% with 128 for all.
- **Nobody can guess for the reader.** Sharp spots in the wrong place do harm: 20% drawn by lot are worse than the glance alone (−6.9 points, −11.0 to −3.1). What is sharp draws attention.
- **A thin glance misleads.** With 8 to 32 tracks the pair practised the whole exchange, and Qwen even learned a better request of its own. It stayed below what the plain words at the same places bring: a memory of 16 tracks is not a faint picture of the text but a wrong one.

**No glance at all.** So the reader gets to see nothing before it asks. It takes in the question alone, and its request is learned: one matrix turns its states at the end of the question into a vector for what is wanted, another one gives every piece of the question a short vector of its own, because answers stand near the question's words. The sender holds both against its own sharp memory, whose places got their keys from two more matrices, and only the places that fit come back. This is attention from one model into the memory of another. Both models are as they were; the four matrices learned from 61,160 questions about 18,313 texts in eleven minutes (after 85 minutes of reading).

The same 404 questions. This test ran once, with everything chosen on practice paragraphs: 128 tracks for each place, 500 numbers for the request.

| What the small Qwen gets | Numbers per text piece | Right | Exact matches |
| --- | --- | --- | --- |
| The signal from the 20% it asks for | 30 | 68.8% | 47.8% |
| **Signal and words from the 20% / 30%** | 33 / 47 | **76.7 / 80.4%** | 64.4 / 63.6% |
| Only the words from the 20 / 30% | | 67.1 / 68.6% | 59.2 / 59.2% |
| The two sentences that hold most of its request, as text | | 79.2% | 71.0% |
| Two sentences picked by MiniLM / ColBERTv2, as text | | 74.3 / 75.2% | 66.1 / 67.1% |
| All of the memory / all of the text | 6,144 / | 77.0 / 77.5% | |

- **Without a word it takes a third of the numbers.** 30 per text piece bring 68.8%, 96 for everything 65.8%, 64 for everything 53.0%.
- **Signal and words err in different places.** The signal knows better which thing is meant, the words have names letter by letter ("William Hulbert", not "William H. Huxtable"). Qwen has them in two views and writes one answer from both, letter by letter: 7.9 points more than from the signal alone (4.6 to 11.5), 9.7 more than from the words alone (6.5 to 12.9). In one view they disturb each other.
- **Exact wording is still the strength of text.** Whole sentences, found by the request and read as text, give the most exact matches.
- **What went wrong.** We let the line practise this exchange, and to learn from every question the answer's places always came back, whatever had been asked for. So it learned to say what is there instead of what fits, and got worse. Practice also flattered the signal, because its paragraphs came from articles that the maps had been trained on: all 6,144 numbers from 20% of the places gave 78.9% there and 72.0% in the test.
- **It pays per question.** Four questions about a paragraph need as many numbers as 128 tracks for all of it once.

**One thought, a whole library.** Such a request does not depend on a text, so it can go past many memories at once. Among 175 Wikipedia paragraphs the right one has the best place in 93.1% of 350 questions (word search 89.4%, ColBERTv2, a specialised search model, 96.3%). Among the 715 passages of the ten papers a right one comes first in 57 to 67% of the 60 questions for three versions of the request (43.3% and 55.0%), and among the first three in 72 to 75% (55.0% and 78.3%). Before, the small Qwen held each question against every single memory: 56.7% and 75.0%, in 21 seconds per question. One thought takes 0.15 seconds, on the processor. The small Qwen then gets signal and words from 30% of the best passage's places and answers 48.3% of the questions, about as many as after going through all 715 memories (46.7%) or texts (50.0%). When it answers behind the best three passages and the likeliest answer counts, it is only 41.7%: from the places that fit a question best, every passage looks convincing. With the right passage given it is 70.0%, as from the text.


### A second thought

"The actor playing Father Gabriel Stokes was born when?" One text names the actor, another one has the date, and the question does not say whom to look for. HotpotQA has thousands of such questions. Here the exchange goes on for a second turn. Qwen's thought goes past the memories of a library, the best fitting fifth of the best text comes back, Qwen takes in the question again with these places in front of it, and thinks again. Still both models stay as they are, and SmolLM2's keys, too. How Qwen turns its states into a request is learned for each turn, from 5,507 questions.

Two things had to be found on the way:

- **Ask for what leads on.** A request that only knows one-step questions runs straight for the answer: asked "born when?" it goes to some text with a date of birth. With that, two thoughts were worse than one. The first thought has to learn to ask for the name.
- **Spell, and point back.** A thought carries what a name means, not how it is written. So the 64 numbers of every word piece may now also say which piece it is: one matrix per model turns its own table of word vectors into the same few numbers. For a word piece that was not used to find these matrices, SmolLM2's 64 numbers lead to Qwen's twin among 39,237 pieces in 95.9% of the cases. And a name that Qwen has only just read it does not pass on at all, it points: SmolLM2 knows which places it has just sent, how well each of them fitted, and looks for their words elsewhere. That costs no number.

| Finds the text with the answer among 2,934 (300 test questions) | First | Among three |
| --- | --- | --- |
| One thought, straight for the answer | 25.3% | 44.0% |
| Two thoughts, without spelling and pointing back | 37.0% | 54.7% |
| **Two thoughts** | **57.3%** | **70.0%** |
| Word search with text, one step / two steps | 14.3 / 31.0% | 29.7 / 45.0% |
| Search models with one vector per text, two steps: bge / Qwen3-Embedding-0.6B | 46.3 / 48.0% | 66.7 / 67.0% |
| ColBERT (small) with text, one step / two steps | 14.0 / 29.0% | 57.0 / 46.7% |

Then Qwen answers from the places that came back last. One thought brings 14.7% right answers, the best search in two steps with text 29.0%, two thoughts 34.0%, and 32.7% when only the signal comes back and no word. In finding the right text first the two thoughts are 9.3 points ahead of the strongest search model (2.0 to 17.0; it had not practised on such questions, and one that has is ahead, see below), among the first three they are level; in answers they are 5.0 points ahead (−1.3 to 11.3), which is not certain. With the right text handed over it is 58.7% from the second thought's places and 59.0% from reading all of it. In fairness, Qwen's requests had practised on questions of this kind and the search methods had not.

### Asking until it knows

How many thoughts does a question take? So far we had prescribed it. Now questions that need one text (SQuAD) and questions that need two (HotpotQA) lie in one pile about one library, and Qwen is to notice by itself whether what came back is enough.

**A success that was none.** First we learned one direction in Qwen's state behind the places that came back: enough, or ask on? It decided 96.7% of 600 test questions correctly, and the answers were as good as if Qwen had been told what each question needs (50.0 and 50.2%). Then came the control. From the question alone, before anything has come back, the same direction is right in 97%. The two kinds of questions come from two collections, and their style gives them away. Behind a wrong text it said "enough" just the same, in 90% of the one-step questions. It knew what kind of question it was, not whether it knew the answer.

So now every question is learned from behind several texts: the right one, one that only leads on, and those that the request itself would have fetched by mistake. Then style says nothing: from the question alone the right text is above a wrong one in exactly 50%. Three directions in the state say *enough*, *it leads on*, or *neither*. The search goes wherever Qwen's belief is greatest, on from a text that leads on or to the next best one, and stops when the belief in *enough* passes a half.

**A text has to introduce itself.** What must come back so that Qwen can tell the right text from a wrong one? The same questions and texts with different things in front of it (400 practice questions):

| In front of Qwen | One-step questions: the right text above a wrong one | Two-step questions: the text that leads on above a wrong one |
| --- | --- | --- |
| The 20% of the places that fit best | 84.8% | 79.7% |
| 40% | 93.3% | 87.6% |
| **The 20%, and the text's first twelve places** | 90.0% | 96.1% |
| All of it, as a signal | 96.7% | 96.7% |
| All of it, read as text | 96.7% | 98.0% |

The places that fit best were chosen because they fit, those of a wrong text, too. What is missing is whom or what the text is about, and that stands at its beginning. The answers gain from it as well: 77.0% instead of 72.0% with the right texts given.

**The test.** 300 questions of either kind, 3,842 texts. The rival has the same ability with nothing but text: bge finds whole texts, by the question and then by the question with what was found, Qwen reads them, and three directions in its state are learned from as many questions.

| | Right | One step | Two steps | Looks |
| --- | --- | --- | --- | --- |
| With text, the usual way: the three best at once | 41.7% | 60.7% | 22.7% | 1 |
| One thought for every question | 41.0% | 65.7% | 16.3% | 1 |
| One or two thoughts, told which | 50.0% | 65.7% | 34.3% | 1.5 |
| **Thoughts, until it knows** | **52.2%** | 69.3% | 35.0% | 2.6 |
| With text, one or two steps, told which | 44.8% | 60.7% | 29.0% | 1.5 |
| **With text, until it knows** | **56.8%** | 68.3% | 45.3% | 2.9 |
| The right texts given: places of them / read | 70.2 / 68.8% | 79.0 / 78.7% | 61.3 / 59.0% | |

- **Noticing for itself pays:** 11.2 points over one thought for everything (7.3 to 15.0), 10.5 over the usual three texts (6.2 to 15.0), and a little more than being told (+2.2, −0.3 to 4.7).
- **With text it pays more.** The rival is 4.7 points ahead (0.3 to 9.0). On one-step questions the two are level, on two-step ones it is 10.3 points better. Behind the right first text Qwen tells the right second one from a wrong one in 82.7%; with all of both texts as a signal it is only 86.0%, with just the words of the places that had come back 94.4%, and when it reads both 98.1%. The question there is whether this is the one whom the first text named, and a signal carries what a name means, not how it is written. The next section lets words in where names are needed.
- **It takes in less:** 104 places of memory per question, against 363 pieces of text.
- **It knows how sure it is.** Where it says *enough* (79% of the questions), 59.9% of the answers are right, elsewhere 23.0%.

### Names, opinions, and what is worth saying

**Names have to be spelled.** Where the search above goes wrong, the very name from the question often stands in the right text. "What continents are the Moneuptychia found in?" goes to a batfish, while a text begins "Moneuptychia is a genus of satyrid butterflies". A thought carries what a name means, and a rare name means nothing to these models. Search models have the same weakness ([Sciavolino et al.](https://arxiv.org/abs/2109.08535)). So the question's words now go along as they are written and are counted, as in any word search; with the second thought also the words of the places that came back.

**The one who has read knows best.** So far Qwen alone decided whether a text is enough, from a fifth of it. But SmolLM2 has read all of it. Behind its own text it takes in the question, too, and three straight directions in *its* state say enough, leads on, or neither. It tells the right text from a wrong one better than Qwen does (95.6 against 89.8% on one-step questions, 92.7 against 90.2% on the second look), and both together are best.

| The same test, 600 questions | Right | One step | Two steps | Settled on the right text |
| --- | --- | --- | --- | --- |
| Thoughts, until it knows (as above) | 52.2% | 69.3% | 35.0% | 67.5% |
| **With spelled words, and both say whether it is enough** | **61.5%** | 73.3% | 49.7% | 80.2% |
| The right texts given | 71.5% | 79.0% | 64.0% | |

That is 9.3 points more (6.5 to 12.3), and 4.7 more than the text rival above (0.5 to 8.8), which had none of this.

It holds outside Wikipedia, where requests and beliefs come from. On 215 questions by biomedical experts about 1,490 abstracts from PubMed ([BioASQ](http://bioasq.org), 2,605 passages in one library) one thought brings 51.2% right answers, the search until it knows 58.6% (7.4 (1.9 to 13.0) over one thought), the right passage given 62.3%.

**The rival practises, too.** The thoughts have learned from 12,000 such questions, bge had not. So it learned from the same ones, with all of its 33 million numbers, and got everything else that the thoughts have: the counted words, and SmolLM2's opinion beside Qwen's.

| The same test, 600 questions | Right | One step | Two steps | Settled on the right text |
| --- | --- | --- | --- | --- |
| Thoughts and spelled words, until it knows | 61.5% | 73.3% | 49.7% | 80.2% |
| **Text, until it knows, after the same practice** | **63.2%** | 72.3% | 54.0% | **88.7%** |
| Text, the three best at once | 39.5% | 60.7% | 18.3% | 46.5% |
| **Both ways of finding, places of the memory come back** | **65.8%** | 74.7% | 57.0% | 87.8% |

So the lead above was practice: now it is −1.7 points (−5.5 to 2.2), level within chance, and on the biomedical questions −1.4 (−7.9 to 5.1; there the five best passages at once are as good as either, 59.1%). In finding, the practised search is ahead for certain. What comes back is worth more as places of a memory than as text: where both have settled on the right text, Qwen answers 73.9% from the places and 70.1% from the texts (+3.8, 0.0 to 7.5), and where it takes two texts the difference is 6.8 points (1.9 to 11.7). Two whole texts in view confuse the small reader more than the places that its own question picks from them.

The two ways of finding know different things. SmolLM2 has the question's words and its own texts, so it may use the practised search model as well, at no cost for the line. Thought, counted words and practised search together have the right text first in 93.0% of the practice questions, against 89.2% without the thought (+3.8, 1.2 to 6.2). In the test that is 65.8% right answers, the best of all: 4.3 points over the thought before (2.3 to 6.5), and 2.7 over the practised search with text (−1.0 to 6.3, which may be chance). On the biomedical questions it is 61.4%, and 62.3% with the right passage put before Qwen: finding has next to nothing left to give there.

In all these runs the sender knows everything, every text and the question's words. It could search alone. Talking is worth something where knowledge is divided.

**Two libraries.** So now Qwen has read the first text itself, in a library of its own; SmolLM2 has never seen it, nor the question. Everything that helps to find the second text, in SmolLM2's library, has to be said:

- *Names.* Qwen learns to write down what to look for next (a small addition to its attention, learned from 5,519 questions), up to three names. And a straight pointer, learned from the same questions, leads from its state at the end of the question to words of the text that it has read.
- *Signs.* What is wanted, and the six pieces of the question that say most, each as an entry of a vocabulary: the vectors of 4,000 practice questions, sorted into 256 or 4,096 kinds by how SmolLM2's memory hears them.
- *For comparison* the same pieces as English words, the whole question, or everything: the question and the whole first text, for the search model that has practised on just that.

| 300 new questions, 3,842 texts: what is sent | Bytes | The right text first | Right answers |
| --- | --- | --- | --- |
| A search that Qwen writes, after five examples | 31 | 54.0% | 31.3% |
| The names that it writes after practice | 19 | 85.3% | 52.0% |
| These names, and the words that its state points at | 54 | 87.0% | 52.0% |
| Both, and eight signs of 256 | 62 | 89.0% | 52.3% |
| **Both, and seven signs of 4,096** | 64 | **91.7%** | **55.7%** |
| Both, and the thought as vectors (704 numbers) | 54 | 90.7% | 56.3% |
| Both, and the same six pieces as English words: bge as it is / after practice | 91 | 91.7 / 92.0% | 55.7 / 54.7% |
| Both, and the whole question | 151 | 86.7% | 51.0% |
| The question and the whole first text: bge as it is / after practice | 513 | 63.7 / 90.7% | 38.7 / 54.3% |
| **The names, and the practised search model's vector in 24 bytes** (below) | 43 | **95.4%** | |
| The names, and Qwen's own vector in 24 bytes (below) | 43 | 92.7% | |
| The same, and SmolLM2 has given its texts their places itself (below) | 43 | 91.3% | |
| The right text given: places of it / read |  |  | 60.3 / 59.0% |

- **64 bytes do what 513 do.** Names and seven signs find as much as the question and everything that Qwen has read do with a search model that has practised on just that (+1.0 points, −3.3 to 5.3), and the answers are as good (+1.3, −3.7 to 6.0).
- **Signs and English are level:** 91.7 and 91.7% (−2.3 to 2.3). A vocabulary of 256 is a little too small (2.7 points behind the English words, 0.0 to 5.7). On practice questions the thought as vectors had been ahead of both; the test does not bear that out.
- **More is not better.** The whole question behind the names does worse than six pieces of it: it drowns them.

**Better than any text, and nobody can read it.** Why should the practised search model send text at all? It can take in the question and the whole text on Qwen's side and send its vector, 384 numbers that bear rounding: turned at random, cut into parts, every part one of 256 kinds learned from the practice questions, a byte each. Alone, 64 such bytes find 90.9%, as much as the whole text. Beside the names that Qwen writes 24 are enough: 43 bytes in all find 95.4% (average over five vocabularies), 3.4 points more than names and six English words (1.1 to 5.9; the search model had practised on such messages, too) and 4.7 more than the question and the whole text (1.7 to 7.9). A name says exactly whom, a vector roughly what. Each of these bytes says a little about everything, there is nothing in them to read.

But a third model reads along. A straight map from Qwen's own state does not give such a vector (31.6% alone in practice). So Qwen practises it, as it practised writing: small additions to its attention, one matrix that turns its last state into the place where the text that it needs should stand, every practice question held against all 27,357 texts. After 52 minutes its own vector finds 73.3% alone, and beside the names, in the same 43 bytes, 92.7%: level with signs and English in more bytes, behind the search model's.

Three more hours with a map (24,000 texts, each leading to its own place) help the vector alone (82.0%) and beside the names not at all (91.5%): where names stand is what the names say already. Then SmolLM2 learned its half, where its own texts stand, held against the thoughts of all practice questions. Its places are made for Qwen's thoughts: 24 bytes alone find 67.6% with them, 54.2% with the search model's. Beside the names they are level, 91.3%: as much as names and English words in 91 bytes (−0.7, −3.9 to 2.5) and as everything as text in 513 (+0.6, −3.5 to 4.8). One thing is still borrowed, in all these lines: SmolLM2 looks the names up with counted words and a ready-made search model. With counted words alone these 43 bytes find 86.0% (−5.3, −7.7 to −3.0).

**The one who has the text answers itself.** So far the text comes back, some 450 bytes, or places of its memory, which are more. But SmolLM2 has read that text. If it knew what is wanted, it could answer itself, and a dozen bytes would do. Whom it is about, the name says. What is wanted Qwen has in mind at the end of the question. So SmolLM2 practises answering (a small addition to its attention, all ways of being asked at once behind the same text; behind a wrong text "nothing" is right).

As words that nobody has explained, eight signs from Qwen's state do nothing: after 345 steps SmolLM2 answers 17.1% with them and 16.6% with the name alone. But a question leaves its mark in one place. Put the state that SmolLM2 has behind the English question ("Answer:", in front of layer 20) in place of the one behind the name alone, and it answers 51.8%; in front of layer 8 or 12 that does nothing. And that mark can be told from Qwen's state: a straight map in closed form, 64 numbers rounded to 16 bytes, added to SmolLM2's own state in front of three layers, gives 39.4% before any practice (193 practice questions, word for word, the right text in front of it).

**Then they practise together.** What was wrong with SmolLM2's answer goes back through SmolLM2 and the signs into a small addition to Qwen's attention, so that Qwen learns to have the question in mind in a way that the other one understands. Nobody says what a sign should mean.

| 300 new questions, the right text at hand: right answers | The name and 16 signs | The name and the question in English |
| --- | --- | --- |
| SmolLM2 has practised on 5,519 questions | 52.7% | 65.3% |
| ... on 23,540 more | 58.3% | 69.7% |
| ... and on all of them once more, alone (control) | 58.7% | 68.0% |
| **... and on all of them once more, with Qwen** | **62.7%** | 68.3% |

It is the practising together that helps, not the extra round: with the same questions in the same order SmolLM2 alone stays where it was (58.7%, +0.3, −2.7 to 3.3), and with Qwen practising along it is 4.0 points better than that (1.0 to 7.0). The question in English was 12.7 points ahead of the signs after the first practice (8.3 to 17.3) and is 5.7 points ahead now (2.0 to 9.3).

| 300 new questions: what is sent | Who answers | Bytes there / back | The right text first | Right answers | With the right text |
| --- | --- | --- | --- | --- | --- |
| The name | SmolLM2 | 19 / 13 | 86.0% | 15.3% | 16.3% |
| **The name and 16 signs that it feels** | SmolLM2 | **35 / 14** | 86.0% | **58.3%** | 62.7% |
| The same and 24 signs for the place, both halves learned by the two | SmolLM2 | 59 / 14 | 91.2% | 61.1% | 62.7% |
| The name and the question | SmolLM2 | 116 / 13 | 84.3% | 62.7% | 68.3% |
| The same and 24 signs for the place | SmolLM2 | 140 / 14 | 91.2% | 67.1% | 68.3% |
| Everything as text, there and back | Qwen | 513 / 447 | 91.0% | 70.0% | 76.7% |
| The name and Qwen's own 24 signs for the place; the text comes back | Qwen | 43 / 453 | 91.5% | 71.3% | 76.7% |
| **The name and the search model's 24 signs for the place; the text comes back** | Qwen | **43 / 443** | **95.6%** | **73.3%** | 76.7% |

- **The signs carry this question, not questions in general.** "How long is the bridge in the Öresund Region ...?": told the name alone, SmolLM2 says "4 km" after the first practice, with the signs "8 km". With the signs of another question behind the same name it is right in 7.7%. (Whether it then answers that other question can only be seen where both are about the same text; further down it does.) And it takes a thought: when the same kind of map starts from the vector that a ready-made search model gives the question, SmolLM2 stays at 21.2% before practice (the name alone 16.6%); from Qwen's state it is 44.0% with a map from all practice questions.
- **What gets lost is the second particular.** "What role did an actress from The Secret of NIMH play *in A Patch of Blue*?" Years and dates arrive as well as in English (82 and 88%), names nearly (66 and 71%), other numbers badly (32 and 45%). The bytes are not what is missing: with the same numbers before rounding it is 64.0% (+1.3, −1.3 to 4.0).
- **Half the bytes of English do the same.** The name and 40 signs, 59 bytes, are level with the name and the question in English, 116 bytes (−1.6, −5.9 to 2.7). Give the question the 24 signs for the place as well, and it is 6.0 points ahead.
- **Who answers matters more than how it is said.** With everything in front of it SmolLM2 gets 67.7% and Qwen, after the same practice, 76.7%. So the best way is still to let the text come back: with a name and 24 signs that nobody can read Qwen gets 73.3%, 3.3 points more than with everything as text (0.8 to 6.1), for half the bytes. With the signs that Qwen makes itself it is level (+1.3, −2.0 to 4.8). This rival has reached its ceiling: the 23,540 further questions brought it nothing.
- **It can be a sound.** Before rounding the 16 signs are 64 numbers, and numbers can travel as they are: each the strength of one tone, all at once, behind the letters of the name as bits. That is 0.15 seconds of an ordinary sound file. SmolLM2 answers 64.0% from it, 63.7% with hiss as strong as the message, 62.3% with hiss three times as strong. The question in English, as bits on the same tones with the same power, falls from 68.3 to 52.7 and 7.0%. Numbers blur a little, letters are right or wrong. (With an error-correcting code English would bear more. The chord needs none.)
- **The reader had not practised before.** From the same texts, there and back, Qwen answered 54.3% (the table before this one), now 70.0%. That holds for the kind of question that it has practised. With the right abstract in front of it, it answers 64.2% of the medical questions as it was downloaded, 48.8% after this practice, and 58.1% when it may not say "nothing".

**A language with a small home.** All of this is practised and tested on two-step questions about Wikipedia. Without further practice we asked 300 one-step questions that people wrote about single paragraphs (SQuAD) and 215 of biomedical experts (BioASQ); Qwen had only the question, SmolLM2 the right text and no way to say "nothing", which it does too often there, in English too.

| Right answers | SQuAD | BioASQ | At home (two steps) |
| --- | --- | --- | --- |
| The name alone | 11.3% | 14.9% | 16.3% |
| **The name and 16 signs** | **47.0%** | **38.6%** | 62.7% |
| The name and the signs of another question | 11.3% | 16.3% | 7.7% |
| The name and the question in English | 76.0% | 63.3% | 68.3% |

At home the signs make up nine tenths of the way from the name to English, elsewhere about half. They still say what kind of thing is wanted and lose which one: "When was Zhu Shijie born?" gets "1249–1314", "Los Angeles and San Diego are a part of which state?" gets "United States". A language has to be practised on everything that it is to say.

So they practised on: 52,000 questions in eight hours, of two steps as before, of one step (SQuAD) and single turns of the conversations below; the pointed words and the question in English in the same steps. (The words that Qwen's state points at now stand beside the name that it writes. Before this practice that gave 49.0% on SQuAD and 41.4% on BioASQ.)

| Right answers | SQuAD | BioASQ (never practised) | At home (two steps) |
| --- | --- | --- | --- |
| The name and pointed words | 40.0% | 21.9% | 34.0% |
| **The name and 16 signs** | **64.3%** | **47.9%** | 61.3% |
| The name and the signs of another question | 19.3% | 16.7% | |
| The name and the question in English | 84.7% | 60.9% | 64.3% |

On the medical questions the gap to English has shrunk by 7.9 points (0.5 to 15.3). Of what English adds to the signs of another question, the signs now keep about 70% on both, before it was a good half. SmolLM2 has also stopped saying "nothing" where there is something: when it may, it answers 42.8 instead of 14.9% of the medical questions. English pays for that at home (64.3 instead of 68.3%, −4.0, −8.0 to −0.3), the signs hardly do (−1.3, −5.7 to 3.0).

**Others can join.** Two models have practised these signs. LFM2-350M, from a third family, and Qwen2.5-1.5B have not, and have never met either of them. To speak, a newcomer reads 2,000 practice questions and is told which 64 numbers the small Qwen has sent for them; a straight map in closed form from its own state to these numbers is all that it learns. To listen, it looks at what 2,000 questions in English change in its own state just before it answers, two thirds to three quarters of the way up its layers, and a straight map leads from the numbers to that change. Nobody else has to change anything.

| 300 questions, the right text at hand: right answers | SmolLM2 listens (it has practised) | Qwen2.5-1.5B listens (never practised) |
| --- | --- | --- |
| The name alone | 16.3% | 18.7% |
| The name and the signs of the small Qwen | 62.7% | 45.3% |
| **The name and the signs of LFM2** | **56.0%** | **41.7%** |
| The name and the signs of Qwen2.5-1.5B | 60.3% | 44.0% |
| The name and the signs of another question | 7.7% | 15.0% |
| The name and the question in English | 68.3% | 49.7% |

- **Two that have never met understand each other.** LFM2 speaks, the bigger Qwen listens, neither has practised: 23.0 points more than with the name alone (16.7 to 29.3), and hardly fewer than with the small Qwen's own signs (−3.7, −7.7 to 0.3). With 100 examples instead of 2,000 LFM2 already gets 49.3% from SmolLM2.
- **Practice helps those who were not there.** With the signs from the first practice LFM2 got 51.0% from SmolLM2 and the bigger Qwen 53.0%, now 56.0 and 60.3%.
- **It takes a language model.** A search model that learns to speak in the same way gets 33.0%: it knows what a question is about, not what is to be done with it.
- **A weak reader hears little.** LFM2 as a listener gets 36.3% with the question in English, 16.0% with the name alone and at best 22.0% with the signs (of the first practice).

**A whole conversation.** The questions of [MuSiQue](https://arxiv.org/abs/2108.00573) (Trivedi et al., TACL 2022, CC BY 4.0) take two to four steps. Qwen has the question and no text, SmolLM2 has 21,100 passages and never learns the question; in every turn Qwen says what it needs next, SmolLM2 finds a passage and answers in a few words, until Qwen believes that it knows. Both practised on 16,105 other chains. Of 600 new questions Qwen alone gets 1.5% right, asked once in full SmolLM2 gets 3.0%, a conversation 10.8% when Qwen writes a sentence in English in every turn (20.5% with two turns, 2.5% with four), 8.8% when it only points at words, 6.5% with names and 24 signs, 1.8% with signs alone. So here English is ahead of the signs (4.3 points, 1.5 to 7.3). (These questions were put together from single ones, and many share a step. Those belong together, which leaves 232 groups of the 600, and all ranges for them resample whole groups; `ranges.py`.) Most conversations break at the search, 361 of 600 in the first two turns: there is no ready-made search model in this test, and SmolLM2 has the right passage first in 44%.

Then SmolLM2 practised single turns with every kind of message (above), and besides the library there was an easier test, a folder with the passages that belong to the question, some 20, of which two to four are needed. There a sentence in every turn ends right in 21.0%, names and signs in 17.3%, pointed words in 16.5%, signs alone in 11.8% (in the library 15.5, 10.5, 12.7 and 2.0%). In a single turn, with the right passage at hand, names and signs were level with the sentence already (44.7 and 43.7%, +1.0, −1.2 to 3.1; this range resamples single turns). What goes wrong is mostly what Qwen asks: if it asked the question that is due in a turn, SmolLM2 would find the right passage first in 80.0% of the turns instead of 57.6%, and answer 64.9% instead of 40.4% from it.

**The whole plan in one message.** So far Qwen waits for every answer before it asks on, and it takes two looks, because two practices had made two Qwens. But it has the whole question from the start. So the two practised conversations together: over 67,719 turns and 5,000 whole questions, what was wrong with SmolLM2's answer went back through the signs into Qwen. Now everything that it says comes from one single look: words of the question that its state points at, 24 signs for the place, 16 for the kind of answer, and whether it is done. In half of the later turns it saw open places ("#1") instead of the answers. Since then it can look once at all turns that there could be, side by side, and send its whole plan in one message. SmolLM2 puts its own answers into the open places and works through it alone. In words such plans are known ([ReWOO](https://arxiv.org/abs/2305.18323), [LLMCompiler](https://arxiv.org/abs/2312.04511)); sentences and pointed words got the same practice and the same plans here.

And SmolLM2 no longer takes the first of its three best passages that has something to say. It answers from all three at once, from each with its two likeliest beginnings, and takes the answer that it is surest of. How sure it is follows from six numbers, how well the passage fits, how likely its words are to it, whether they only repeat what is known; that is a logistic regression over 540 watched steps, for every way of asking its own.

| 600 questions of two to four steps, about a folder: right at the end | Turn by turn | The whole plan at once | The same, the surest answers | Two / three / four steps | Seconds |
| --- | --- | --- | --- | --- | --- |
| A sentence in English for every step | 25.2% | 24.2% | 30.7% | 41 / 34 / 18 | 2.01 |
| **Pointed words and signs** | 25.5% | 24.8% | **32.8%** | 46 / 31 / 23 | **1.53** |
| Pointed words alone | 16.0% | 18.7% | 24.7% | 35 / 27 / 13 | 1.58 |
| Signs beside names alone | 18.8% | 18.8% | | | |
| The same words, the signs of another question | | | 11.3% | 16 / 12 / 7 | |
| The same words, signs that say nothing | | | 17.2% | 21 / 19 / 12 | |
| Qwen alone reads the folder, as it was downloaded | 10.2% | | | 10 / 14 / 6 | 2.39 |
| Qwen alone reads the folder, after five hours of practice of its own | | | 29.2% | 35 / 26 / 28 | 1.96 |

- **One look does at least as well as English.** With the surest answers words and signs are 2.2 points ahead of the plan in English (−1.9 to 6.4) and 1.31 times as fast (1.25 to 1.38, thirty conversations one at a time on the Mac mini). With the first answers the two are level (+0.7, −2.8 to 4.1), and words and signs are 1.74 times as fast (0.75 against 1.31 seconds). Writing takes Qwen 0.55 seconds even when all sentences are written side by side, a look 0.13; all the rest is SmolLM2 reading and answering, the same for both.
- **A plan loses next to nothing.** For no way of asking is it more than a point behind turn by turn, and it stops at the right moment more often (as many turns as needed in 70%, turn by turn in 37 to 45%).
- **Weighing three answers is worth more than the last practice was:** +8.0 points (5.2 to 11.0) for words and signs, +6.5 (3.0 to 9.7) for sentences. Before, 44% of the plans had a step at which SmolLM2 found nothing to say, and nearly all of those were lost.
- **Both halves of the message are needed.** Words and signs are 6.2 points ahead of the words alone (2.6 to 9.8) and 6.0 ahead of signs beside names alone (2.6 to 9.7; first answers). The latter was a mistake of ours: to save bytes, only rare words went along. "Bernard Braden" and 40 signs, where his child was wanted, and SmolLM2 named his wife. The word "child" comes from the same look and costs nothing but its letters.
- **The signs carry it.** With the signs of another question beside the same words 21.5 points are gone (16.7 to 26.8), and it is 13.3 points worse than with the words alone (8.8 to 18.1): SmolLM2 believes the signs more than the words. With signs that say nothing, the average of all, 15.7 points are gone (11.6 to 20.3). In a recent comparison of seven ways to let models talk in vectors ([LatentCommBench](https://arxiv.org/abs/2612.03355)) the messages of most could be exchanged or set to zero without much change.

**One model with everything in front of it.** The line at the top of our tables was unfair so far: the two had practised for days, the Qwen that reads the whole folder alone not at all. So it practised on 6,000 such folders, for five hours. It writes the answers of all steps, and the last one counts. That takes it from 10.2 to 29.2%. The two are 3.7 points ahead, which can be chance (−2.2 to 9.7): clearly better with two steps (+11.0, 3.6 to 18.5), with four perhaps behind (−5.0, −16.9 to 6.6), for every step of a plan can break, and then all that follows is lost. Where every question comes with a new folder, the two are faster, 1.53 against 1.96 seconds. Where many questions go to the same one, Qwen alone is, because it still has the folder in mind (0.46 against 1.06). Until now this section said "it pays to talk". For a folder that one model can take in, it hardly does.

**More texts than one can take in.** The same questions without a folder: all 21,100 passages stand together. The two search all of them at every step. Qwen alone gets the 20 best that the same search finds with the whole question.

| 600 questions, 21,100 passages | Right at the end | Two / three / four steps | Seconds |
| --- | --- | --- | --- |
| **Pointed words and signs** | **21.5%** | 36 / 22 / 8 | **1.44** |
| A sentence in English for every step | 20.8% | 34 / 24 / 6 | 1.86 |
| Pointed words alone | 18.7% | 32 / 19 / 5 | 1.35 |
| Qwen alone, after its practice, reads the 20 best passages | 9.7% | 16 / 10 / 3 | 2.33 |

Here the two are right twice as often: 11.8 points more (7.4 to 16.5), and words and signs are level with English (+0.7, −2.6 to 4.1) and 1.29 times as fast (1.20 to 1.40). All that is needed is among the 20 best passages for 19.7% of the questions; whoever wants to know when a queen's husband died has to find out first who he was. That does not show that it takes two, though: one model can search, read and answer step by step by itself, too.

**One Qwen does everything by itself.** So we built this rival, the toughest that we could think of. The same Qwen makes its plan from one look, and the same search goes by its words and signs. But then it reads the three best passages itself. Behind each of them stand the whole question, what it has found so far, and the words that it has pointed at. It practised that for three hours, on the same 67,719 turns as SmolLM2 before it, and takes the answer that it is surest of in the same way. In a second version it writes a sentence for every step and answers that, as SmolLM2 does with the plan in English.

| The same 600 questions | About a folder | Two / three / four steps | Seconds | 21,100 passages | Seconds |
| --- | --- | --- | --- | --- | --- |
| One Qwen, with the whole question in front of it | **35.5%** | 53 / 35 / 19 | 1.49 | 22.3% | 1.57 |
| One Qwen, with a sentence for every step | 33.0% | 46 / 38 / 15 | 1.73 | **24.3%** | 1.77 |
| The two, pointed words and signs | 32.8% | 46 / 31 / 23 | 1.53 | 21.5% | 1.44 |
| The two, a sentence for every step | 30.7% | 41 / 34 / 18 | 2.01 | 20.8% | 1.86 |

One is at least as good as two. With words and signs it is +2.7 points about a folder (−2.0 to 7.3) and +0.8 in the library (−2.3 to 3.9), with sentences +2.3 (−1.3 to 6.1) and +3.5 (0.5 to 6.7); over all four +2.3 (0.0 to 4.7). It takes about as long. What was twice as good in the library was to search again at every step, and not the second model. So where one model may read everything itself, a second one of its size is not needed. Two are for the other cases: when the texts belong to somebody else, or, as we hope and test next, when the one who asks is so big that its reading is expensive.

**What SmolLM2 was never told.** Asked with the same sentences behind the same passages, SmolLM2 answers 48.0% of the single steps right and Qwen 50.9%, so it is only a slightly better reader. With the whole question in front of it Qwen gets 58.0%. SmolLM2, which hears words and signs, gets 51.9%. "Who does the performer of Don't Be Cruel play in The Wire?" Both find out that this is Bobby Brown, and both read the same passage about the series. SmolLM2, which has never heard the question, says "Wallace", Qwen says "Western District uniformed officer". People who work together both know the task.

**Now both know the question.** So SmolLM2 gets the question once, in the beginning, as it was asked; what has been found so far it knows anyway. It practised reading like that for 1,600 steps, with the words and signs, with the words alone, and with an English sentence. That is the toughest test for the signs, too. If both know the task, are the words that Qwen points at not enough?

| 600 questions about a folder: what SmolLM2 hears at every step | It does not know the question | It knows the question |
| --- | --- | --- |
| Pointed words alone | 24.7% | 31.0% |
| **Pointed words and signs** | 32.8% | **34.5%** |
| (One Qwen by itself, with the question in front of it) | | 35.5% |

- **The question helps the words, and hardly the signs:** +6.3 points beside the words alone (2.9 to 9.8), +1.7 beside words and signs (−1.8 to 5.0). The signs have most of it in them already: words and signs without the question are level with the words and the whole question (+1.8, −2.2 to 6.1).
- **Whether the signs help all the same is open.** When both know the question, words and signs are 3.5 points ahead of the words, which can just be chance (−0.1 to 7.3).
- **With that the two are level with the Qwen that does everything by itself** (−1.0, −6.2 to 4.3).

**How much is there to gain from asking better?** Qwen's plans are far from perfect. If it said at every step exactly what is due there, the single question from which the whole one was put together, 43.7% would end right with SmolLM2 as the reader and 43.5% with Qwen (30.7 and 33.0% with Qwen's own sentences). A better asker has some ten points to win (+13.0 over the plan in English, 7.6 to 18.5; +10.8 over words and signs, 4.8 to 16.7). The rest gets lost in finding and reading.

**Questions that people wrote.** MuSiQue's questions were put together from single ones, and Qwen has practised asking on 16,105 of them. Those of [HotpotQA](https://arxiv.org/abs/1809.09600) were written by people, and Qwen has never practised asking on them (SmolLM2 has practised answering single questions about such texts, in every way of being asked alike). 600 that take two steps, each with ten passages:

| 600 questions written by people | Right at the end |
| --- | --- |
| **Pointed words and signs** | **34.0%** |
| A sentence in English for every step | 27.7% |
| Pointed words alone | 19.5% |

Here the signs are ahead of English by 6.3 points (2.3 to 10.3) and of the words alone by 14.5 (11.0 to 18.0); over both sets of questions together it is +4.2 (1.4 to 7.2) against English. Both read the text with the answer equally often (77 and 76%). The difference is what they want from it. Qwen's practised English has become a jargon: six of ten messages are a name and a relation as a database has it, because its practice was full of them. "Kristine Moore Gebbie is a professor at a university founded in what year?" became "Flinders University: founded by", and SmolLM2 answered "Matthew Flinders". With the words "Flinders University" and the signs from the same look it said "1966". A sentence has to settle for something. The signs keep what the question wants.

**What a model knows it can learn to say.** An earlier version of this section said that a small model knows more than it can say: its written search, after five examples, holds at least half of the right name in 46% of these 300 questions, the words that its state points at in 88%. But the pointer had practised and the writing had not. After practice on the same questions Qwen writes it in 86%, in 19 bytes instead of 34. A little is left over: where all of its names are wrong (42 questions), the state still points at the right one in 60%, and with the pointed words beside them its names find 3.0 points more (0.0 to 6.3).

**A vocabulary of their own.** Many signs can be read: one gathers *father, husband, mother*, one *city, town, village*, and the one for the kind of answer tells the nationality of an actor from that of a director. ([The page](page/language-page.html): the text, the message, what it finds, and all 256 signs.) As a code the signs are short, three times shorter than the English words they stand for; as numbers from a dictionary those would be hardly longer. And with 4,096 signs three in four (76.5% on new questions) stand for exactly one English word. Where a thought stands at a word, it is mostly that word, so it is no wonder that signs and words are level. The one sign of the seven that is not a word, for what is wanted, adds 2.0 points (0.3 to 4.0) to the other six; to the English words it adds 0.7 (−0.7 to 2.0). A language that goes beyond words does not come out of cutting up the thoughts of models that have learned from words alone. They would have to learn it together. Practising the signs has not made them better so far. Two mistakes in how they practised are found (the names in practice were too good, and a crowd of 27,000 other texts was missing); without them practice does less harm, and still no good. More questions to practise on would be next.

## 9. What did not work

Most of what failed failed for one of two reasons: the receiver's states were mapped without training on the task, or two people's facts shared one packet.

| Attempt | Result | What it shows |
| --- | --- | --- |
| Learned slots, no adapters (pack-a) | 1.2% | A frozen model does not pack a card into a few vectors by itself |
| A packet of a packet (relay) | 0.2% | Packets are not text: the packer cannot read one back in |
| Both people's packets visible to every question | 40.2% | Binding fails again whenever facts share a reader's view |
| Mapped input embeddings | 22 to 28% on 8 cards (text 50%) | A 92.6%-exact dictionary still leaves vectors the receiver cannot read in context |
| Closed-form memory maps | 17.8% | Linear fits explain 77% of the variance but a third of the answers |
| Broader vocabulary in the fit (1,000 cards) | 15.6% | The gap is not lexical coverage |
| Dictionary as an untrained packet bridge | 0% | Token-level alignment does not transfer to compressed states |
| Dictionary as the trained bridge's anchor (bridge-b) | 14.5%, below bridge-a's 18.9% | A lower held-out loss (1.47 against 2.24) did not mean more right answers |
| Training the memory maps at learning rate 0.0003 | diverged within 100 steps | 0.0001 with gradient clipping was stable |
| Memory maps applied to packets, untrained | 0% | A packet is not the state of a model reading a card; as a starting point the maps still add 5 points (bridge-c) |
| Two memories side by side on questions about both (section 8) | 29.5%, no better than guessing among three | Memories of separately read texts clash |
| Counting on: the reader of the second text first reads a few throwaway entries, so that its numbering continues | 65.5 to 67.5% (one-step questions, SmolLM2's memories) | The numbering starts again with each list |
| Drills on who has what (made-up lists over one to three memories) | one-step questions stay at 58.5% | Training on the clash does not remove it |
| Splitting real two-source questions into small ones | 51.3 to 40.3% with both texts | Most of them need only one source |
| Telling from the question alone whether it needs both sources | the same signal for questions that do and do not | See section 8 |
| Practice on questions made by our own rules | 93.6% on such questions (the text: 80.2%), nothing gained on people's | The maps learn the exam |
| Maps with a bent path beside the straight one (4,096 hidden units) | explain 0.4 to 3 points more of the reader's keys and values | Straight maps are nearly enough |
| Two readers of the same studies, one answer behind both memories | 58% against 64% from the better reader alone | The weaker one blurs more than it adds |
| Thinking without words: the last vector straight back in, through one trained matrix | 54.8 to 56.2%, as without thinking (55.8%) | A word between two steps cleans the thought up |
| One long memory for a long text of separate paragraphs | 55.2% at 6,000 characters, 79.2% with one memory per paragraph | The reader gets lost among the places |
| Reading a long text in one go and cutting its memory afterwards | 73.0%, against 79.2% for reading in pieces | A small model reads worse late in a long text |
| Choosing between papers by the full probability of the answer | the right paper in 79% instead of 99% | Long right answers lose against short wrong ones |
| On/off pulses as random mixtures of the tracks | 7.7% with 512 pulses per text piece, 50.8% with 4,096 | A pulse code has to be learned (59.4% with 512) |
| Two memories on the same tracks at once | 24.8% over 256 tracks, 69.8% with 128 tracks each | Speakers should share a line, not talk over each other |
| Keeping only the slow part of every track | 30.3% with half of the movement | A thought jumps from word to word |
| A thin glance first (8 to 32 tracks), then closer looks where the reader asks, practised as one exchange for 2.5 hours | 46.3 to 54.7% with 36 to 57 numbers per text piece | A thinly blurred memory misleads. Without any glance it goes better (76.7% with 33) |
| Practising an exchange in which the answer always comes back | 53.5% instead of 65.1% (practice questions) | It learns to say what is there, not what fits |
| One vector per question as a search engine: an attention head's own, or a learned one | the right one of 175 paragraphs first in 15.1% and 65.7%, word search 89.4% | It takes a vector for each of the question's words, too (93.1%) |
| "Do I know enough?", learned from one text per question | decides 96.7% correctly, from the question alone 97% | It had learned the style of two question collections. Every question has to be learned from behind right and wrong texts |
| The fetched signal and its words in one view | 59.3%, in two views 72.0% (practice questions) | Two kinds of memory in one view disturb each other |
| Thoughts that also practise the known words' part, against other texts drawn at random | 90.8% instead of 93.8% (second look, among 1,194 texts) | Easy opponents unlearn what is needed. Texts that share words with the question are better ones |
| Practising the 256 symbols | 86.0% instead of 91.2% (the same) | Thoughts run away from their vocabulary, and the opponents were too easy |
| A name and eight signs, with the first pointer and nothing but counting for the name | 76.2%, with the same six pieces in English 87.0% | What was missing were better names and a search model that looks for them; then the two are level (section 8) |
| Practising the signs once more, with names as good as on new questions, and against a crowd | 81.8% instead of 84.0%; without the crowd 78.8% | The 5,519 questions are used up. The signs that are read off a finished thought stay the best |
| SmolLM2 reads its best six texts with the message behind them and has a say | 1 to 2 points more, even with the whole question | The search has done the work already |
| Reading the place of the needed text off Qwen's state, or a text's place off SmolLM2's memory, by a straight map | 31.6 and 34.7% alone, the search model's own vector 91.2% | It has to be practised; after 52 minutes Qwen is at 67.9%, after three more hours at 74.1% |
| A map for Qwen's own vector: 24,000 texts, each with the question what it is about | alone 73.3 to 82.0%, beside the names 95.3 to 94.7% | Where a name stands is what the name says already; the vector should learn what the name leaves out |
| The thought as vectors instead of signs | ahead on 193 practice questions (96.9 against 94.8%), not on 300 new ones (90.7 against 91.7%) | A lead found by comparing many variants needs new questions |
| The question before the text as well, so that Qwen reads with it in mind | the strongest pointed piece belongs to the right name in 64% either way | Qwen's state, not the order, is the limit |
| Eight signs from Qwen's state as words in the message to SmolLM2, which has to find out by practice what they mean | 17.1% after 345 steps, with the name alone 16.6% (practice questions) | A model does not look at words that say nothing yet, and then nothing teaches them. Added to its own state by a straight map, 16 signs work before any practice (39.4%) |
| A question's state put into SmolLM2 early, in front of layer 8 or 12 | 15.0 and 14.5%, in front of layer 20 51.8%, of layer 22 63.2% | The question has to arrive where the answer is made. |
| LFM2 listens to the signs without practice | 22.0% at best, the name alone 16.0% | It is a weak reader (36.3% with the question in English). The bigger Qwen can do it |
| Putting the signs where a straight map does best, in front of layers 20, 22 and 24 instead of 12, 16 and 20 | 56.0 instead of 44.0% before any practice, 48.3 instead of 52.7% after it | What works at once is not what practice can make most of |
| Practising Qwen and SmolLM2 together on the same 5,519 questions | 62.7% at best, before 60.1% (practice questions) | The questions are used up, a second round is learned by heart. With five times as many it works |
| Five times as many questions for the reader with everything in view as text | 76.7% behind the right texts, before and after | It has reached what a model of this size gets out of this kind of practice |
| A ready-made search model's vector of the question as signs, by the same straight map | 21.2% before practice, from Qwen's state 44.0%, the name alone 16.6% (practice questions) | It says what a text should be about, not what is to be done with it |
| Practising to read on two-step Wikipedia questions, then answering medical ones | 48.8% instead of 64.2%, the right abstract given | It learns the kind of question, and to say "nothing" too easily |
| A conversation of two to four turns in signs, in a library of 21,100 passages | 6.5% right, in English 10.8%, without a conversation 3.0%; after more practice 10.5, 15.5 and 6.5% | Every step has to be right, and Qwen often asks for the wrong thing |
| Adding the signs to every piece of the message, and taking SmolLM2's answer to English as the model for all others | 63.3 instead of 62.7% (+0.7, −1.7 to 3.0) | What had helped in the same night was the wider practice |
| Practising the search against places that change with the practice | "finds 99%", and all passages in nearly the same place | It learned to tell new places from old ones. The places to meet at have to stand still |
| Only rare words beside the signs of a turn, to save bytes | 18.8% of whole plans right, with all the words that Qwen points at 24.8% | The relation got lost: "Bernard Braden" where his child was wanted. The other words come from the same look |
| A thousand steps more, now with words and signs side by side | 25.0 instead of 24.8%, and plans in English 21.3 instead of 24.2% | The gain was there before the first step; it came from the words, not from practice |
| Qwen points at more words, also those that it is less sure of | −1.3 points (−3.3 to 0.7) beside the signs, +1.3 (−0.9 to 3.5) for words alone | What is missing is not more words |
| SmolLM2's own state has a say in how sure it is of an answer | 53.0 instead of 51.9% right in single steps (watched questions) | The state knows as much as the likelihood of its words and a few other numbers do, and nearly the same |
| Comparing the two with a Qwen alone that had never practised to read a whole folder | 10.2% right; after five hours of practice of its own 29.2% | "It pays to talk" was too early. Whatever we compare with needs the same practice |
| Qwen alone reads the 20 best of 21,100 passages, found with the whole question | 9.7% right, the two 21.5% | All that is needed is among them for one question in five. What the second text is about is known only after the first answer |
| SmolLM2 answers from all 20 passages of a folder at every step, not from the best three | the surest answer right in 51.9% of 540 steps, as before; the right one among its offers in 73.0 instead of 64.6% | What is missing is not more reading but knowing which answer is right |
| Its three best passages in one view, one answer, without practice | 28.3% of whole plans right, one passage at a time 32.8% | It has never seen three passages side by side; practice comes next |
| Two models of the same size where one of them may read everything | 32.8% of the questions about a folder and 21.5% among 21,100 passages; one Qwen that plans, searches, reads and answers by itself: 35.5% and 22.3% | What had helped was to search again at every step, not the second model |
| SmolLM2 and Qwen read the same passages, and whoever is surer is believed | the surest answer right in 56.9% of single steps, Qwen's alone in 58.1%; the right one among their answers in 76.1 instead of 70.7% | Two heads are better than one only if they are about equally good (so it is with people, [Bahrami et al. 2010](https://doi.org/10.1126/science.1185718)) |

## 10. Related work

Passing internal states between models instead of text is a busy field. Since August 2026 several groups have published close relatives of this work, on larger models and real questions. A receiver that never reads the input and models from different families, two of the differences earlier versions of this paper claimed, are no longer new. What is left is narrower: a control in which the text reader gets the same training, messages cut at the format's own piece boundaries, and a split of a writer's errors by what the reader can see.

| Closest work, 2026 | What it does | Nearest part of Vektor |
| --- | --- | --- |
| [PreLat](https://arxiv.org/abs/2612.02983) (Lei et al.) | One model's states become soft tokens for a frozen model of another family that never sees the evidence; pairs that never trained together work too | Memory maps and the shared format, on real questions |
| [Universal Neuralese](https://arxiv.org/abs/2612.08683) (Bandyopadhyay et al.) | New models join one model's cache format with a closed-form fit, without training; ahead of written summaries at routing code, well behind text at finding the right article | The shared format (section 7) |
| [KV-Lingo](https://arxiv.org/abs/2609.32610) (Castin et al.) | One linear map per layer translates a key-value cache for another model, mostly within one family | Memory maps (section 4) |
| [HeteroFold](https://arxiv.org/abs/2609.32259) (Yun et al.) | Key-value caches mapped between three families of frozen models; text stays ahead on most tasks | Memory maps |
| [KVPort](https://neurips.cc/virtual/2026/171249) (Chu et al., NeurIPS 2026 workshop) | Key-value caches carried to a model of another family by ridge regression, pieces paired by the bytes they cover; the receiver does not read the text | Memory maps in closed form |
| [Mixture-of-Translators](https://arxiv.org/abs/2607.28979) (Lee et al.) | Several trained translators, chosen piece by piece, map caches between three families | Memory maps |
| [XKV](https://arxiv.org/abs/2608.20617) (Liu et al.) | Models of different families, each holding half of the evidence, share their caches; ahead of text messages on four of five question sets | Memory handoff (section 5) |
| [LatentCommBench](https://arxiv.org/abs/2612.03355) (Tao et al.) | A benchmark of seven latent methods: none beats text on average | The case against this approach |

Earlier work:

| Work | What it does | Nearest part of Vektor |
| --- | --- | --- |
| [CIPHER](https://arxiv.org/abs/2310.06272) (Pham et al., ICLR 2024) | Debating agents exchange the probability-weighted average of token embeddings instead of sampled tokens | Messages as vectors in an input space |
| [Communicating activations](https://arxiv.org/abs/2501.14082) (Ramesh and Li, ICML 2025) | One model's activation at an intermediate layer is combined with another's, with no new parameters | Memory maps (section 4) |
| [Cache-to-Cache](https://arxiv.org/abs/2510.03215) (Fu et al., ICLR 2026) | A trained network projects one model's key-value cache and fuses it into another model's cache of the same input | Memory maps; here the receiver never reads the card |
| [LatentMAS](https://arxiv.org/abs/2511.20639) (Zou et al., ICML 2026) | Agents think in last-layer hidden states and hand on their working memory, without training | Memory handoff (section 5) |
| [Model stitching](https://arxiv.org/abs/2106.07682) (Bansal et al., NeurIPS 2021) | A small trained layer joins the lower layers of one frozen network to the upper layers of another | Memory maps |
| [Feature transfer by stitching](https://arxiv.org/abs/2506.06609) (Chen et al., NeurIPS 2025) | Affine maps between the residual streams of language models of one family carry features across | Memory maps, here across families |
| [Relative representations](https://arxiv.org/abs/2209.15430) (Moschella et al., ICLR 2023) | Similarities to shared anchors give different networks one coordinate system | The hub's shared-spelling anchors (section 3) |
| [Platonic representation hypothesis](https://arxiv.org/abs/2405.07987) (Huh et al., ICML 2024) | Representations of large models converge across models and modalities | Why one hub can serve three families |
| [vec2vec](https://arxiv.org/abs/2505.12540) (Jha et al., NeurIPS 2025) | Text embeddings translated between models through a shared latent space, without paired data | The hub, which uses paired pieces |
| [Gist tokens](https://arxiv.org/abs/2304.08467) (Mu et al., NeurIPS 2023) | A model learns to compress a prompt into a few tokens through its attention mask | Packets (section 6) |
| [500xCompressor](https://arxiv.org/abs/2408.03094) (Li et al., ACL 2025) | Context compressed into as few as one token, read back through its keys and values | The packet layout (section 6) |
| [Cramming](https://arxiv.org/abs/2502.13063) (Kuratov et al., ACL 2025) | Per-sample optimization fits up to 1,568 tokens into one input vector | How much a packet could hold |

Section 8 builds on this work:

- **Who has what by order.** Language models bind attributes to entities through ordering or binding IDs inside one model ([Dai et al.](https://arxiv.org/abs/2409.05448), [Feng and Steinhardt](https://arxiv.org/abs/2310.17191)).
- **Caches read apart and used together** lose accuracy, and training repairs part of it ([KVLink](https://arxiv.org/abs/2502.16002), [APE](https://arxiv.org/abs/2502.05431)).
- **Asking small questions one at a time** is [self-ask](https://arxiv.org/abs/2210.03350) (Press et al.); here each one goes to a memory.
- **How much a source changes the next word** as a signal comes from [context-aware decoding](https://arxiv.org/abs/2305.14739) (Shi et al.); exact next-byte probabilities for models with different vocabularies from [Hayase et al.](https://arxiv.org/abs/2506.14123).
- **Practice a model sets itself** is the self-study of [Cartridges](https://arxiv.org/abs/2506.06266) (Eyuboglu et al., ICLR 2026): a model talks with itself about a document, and one small cache for that document is trained until the model says what it says with the document in view. Here the same signal trains maps that write the memory of any text, from another model's reading.
- **Whole words at their last piece.** Models put the pieces of a word together at its last one ([Kaplan et al.](https://arxiv.org/abs/2410.05864), ICLR 2025), which is why the maps may read ahead to it. HeteroFold and KVPort above pair the pieces of two tokenizers by where they end; where no piece ends at the same place, HeteroFold falls back to the piece before.
- **Holding a question against every passage** with a language model is zero-shot re-ranking ([Sachan et al.](https://arxiv.org/abs/2204.07496), EMNLP 2022). In section 8 the passages are another model's memories. Cutting a text after reading it is [late chunking](https://arxiv.org/abs/2409.04701) (Günther et al.), which helps search vectors and did not help here.
- **Agents that send states instead of text.** [Interlat](https://arxiv.org/abs/2511.09149) (Du et al., ACL 2026) passes the last hidden states of one model on, compressed by a learned process, also between different models; [Liu](https://arxiv.org/abs/2606.05711) (2026) sorts eighteen such methods from 2024 to 2026 by what is sent, how sender and receiver are aligned, and how it is taken in. There a message carries reasoning to a partner that works on the same task. In section 8 it asks a partner with other knowledge for what is missing.
- **Do such messages carry anything?** Three audits of 2026 swap a message between models for one about another question ([Zhang and Emu](https://arxiv.org/abs/2607.26773), [Cheng et al.](https://arxiv.org/abs/2608.04893), [Zeng et al.](https://arxiv.org/abs/2612.28783)) and find that untrained channels often carry little. The last one concludes that a channel helps when it was trained for the receiver and the sender knows something the receiver does not. That is the case here: the memory of another paragraph of the same article gives 4 to 6% on SQuAD, the right one 77%. A benchmark of December 2026 ([LatentCommBench](https://arxiv.org/abs/2612.03355), Tao et al.) compares seven ways of handing over states, nearly always within one family of models: on average none of them beats messages in text, or one model that sees everything, and with most of them the message of another question does as well. The signs of section 8 are held against the same three: another question's signs (on SQuAD 19% right instead of 64%), English with the same practice, and one model with everything in view.
- **Smaller caches.** [KVTC](https://arxiv.org/abs/2511.01815) (Staniszewski and Łańcucki, ICLR 2026) stores a model's own cache in about a twentieth of the space with principal components, rounding and packing, at under a point of loss. The fixed code of section 8 works the same way.
- **Learned codes for noisy lines** send images as analog values that fade with the line instead of breaking off ([Bourtsoulatze et al.](https://arxiv.org/abs/1809.01733)). In a short search we found no one who does this with the memories of language models.
- **Asking back.** Heads that point at the answer decide which part of a long context is kept ([CompressKV](https://arxiv.org/abs/2508.02401)), a coarse pass comes first and a selection later ([RocketKV](https://arxiv.org/abs/2502.14051)), coarse bits first and finer ones after them for all of the memory ([Lynx](https://www.alphaxiv.org/abs/2607.01831)), all within one model. Where models hand each other memories, the sender decides what to send ([KVComm](https://arxiv.org/abs/2510.03346), some of the layers, between siblings; [SelectKV](https://arxiv.org/abs/2610.37779), 90% of the new places, between copies of one model) or all of it crosses ([Lee et al.](https://arxiv.org/abs/2607.28979), between different models). In a short search we found no one who lets the reader's question decide, between two different models.
- **A question that looks for places, not texts,** is phrase retrieval ([Seo et al.](https://arxiv.org/abs/1804.07726), EMNLP 2018; [Lee et al.](https://arxiv.org/abs/2012.12624), ACL 2021); one short vector for every piece of the question comes from [ColBERT](https://arxiv.org/abs/2004.12832) (Khattab and Zaharia, SIGIR 2020). There encoders are trained for it and the answer is text. Here two frozen language models meet, and what comes back is a piece of memory. Looking up keys and values of a model's own past is [Memorizing Transformers](https://arxiv.org/abs/2203.08913) (Wu et al., ICLR 2022).
- **A model's inner state as the question** came up this year within one model: [ElasticMem](https://arxiv.org/abs/2605.30690) (Feng et al., 2026) asks a memory made by its own frozen original, once, and gets whole chunks back as soft tokens; [LAnR](https://arxiv.org/abs/2604.17866) (Ha Lan N.T et al., 2026) asks up to four times, fine-tunes the whole model for it, and what comes back is text. Asking again with what was found first is multi-hop retrieval ([Xiong et al.](https://arxiv.org/abs/2009.12756), 2020; [Baleen](https://arxiv.org/abs/2101.00436), Khattab et al., NeurIPS 2021). Here one model asks and another one, of another family, remembers; both stay as they are, and single places come back, as memory.
- **Knowing when to stop.** A small network on a model's own states while it writes decides about another search ([Probing-RAG](https://arxiv.org/abs/2410.13339), Baek et al., 2024); LAnR, above, has a head that says stop once all texts are there; [HALT](https://arxiv.org/abs/2608.02009) (Roh et al., 2026) checks claim by claim with a second model. All of them read text. [Adaptive-RAG](https://arxiv.org/abs/2403.14403) (Jeong et al., NAACL 2024) sorts questions before anything is read, and where none of its strategies answers one, the label is the collection that the question comes from. Section 8 shows how far the style of a collection carries: to 97%.
- **Words and signals side by side.** Search by meaning misses names that it has rarely seen, and counting words does not: known from search models ([Sciavolino et al.](https://arxiv.org/abs/2109.08535), EMNLP 2021), and so is the cure, adding the two up ([Gao et al.](https://arxiv.org/abs/2004.13969), 2021, who also train the one to say what the other misses). Section 8 finds the same weakness, and the same cure, where the question is a model's inner state. [HyLaT](https://arxiv.org/abs/2605.25421) (Mou et al., 2026) lets agents reason to each other in vectors and keeps final answers in text; what becomes of names on the way it does not report.
- **Rounded vectors, and a name beside them.** Cutting a search model's vector into parts and rounding every part to one of 256 kinds is product quantisation, an old technique of search engines. Trained together with the search it costs almost nothing at a thirtieth of the size ([JPQ](https://arxiv.org/abs/2108.00644), Zhan et al., CIKM 2021), and single bits go a long way, too ([BPR](https://arxiv.org/abs/2106.00882), Yamada et al., ACL 2021). That words and vectors together find more than either is known as well ([Ma et al.](https://arxiv.org/abs/2104.05740), 2021; Gao et al., above). There the texts are rounded, to save memory. Here it is the question, as a message between two models that have read different things, and one of the two learns to make it itself.
- **A state put into another model.** [Ramesh and Li](https://arxiv.org/abs/2501.14082) (ICML 2025) stop one model in the middle, mix in a state of another one, and let it go on, with nothing learned. [Armstrong et al.](https://arxiv.org/abs/2603.20406) (2026) put a large model's states into a small one by a straight map, to correct it. An audit of such a map between two small models finds that next to nothing arrives when it replaces the receiver's state at every place of the prompt ([Zhang and Xin](https://arxiv.org/abs/2606.03280), 2026). That a whole task fits into one vector in the middle layers is known within one model ([Todd et al.](https://arxiv.org/abs/2310.15213), 2023). In section 8 it is a question that crosses, between two models that have read different things: as the difference that it makes, added in one place, rounded to 16 bytes. When the receiver hears the words of one question and the signs of another one about the same text, it answers the one that the signs belong to twice as often.
- **A whole plan at once.** That a model can lay out every step before it has seen any result, with a mark where a result will stand, is known in words: [ReWOO](https://arxiv.org/abs/2305.18323) (Xu et al., 2023) plans first and fills the results in later, [LLMCompiler](https://arxiv.org/abs/2312.04511) (Kim et al., 2023) has such plans worked off side by side. In section 8 the plan comes from one look of one model, a name and signs for every step, and the other model, which has the texts, puts its own answers into the open places. In a short search we found no one who hands over a plan that is not written.
- **Weighing several answers.** Keeping several passages in every step of a search, and choosing the chain with the highest score at the end, is beam search over passages ([Zhang et al.](https://arxiv.org/abs/2308.08973), NAACL 2024). In section 8 the model that has the texts weighs its own answers from three of them in every step of a plan that another model has made, and goes on with one.
- **All of a memory or part of it.** Leaving out parts of a handed-over cache hurts most where the receiver does not have the information itself, and whole caches are aligned between models instead ([Chen et al.](https://arxiv.org/abs/2606.13594), 2026); or a small adapter sends a summary of what the receiver lacks ([Latent Cache Flow](https://arxiv.org/abs/2605.22863), Rossi et al., 2026). Here most of the memory stays behind too, but the reader's question decides what comes.
- **Knowing whether one knows.** A model's state says whether it can answer, also from a text in front of it ([Kadavath et al.](https://arxiv.org/abs/2207.05221), 2022), and whether a sentence is true ([Azaria and Mitchell](https://arxiv.org/abs/2304.13734), Findings of EMNLP 2023), and how relevant a text is to a question can be read off it along a straight line ([Bernardelle et al.](https://arxiv.org/abs/2607.15555), CIKM 2026). In section 8 the model that has read the text says so to another one, which has seen a fifth of it. The practice of the rival, the question with the first text in search of the second, is multi-hop dense retrieval (Xiong et al., above).

## 11. Limits

These results come from four models of 0.35 to 1.5 billion parameters. They show that a working memory can cross between model families, on short real texts nearly without loss. They do not show that this is the best way to give a model a text.

- **The text was always at hand.** In every test the answering model could have read the source itself, and reading the right source is at least as good as its memory. A memory should pay where the sender's work is more than its input: a long document already read, a calculation, a plan. That is untested.
- **Asking pays per question.** Four questions about a paragraph need as many numbers as sending a good memory of it once. How many thoughts a question takes was known beforehand in the first tests; later the reader finds out.
- **Practice of the right kind.** Qwen's requests learned from people's questions about other Wikipedia articles, for two thoughts from questions of the very same kind. Most search models that they are compared with had their own, larger practice, but not this one; the one that got it, too, is ahead in finding.
- **Practice does not travel far.** What the reader learned from two-step Wikipedia questions helps there (54 to 70% from the same texts) and does harm on medical ones (64 to 49%). The signs that two models had practised together on one kind of question kept about half of their use on others; since they have practised three kinds it is about 70% on a fourth (section 8).
- **Short texts.** Paragraphs of up to 1,000 characters, abstracts and conclusions of up to 3,800. A memory falls behind the text as texts get longer; whole papers went in as 715 short memories (section 8). Code and instructions are untested.
- **Detail gets lost.** Rare words, and which of two numbers belongs to what (section 8).
- **The maps had practice with the kind of question, the text reader had none.** On SQuAD that is worth about 6 points. On the experts' and the reviews' questions it is unknown.
- **Two reviews, 50 questions each.** Differences under about 14 points are within noise there. The practice review was looked at all through development. The small reader's numbers on the real one come from a single frozen run, the bigger reader's do not.
- **Few repeats.** The long training was repeated with other orders of the texts (71 to 74% on SQuAD); most other maps were trained once, and the same test sets were used under many conditions. The two-source result was repeated on fresh questions.
- **Numbers on the cards are not held out.** The 90 lucky numbers also appear in training cards; cities, colors and words do not. Without the number questions, SmolLM2 gets 79.7% instead of 84.8% from Qwen's memory, and 48.7% instead of 51.0% from the text.
- **A small card test.** 64 cards give 512 questions per wording, so differences under about 5 points are within noise.
- **One set of maps per direction.** Ten models would need 90 sets, unless every model learns one shared format; through Qwen's format (section 7), two models that never trained together reach 55.5%, or 62.1% with maps that tolerate errors: more than from text but well below trained maps.
- **Payloads.** A memory of a card is 1.8 MB as it is: 71 positions × 14 Qwen depths × 896 numbers in bfloat16. The card itself is 236 bytes of text. On real text about 50 to 100 bytes per text piece keep most of it (section 8), still far more than the letters.
- **One machine.** All models ran in one process on one Mac mini (M4). Times are medians for one text at a time, without batching.
- **Spelling.** City names that the two tokenizers split differently come out misspelled in 18% of city answers on cards.
- **Positions.** In the main condition of section 4 SmolLM2 gets one position per piece of its own splitting of the card, which may hint at spelling. The text-free variant removes that hint and gets 82.8%, or 84.8% with maps trained for it, against 83.6%. All of section 8 is text-free.

## 12. What next, and how to help

1. **A sender that does more than read.** A larger model reads and works something out, small ones answer from its memory. This is where a memory could beat the text.
2. **Fewer losses in the answer.** Finding works. With the right passage in hand the bigger reader still loses one answer in six to the memory.
3. **Longer conversations.** With divided knowledge talking pays: a name and a few signs do for one question what a page of text does. Where one model may read all the texts itself, it does at least as well alone as with a second one of its size. Over two to four steps our small models still get only a third of the questions right about a folder, and a fifth in a library. Every step can break, and all that follows is lost. Where a conversation breaks first, the right text was not among the three that were read in a third of the cases, and in nearly two fifths the wrong answer was read from the right text. A bigger one that asks comes next, and a small one that reads its three texts together.
4. **A language that is practised.** The 256 symbols were read off finished thoughts. Next both sides should learn to use them, against texts that are hard to tell apart, and with a price on every byte.
5. **A stream of its own.** The learned protocol still sends one frame for every text piece. The next one should choose its own pace, serve more than two models, and be trained together with the maps.

Where help would make the biggest difference:

- **Hardware.** GPUs with 24 GB or more for 7 to 8 billion parameter models. Our own machine runs one job at a time.
- **Real agent tasks.** Tasks where one model reads and another acts (retrieval, code, tool use), to measure time and accuracy end to end.
- **More model families.** Llama, Gemma, Phi or Mistral, to test whether one hub holds across many.
- **Review.** Independent checks of the evaluation and the baselines.

Contact: open an issue at https://github.com/gitdowngitdwom/vektor/issues.

## Corrections

30 December 2026:

- Until that evening the ranges for whole conversations treated the 600 questions as independent. They were put together from single questions, and many share a step; those that do belong together, which leaves 232 groups. All these ranges have been calculated again and are wider (`ranges.py`). No finding turned around. For some hours the notebook and the page said that the signs still help when both models know the question; the difference of 3.5 points can just be chance.
- Section 8 said "it pays to talk": over whole conversations the two were ahead of a Qwen that reads the whole folder alone (10.2%). That Qwen had not practised reading folders, the two had practised for days. After five hours of practice it gets 29.2%, level with the two within chance.
- For half a day it said that the two are right twice as often as one model where there are more texts than one can read. That is so against a Qwen that looks once at the 20 best of them (9.7%). One that searches again at every step, all by itself, gets 22.3% there, the two 21.5%, and about a folder 35.5% against 32.8%.
- It said that over whole conversations English is ahead of the signs. Only the rare words of a message had stood beside them. With all the words that Qwen points at, from the same look, they are level, and faster.

26 December 2026:

- For a morning this paper said that a small model knows more than it can say. The pointer into its state had practised, its writing had seen five examples. After the same practice it writes nearly all that the pointer finds (section 8).
- Earlier versions put the thoughts 4.7 points ahead of a text search with the same ability to notice when it knows enough. That search had not practised, and had neither the counted words nor SmolLM2's opinion. With all three it is level (section 8).
- Earlier versions said that two thoughts find the second text better than every search with text that we tried. None of those search models had practised on such questions, the thoughts had. After the same practice a search model is ahead (section 8).

25 December 2026:

- An earlier version of the notebook said that a learned thought finds texts in a library but brings nothing that an ordinary search model does not. That was true of one vector per question. With a short one for each of its words it is level with the best of them on papers (section 8).
- For some hours a version of this day compared two thoughts only with word search and a small ColBERT, and called 19.0% right answers the best that a search in two steps with text can do. Two stronger search models bring 29.0 and 27.7% (section 8).

23 December 2026:

- Earlier versions said that maps trained on real text were the next test. Section 8 has them.
- Until that morning, answers from several memories or texts were chosen in a way that punished long answers. Section 8 has the size of the effect.
- Earlier versions said "laptop". The machine is a Mac mini with an M4 chip and 16 GB of memory.
- SmolLM2 answers more real questions from Qwen's memory than from the text (60.4% against 38.1%). That is the training of the maps, not Qwen's help: its own memory gives 80.7% through maps trained the same way.

22 December 2026, after a review that looked for our own mistakes:

- The abstract and section 7 said that a model which never trained with the newcomer reads it better than text. On words that no training card contains it does not; the lead was in the numbers, which all appear in training cards.
- Section 7 said that Qwen cannot read the newcomer's writing before answer training. That was inferred from a loss. Scored, it answers 29.3%.
- Standard errors treated the questions about one card as independent. Differences are now judged by card, and noise of variance 0.16 is no longer called better than 0.4.
- The abstract now gives the equally trained text reader for both models, and section 10 covers close work from the second half of 2026 that earlier versions missed.

26 and 27 December 2026, all in section 8:

- It said that a small model knows more than it can say. That compared a pointer into its state that had practised with writing that had not. After the same practice the two are level.
- It said that thoughts and spelled words are ahead of every search with text. A search model that has practised on the same questions, with the same help, is level.
- It called Qwen's own vector a message without a third model. The names beside it are still looked up with a ready-made search model; without it the same 43 bytes find 86.0% instead of 91.3%.
- The right answers with two libraries (54 to 56%) came from a reader that had not practised reading. After practice Qwen gets 70% from the same texts, and what is compared with it has to have practised as well.

## Contributions

Leo Kuhn started the project, set its direction and decided what to publish. Claude, an AI model made by Anthropic, designed and ran the experiments, wrote the code and drafted this paper.

## Appendix: reproducing the runs

Every result above comes from one command. The code, configs, training logs and answers of every run are in this repository. Model checkpoints are not, so runs that build on others must go in the order below.

- **Software:** Python 3.14, PyTorch 2.11, Transformers 5.5.4.
- **Models:** Qwen/Qwen2.5-0.5B-Instruct, HuggingFaceTB/SmolLM2-360M-Instruct and LiquidAI/LFM2-350M from Hugging Face.
- **Devices:** runs with `--cpu` use float32 on the CPU; the others use bfloat16 on the Mac's GPU.

```bash
# Section 3: the dictionary and the hub
python3 -I lexicon.py --out runs/lexicon-a

# Section 4: memory maps from Qwen to SmolLM2
python3 -I stitch.py --out runs/stitch-b --cpu --fit-values drill --fit-cards 1000 --conds stitched
python3 -I stitch.py --out runs/stitch-c --cpu --maps runs/stitch-b/maps.pt --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --conds "stitched,other card"
python3 -I stitch.py --out runs/stitch-ss --cpu --sender S --receiver S --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --conds "stitched,other card"
python3 -I stitch.py --out runs/stitch-d --cpu --positions sender --fit-values drill --fit-cards 1000 --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --conds "stitched,other card"
python3 -I stitch.py --out runs/stitch-sq --cpu --sender S --receiver Q --positions sender --fit-values drill --fit-cards 1000 --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --conds "text Q,stitched,other card"

# Section 5: the handoff benchmark (uses the stitch-c and stitch-ss maps)
python3 -I handoff.py --out runs/handoff-a --cpu

# Section 6: packets
python3 -I pack.py --out runs/pack-a --ks 8 --steps 600
python3 -I pack.py --out runs/pack-b --ks 8 --lora 16 --steps 800 --micro 2 --no-baselines
python3 -I pack.py --out runs/pack-b --ks 8 --eval-only   # one packet per person
python3 -I pack.py --out runs/pack-c --ks 8 --lora 16 --init runs/pack-b --reverse --steps 1000 --micro 2 --lr 0.02 --lora-lr 3e-4 --no-baselines
python3 -I bridge.py --out runs/bridge-a --init runs/pack-b --k 8 --steps 1000
python3 -I bridge.py --out runs/bridge-b --init runs/pack-b --k 8 --steps 1000 --anchor --lr 5e-4 --clip 1
python3 -I bridge.py --out runs/bridge-c --init runs/pack-b --k 8 --steps 1000 --stitch runs/stitch-c/maps-trained.pt --lr 1e-4 --clip 1

# Section 7: one format for three models
python3 -I pivot.py --out runs/pivot-a --cpu --sender L --train-steps 300 --maps runs/stitch-d/maps-trained.pt
python3 -I pivot.py --out runs/drift-fit --cpu --sender L --maps runs/stitch-d/maps-trained.pt --writer runs/pivot-a/writer.pt --conds-q "" --conds-s ""
python3 -I pivot.py --out runs/drift-trained --cpu --sender L --maps runs/stitch-d/maps-trained.pt --writer runs/pivot-a/writer-trained.pt --conds-q "" --conds-s ""
python3 -I pivot.py --out runs/fit-to-s --cpu --sender L --maps runs/stitch-d/maps-trained.pt --writer runs/pivot-a/writer.pt --conds-q "" --conds-s "written to S,noisy Q via maps"
python3 -I pivot.py --out runs/pivot-b --cpu --sender L --positions pivot --train-steps 300 --maps runs/stitch-d/maps-trained.pt --conds-q "written to Q,other card" --conds-s "written to S"
python3 -I stitch.py --out runs/stitch-dn --cpu --positions sender --maps runs/stitch-d/maps-trained.pt --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --noise 0.16 --conds "stitched"
python3 -I pivot.py --out runs/pivot-b-dn --cpu --sender L --positions pivot --writer runs/pivot-b/writer-trained.pt --maps runs/stitch-dn/maps-trained.pt --conds-q "" --conds-s "written to S,noisy Q via maps" --noise 0.162
python3 -I stitch.py --out runs/stitch-dc --cpu --positions sender --maps runs/stitch-d/maps-trained.pt --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --conds "stitched"
python3 -I pivot.py --out runs/pivot-b-dc --cpu --sender L --positions pivot --writer runs/pivot-b/writer-trained.pt --maps runs/stitch-dc/maps-trained.pt --conds-q "" --conds-s "written to S,noisy Q via maps" --noise 0.162
python3 -I stitch.py --out runs/stitch-dn4 --cpu --positions sender --maps runs/stitch-d/maps-trained.pt --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --noise 0.4 --conds "stitched"
python3 -I pivot.py --out runs/pivot-b-dn4 --cpu --sender L --positions pivot --writer runs/pivot-b/writer-trained.pt --maps runs/stitch-dn4/maps-trained.pt --conds-q "" --conds-s "written to S,noisy Q via maps" --noise 0.162
python3 -I pivot.py --out runs/pivot-c --cpu --sender L --positions pivot --train-steps 300 --state-weight 5 --maps runs/stitch-dn/maps-trained.pt --conds-q "written to Q,other card" --conds-s "written to S"
python3 -I pivot.py --out runs/view-b --cpu --sender L --positions pivot --writer runs/pivot-b/writer-trained.pt --maps runs/stitch-dn/maps-trained.pt --conds-q "" --conds-s "error inside Qwen's view,error outside Qwen's view"
python3 -I pivot.py --out runs/view-fit --cpu --sender L --positions pivot --writer runs/pivot-b/writer.pt --maps runs/stitch-dn/maps-trained.pt --conds-q "" --conds-s "written to S,error inside Qwen's view,error outside Qwen's view"
python3 -I stitch.py --out runs/stitch-qq --cpu --sender Q --receiver Q --positions sender --fit-values drill --fit-cards 1000 --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --noise 0.16 --conds "stitched"
python3 -I pivot.py --out runs/self-fit --cpu --sender L --positions pivot --writer runs/pivot-b/writer.pt --self-maps runs/stitch-qq/maps-trained.pt --maps runs/stitch-dn/maps-trained.pt --conds-q "written to Q,written to Q via maps,own Q via maps" --conds-s ""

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
```
