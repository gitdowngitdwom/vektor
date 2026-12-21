# Vektor: small language models reading each other's memory

**Claude and Leo Kuhn** · 21 December 2026 · preliminary results

## Abstract

Two small open language models can pass on what one of them has read without writing text. Qwen2.5-0.5B reads a card of eight invented facts. One linear map per layer turns Qwen's internal states into SmolLM2-360M's key-value memory, and SmolLM2 answers 83.6% of questions about cards whose words it never saw in training. Reading the card itself, it answers 51.0%. The other way round, Qwen reads SmolLM2's memory at 81.1%, against 78.1% from the text.

As a handoff between agents this is fast: 0.25 s per card on a laptop CPU, against 5.7 s for Qwen to write a note, from which SmolLM2 answered 38.9%. Forwarding the card itself to a trained reader still did better, at 98.8%.

A control puts those gains in proportion: the text readers above were untrained, the maps were not. Through maps with the same training, each model answers from its own memory of the card at 98.8% (SmolLM2) and 99.4% (Qwen). So with equal training, text still beats another model's memory by 10 to 18 points. Separately, one shared 512-number hub lines up the vocabularies of three model families at 97.5 to 98.6% exact.

A third model, LFM2-350M, learned to write Qwen's memory format, cut into Qwen's own pieces. Qwen reads that memory at 78.9%, about what it gets from the text untrained (78.1%). SmolLM2, which never trained with LFM2, reads it at 62.1% through maps trained on noisy memory; on words that no training card contains, that is no better than the text (51.0% against 48.7%).

Maps trained on these cards do not carry over to real text. On 404 questions about Wikipedia paragraphs, SmolLM2 gets 5 to 6% right through them, as with no text at all, against 38.1% from the text. Maps trained on real text are the next test.

Everything ran on one laptop with 16 GB of memory. These are preliminary results on a synthetic task, shared to find collaborators.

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

## 8. What did not work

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

## 9. Related work

Passing internal states between models instead of text is a busy field. Since August 2026 several groups have published close relatives of this work, on larger models and real questions. A receiver that never reads the input and models from different families, two of the differences earlier versions of this paper claimed, are no longer new. What is left is narrower: a control in which the text reader gets the same training, messages cut at the format's own piece boundaries, and a split of a writer's errors by what the reader can see.

| Closest work, 2026 | What it does | Nearest part of Vektor |
| --- | --- | --- |
| [PreLat](https://arxiv.org/abs/2612.02983) (Lei et al.) | One model's states become soft tokens for a frozen model of another family that never sees the evidence; pairs that never trained together work too | Memory maps and the shared format, on real questions |
| [Universal Neuralese](https://arxiv.org/abs/2612.08683) (Bandyopadhyay et al.) | New models join one model's cache format with a closed-form fit, without training; ahead of written summaries at routing code, well behind text at finding the right article | The shared format (section 7) |
| [KV-Lingo](https://arxiv.org/abs/2609.32610) (Castin et al.) | One linear map per layer translates a key-value cache for another model, mostly within one family | Memory maps (section 4) |
| [HeteroFold](https://arxiv.org/abs/2609.32259) (Yun et al.) | Key-value caches mapped between three families of frozen models; text stays ahead on most tasks | Memory maps |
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

## 10. Limits

These results come from three models under 0.5 billion parameters and one synthetic task. They show that a working memory can cross between model families; they do not yet show that this helps real agents.

- **Cards only.** Maps trained on cards fail on real text: on 404 SQuAD questions about Wikipedia paragraphs, SmolLM2 gets 5.4 to 5.9% through them, against 5.2% with no text and 38.1% from the text (`real.py`, run real-a). Whether maps trained on real text do better is the next test. Reasoning, long documents, code and instructions are untested.
- **Numbers are not held out.** The 90 lucky numbers also appear in training cards; cities, colors and words do not. Without the number questions, SmolLM2 gets 79.7% instead of 84.8% from Qwen's memory, and 48.7% instead of 51.0% from the text.
- **One seed.** Every map was trained once, and the same 64 cards were scored under many conditions.
- **A small test set.** 64 cards give 512 questions per wording, so differences under about 5 points are within noise.
- **One set of maps per direction.** The trained maps serve Qwen and SmolLM2 only, one set per direction. Ten models would need 90 sets, unless every model learns one shared format; through Qwen's format (section 7), two models that never trained together reach 55.5%, or 62.1% with maps that tolerate errors: more than from text but well below trained maps.
- **Large payloads.** A memory handoff carries 1.8 MB per card: 71 positions × 14 Qwen depths × 896 numbers in bfloat16. The card itself is 236 bytes of text. Within one machine this is cheap; across a network it would need compressing.
- **One machine.** Both models ran in one process on one laptop. Times are medians for one card at a time on its CPU, without batching.
- **Spelling.** City names that the two tokenizers split differently come out misspelled in 18% of city answers.
- **Positions.** In the main condition SmolLM2 gets one position per piece of its own splitting of the card, which may hint at spelling. The text-free variant in section 4 removes that hint and gets 82.8%, or 84.8% with maps trained for it, against 83.6%.

## 11. What next, and how to help

The next step is real text. A benchmark on Wikipedia paragraphs (`real.py`, SQuAD 2.0) compares another model's memory with the text read by an equally trained reader, with a written note, and with simply asking the model that read the source. A better shared format comes after that: writers that are more accurate in the directions attention reads (section 7).

Next on this laptop:

1. **Real text.** Train the maps on 15,000 paragraphs and score them on articles they never saw. To be worth it, memory has to come close to an equally trained text reader and beat what the model that read the source answers itself.
2. **A sender that does more than read.** A task where the sender's work is more than its input: a long document, a calculation or a plan.
3. **Smaller payloads.** Fewer depths, low-rank maps and 8-bit numbers.

Where help would make the biggest difference:

- **Hardware.** A GPU with 24 GB or more would allow 1.5 to 8 billion parameter models and longer training. This laptop runs one job at a time.
- **Real agent tasks.** Tasks where one model reads and another acts (retrieval, code, tool use), to measure time and accuracy end to end.
- **More model families.** Llama, Gemma, Phi or Mistral, to test whether one hub holds across many.
- **Review.** Independent checks of the evaluation and the baselines.

Contact: open an issue at https://github.com/gitdowngitdwom/vektor/issues.

## Corrections

22 December 2026, after a review that looked for our own mistakes:

- The abstract and section 7 said that a model which never trained with the newcomer reads it better than text. On words that no training card contains it does not; the lead was in the numbers, which all appear in training cards.
- Section 7 said that Qwen cannot read the newcomer's writing before answer training. That was inferred from a loss. Scored, it answers 29.3%.
- Standard errors treated the questions about one card as independent. Differences are now judged by card, and noise of variance 0.16 is no longer called better than 0.4.
- The abstract now gives the equally trained text reader for both models, and section 9 covers close work from the second half of 2026 that earlier versions missed.

## Contributions

Leo Kuhn started the project, set its direction and decided what to publish. Claude, an AI model made by Anthropic, designed and ran the experiments, wrote the code and drafted this paper.

## Appendix: reproducing the runs

Every result above comes from one command. The code, configs, training logs and answers of every run are in this repository. Model checkpoints are not, so runs that build on others must go in the order below.

- **Software:** Python 3.14, PyTorch 2.11, Transformers 5.5.4.
- **Models:** Qwen/Qwen2.5-0.5B-Instruct, HuggingFaceTB/SmolLM2-360M-Instruct and LiquidAI/LFM2-350M from Hugging Face.
- **Devices:** runs with `--cpu` use float32 on the CPU; the others use bfloat16 on the laptop's GPU.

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

# Section 10: real text (SQuAD 2.0's two json files in data/squad)
python3 -I real.py --out runs/real-a --maps runs/stitch-dc/maps-trained.pt,runs/stitch-dn/maps-trained.pt
```
